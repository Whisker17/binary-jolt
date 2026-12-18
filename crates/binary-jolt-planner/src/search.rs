//! Exact bytes-first schedule search over the geometry and agreement grid.

use std::cmp::Reverse;
use std::collections::{BTreeMap, HashMap};
use std::sync::Arc;

use binary_jolt_verifier::grinding::policy::DEFAULT_MAX_BITS;
use binary_jolt_verifier::whir::params::LevelKind;
use binary_jolt_verifier::whir::params::{ParameterSet, SetRole, MAX_DOMAIN_VARIABLES};
use num::bigint::BigUint;
use num::One;
use rayon::prelude::*;
use std::ops::RangeInclusive;
use thiserror::Error;

use crate::cost::{MAX_BITS, STATIC_ROW_EXPONENTS, TRACE_EXPONENTS};
use crate::exact::{Bytes, Dyadic};
use crate::geometry::{level0_layout, successors, Shape};
use crate::levels::{level_options, Body, Kinds};
use crate::phases::{
    entry_cost, entry_phases, fixed_part, Phase, Site, COMMIT_SAMPLE_ERROR_BITS,
    SAMPLED_SNAPSHOT_FROM,
};
use crate::row::{Role, Row, RowId};
/// Snapshot exponents `s`.
pub const SNAPSHOT_EXPONENTS: RangeInclusive<u32> = 3..=29;

/// Bytes first, with total difficulty bits as the tie breaker.
#[derive(Clone, Copy, Default, PartialEq, Eq, PartialOrd, Ord, Debug)]
struct Score(Bytes, u64);

impl Score {
    fn plus(self, bytes: Bytes, bits: u64) -> Self {
        Self(self.0 + bytes, self.1 + bits)
    }
}

type Path = Option<Arc<PathLevel>>;

struct PathLevel {
    body: Arc<Body>,
    previous: Path,
}

#[derive(Clone, Default)]
struct Prefix {
    score: Score,
    path: Path,
}

type ByQueries = BTreeMap<u64, Prefix>;
type Pending = BTreeMap<(Reverse<u32>, Shape, usize), ByQueries>;

pub(crate) struct LevelCaps {
    pub site: u32,
    pub positions: u32,
}

pub(crate) fn level_caps(id: RowId, index: usize, max_bits: u32) -> LevelCaps {
    let RowId::Trace { t, .. } = id else {
        return LevelCaps {
            site: max_bits,
            positions: max_bits,
        };
    };
    let i = u32::try_from(index).unwrap_or(u32::MAX);
    let site = DEFAULT_MAX_BITS
        .saturating_sub(i.saturating_mul(2))
        .min(t.saturating_sub(4).max(12))
        .min(max_bits);
    let positions = match index {
        1 => site.min(16),
        2 => site.min(14),
        3 => site.min(12),
        _ => site,
    };
    LevelCaps { site, positions }
}

#[derive(Clone, Copy)]
struct Search {
    id: RowId,
    cap: u32,
    kinds0: Kinds,
    step: u32,
    reset_rate: Option<u32>,
}

impl Search {
    fn entry(
        self,
        body: &Body,
        index: usize,
        cap: u32,
        prefix: &[(u64, Prefix)],
    ) -> Option<Prefix> {
        let first = index == 0;
        let mut best: Option<Prefix> = None;
        let previous = prefix.iter().map(|(q, p)| (Some(*q), p.clone()));
        let first_entry = first.then(|| (None, Prefix::default()));
        for (q, p) in first_entry.into_iter().chain(previous) {
            let (phases, samples) =
                entry_phases(&body.level, index, q, self.id.role(), self.id.mu());
            if first && self.id.role() == Role::Snapshot {
                let ceiling = Dyadic::new(BigUint::one(), COMMIT_SAMPLE_ERROR_BITS);
                if phases
                    .iter()
                    .any(|p| p.site == Site::CommitSamples && p.error > ceiling)
                {
                    continue;
                }
            }
            if phases.iter().any(|p| p.bits > cap) {
                // Later entry difficulty is nondecreasing in the previous query count.
                break;
            }
            let Some((_, bytes)) = entry_cost(&phases, samples, index) else {
                continue;
            };
            let score = p.score.plus(bytes, bit_sum(&phases));
            if best.as_ref().is_none_or(|best| score < best.score) {
                best = Some(Prefix {
                    score,
                    path: p.path,
                });
            }
        }
        best
    }

    fn at_shape(self, shape: Shape, index: usize, incoming: ByQueries) -> ByQueries {
        let first = index == 0;
        let caps = level_caps(self.id, index, self.cap);
        // A shorter/equal prefix with fewer queries stays shorter/equal through any
        // next entry. Only the batching loss depends on the previous query count.
        let mut least = None;
        let prefix: Vec<_> = incoming
            .into_iter()
            .filter(|(_, p)| {
                if least.is_some_and(|l| l <= p.score) {
                    return false;
                }
                least = Some(p.score);
                true
            })
            .collect();
        let (k, c, d) = shape;
        let kinds = if first {
            self.kinds0
        } else {
            Role::Trace.kinds0()
        };
        let mut out = ByQueries::new();
        let mut entries: HashMap<_, Option<Prefix>> = HashMap::new();
        for body in level_options(k, c, d, kinds) {
            let v = &body.level;
            if v.gq > caps.positions || v.gf.iter().any(|&g| g > caps.site) {
                continue;
            }
            let prefix = entries
                .entry((v.kind, v.entry_list()))
                .or_insert_with(|| self.entry(&body, index, caps.site, &prefix));
            let Some(prefix) = prefix else { continue };
            let overhead = if first { 0 } else { 40 };
            let bits = v.gf.iter().copied().map(u64::from).sum::<u64>() + u64::from(v.gq);
            let score = prefix.score.plus(body.bytes + Bytes::whole(overhead), bits);
            keep_best(&mut out, v.q, score, || {
                Some(Arc::new(PathLevel {
                    body,
                    previous: prefix.path.clone(),
                }))
            });
        }
        out
    }

    fn best(self, root: Shape) -> Option<(Score, Path)> {
        let key = |shape: Shape, index| (Reverse(shape.1), shape, index);
        let mut pending = Pending::from([(key(root, 0), ByQueries::new())]);
        let mut best = None;
        while let Some(((_, shape, index), incoming)) = pending.pop_first() {
            let outgoing = self.at_shape(shape, index, incoming);
            if let Some(p) = outgoing.values().min_by_key(|p| p.score) {
                let (closing, _, bytes) = fixed_part(self.id.mu(), &[shape]);
                if closing.iter().all(|&g| g <= self.cap) {
                    let score = p
                        .score
                        .plus(bytes, closing.into_iter().map(u64::from).sum());
                    if best.as_ref().is_none_or(|(old, _)| score < *old) {
                        best = Some((score, p.path.clone()));
                    }
                }
            }
            if outgoing.is_empty() {
                continue;
            }
            for next in successors(shape, self.reset_rate.filter(|_| index == 0), self.step) {
                let dest = pending.entry(key(next, index + 1)).or_default();
                for (&q, p) in &outgoing {
                    keep_best(dest, q, p.score, || p.path.clone());
                }
            }
        }
        best
    }
}

fn keep_best(out: &mut ByQueries, q: u64, score: Score, path: impl FnOnce() -> Path) {
    if out.get(&q).is_none_or(|p| score < p.score) {
        let _ = out.insert(
            q,
            Prefix {
                score,
                path: path(),
            },
        );
    }
}

fn bit_sum(phases: &[Phase]) -> u64 {
    phases.iter().map(|p| u64::from(p.bits)).sum()
}

/// Find the smallest row over the planner's geometry and agreement grid, with
/// the row policy and per-site maximum. The checked schedule has per-phase error at most 2^-128.
pub fn search_row(id: RowId, max_bits: u32) -> Option<Row> {
    let supported = match id {
        RowId::Trace { t, set } => TRACE_EXPONENTS.contains(&t) && has_row(t, set),
        RowId::Static { b_s } => STATIC_ROW_EXPONENTS.contains(&b_s),
        RowId::Snapshot { s } => SNAPSHOT_EXPONENTS.contains(&s),
        RowId::AuxiliaryPricing { t, rate } => (1..=22).contains(&t) && (9..=10).contains(&rate),
    };
    if max_bits > MAX_BITS || !supported {
        return None;
    }
    let (r0, shrink) = rates(id);
    let (role, mu) = (id.role(), id.mu());
    let kinds0 = match id {
        RowId::Snapshot { s } if s >= SAMPLED_SNAPSHOT_FROM => Kinds::Only(LevelKind::Johnson),
        RowId::Snapshot { .. } => Kinds::Only(LevelKind::Exact),
        _ => role.kinds0(),
    };
    let root = level0_layout(mu, r0);
    let variants: Vec<_> = if role.reset() {
        (1..=3).flat_map(|r| [(Some(r), 1), (Some(r), 2)]).collect()
    } else {
        vec![(None, shrink)]
    };
    let (score, path) = variants
        .into_iter()
        .filter_map(|(reset_rate, step)| {
            Search {
                id,
                cap: max_bits,
                kinds0,
                step,
                reset_rate,
            }
            .best(root)
        })
        .min_by_key(|(score, _)| *score)?;
    let mut levels = Vec::new();
    let mut next = path.as_deref();
    while let Some(node) = next {
        levels.push(Arc::clone(&node.body));
        next = node.previous.as_deref();
    }
    levels.reverse();
    let row = make_row(id, levels)?;
    assert!(row
        .levels
        .iter()
        .all(|body| body.level.well_formed().is_ok()));
    let opening = row.opening_phases(false);
    assert_eq!(score, Score(row.bytes, bit_sum(&opening)));
    assert!(opening
        .iter()
        .chain(&row.commit_phases())
        .all(|p| p.within_target() && p.bits <= max_bits));
    Some(row)
}

/// Every parameter set, trace and auxiliary, in id order.
pub fn parameter_sets() -> Vec<ParameterSet> {
    (1..=u8::MAX)
        .filter_map(|id| ParameterSet::new(id).ok())
        .collect()
}

/// The [`SetRole::Trace`] sets in id order: the configured sets, sources and join tails of
/// the committed selection. The auxiliary sets take no part in it.
pub fn trace_parameter_sets() -> Vec<ParameterSet> {
    parameter_sets()
        .into_iter()
        .filter(|set| set.role() == SetRole::Trace)
        .collect()
}

/// Whether `set` has a trace-role row at `t`: its level-0 domain fits
/// [`MAX_DOMAIN_VARIABLES`]. Every trace set has a row at every `t`.
pub fn has_row(t: u32, set: ParameterSet) -> bool {
    let (_, _, d) = level0_layout(t + 1, u32::from(set.log_inverse_rate()));
    d as usize <= MAX_DOMAIN_VARIABLES
}

/// Every row of the manifest, in manifest order: trace-role rows by (t, set), statics by
/// `b_s`, snapshots by `s`.
pub fn jobs() -> Vec<RowId> {
    let mut out = Vec::new();
    for t in TRACE_EXPONENTS {
        for set in parameter_sets() {
            if has_row(t, set) {
                out.push(RowId::Trace { t, set });
            }
        }
    }
    out.extend(STATIC_ROW_EXPONENTS.map(|b_s| RowId::Static { b_s }));
    out.extend(SNAPSHOT_EXPONENTS.map(|s| RowId::Snapshot { s }));
    out.extend(
        (1..=22).flat_map(|t| (9..=10).map(move |rate| RowId::AuxiliaryPricing { t, rate })),
    );
    out
}

#[derive(Debug, Error)]
#[error("no schedule within the default grinding class for {0}")]
pub struct NoSchedule(pub RowId);

/// Searches the current rayon pool, largest jobs first, and returns the rows
/// in manifest order. `progress` sees each finished job.
pub fn generate(progress: impl Fn(RowId) + Sync) -> Result<Vec<Row>, NoSchedule> {
    let ids = jobs();
    let weight = |id: RowId| match id {
        RowId::Trace { t, .. } | RowId::AuxiliaryPricing { t, .. } => t,
        RowId::Static { b_s } => b_s + 2,
        RowId::Snapshot { s } => s + 2,
    };
    let mut order: Vec<usize> = (0..ids.len()).collect();
    order.sort_by_key(|&i| Reverse(weight(ids[i])));
    let rows: Result<Vec<(usize, Row)>, NoSchedule> = order
        .par_iter()
        .with_max_len(1)
        .map(|&i| {
            let id = ids[i];
            let row = search_row(id, DEFAULT_MAX_BITS).ok_or(NoSchedule(id))?;
            progress(id);
            Ok((i, row))
        })
        .collect();
    let mut rows = rows?;
    rows.sort_by_key(|r| r.0);
    Ok(rows.into_iter().map(|r| r.1).collect())
}

/// `(r0, shrink)` of an opening's geometries.
pub(crate) fn rates(id: RowId) -> (u32, u32) {
    match id {
        RowId::Trace { set, .. } => (u32::from(set.log_inverse_rate()), u32::from(set.shrink())),
        RowId::AuxiliaryPricing { rate, .. } => (rate, 1),
        RowId::Static { .. } => (3, 1),
        RowId::Snapshot { .. } => (1, 1),
    }
}

/// A row from its chosen levels, with exact wire and reporting totals.
pub fn make_row(id: RowId, levels: Vec<Arc<Body>>) -> Option<Row> {
    let bodies: Vec<&Body> = levels.iter().map(Arc::as_ref).collect();
    let ev = crate::phases::evaluate(id.mu(), &bodies, id.role())?;
    Some(Row {
        id,
        levels,
        closing_g: ev.closing,
        bytes: ev.bytes,
        seconds: ev.seconds,
        ps: ev.ps,
        commit_sample_bytes: ev.commit_sample_bytes,
    })
}

#[cfg(test)]
#[expect(clippy::unwrap_used, reason = "tests")]
mod tests {
    use super::*;
    use crate::certificate::check_trace;
    use crate::emit::parse_manifest;

    // keep: (d) The default trace set has a certified row at every supported exponent.
    #[test]
    fn default_trace_grinding_limits() {
        let set = ParameterSet::default();
        assert_eq!((set.id(), set.name()), (5, "r1-s2"));
        let manifest = parse_manifest(
            include_str!("../../../scripts/binary_jolt_johnson_schedules.json"),
            &parameter_sets(),
        )
        .unwrap();
        for t in TRACE_EXPONENTS {
            let row = check_trace(&manifest, RowId::Trace { t, set }).unwrap();
            if t <= 16 {
                assert!(row.levels.iter().all(|body| body.level.gq <= 12));
            }
            for (body, limit) in row.levels.iter().zip([20, 16, 14, 12]) {
                assert!(body.level.gq <= limit, "t={t}");
            }
        }
    }

    #[test]
    fn reference_row() {
        let set = ParameterSet::new(1).unwrap();
        let id = RowId::Trace { t: 22, set };
        let manifest = parse_manifest(
            include_str!("../../../scripts/binary_jolt_johnson_schedules.json"),
            &parameter_sets(),
        )
        .unwrap();
        let expected = check_trace(&manifest, id).unwrap();
        let row = search_row(id, DEFAULT_MAX_BITS).unwrap();
        assert_eq!(row.bytes, expected.bytes);
        assert_eq!(row.closing_g, expected.closing_g);
        let levels = |row: &Row| {
            row.levels
                .iter()
                .map(|body| body.level.clone())
                .collect::<Vec<_>>()
        };
        assert_eq!(levels(&row), levels(&expected));
    }
}
