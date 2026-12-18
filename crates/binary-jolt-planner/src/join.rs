//! Committed-mode openings. For each `(log T, set, b_s)` the planner selects the least
//! admitted opening between the two-recursion opening and every slice join,
//! which enters the trace and the static table at one level each and finishes on the join
//! root with a tail recursion. The default trace uses its own schedule.
//! Other trace sets may use a source at the same `log T` compatible with the configured
//! set's (`docs/book/src/implementation/planners.md`, `scripts/f128_johnson_committed.py`).

use std::collections::HashMap;

use binary_jolt_verifier::grinding::policy::DEFAULT_MAX_BITS;
#[cfg(feature = "test-utils")]
use binary_jolt_verifier::grinding::GrindBits;
use binary_jolt_verifier::whir::error::WhirError;
use binary_jolt_verifier::whir::params::{CommitmentDescriptor, LevelKind, ParameterSet};
use rayon::prelude::*;

use crate::bounds::{sample_batching_units, separation_error};
use crate::compose::Bound;
use crate::cost::{
    nonce_bytes, query_bytes, query_count, Seconds, STATIC_ROW_EXPONENTS, TRACE_EXPONENTS,
};
use crate::exact::{bits_for, Bytes, Dyadic};
use crate::levels::Level;
use crate::phases::{positions_error, Phase, Site, OOD_SAMPLES};
use crate::row::{Role, Row, RowId};
use crate::search::trace_parameter_sets;
#[cfg(feature = "test-utils")]
use crate::{certificate::Certified, report::ReportError};
#[cfg(feature = "test-utils")]
use binary_jolt_verifier::whir::{join::JoinContext, join_schedule::Selection};

/// Phases with their nonce bytes, grinding time and modelled grinding picoseconds.
struct Segment {
    phases: Vec<Phase>,
    nonces: Bytes,
    seconds: Seconds,
}

impl Segment {
    fn new(phases: Vec<Phase>) -> Self {
        let nonces = phases.iter().map(|p| nonce_bytes(p.bits)).sum();
        let seconds = phases.iter().map(|p| Seconds::grinding(p.bits)).sum();
        Self {
            phases,
            nonces,
            seconds,
        }
    }
}

/// The pieces of one row that its committed openings reuse.
struct Parts<'a> {
    row: &'a Row,
    /// Bytes without nonces.
    structure: Bytes,
    /// `prefixes[count - 1]`: the phases of levels `0..count` after the bridge, without
    /// the entrance's OOD and positions.
    prefixes: Vec<Segment>,
    /// `prefix_structure[count - 1]`: rounds, roots, count words, overflow and OOD answers
    /// of levels `0..count`, and the query bytes of every level before the entrance.
    prefix_structure: Vec<Bytes>,
    /// The trace side of the two-recursion opening, or the static body after its bridge.
    body: Segment,
}

impl<'a> Parts<'a> {
    fn new(row: &'a Row) -> Self {
        let levels = &row.levels;
        let prefix_structure = (1..=levels.len())
            .map(|count| {
                let rounds: u64 = levels[..count]
                    .iter()
                    .map(|v| if v.level.kind == LevelKind::Johnson { 80 } else { 32 } * u64::from(v.level.k))
                    .sum();
                let queries: u64 = levels[..count - 1].iter().map(|v| v.qbytes).sum();
                let ood = levels[1..count].iter().filter(|v| v.level.kind == LevelKind::Johnson).count() as u64;
                Bytes::whole(rounds + 8 * count as u64 + 32 * (count as u64 - 1) + queries + 16 * u64::from(OOD_SAMPLES) * ood)
            })
            .collect();
        let prefixes = (1..=levels.len())
            .map(|count| Segment::new(row.level_phases(0, count, false)))
            .collect();
        let body = if row.role() == Role::Trace {
            row.opening_phases(true)
        } else {
            row.static_body_phases()
        };
        Self {
            row,
            structure: row.structure_bytes(),
            prefixes,
            prefix_structure,
            body: Segment::new(body),
        }
    }
}

/// A trace row as a join's tail: its opening without the level-0 bridge, with the last
/// closing site at the terminal 4 bits.
fn tail_body(row: &Row) -> Segment {
    let mut ph = row.opening_phases(false);
    let _ = ph.remove(0);
    Segment::new(ph)
}

/// The Johnson trace rows by `(t, set id)`, with their tail bodies.
type Traces<'a> = HashMap<(u32, u8), (Parts<'a>, Segment)>;

/// A committed opening's compatible trace source.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Source {
    pub set: ParameterSet,
}

impl TryFrom<&Row> for CommitmentDescriptor {
    type Error = WhirError;

    fn try_from(row: &Row) -> Result<Self, Self::Error> {
        const INVALID: WhirError = WhirError::InvalidSchedule { level: 0 };
        let bytes = usize::try_from(row.commit_sample_bytes).map_err(|_| INVALID)?;
        if row.role() != Role::Trace || !bytes.is_multiple_of(Self::SAMPLE_BYTES) {
            return Err(INVALID);
        }
        let level = &row.levels.first().ok_or(INVALID)?.level;
        Ok(Self {
            mu: row.mu() as usize,
            kind: level.kind,
            k: level.k as usize,
            c: level.c as usize,
            d: level.d as usize,
            commit_samples: bytes / Self::SAMPLE_BYTES,
        })
    }
}

fn compatible(source: &Row, configured: &Row) -> bool {
    match (
        CommitmentDescriptor::try_from(source),
        CommitmentDescriptor::try_from(configured),
    ) {
        (Ok(source), Ok(configured)) => source.compatible_with(&configured),
        _ => false,
    }
}

/// The compatible trace sources in deterministic order, configured set first.
fn trace_sources<'a>(
    traces: &'a Traces<'a>,
    t: u32,
    set: ParameterSet,
    sets: &[ParameterSet],
) -> Vec<(Source, &'a Parts<'a>)> {
    let incumbent = &traces[&(t, set.id())].0;
    let mut out = vec![(Source { set }, incumbent)];
    for &other in sets {
        let parts = &traces[&(t, other.id())].0;
        if other != set && compatible(parts.row, incumbent.row) {
            out.push((Source { set: other }, parts));
        }
    }
    out
}

/// The common position draw of a join's sampled entrances.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Positions {
    pub q: u64,
    pub gq: u32,
}

/// A slice join entering the trace at level `it - 1` and the static table at `js - 1`,
/// with the tail recursion `tail` on the join root's `m + 1` variables.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SliceJoin {
    pub it: usize,
    pub js: usize,
    pub tail: ParameterSet,
    pub m: u32,
    /// `None` when both entrances open every position.
    pub positions: Option<Positions>,
    pub gb: u32,
}

/// The opening chosen for one `(log T, set, b_s)`.
#[derive(Clone, Copy, Debug)]
pub enum Choice {
    /// `forced` is the least admitted slice join on the same source, kept only when every
    /// phase it adds is within target, so a test that forces a join still runs a certified
    /// opening.
    TwoRecursions {
        forced: Option<SliceJoin>,
    },
    SliceJoin(SliceJoin),
}

/// A candidate's bytes and grinding time, and the phases that only a slice join adds:
/// the join-root OOD, the common entrance positions and the join batching.
struct Candidate {
    join: SliceJoin,
    bytes: Bytes,
    seconds: Seconds,
    middle: Vec<Phase>,
}

/// The common positions phase of a join's sampled entrances.
struct CommonPositions {
    gq: u32,
    q: u64,
    error: Dyadic,
}

/// The least common `Q` of the sampled entrances at the largest entrance position bits,
/// or `None` when both entrances open every position.
#[expect(clippy::expect_used, reason = "a sampled level has a far agreement")]
fn common_positions(entrances: [&Level; 2]) -> Option<CommonPositions> {
    let sampled: Vec<&Level> = entrances.into_iter().filter(|v| !v.all).collect();
    let gq = sampled.iter().map(|v| v.gq).max()?;
    let q = sampled
        .iter()
        .map(|v| query_count(v.d, v.far_agreement().expect("a sampled entrance"), gq))
        .max()?;
    let error = sampled.iter().map(|v| positions_error(v, q)).max()?;
    Some(CommonPositions { gq, q, error })
}

/// The slice join entering the trace at level `it - 1` and the static table at `js - 1`,
/// with the tail recursion `tail` (a trace row at `t = M`) on the join root.
fn join(
    trace: &Parts,
    stat: &Parts,
    it: usize,
    js: usize,
    (tail, tail_body): &(Parts, Segment),
    tail_set: ParameterSet,
) -> Option<Candidate> {
    let (vt, vs) = (
        &trace.row.levels[it - 1].level,
        &stat.row.levels[js - 1].level,
    );
    let m = vt.c.max(vs.c);
    assert_eq!(tail.row.mu(), m + 1);
    let tl = &tail.row.levels[0].level;
    let ell = tl.entry_list();
    let common = common_positions([vt, vs]);
    let qs = [vt, vs].map(|v| match &common {
        Some(c) if !v.all => c.q,
        _ => v.n(),
    });
    let johnson = tl.kind == LevelKind::Johnson;
    let samples = if johnson { OOD_SAMPLES } else { 0 };
    let mut middle = Vec::new();
    if johnson {
        let separation = separation_error(ell, m + 1, samples);
        if separation > Dyadic::units(1u32) {
            return None;
        }
        middle.push(Phase::new(Site::OodJoinRoot, 0, separation));
    }
    if let Some(c) = &common {
        middle.push(Phase::new(
            Site::CommonEntrancePositions,
            c.gq,
            c.error.clone(),
        ));
    }
    // Join batching: lambda powers over the two residual claims and the query claims (degree
    // 1 + nu), and gamma powers over the sample claims (degree s) for a Johnson tail.
    let nu = 1 + qs[0] + qs[1];
    let units = if johnson {
        sample_batching_units(nu, samples.into(), ell)
    } else {
        nu
    };
    let error = Dyadic::units(units);
    let gb = bits_for(&error);
    if gb > DEFAULT_MAX_BITS {
        return None;
    }
    let site = if johnson {
        Site::JoinBatchingSampled
    } else {
        Site::JoinBatching
    };
    middle.push(Phase::new(site, gb, error));
    let entrance_queries: u64 = [vt, vs]
        .iter()
        .zip(qs)
        .map(|(v, q)| query_bytes(v.d, v.k, q, v.all))
        .sum();
    let structure = trace.prefix_structure[it - 1]
        + stat.prefix_structure[js - 1]
        + Bytes::whole(32 + 16 * u64::from(samples) + entrance_queries)
        + tail.structure;
    let bridge = &trace.body.phases[0];
    let segments = [&trace.prefixes[it - 1], &stat.prefixes[js - 1], tail_body];
    let middle_nonces: Bytes = middle.iter().map(|p| nonce_bytes(p.bits)).sum();
    let middle_seconds: Seconds = middle.iter().map(|p| Seconds::grinding(p.bits)).sum();
    Some(Candidate {
        join: SliceJoin {
            it,
            js,
            tail: tail_set,
            m,
            positions: common.map(|c| Positions { q: c.q, gq: c.gq }),
            gb,
        },
        bytes: structure
            + nonce_bytes(bridge.bits)
            + middle_nonces
            + segments.iter().map(|s| s.nonces).sum::<Bytes>(),
        seconds: Seconds::grinding(bridge.bits)
            + middle_seconds
            + segments.iter().map(|s| s.seconds).sum::<Seconds>(),
        middle,
    })
}

/// The selected committed-mode opening of one `(log T, set, b_s)`.
pub struct Opening {
    pub t: u32,
    pub set: ParameterSet,
    pub b_s: u32,
    /// The trace source of the choice, and of its forced join.
    pub source: Source,
    pub choice: Choice,
    /// `g_J`: the bits of the source's joint bridge phase that both committed forms open
    /// with.
    pub bridge: u32,
    pub bytes: Bytes,
    pub seconds: Seconds,
    /// The bound of the selected opening's phases.
    pub bound: Bound,
    /// The bound of the source's commit sample phases, which precede the front end.
    pub commit: Bound,
    /// The configured source's two-recursion bytes.
    pub two_recursions: Bytes,
}

/// The phases of a slice join of `trace` and `stat` in transcript order.
fn join_phases(trace: &Parts, stat: &Parts, join: &Candidate, tail: &Segment) -> Vec<Phase> {
    let SliceJoin { it, js, .. } = join.join;
    std::iter::once(&trace.body.phases[0])
        .chain(&trace.prefixes[it - 1].phases)
        .chain(&stat.prefixes[js - 1].phases)
        .chain(&join.middle)
        .chain(&tail.phases)
        .cloned()
        .collect()
}

fn two_recursion_phases(trace: &Parts, stat: &Parts) -> Vec<Phase> {
    trace
        .body
        .phases
        .iter()
        .chain(&stat.body.phases)
        .cloned()
        .collect()
}

#[cfg(feature = "test-utils")]
pub(crate) fn selected_phases(
    certificate: &Certified,
    context: JoinContext,
) -> Result<(Choice, Source, Vec<Phase>, Vec<Phase>), ReportError> {
    let missing = |id: RowId| ReportError::new(format!("missing certified WHIR row {id}"));
    let (selection, schedule, set, tail_set) = Selection::committed_with_source(context)
        .map_err(|error| ReportError::new(error.to_string()))?;
    let find_trace = |t: usize, set| {
        let id = RowId::Trace { t: t as u32, set };
        certificate
            .traces()
            .iter()
            .find(|row| row.id == id)
            .map(Parts::new)
            .ok_or_else(|| missing(id))
    };
    let trace = find_trace(context.geometry.log_rows, set)?;
    let id = RowId::Static {
        b_s: context.static_geometry.log_rows() as u32,
    };
    let statics = certificate
        .statics()
        .iter()
        .find(|row| row.id == id)
        .map(Parts::new)
        .ok_or_else(|| missing(id))?;
    let bits = |value: Option<GrindBits>| value.map_or(0, |bits| u32::from(bits.get()));
    let mismatch =
        || ReportError::new("certified WHIR phases disagree with the committed selection");
    if trace.body.phases.first().map(|phase| phase.bits)
        != Some(bits(selection.bridge_grind_bits(&schedule)))
    {
        return Err(mismatch());
    }
    let (choice, opening) = match selection {
        Selection::TwoRecursions => (
            Choice::TwoRecursions { forced: None },
            two_recursion_phases(&trace, &statics),
        ),
        Selection::Join(selected) => {
            let tail_set = tail_set.ok_or_else(mismatch)?;
            let tail = find_trace(selected.m, tail_set)?;
            let body = tail_body(tail.row);
            let tail = (tail, body);
            let candidate = join(
                &trace,
                &statics,
                selected.trace_count,
                selected.static_count,
                &tail,
                tail_set,
            )
            .ok_or_else(mismatch)?;
            let (q, gq) = candidate.join.positions.map_or((0, 0), |p| (p.q, p.gq));
            if q != selected.query_count as u64
                || gq != bits(selected.gq)
                || candidate.join.gb != bits(selected.gb)
            {
                return Err(mismatch());
            }
            (
                Choice::SliceJoin(candidate.join),
                join_phases(&trace, &statics, &candidate, &tail.1),
            )
        }
    };
    Ok((choice, Source { set }, trace.row.commit_phases(), opening))
}

fn certified(phases: &[Phase]) -> bool {
    phases
        .iter()
        .all(|p| p.bits <= DEFAULT_MAX_BITS && p.within_target())
}

/// One candidate that meets every per-site class maximum and error target.
struct Admitted<'a> {
    source: Source,
    trace: &'a Parts<'a>,
    join: Option<Candidate>,
    bytes: Bytes,
    seconds: Seconds,
    bits: u64,
}

impl Admitted<'_> {
    fn key(&self) -> (Bytes, u64) {
        let framing = if self.join.is_some() { 5 } else { 9 };
        (self.bytes + Bytes::whole(framing), self.bits)
    }
}

/// Select the least wire bytes, then the least sum of difficulty bits.
fn select(
    traces: &Traces,
    stat: &Parts,
    (t, set, b_s): (u32, ParameterSet, u32),
    sets: &[ParameterSet],
) -> Opening {
    let two = |trace: &Parts| {
        (
            trace.structure + stat.structure + trace.body.nonces + stat.body.nonces,
            trace.body.seconds + stat.body.seconds,
        )
    };
    let mut admitted = Vec::new();
    // A compatible r1-s1 commitment does not give the r1-s2 trace its shrink
    // policy. The join root is a separate commitment and may still use any tail.
    let alternatives: &[ParameterSet] = if set == ParameterSet::default() {
        &[]
    } else {
        sets
    };
    for (source, trace) in trace_sources(traces, t, set, alternatives) {
        let (bytes, seconds) = two(trace);
        let phases: Vec<_> = trace
            .body
            .phases
            .iter()
            .chain(&stat.body.phases)
            .cloned()
            .collect();
        if certified(&phases) {
            admitted.push(Admitted {
                source,
                trace,
                join: None,
                bytes,
                seconds,
                bits: phases.iter().map(|p| u64::from(p.bits)).sum(),
            });
        }
        for it in 1..=trace.row.levels.len() {
            for js in 1..=stat.row.levels.len() {
                let m = trace.row.levels[it - 1]
                    .level
                    .c
                    .max(stat.row.levels[js - 1].level.c);
                for &tail_set in sets {
                    if let Some(candidate) =
                        join(trace, stat, it, js, &traces[&(m, tail_set.id())], tail_set)
                    {
                        let phases = join_phases(
                            trace,
                            stat,
                            &candidate,
                            &traces[&(candidate.join.m, candidate.join.tail.id())].1,
                        );
                        if certified(&phases) {
                            admitted.push(Admitted {
                                source,
                                trace,
                                bytes: candidate.bytes,
                                seconds: candidate.seconds,
                                bits: phases.iter().map(|p| u64::from(p.bits)).sum(),
                                join: Some(candidate),
                            });
                        }
                    }
                }
            }
        }
    }
    let best = admitted
        .iter()
        .min_by_key(|candidate| candidate.key())
        .unwrap_or_else(|| unreachable!("the configured two recursions meet the class policy"));
    let trace = best.trace;
    let joint = &trace.body.phases[0];
    assert_eq!(joint.site, Site::JointBridges);
    let (choice, phases) = if let Some(join) = &best.join {
        (
            Choice::SliceJoin(join.join),
            join_phases(
                trace,
                stat,
                join,
                &traces[&(join.join.m, join.join.tail.id())].1,
            ),
        )
    } else {
        let forced = admitted
            .iter()
            .filter(|candidate| candidate.source == best.source && candidate.join.is_some())
            .min_by_key(|candidate| candidate.key())
            .and_then(|candidate| candidate.join.as_ref().map(|join| join.join));
        let phases = two_recursion_phases(trace, stat);
        (Choice::TwoRecursions { forced }, phases)
    };
    assert!(
        certified(&phases),
        "every selected committed phase meets the class policy"
    );
    Opening {
        t,
        set,
        b_s,
        source: best.source,
        choice,
        bridge: joint.bits,
        bytes: best.bytes,
        seconds: best.seconds,
        bound: Bound::of_phases(&phases),
        commit: Bound::of_phases(&trace.row.commit_phases()),
        two_recursions: two(&traces[&(t, set.id())].0).0,
    }
}

/// Every committed opening, using one row per trace shape and every compatible source.
pub fn committed_openings(traces: &[Row], statics: &[Row], sets: &[ParameterSet]) -> Vec<Opening> {
    let trace_parts: Vec<_> = traces
        .par_iter()
        .map(|row| {
            let RowId::Trace { t, set } = row.id else {
                unreachable!("trace rows")
            };
            ((t, set.id()), (Parts::new(row), tail_body(row)))
        })
        .collect();
    let trace_parts: Traces = trace_parts.into_iter().collect();
    let static_parts: Vec<_> = statics.par_iter().map(Parts::new).collect();
    let tails = trace_parameter_sets();
    let mut jobs = Vec::new();
    for &set in sets {
        for t in TRACE_EXPONENTS.rev() {
            for (i, b_s) in STATIC_ROW_EXPONENTS.enumerate() {
                jobs.push((t, set, b_s, i));
            }
        }
    }
    jobs.par_iter()
        .map(|&(t, set, b_s, i)| select(&trace_parts, &static_parts[i], (t, set, b_s), &tails))
        .collect()
}
