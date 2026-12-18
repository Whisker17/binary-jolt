//! Family re-certification over the Johnson rows of parameter set 1 (`r1-s1`): the opening
//! envelope against `prefix_bound`, and the opening and backend-resource premises.

use std::collections::HashMap;
use std::fmt::Write as _;
use std::ops::RangeInclusive;
use std::sync::Arc;

use num::bigint::BigUint;
use num::One;

use crate::compose::{scaled_decimals, Bound};
use crate::exact::{Dyadic, FIELD_BITS};
use crate::join::{Choice, Opening};
use crate::levels::{Body, Level};
use crate::report::{Openings, ReportError};
use crate::row::{Row, RowId};

const FAMILY_SET_ID: u8 = 1;
const TRACE_ROWS: RangeInclusive<u32> = 20..=27;
const STATIC_ROWS: RangeInclusive<u32> = 2..=25;

// Caps of the opening and backend-resource premises.
const MAX_OPENING_PHASES: usize = 73;
const MAX_QUERY_LEAVES: u64 = 279;
const PHASE_SQUEEZE_CAP: u64 = 4096;
const MAX_ORACLE_TREES: usize = 16;
const MAX_K: u32 = 5;
const MAX_C: u32 = 24;
const MAX_D: u32 = 24;

fn prefix_bound() -> Bound {
    Bound {
        eta: Dyadic::units(1_u32),
        fv: Dyadic::new(BigUint::one() << 42, u64::from(FIELD_BITS)),
        k: 65_536,
        g: 0,
        bits: 0,
    }
}

fn public_limit() -> Dyadic {
    Dyadic::new(BigUint::one(), u64::from(FIELD_BITS) + 2)
}

/// `(1/4 + 2/8192) * 2^-128 = 1025 / 2^140`.
fn committed_limit() -> Dyadic {
    Dyadic::new(BigUint::from(1025_u32), u64::from(FIELD_BITS) + 12)
}

fn sampled_queries(levels: &[Arc<Body>]) -> u64 {
    levels
        .iter()
        .filter(|body| !body.level.all)
        .map(|body| body.level.q)
        .max()
        .unwrap_or(0)
}

fn leaves(level: &Level, shared_q: Option<u64>) -> u64 {
    if level.all {
        level.n()
    } else {
        shared_q.unwrap_or(level.q)
    }
}

struct Envelope {
    public_fv: Dyadic,
    public_t: u32,
    committed_fv: Dyadic,
    committed_t: u32,
    phases: usize,
    queries: u64,
    tape: u64,
}

struct Resources {
    trace_levels: usize,
    static_levels: usize,
    tail_levels: usize,
    trees: usize,
    k: u32,
    c: u32,
    d: u32,
    leaves: u64,
    joins: usize,
    two_recursions: usize,
}

fn envelope(
    traces: &HashMap<(u32, u8), &Row>,
    statics: &HashMap<u32, &Row>,
    selected: &HashMap<(u32, u32), &Opening>,
) -> Result<Envelope, ReportError> {
    let prefix = prefix_bound();
    let unit = Dyadic::units(1_u32);
    let mut public_worst = (Dyadic::zero(), 0_u32);
    let mut committed_worst = (Dyadic::zero(), 0_u32);
    let mut max_phases = 0_usize;
    let mut max_queries = 0_u64;

    for t in TRACE_ROWS {
        let row = traces[&(t, FAMILY_SET_ID)];
        let public_commit = Bound::of_phases(&row.commit_phases());
        let public_phases = row.opening_phases(false);
        for phase in &public_phases {
            if !phase.within_target() {
                return Err(ReportError::new(format!(
                    "family public phase {} at log T {t} exceeds 2^-128",
                    phase.site
                )));
            }
        }
        let public_body = Bound::of_phases(&public_phases);
        let public_bound = public_commit.then(&prefix).then(&public_body);
        if (public_bound.fv.clone(), t) > public_worst {
            public_worst = (public_bound.fv, t);
        }
        max_phases = max_phases.max(public_body.k);
        max_queries = max_queries.max(sampled_queries(&row.levels));

        for b_s in STATIC_ROWS {
            let op = selected[&(t, b_s)];
            if op.bound.eta > unit {
                return Err(ReportError::new(format!(
                    "family committed opening at (log T {t}, b_s {b_s}) exceeds 2^-128"
                )));
            }
            let committed_bound = op.commit.then(&prefix).then(&op.bound);
            if (committed_bound.fv.clone(), t) > committed_worst {
                committed_worst = (committed_bound.fv, t);
            }
            max_phases = max_phases.max(op.bound.k);

            let source = traces[&(t, op.source.set.id())];
            match op.choice {
                Choice::SliceJoin(join) => {
                    if let Some(pos) = join.positions {
                        max_queries = max_queries.max(pos.q);
                    }
                    max_queries = max_queries.max(sampled_queries(&source.levels[..join.it]));
                }
                Choice::TwoRecursions { .. } => {
                    max_queries = max_queries.max(sampled_queries(&source.levels));
                }
            }
        }
    }
    for b_s in STATIC_ROWS {
        max_queries = max_queries.max(sampled_queries(&statics[&b_s].levels));
    }

    if public_worst.0 >= public_limit() {
        return Err(ReportError::new(format!(
            "family public 2^128 F_V {} reaches limit 1/4 at log T {}",
            scaled_decimals(&public_worst.0, 6),
            public_worst.1
        )));
    }
    if committed_worst.0 >= committed_limit() {
        return Err(ReportError::new(format!(
            "family committed 2^128 F_V {} reaches limit {} at log T {}",
            scaled_decimals(&committed_worst.0, 9),
            scaled_decimals(&committed_limit(), 9),
            committed_worst.1
        )));
    }
    let tape = 16 * max_queries.div_ceil(4) + 8;
    if max_phases > MAX_OPENING_PHASES || max_queries > MAX_QUERY_LEAVES || tape > PHASE_SQUEEZE_CAP
    {
        return Err(ReportError::new(format!(
            "family opening premises exceeded: phases {max_phases} ({MAX_OPENING_PHASES}), \
             queries {max_queries} ({MAX_QUERY_LEAVES}), squeeze {tape} ({PHASE_SQUEEZE_CAP})"
        )));
    }
    Ok(Envelope {
        public_fv: public_worst.0,
        public_t: public_worst.1,
        committed_fv: committed_worst.0,
        committed_t: committed_worst.1,
        phases: max_phases,
        queries: max_queries,
        tape,
    })
}

fn resources(
    traces: &HashMap<(u32, u8), &Row>,
    statics: &HashMap<u32, &Row>,
    selected: &HashMap<(u32, u32), &Opening>,
) -> Result<Resources, ReportError> {
    let mut trace_sources: Vec<&Row> = TRACE_ROWS.map(|t| traces[&(t, FAMILY_SET_ID)]).collect();
    let static_sources: Vec<&Row> = STATIC_ROWS.map(|b_s| statics[&b_s]).collect();
    let mut tails: Vec<&[Arc<Body>]> = Vec::new();
    let mut max_leaves = 0_u64;

    for body in trace_sources.iter().flat_map(|row| row.levels.iter()) {
        max_leaves = max_leaves.max(leaves(&body.level, None));
    }

    for t in TRACE_ROWS {
        for b_s in STATIC_ROWS {
            let op = selected[&(t, b_s)];
            let trace_row = traces[&(t, op.source.set.id())];
            trace_sources.push(trace_row);
            let trace = &trace_row.levels;
            let stat = &statics[&b_s].levels;
            match op.choice {
                Choice::SliceJoin(join) => {
                    let tail = traces[&(join.m, join.tail.id())].levels.as_slice();
                    tails.push(tail);
                    let shared_q = join.positions.map(|p| p.q);
                    max_leaves = max_leaves
                        .max(leaves(&trace[join.it - 1].level, shared_q))
                        .max(leaves(&stat[join.js - 1].level, shared_q));
                    for body in trace[..join.it]
                        .iter()
                        .chain(&stat[..join.js])
                        .chain(tail.iter())
                    {
                        max_leaves = max_leaves.max(leaves(&body.level, None));
                    }
                }
                Choice::TwoRecursions { .. } => {
                    for body in trace.iter().chain(stat.iter()) {
                        max_leaves = max_leaves.max(leaves(&body.level, None));
                    }
                }
            }
        }
    }

    let trace_levels = trace_sources
        .iter()
        .map(|row| row.levels.len())
        .max()
        .unwrap_or(0);
    let static_levels = static_sources
        .iter()
        .map(|row| row.levels.len())
        .max()
        .unwrap_or(0);
    let tail_levels = tails.iter().map(|tail| tail.len()).max().unwrap_or(0);
    let trees = trace_levels + static_levels + tail_levels + 1;

    let mut max_k = 0_u32;
    let mut max_c = 0_u32;
    let mut max_d = 0_u32;
    for body in trace_sources
        .iter()
        .chain(&static_sources)
        .flat_map(|row| row.levels.iter())
        .chain(tails.iter().flat_map(|tail| tail.iter()))
    {
        max_k = max_k.max(body.level.k);
        max_c = max_c.max(body.level.c);
        max_d = max_d.max(body.level.d);
    }

    let joins = tails.len();
    let total = TRACE_ROWS.count() * STATIC_ROWS.count();
    if trees > MAX_ORACLE_TREES {
        return Err(ReportError::new(format!(
            "family oracle trees {trees} exceeds {MAX_ORACLE_TREES}"
        )));
    }
    if max_k > MAX_K || max_c > MAX_C || max_d > MAX_D {
        return Err(ReportError::new(format!(
            "family level shape (k={max_k}, c={max_c}, d={max_d}) exceeds ({MAX_K}, {MAX_C}, {MAX_D})"
        )));
    }
    if max_leaves > MAX_QUERY_LEAVES {
        return Err(ReportError::new(format!(
            "family authenticated leaves {max_leaves} exceeds {MAX_QUERY_LEAVES}"
        )));
    }
    Ok(Resources {
        trace_levels,
        static_levels,
        tail_levels,
        trees,
        k: max_k,
        c: max_c,
        d: max_d,
        leaves: max_leaves,
        joins,
        two_recursions: total - joins,
    })
}

fn certify(openings: &Openings) -> Result<(Envelope, Resources), ReportError> {
    if !openings.sets().iter().any(|set| set.id() == FAMILY_SET_ID) {
        return Err(ReportError::new(
            "family re-certification requires parameter set r1-s1",
        ));
    }
    let traces: HashMap<(u32, u8), &Row> = openings
        .certified()
        .traces()
        .iter()
        .filter_map(|row| match row.id {
            RowId::Trace { t, set } => Some(((t, set.id()), row)),
            _ => None,
        })
        .collect();
    let statics: HashMap<u32, &Row> = openings
        .certified()
        .statics()
        .iter()
        .filter_map(|row| match row.id {
            RowId::Static { b_s } => Some((b_s, row)),
            _ => None,
        })
        .collect();
    let selected: HashMap<(u32, u32), &Opening> = openings
        .list()
        .iter()
        .filter(|o| o.set.id() == FAMILY_SET_ID)
        .map(|o| ((o.t, o.b_s), o))
        .collect();

    Ok((
        envelope(&traces, &statics, &selected)?,
        resources(&traces, &statics, &selected)?,
    ))
}

/// Certifies and formats the family opening envelope, premises and backend resources over
/// parameter set 1 (`r1-s1`), rows `20..=27` and static rows `2..=25`.
pub fn families_report(openings: &Openings) -> Result<String, ReportError> {
    let (env, res) = certify(openings)?;

    let mut out = String::new();
    let _ = writeln!(
        out,
        "Opening component (set 1, rows {}..{}, static {}..{}): public 2^128 F_V {} < 1/4 at log T {}; \
         committed {} < {} at log T {}.",
        TRACE_ROWS.start(),
        TRACE_ROWS.end(),
        STATIC_ROWS.start(),
        STATIC_ROWS.end(),
        scaled_decimals(&env.public_fv, 6),
        env.public_t,
        scaled_decimals(&env.committed_fv, 9),
        scaled_decimals(&committed_limit(), 9),
        env.committed_t,
    );
    let _ = writeln!(
        out,
        "Opening premises: at most {} opening phases ({MAX_OPENING_PHASES}), \
         at most {} query leaves ({MAX_QUERY_LEAVES}), largest squeeze {} bytes ({PHASE_SQUEEZE_CAP}).",
        env.phases, env.queries, env.tape,
    );
    let _ = writeln!(
        out,
        "Backend resources ({} joins, {} two-recursion openings): at most {} + {} + {} + 1 = {} \
         oracle trees ({MAX_ORACLE_TREES}); k <= {}, c <= {}, d <= {} ({MAX_K}, {MAX_C}, {MAX_D}); \
         at most {} authenticated leaves per level ({MAX_QUERY_LEAVES}).",
        res.joins,
        res.two_recursions,
        res.trace_levels,
        res.static_levels,
        res.tail_levels,
        res.trees,
        res.k,
        res.c,
        res.d,
        res.leaves,
    );
    Ok(out)
}

#[cfg(test)]
#[expect(clippy::unwrap_used)]
mod tests {
    use binary_jolt_verifier::whir::params::LevelKind;

    use super::*;
    use crate::certificate::{check, check_trace};
    use crate::emit::{parse_manifest, Manifest};
    use crate::levels::level_body;
    use crate::report::openings;
    use crate::search::{make_row, parameter_sets, trace_parameter_sets};

    fn manifest() -> Manifest {
        parse_manifest(
            include_str!("../../../scripts/binary_jolt_johnson_schedules.json"),
            &parameter_sets(),
        )
        .unwrap()
    }

    // keep: (a) family re-certification rejects an Openings value that omits parameter set 1
    #[test]
    fn family_certification_requires_set_1() {
        let certified = check(&manifest()).unwrap();
        let sets = trace_parameter_sets();
        let set2 = openings(&certified, &sets[1..2]).unwrap();
        let err = families_report(&set2).unwrap_err();
        assert!(err.to_string().contains("r1-s1"), "{err}");
    }

    // keep: (b) family certification rejects an oversized public all-position level even when committed routes stay within the cap
    #[test]
    fn oversized_public_all_position_level_is_rejected() {
        let mut manifest = manifest();
        let sets = trace_parameter_sets();
        let t = *TRACE_ROWS.start();
        let id = RowId::Trace { t, set: sets[0] };
        let mut bodies = check_trace(&manifest, id).unwrap().levels;
        let level_count = bodies.len();
        let last = &bodies.last().unwrap().level;
        let exact = level_body(last.k, last.c, last.d, None, LevelKind::Exact, 0, None).unwrap();
        let expected_leaves = exact.level.n();
        *bodies.last_mut().unwrap() = Arc::new(exact);

        let rebuilt = make_row(id, bodies).unwrap();
        let (seconds_num, seconds_den) = rebuilt.seconds.fraction();
        let slot = manifest.traces.iter_mut().find(|row| row.id == id).unwrap();
        slot.levels = rebuilt
            .levels
            .iter()
            .map(|body| body.level.clone())
            .collect();
        slot.closing_g = rebuilt.closing_g;
        slot.bytes = rebuilt.bytes.fraction();
        slot.seconds = (BigUint::from(seconds_num), BigUint::from(seconds_den));
        slot.model_picoseconds = rebuilt.ps;
        slot.commit_sample_bytes = rebuilt.commit_sample_bytes;

        let certified = check(&manifest).unwrap();
        let set1 = openings(&certified, &sets[..1]).unwrap();
        assert!(set1
            .list()
            .iter()
            .filter(|op| TRACE_ROWS.contains(&op.t) && STATIC_ROWS.contains(&op.b_s))
            .all(|op| {
                let touches_source_last = op.t == t
                    && op.source.set == sets[0]
                    && !matches!(op.choice, Choice::SliceJoin(join) if join.it < level_count);
                let touches_tail = matches!(
                    op.choice,
                    Choice::SliceJoin(join) if join.m == t && join.tail == sets[0]
                );
                !touches_source_last && !touches_tail
            }));

        let err = families_report(&set1).unwrap_err();
        assert!(
            err.to_string().contains(&format!(
                "authenticated leaves {expected_leaves} exceeds {MAX_QUERY_LEAVES}"
            )),
            "{err}"
        );
    }
}
