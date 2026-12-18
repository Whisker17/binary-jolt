//! The requests an external evaluator receives, answered from their contents alone.

use super::{alternating, assert_rejected, bound, chunk_points, lookups, uniform, widths};
use crate::support::{equality, point, rng, ONE, ZERO};
use binary_jolt_kernels::chunk_product::{
    ChunkDenseEngine, ChunkPhase, ChunkProductError, ChunkRound, ChunkRoundPlan, TermSums,
    TermWeights, WeightTable, GATHERED_BINDS, TERM_LANES,
};
use binary_jolt_kernels::oracle::mle_at;
use binary_jolt_kernels::source::PresentGroup;
use jolt_field::F128;
use jolt_kernel_algorithms::lazy_ra::ChunkIndexSource;

fn reverse(index: usize, bits: usize) -> usize {
    (0..bits).fold(0, |reversed, bit| {
        reversed | ((index >> bit) & 1) << (bits - 1 - bit)
    })
}

/// One term's lanes `[q(0), leading coefficient, q(2), ..., q(1)]`, where
/// `q(X) = sum_p weight(p) prod_c (columns[c][2p] + X (columns[c][2p] + columns[c][2p + 1]))`.
fn lanes(columns: &[Vec<F128>], weight: impl Fn(usize) -> F128) -> TermSums {
    let d = columns.len();
    let mut sums = [ZERO; TERM_LANES];
    for pair in 0..columns[0].len() / 2 {
        let weight = weight(pair);
        let slope = |column: &Vec<F128>| column[2 * pair] + column[2 * pair + 1];
        let at = |x: F128| -> F128 {
            let factors = columns.iter().map(|c| c[2 * pair] + x * slope(c));
            weight * factors.product::<F128>()
        };
        sums[0] += at(ZERO);
        sums[1] += weight * columns.iter().map(slope).product::<F128>();
        for (node, sum) in sums.iter_mut().enumerate().take(d).skip(2) {
            *sum += at(F128::from_raw(node as u128));
        }
        sums[d.max(2)] += at(ONE);
    }
    sums
}

struct Evaluator<'a> {
    group: &'a PresentGroup,
    plan: &'a ChunkRoundPlan,
    weights: Vec<TermWeights>,
    /// The materialized tables and how many binds they carry.
    dense: Option<(usize, Vec<Vec<F128>>)>,
}

impl Evaluator<'_> {
    fn entries(&mut self, phase: &ChunkPhase, bind: Option<F128>) -> Vec<Vec<F128>> {
        match phase {
            ChunkPhase::Gather {
                weights,
                materialize,
            } => {
                let width = weights.len();
                let gather = |(column, table): (usize, &Vec<F128>)| -> Vec<F128> {
                    let digit = |cycle| self.group.index(column, cycle).unwrap();
                    let entry = |start: usize| {
                        let binds = weights.iter().enumerate();
                        binds.map(|(o, &w)| w * table[digit(start + o)]).sum()
                    };
                    (0..self.group.cycles()).step_by(width).map(entry).collect()
                };
                let entries: Vec<_> = self.plan.tables().iter().enumerate().map(gather).collect();
                if *materialize {
                    self.dense = Some((width.ilog2() as usize, entries.clone()));
                }
                entries
            }
            ChunkPhase::Dense { bound: binds } => {
                let (held, tables) = self.dense.take().unwrap();
                assert_eq!(held, *binds);
                let bind = bind.unwrap();
                let entries: Vec<_> = tables.iter().map(|table| bound(table, bind)).collect();
                self.dense = Some((binds + 1, entries.clone()));
                entries
            }
        }
    }

    fn round(&mut self, request: &ChunkRound) -> Vec<TermSums> {
        if let Some(table) = request.halve() {
            for weights in &mut self.weights {
                let halved = match table {
                    WeightTable::Early => &mut weights.early,
                    WeightTable::Late => &mut weights.late,
                };
                let (low, high) = halved.split_at(halved.len() / 2);
                *halved = low.iter().zip(high).map(|(&a, &b)| a + b).collect();
            }
        }
        let (early, late) = request.weight_bits();
        assert_eq!(request.pairs(), 1 << (early + late));
        let columns = self.entries(request.phase(), request.bind());
        assert_eq!(columns[0].len(), 2 * request.pairs());
        self.weights
            .iter()
            .map(|weights| {
                let lengths = (weights.early.len(), weights.late.len());
                assert_eq!(lengths, (1 << early, 1 << late));
                lanes(&columns, |pair| {
                    weights.early[reverse(pair % (1 << early), early)]
                        * weights.late[reverse(pair >> early, late)]
                })
            })
            .collect()
    }
}

// keep: (c) the scheduled requests determine each term's defining lanes and the final lookups
#[test]
fn schedule_requests_determine_the_defining_lanes() {
    let mut rng = rng(0xc8_0012);
    let shapes = (1..=12).map(|d| widths(d, 2)).chain([widths(2, 8)]);
    let cases =
        shapes.flat_map(|shape| (2..=13).map(move |case| (shape.clone(), case / 2, case % 2)));
    for (widths, log_t, extra) in cases {
        let count = 1 + extra;
        let case = format!("widths = {widths:?}, t = {log_t}, terms = {count}");
        let d = widths.len();
        let group = uniform(log_t, &widths, &mut rng);
        let group_plan = group.clone().into_parts().0;
        let points = chunk_points(&widths, &mut rng);
        let term_points = [alternating(log_t), point(log_t, &mut rng)];
        let term_points = &term_points[..count];
        let plan = ChunkRoundPlan::new_terms(&group_plan, points.clone(), term_points).unwrap();
        assert_eq!(plan.lanes(), d.max(2) + 1, "{case}");
        assert_eq!(plan.rounds(), log_t, "{case}");
        assert_eq!(plan.group(), &group_plan, "{case}");
        assert_eq!(plan.terms().len(), count, "{case}");
        for (table, point) in plan.tables().iter().zip(&points) {
            let expected: Vec<_> = (0..1 << point.len())
                .map(|digit| equality(point, digit))
                .collect();
            assert_eq!(*table, expected, "{case}");
        }
        let mut evaluator = Evaluator {
            group: &group,
            plan: &plan,
            weights: plan.terms().to_vec(),
            dense: None,
        };
        let mut schedule = plan.schedule();
        let challenges = point(log_t, &mut rng);
        let columns = lookups(&group, &points);
        let mut bound_columns = columns.clone();
        for round in 0..log_t {
            let bind = round.checked_sub(1).map(|previous| challenges[previous]);
            if let Some(r) = bind {
                bound_columns = bound_columns.iter().map(|c| bound(c, r)).collect();
            }
            let singular = round % 4;
            let request = schedule.next_round(round, bind, singular).unwrap();
            assert_eq!(request.plan(), plan.id(), "{case}");
            assert_eq!(request.round(), round, "{case}");
            assert_eq!(request.bind(), bind, "{case}");
            assert_eq!(request.last_read(), round == GATHERED_BINDS, "{case}");
            assert_eq!(request.singular_endpoints(), singular, "{case}");
            let expected: Vec<_> = term_points
                .iter()
                .map(|point| lanes(&bound_columns, |pair| equality(&point[round + 1..], pair)))
                .collect();
            assert_eq!(evaluator.round(&request), expected, "{case}, round {round}");
        }
        let last = challenges[log_t - 1];
        let finish = schedule.finish_request(last).unwrap();
        assert_eq!(finish.plan(), plan.id(), "{case}");
        assert_eq!(finish.bind(), last, "{case}");
        let expected: Vec<_> = columns
            .iter()
            .map(|column| vec![mle_at(column, &challenges).unwrap()])
            .collect();
        let values = evaluator.entries(finish.phase(), Some(finish.bind()));
        assert_eq!(values, expected, "{case}");
    }
}

// keep: (a) every plan has its own identity, and a terms plan checks its geometry
#[test]
fn plans_have_identities_and_reject_malformed_geometry() {
    let mut rng = rng(0xc8_0013);
    let mut group = |log_t, d| uniform(log_t, &vec![4; d], &mut rng).into_parts().0;
    let small = group(2, 1);
    let points = vec![vec![ONE; 4]];
    let (_, dense) = ChunkDenseEngine::new(&small, points.clone()).unwrap();
    let terms = ChunkRoundPlan::new_terms(&small, points, &[vec![ONE; 2]]).unwrap();
    assert_ne!(dense.id(), terms.id());

    for (log_t, d, coordinates, term, expected) in [
        (
            3,
            13,
            4,
            3,
            ChunkProductError::AddressColumns { columns: 13 },
        ),
        (
            3,
            1,
            4,
            4,
            ChunkProductError::TermPoint {
                term: 0,
                expected: 3,
                actual: 4,
            },
        ),
        (
            3,
            1,
            5,
            3,
            ChunkProductError::PointLength {
                column: 0,
                expected: 4,
                actual: 5,
            },
        ),
        (0, 1, 4, 0, ChunkProductError::Cycles { cycles: 1 }),
    ] {
        let points = vec![vec![ONE; coordinates]; d];
        assert_rejected(
            ChunkRoundPlan::new_terms(&group(log_t, d), points, &[vec![ONE; term]]),
            expected,
        );
    }
}
