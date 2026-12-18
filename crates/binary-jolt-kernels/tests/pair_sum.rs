//! Sums of dense table products: the general core, and the bytecode engine with
//! its sparse membership product.

mod routed_columns;

use crate::support::allocator::{AllocationMeasurement, CountingAllocator, RAYON_WORKER_ALLOWANCE};
use crate::support::proof::Batch;
use crate::support::relation::Relation;
use crate::support::{allocation_tests, assert_live, drive, on_pool, point, rng, ONE, POOLS, ZERO};
use binary_jolt_kernels::pair_sum::{
    BytecodePairs, PairBackendError, PairSelector, PairSumCore, PairSumError,
};
use jolt_field::{Field, F128};
use jolt_sumcheck::{ProveRounds, SumcheckError};
use rand_chacha::ChaCha20Rng;
use rayon::ThreadPool;
use std::mem::size_of_val;

type Pair = (Vec<F128>, Vec<F128>);

fn random_pairs(count: usize, rounds: usize, rng: &mut ChaCha20Rng) -> Vec<Pair> {
    (0..count)
        .map(|_| (point(1 << rounds, rng), point(1 << rounds, rng)))
        .collect()
}

/// `sum_x sum_t H_t(x) * R_t(x)`, with leaves `H_0, R_0, H_1, ...`.
fn definition(pairs: &[Pair]) -> Relation {
    let leaves = pairs.iter().flat_map(|(h, r)| [h.clone(), r.clone()]);
    Relation::new(leaves.collect(), 2, |values| {
        let pairs = values.as_chunks::<2>().0;
        pairs.iter().map(|&[h, r]| h * r).sum()
    })
}

fn paired(values: &[F128]) -> Vec<(F128, F128)> {
    let pairs = values.as_chunks::<2>().0;
    pairs.iter().map(|&[h, r]| (h, r)).collect()
}

// keep: (c) every pair count and dimension equals the product sum, at 13 rounds on every pool
#[test]
fn core_matches_definition() {
    for count in 1..=8 {
        for rounds in 1..=10 {
            let mut rng = rng(617 + count as u64 * 32 + rounds as u64);
            let pairs = random_pairs(count, rounds, &mut rng);
            let relation = definition(&pairs);
            let mut core = PairSumCore::new(pairs).unwrap();
            let proved = Batch::new(vec![(&relation, ONE)]).check(&mut [&mut core]);
            assert_eq!(
                core.final_values(),
                paired(&relation.leaf_values(&proved.challenges))
            );
        }
    }
    // Thirteen rounds start with two 4,096-entry chunks.
    let mut rng = rng(886);
    let pairs = random_pairs(8, 13, &mut rng);
    let run = definition(&pairs).run(&point(13, &mut rng));
    for threads in POOLS {
        on_pool(threads, || {
            let mut core = PairSumCore::new(pairs.clone()).unwrap();
            run.check(&mut core);
            assert_eq!(core.final_values(), paired(&run.leaf_values));
        });
    }
}

/// The `(expected, got)` rounds of an out-of-order call, or `None` for a bind that
/// is missing or premature.
fn refusal<T>(result: Result<T, SumcheckError<F128>>) -> Option<(usize, usize)> {
    match result.err() {
        Some(SumcheckError::WrongNumberOfRounds { expected, got }) => Some((expected, got)),
        Some(SumcheckError::MissingEvaluationSource { .. }) => None,
        _ => panic!("expected a refused call"),
    }
}

// keep: (a) a hand-computed message, and refused calls leave the core usable
#[test]
fn literal_message_and_refusals() {
    let pairs = vec![(vec![ONE, F128::from_raw(2)], vec![F128::from_raw(3), ONE])];
    let relation = definition(&pairs);
    assert_eq!(relation.claim(), ONE);
    let mut core = PairSumCore::new(pairs).unwrap();
    assert_eq!(core.final_values(), []);
    assert_eq!(refusal(core.finish_rounds(ONE)), None);
    assert_eq!(refusal(core.prove_round(None, 1, ONE)), Some((0, 1)));
    assert_eq!(refusal(core.prove_round(Some(ONE), 0, ONE)), None);
    let message = core.prove_round(None, 0, ONE).unwrap();
    assert_eq!(message.coefficients(), [3, 7, 6].map(F128::from_raw));
    assert_eq!(refusal(core.prove_round(None, 0, ONE)), Some((1, 0)));
    let challenge = F128::from_raw(19);
    core.finish_rounds(challenge).unwrap();
    assert_eq!(
        core.final_values(),
        paired(&relation.leaf_values(&[challenge]))
    );
    assert_eq!(refusal(core.finish_rounds(challenge)), None);
    assert_eq!(
        refusal(core.prove_round(Some(challenge), 1, ONE)),
        Some((1, 1))
    );

    let pairs = random_pairs(2, 2, &mut rng(683));
    let run = definition(&pairs).run(&[challenge; 2]);
    let mut core = PairSumCore::new(pairs).unwrap();
    assert!(matches!(
        core.prove_round(None, 0, run.claim + ONE),
        Err(SumcheckError::RoundCheckFailed { round: 0, expected, actual })
            if expected == run.claim + ONE && actual == run.claim
    ));
    let claim = run.check_round(&mut core, 0, run.claim);
    assert_eq!(refusal(core.prove_round(None, 1, claim)), None);
    assert_eq!(run.check_round(&mut core, 1, claim), run.value);
    core.finish_rounds(challenge).unwrap();
}

// keep: (e) each malformed pair count and table length returns its typed error
#[test]
fn core_rejects_malformed_pairs() {
    let pair = |h, r| (vec![ZERO; h], vec![ZERO; r]);
    let length = |pair, table, expected, actual| PairSumError::Length {
        pair,
        table,
        expected,
        actual,
    };
    for (pairs, expected) in [
        (vec![], PairSumError::Pairs { count: 0 }),
        (vec![pair(2, 2); 9], PairSumError::Pairs { count: 9 }),
        (vec![pair(0, 0)], length(0, "H", 0, 0)),
        (vec![pair(1, 1)], length(0, "H", 1, 1)),
        (vec![pair(12, 12)], length(0, "H", 12, 12)),
        (vec![pair(8, 4)], length(0, "R", 8, 4)),
        (vec![pair(8, 8), pair(4, 4)], length(1, "H", 8, 4)),
    ] {
        assert_eq!(PairSumCore::new(pairs).err(), Some(expected));
    }
}

fn check_core_allocations(pool: &ThreadPool) {
    let threads = pool.current_num_threads();
    let (dimensions, allowance) = match threads {
        1 => ([8, 14], 0),
        _ => ([13, 19], RAYON_WORKER_ALLOWANCE.allocs * threads),
    };
    pool.install(|| {
        let counts = dimensions.map(|rounds| {
            let mut rng = rng(713 + rounds as u64);
            let challenges = point(rounds, &mut rng);
            let device = CountingAllocator::live_bytes();
            let pairs = random_pairs(3, rounds, &mut rng);
            let claim = definition(&pairs).claim();
            let mut core = PairSumCore::new(pairs).unwrap();
            let measurement = AllocationMeasurement::begin();
            let _ = drive(&mut core, &challenges, claim);
            let stats = measurement.finish();
            assert!(
                stats.allocs <= 16 * rounds + 64 + allowance,
                "{} allocations at {threads} threads, {rounds} rounds",
                stats.allocs
            );
            assert_live(device + size_of_val(core.final_values()), threads);
            drop(core);
            assert_live(device, threads);
            stats.allocs
        });
        assert!(counts[1] <= counts[0] + 16 * (dimensions[1] - dimensions[0]) + allowance);
    });
}

// keep: (a) allocations do not grow with the chunk count, and only the final pairs remain
allocation_tests! {
    core_allocations => check_core_allocations;
}

/// Bytecode pairs, the dense Valid table and the one nonzero selector entry.
struct Bytecode {
    pairs: Vec<Pair>,
    valid: Vec<F128>,
    selector: PairSelector,
}

impl Bytecode {
    fn new(count: usize, rounds: usize, index: usize, factor: F128) -> Self {
        let mut rng = rng(0x82_61 + rounds as u64);
        Self {
            pairs: random_pairs(count, rounds, &mut rng),
            valid: point(1 << rounds, &mut rng),
            selector: PairSelector { index, factor },
        }
    }

    fn engine(&self) -> BytecodePairs {
        BytecodePairs::new(self.pairs.clone(), self.valid.clone(), self.selector).unwrap()
    }

    /// The native pairs, then the dense selector times Valid.
    fn definition(&self) -> Relation {
        let mut selector = vec![ZERO; self.valid.len()];
        selector[self.selector.index] = self.selector.factor;
        let mut pairs = self.pairs.clone();
        pairs.push((selector, self.valid.clone()));
        definition(&pairs)
    }
}

// keep: (c) four and six pairs with membership equal the product sum; terminals exclude membership
#[test]
fn bytecode_matches_definition() {
    let mut rng = rng(0x17_9b);
    let nonboolean = F128::random(&mut rng);
    for (count, rounds) in [(4, 1), (4, 2), (4, 7), (6, 1), (6, 2), (6, 7)] {
        let length = 1 << rounds;
        let mut indices = vec![0, 1, length - 2, length - 1];
        indices.sort_unstable();
        indices.dedup();
        let points = [
            vec![ZERO; rounds],
            vec![ONE; rounds],
            point(rounds, &mut rng),
        ];
        for index in indices {
            for factor in [ZERO, ONE, nonboolean] {
                for (zero_h, boolean_valid) in
                    [(false, false), (false, true), (true, false), (true, true)]
                {
                    let mut case = Bytecode::new(count, rounds, index, factor);
                    if zero_h {
                        case.pairs[0].0.fill(ZERO);
                    }
                    if boolean_valid {
                        case.valid = [ZERO, ONE].repeat(length / 2);
                    }
                    let relation = case.definition();
                    for point in &points {
                        check_bytecode(&case, &relation, point);
                    }
                }
            }
        }
    }
}

fn check_bytecode(case: &Bytecode, relation: &Relation, point: &[F128]) {
    let run = relation.run(point);
    let mut engine = case.engine();
    assert_eq!(engine.num_rounds(), point.len());
    assert!(engine.final_values().is_err());
    let mut claim = run.claim;
    for round in 0..point.len() {
        claim = run.check_round(&mut engine, round, claim);
        assert!(engine.final_values().is_err());
    }
    assert_eq!(claim, run.value);
    engine.finish_rounds(*point.last().unwrap()).unwrap();
    assert_eq!(
        engine.final_values().unwrap().values(),
        paired(&run.leaf_values[..2 * case.pairs.len()])
    );
}

fn assert_retired(engine: &mut BytecodePairs, claim: F128) {
    assert!(engine.prove_round(None, 0, claim).is_err());
    assert!(engine.prove_round(Some(ONE), 1, claim).is_err());
    assert!(engine.finish_rounds(ONE).is_err());
    assert!(engine.final_values().is_err());
}

// keep: (e) a false claim or an out-of-order call permanently retires the engine
#[test]
fn bytecode_failures_retire_engine() {
    for rounds in [1, 7] {
        for factor in [ZERO, ONE, F128::from_raw(0x128)] {
            let case = Bytecode::new(4, rounds, (1 << rounds) - 1, factor);
            let claim = case.definition().claim();
            let mut engine = case.engine();
            assert!(matches!(
                engine.prove_round(None, 0, claim + ONE),
                Err(SumcheckError::RoundCheckFailed { round: 0, expected, actual })
                    if expected == claim + ONE && actual == claim
            ));
            assert_retired(&mut engine, claim);
        }
    }
    let case = Bytecode::new(4, 2, 3, ONE);
    // A call is `(bind, round)`, or `None` for a premature final bind.
    for (after_round_zero, call) in [
        (false, Some((Some(ONE), 0))),
        (false, Some((None, 1))),
        (false, None),
        (true, Some((None, 1))),
        (true, Some((None, 0))),
        (true, Some((Some(ONE), 2))),
    ] {
        let mut engine = case.engine();
        let mut claim = case.definition().claim();
        if after_round_zero {
            claim = engine.prove_round(None, 0, claim).unwrap().evaluate(ONE);
        }
        let result = match call {
            Some((bind, round)) => engine.prove_round(bind, round, claim).map(drop),
            None => engine.finish_rounds(ONE),
        };
        assert!(result.is_err());
        assert_retired(&mut engine, claim);
    }
}

// keep: (e) each malformed pair count, table and selector is refused, even under a zero factor
#[test]
fn bytecode_rejects_malformed_inputs() {
    let case = Bytecode::new(4, 2, 0, ONE);
    let length = |pair, table, expected, actual| PairSumError::Length {
        pair,
        table,
        expected,
        actual,
    };
    let mut rows = vec![(case.pairs.clone(), 8, length(0, "H", 8, 4))];
    for actual in [0, 1, 3] {
        let pairs = vec![(vec![ZERO; actual], vec![ZERO; actual]); 4];
        rows.push((case.pairs.clone(), actual, length(4, "Valid", 4, actual)));
        rows.push((pairs, actual, length(4, "Valid", actual, actual)));
    }
    for pair in 0..4 {
        let mut pairs = case.pairs.clone();
        pairs[pair].0.truncate(2);
        rows.push((pairs, 4, length(pair, "H", 4, 2)));
        let mut pairs = case.pairs.clone();
        pairs[pair].1.truncate(2);
        rows.push((pairs, 4, length(pair, "R", 4, 2)));
    }
    for count in [0, 1, 3, 5, 7, 8] {
        let pairs = vec![(vec![ZERO; 4], vec![ZERO; 4]); count];
        rows.push((pairs, 4, PairSumError::BytecodePairs { count }));
    }
    for (pairs, valid, expected) in rows {
        let Err(PairBackendError::Backend(error)) =
            BytecodePairs::new(pairs, vec![ZERO; valid], case.selector)
        else {
            panic!("expected {expected}");
        };
        assert_eq!(error.downcast_ref::<PairSumError>(), Some(&expected));
    }
    for index in [4, usize::MAX] {
        for factor in [ZERO, ONE] {
            let selector = PairSelector { index, factor };
            assert!(matches!(
                BytecodePairs::new(case.pairs.clone(), case.valid.clone(), selector),
                Err(PairBackendError::Selector { index: actual, length: 4 }) if actual == index
            ));
        }
    }
}
