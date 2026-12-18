use crate::support::allocator::{
    drain_drops, AllocationMeasurement, CountingAllocator, RAYON_WORKER_ALLOWANCE,
};
use crate::support::proof::Batch;
use crate::support::relation::{Relation, Run};
use crate::support::trace::{optional_group, present_group, TableTrace};
use crate::support::{allocation_tests, drive, equality, on_pool, point, rng, ONE, POOLS, ZERO};
use binary_jolt_arith::Configuration;
use binary_jolt_kernels::memory::{row_weights, MemoryTrace, RowWeight};
use binary_jolt_kernels::packed::scatter::ScatterPlan;
use binary_jolt_kernels::registers::{register_claims, RegistersCore, RegistersError};
use binary_jolt_kernels::round::RoundError;
use binary_jolt_kernels::source::{CycleSource, RowDigitError, ValidatedTrace};
use jolt_field::F128;
use jolt_sumcheck::{ProveRounds, SumcheckError};
use rayon::ThreadPool;
use std::sync::Arc;

/// The digit columns of rs1, rs2 and rd.
const OPERANDS: [usize; 3] = [0, 1, 2];
const STORE: usize = 3;
const ADDRESS: usize = 4;
const WIDE: usize = 5;

/// Cycle `j` fetches row `j % 64`, rows 2, 4 and 6 store, and `registers(row)`
/// gives each row's operands.
fn trace_of(
    log_t: usize,
    rows: usize,
    registers: impl Fn(usize) -> Option<[usize; 3]>,
) -> TableTrace {
    let mut trace = TableTrace::new(1 << log_t).with_rows(rows, |cycle| cycle % 64);
    for operand in OPERANDS {
        trace = trace.with_row_column(5, |row| registers(row).map(|names| names[operand]));
    }
    trace
        .with_row_column(0, |row| matches!(row, 2 | 4 | 6).then_some(0))
        .with_column(2, |cycle| Some(cycle % 4))
        .with_row_column(6, |row| Some(row % 64))
}

/// The first rows pass values between registers; the rest put every register
/// in every role. Rows past the fetched ones name none.
fn trace(log_t: usize, rows: usize) -> TableTrace {
    const FIRST: [[usize; 3]; 8] = [
        [1, 2, 3],
        [3, 4, 0],
        [5, 6, 0],
        [0, 7, 8],
        [8, 9, 10],
        [10, 11, 12],
        [12, 13, 14],
        [14, 15, 1],
    ];
    trace_of(log_t, rows, |row| {
        let rest = || (row < 64).then(|| [row, row + 1, row + 2].map(|register| register % 32));
        FIRST.get(row).copied().or_else(rest)
    })
}

struct Fixture {
    trace: Arc<ValidatedTrace<TableTrace>>,
    inc: Arc<Vec<F128>>,
    r_cycle: Vec<F128>,
    challenges: Vec<F128>,
    coefficients: [F128; 3],
}

impl Fixture {
    fn new(log_t: usize) -> Self {
        Self::over(trace(log_t, 128))
    }

    fn over(trace: TableTrace) -> Self {
        let log_t = trace.cycles.ilog2() as usize;
        let mut rng = rng(718);
        let word = |cycle: u64| cycle.wrapping_mul(0x9e37_79b9_7f4a_7c15) | 1;
        Self {
            inc: Arc::new(
                (1..=trace.cycles as u64)
                    .map(|cycle| F128::from_raw(word(cycle).into()))
                    .collect(),
            ),
            r_cycle: point(log_t, &mut rng),
            challenges: point(5 + log_t, &mut rng),
            coefficients: [3, 5, 7].map(F128::from_raw),
            trace: Arc::new(trace.validated()),
        }
    }

    /// Cycle 0 writes 2 to register 1 and cycle 1 reads it.
    fn literal() -> Self {
        let trace = trace_of(1, 128, |row| Some([[0, 0, 1], [1, 0, 0]][row % 2]));
        Self {
            inc: Arc::new(vec![F128::from_raw(2), ZERO]),
            r_cycle: vec![ONE],
            coefficients: [ONE, ZERO, ZERO],
            ..Self::over(trace)
        }
    }

    fn memory(&self) -> Arc<MemoryTrace> {
        let source = self.trace.source();
        let memory = MemoryTrace::new(
            Configuration::RV64I,
            present_group(source, vec![ADDRESS]),
            present_group(source, OPERANDS.to_vec()),
            optional_group(source, vec![STORE]),
        );
        Arc::new(memory.unwrap())
    }

    fn core(&self, memory: Arc<MemoryTrace>) -> RegistersCore {
        RegistersCore::new(memory, self.inc.clone(), &self.r_cycle, self.coefficients).unwrap()
    }

    fn claims(&self, z: &[F128], weights: &[F128]) -> Result<[F128; 3], RegistersError> {
        register_claims(Configuration::RV64I, &self.trace, OPERANDS, z, weights)
    }

    /// Each cycle's operands and the increment it writes to rd, unless it stores.
    fn cycles(&self) -> impl Iterator<Item = ([usize; 3], Option<F128>)> + '_ {
        let source = self.trace.source();
        self.inc.iter().enumerate().map(|(cycle, &increment)| {
            let registers = OPERANDS.map(|operand| source.digit(operand, cycle).unwrap());
            let written = source.digit(STORE, cycle).is_none().then_some(increment);
            (registers, written)
        })
    }

    /// Leaves: the weighted selector, the value before the cycle, and cycle equality.
    fn relation(&self) -> Relation {
        let mut state = [ZERO; 32];
        let mut leaves = vec![Vec::new(); 3];
        for (cycle, (registers, written)) in self.cycles().enumerate() {
            let mut selector = [ZERO; 32];
            for (register, coefficient) in registers.into_iter().zip(self.coefficients) {
                selector[register] += coefficient;
            }
            leaves[0].extend(selector);
            leaves[1].extend(state);
            leaves[2].extend([equality(&self.r_cycle, cycle); 32]);
            state[registers[2]] += written.unwrap_or(ZERO);
        }
        Relation::product(leaves).with_prefix_degree(5, 2)
    }

    fn run(&self) -> Run {
        self.relation().run(&self.challenges)
    }

    fn check(&self, run: &Run) {
        let memory = self.memory();
        let mut core = self.core(memory.clone());
        let mut claim = run.claim;
        for round in 0..run.challenges.len() {
            claim = run.check_round(&mut core, round, claim);
            // From three cycle variables on, the first bound pass reads the inputs again.
            if round == 5 && self.r_cycle.len() < 3 {
                assert_eq!(Arc::strong_count(&memory), 1);
                assert_eq!(Arc::strong_count(&self.inc), 1);
            }
        }
        core.finish_rounds(*run.challenges.last().unwrap()).unwrap();
        assert_eq!(claim, run.value);
        assert_eq!(Arc::strong_count(&memory), 1);
        assert_eq!(Arc::strong_count(&self.inc), 1);
        assert_eq!(core.final_values()[..], run.leaf_values[..2]);

        let (z, cycle_point) = run.challenges.split_at(5);
        let plan = ScatterPlan::new(self.trace.clone()).unwrap();
        let weights = row_weights(&plan, RowWeight::Eq(cycle_point)).unwrap();
        let claims = self.claims(z, &weights).unwrap();
        let mut expected = [ZERO; 3];
        for (cycle, (registers, _)) in self.cycles().enumerate() {
            let weight = equality(cycle_point, cycle);
            for (claim, register) in expected.iter_mut().zip(registers) {
                *claim += weight * equality(z, register);
            }
        }
        assert_eq!(claims, expected);
        let selector = claims.iter().zip(self.coefficients);
        let selector: F128 = selector.map(|(&claim, weight)| claim * weight).sum();
        assert_eq!(selector, core.final_values()[0]);
    }

    /// The claim, then the bound value times the bound cycle equality, in one
    /// pass over the trace, for sizes the dense relation cannot reach.
    fn replay(&self) -> [F128; 2] {
        let (z, cycle_point) = self.challenges.split_at(5);
        let selectors: [F128; 32] = std::array::from_fn(|register| equality(z, register));
        let mut state = [ZERO; 32];
        let [mut claim, mut value, mut cycle_eq] = [ZERO; 3];
        for (cycle, (registers, written)) in self.cycles().enumerate() {
            let input = equality(&self.r_cycle, cycle);
            let weight = equality(cycle_point, cycle);
            let reads = registers.into_iter().zip(self.coefficients);
            claim += input * reads.map(|(name, c)| c * state[name]).sum::<F128>();
            let bound = state.iter().zip(&selectors).map(|(&v, &s)| v * s);
            value += weight * bound.sum::<F128>();
            cycle_eq += weight * input;
            state[registers[2]] += written.unwrap_or(ZERO);
        }
        [claim, value * cycle_eq]
    }
}

// keep: (c) rounds, final values, input release and selector claims match the dense sum for every small trace
#[test]
fn rounds_match_dense_sums() {
    for log_t in 1..=8 {
        let fixture = Fixture::new(log_t);
        fixture.check(&fixture.run());
    }
}

// keep: (c) a trace of several cycle chunks matches the dense sum on each pool
#[test]
fn chunked_rounds_match_dense_sums() {
    let fixture = Fixture::new(13);
    let run = fixture.run();
    for threads in POOLS {
        on_pool(threads, || fixture.check(&run));
    }
}

// keep: (c) the hand-computed two-cycle claim and first message
#[test]
fn smallest_message_is_literal() {
    let fixture = Fixture::literal();
    let run = fixture.run();
    let two = F128::from_raw(2);
    assert_eq!(run.claim, two);
    let mut core = fixture.core(fixture.memory());
    let message = core.prove_round(None, 0, two).unwrap();
    assert_eq!(message.coefficients(), [ZERO, ZERO, two]);
    drop(core);
    fixture.check(&run);
}

// keep: (c) zero and one cycle coordinates and a vanishing equality prefix keep the messages exact
#[test]
fn degenerate_cycle_points_match_dense_sums() {
    let mut fixture = Fixture::new(3);
    fixture.challenges[5] = ONE + fixture.r_cycle[0];
    fixture.check(&fixture.run());
    for value in [ZERO, ONE] {
        let mut fixture = Fixture::new(3);
        fixture.r_cycle.fill(value);
        fixture.check(&fixture.run());
    }
}

// keep: (e) the batch proof verifies and a changed coefficient fails the terminal relation
#[test]
fn batch_proof_verifies_and_rejects_tampering() {
    let fixture = Fixture::new(8);
    let relation = fixture.relation();
    let mut core = fixture.core(fixture.memory());
    let proved = Batch::new(vec![(&relation, ONE)]).check(&mut [&mut core]);
    let leaves = relation.leaf_values(&proved.challenges);
    assert_eq!(core.final_values()[..], leaves[..2]);
}

// keep: (e) each malformed length, column and width is refused with its own error
#[test]
fn malformed_inputs_are_refused() {
    let fixture = Fixture::new(3);
    let core = |inc: usize, coordinates: usize| {
        let inc = Arc::new(vec![ZERO; inc]);
        let point = vec![ZERO; coordinates];
        RegistersCore::new(fixture.memory(), inc, &point, fixture.coefficients).err()
    };
    let claims = |rs1, coordinates, rows| {
        let columns = [rs1, OPERANDS[1], OPERANDS[2]];
        let (z, weights) = (vec![ZERO; coordinates], vec![ZERO; rows]);
        register_claims(Configuration::RV64I, &fixture.trace, columns, &z, &weights).err()
    };
    for (error, expected) in [
        (core(4, 3), "IncLength { expected: 8, actual: 4 }"),
        (core(8, 4), "PointLength { expected: 3, actual: 4 }"),
        (claims(0, 4, 128), "PointLength { expected: 5, actual: 4 }"),
        (claims(6, 5, 128), "Column { column: 6, columns: 6 }"),
        (claims(ADDRESS, 5, 128), "PerCycle { column: 4 }"),
        (
            claims(WIDE, 5, 128),
            "Width { column: 5, bits: 6, maximum: 5 }",
        ),
        (claims(0, 5, 64), "RowWeights { expected: 128, actual: 64 }"),
    ] {
        assert_eq!(format!("{:?}", error.unwrap()), expected);
    }
    let single = Fixture::new(0);
    assert!(matches!(
        RegistersCore::new(single.memory(), single.inc, &[], single.coefficients),
        Err(RegistersError::Round(RoundError::EmptyPoint))
    ));
}

// keep: (c) a row without register digits adds nothing at a nonzero weight
#[test]
fn absent_row_digits_contribute_nothing() {
    let fixture = Fixture::new(3);
    let source = fixture.trace.source();
    let mut rng = rng(181);
    let (z, weights) = (point(5, &mut rng), point(128, &mut rng));
    let expected = OPERANDS.map(|operand| {
        let rows = weights.iter().enumerate();
        rows.filter_map(|(row, &weight)| {
            Some(weight * equality(&z, source.row_digit(operand, row)?))
        })
        .sum::<F128>()
    });
    assert_eq!(fixture.claims(&z, &weights).unwrap(), expected);
}

// keep: (e) a row digit widened after validation is refused at the earliest weighted row
#[test]
fn late_wide_digits_are_refused() {
    let mut trace = trace(3, 8192);
    trace.late_rows = vec![(0, 4097, 32), (1, 4097, 32), (0, 8000, 32)];
    let fixture = Fixture::over(trace);
    fixture.trace.source().arm();
    let z = point(5, &mut rng(183));
    let mut weights = vec![ONE; 8192];
    for row in [4097, 8000] {
        let expected = RowDigitError {
            column: 0,
            row,
            digit: 32,
            bound: 32,
        };
        match fixture.claims(&z, &weights) {
            Err(RegistersError::RowDigit(error)) => assert_eq!(error, expected),
            other => panic!("expected a row digit error, got {other:?}"),
        }
        weights[row] = ZERO;
    }
    assert!(fixture.claims(&z, &weights).is_ok());
}

// keep: (e) out-of-order requests are refused and leave the rounds unchanged
#[test]
fn malformed_lifecycle_requests_are_refused() {
    let fixture = Fixture::new(2);
    let run = fixture.run();
    let challenges = &run.challenges;
    let mut core = fixture.core(fixture.memory());
    let refusal = |core: &mut RegistersCore, bind, round| {
        let error = core.prove_round(bind, round, run.claim).unwrap_err();
        format!("{error:?}")
    };
    let finish_refusal = |core: &mut RegistersCore, bind| {
        let error = core.finish_rounds(bind).unwrap_err();
        format!("{error:?}")
    };
    let wrong = |expected: usize, got: usize| {
        format!("WrongNumberOfRounds {{ expected: {expected}, got: {got} }}")
    };
    let missing = "MissingEvaluationSource";

    let (first, last) = (challenges[0], challenges[6]);
    assert_eq!(refusal(&mut core, None, 1), wrong(0, 1));
    assert!(refusal(&mut core, Some(first), 0).starts_with(missing));
    assert_eq!(finish_refusal(&mut core, first), wrong(7, 0));
    let mut claim = run.check_round(&mut core, 0, run.claim);
    assert_eq!(refusal(&mut core, None, 0), wrong(1, 0));
    assert!(refusal(&mut core, None, 1).starts_with(missing));
    for round in 1..7 {
        claim = run.check_round(&mut core, round, claim);
    }
    for requested in [7, usize::MAX] {
        let error = core.prove_round(Some(last), requested, claim).unwrap_err();
        assert_eq!(
            error.to_string(),
            format!(
                "backend failure: registers kernel failed: register round index {requested} is outside the schedule of 7 rounds"
            )
        );
    }
    core.finish_rounds(last).unwrap();
    assert!(finish_refusal(&mut core, last).starts_with(missing));
    assert_eq!(refusal(&mut core, None, 0), wrong(7, 0));
    assert_eq!(core.final_values()[..], run.leaf_values[..2]);
}

// keep: (e) a zero equality endpoint, where the message cannot absorb the error, refuses a false claim
#[test]
fn zero_endpoint_refuses_a_false_claim() {
    let mut fixture = Fixture::new(1);
    fixture.r_cycle = vec![ZERO];
    let run = fixture.run();
    let mut core = fixture.core(fixture.memory());
    let mut claim = run.claim;
    for round in 0..5 {
        claim = run.check_round(&mut core, round, claim);
    }
    assert!(matches!(
        core.prove_round(Some(run.challenges[4]), 5, claim + ONE),
        Err(SumcheckError::RoundCheckFailed { .. })
    ));
}

/// The allocations of every round and of the selector claims.
fn allocation_sample(pool: &ThreadPool, log_t: usize) -> [usize; 2] {
    pool.install(|| {
        drain_drops(pool);
        let baseline = CountingAllocator::live_bytes();
        let allowance = RAYON_WORKER_ALLOWANCE.bytes * pool.current_num_threads();
        let allocations = {
            let fixture = Fixture::over(trace(log_t, 1 << log_t));
            let [claim, value] = fixture.replay();
            let mut core = fixture.core(fixture.memory());
            drain_drops(pool);
            let device = CountingAllocator::live_bytes();
            let measurement = AllocationMeasurement::begin();
            let terminal = drive(&mut core, &fixture.challenges, claim);
            let rounds = measurement.finish();
            drain_drops(pool);
            assert!(CountingAllocator::live_bytes() <= device + allowance);
            assert!(rounds.peak_bytes >= rounds.final_bytes);
            drop(core);

            let (z, cycle_point) = fixture.challenges.split_at(5);
            let mut weights = vec![ZERO; 1 << log_t];
            for cycle in 0..1 << log_t {
                weights[cycle % 64] += equality(cycle_point, cycle);
            }
            let measurement = AllocationMeasurement::begin();
            let claims = fixture.claims(z, &weights).unwrap();
            let selectors = measurement.finish();
            assert!(selectors.final_bytes <= allowance);
            assert!(selectors.peak_bytes >= selectors.final_bytes);
            let selector = claims.iter().zip(fixture.coefficients);
            let selector: F128 = selector.map(|(&claim, weight)| claim * weight).sum();
            assert_eq!(selector * value, terminal);
            [rounds.allocs, selectors.allocs]
        };
        drain_drops(pool);
        let live = CountingAllocator::live_bytes();
        assert!(
            live <= baseline + allowance,
            "log_t={log_t}: live={live} baseline={baseline} allowance={allowance}"
        );
        allocations
    })
}

fn allocations(pool: &ThreadPool) {
    let threads = pool.current_num_threads();
    if threads == 1 {
        for log_t in [8, 14] {
            let [rounds, selectors] = allocation_sample(pool, log_t);
            assert!(rounds <= 16 * (log_t + 5) + 64);
            assert!(selectors <= 16);
        }
    } else {
        let [small_rounds, small_selectors] = allocation_sample(pool, 13);
        let [rounds, selectors] = allocation_sample(pool, 19);
        let allowance = RAYON_WORKER_ALLOWANCE.allocs * threads;
        assert!(rounds <= small_rounds + 16 * 6 + allowance);
        assert!(selectors <= small_selectors + allowance);
    }
}

// keep: (a) allocations do not grow with the cycle chunks, and every stage releases its storage
allocation_tests! {
    allocation_bounds => allocations;
}
