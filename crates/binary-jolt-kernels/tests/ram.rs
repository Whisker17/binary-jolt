mod contracts;
mod events;
mod fusion;
mod port_cube;

use crate::support::allocator::{
    drain_drops, AllocationMeasurement, CountingAllocator, RAYON_WORKER_ALLOWANCE,
};
use crate::support::proof::Batch;
use crate::support::relation::{Relation, Run};
use crate::support::trace::{optional_group, present_group, TableTrace};
use crate::support::{
    allocation_tests, drive, equalities, equality, on_pool, point, rng, weighted_bits, ONE, POOLS,
    ZERO,
};
use binary_jolt_arith::{BitLinearMap, Configuration};
use binary_jolt_kernels::memory::MemoryTrace;
use binary_jolt_kernels::ram::{RamCore, RamError, RamOptions};
use binary_jolt_kernels::round::RoundError;
use binary_jolt_kernels::source::CycleSource;
use binary_jolt_kernels::synth::{SynthProfile, SyntheticTrace};
use jolt_field::F128;
use jolt_sumcheck::ProveRounds;
use rayon::ThreadPool;
use std::sync::Arc;

/// Every cycle's RAM address and whether it stores.
struct Accesses {
    address_bits: usize,
    addresses: Vec<usize>,
    stores: Vec<bool>,
}

impl Accesses {
    /// Interleaved reads and writes of words 0 and 1 and a read of the last
    /// word, then the synthetic trace's accesses with its stores to the last
    /// word moved to word 1.
    fn new(log_t: usize, address_bits: usize) -> Self {
        let base = SyntheticTrace::new(SynthProfile::Local, log_t.max(1), 64, 7103).unwrap();
        let last = (1 << address_bits) - 1;
        let mut addresses = vec![0, 0, 0, 1, 0, 1, 1, last];
        let mut stores = vec![false, true, false, true, false, true, false, false];
        for cycle in 8..1 << log_t {
            let digits = (0..5).map(|chunk| base.digit(24 + chunk, cycle).unwrap() << (4 * chunk));
            let address = digits.sum::<usize>() & last;
            let store = base.digit(17, cycle).is_some();
            addresses.push(if store && address == last { 1 } else { address });
            stores.push(store);
        }
        addresses.truncate(1 << log_t);
        stores.truncate(1 << log_t);
        Self {
            address_bits,
            addresses,
            stores,
        }
    }

    fn memory(&self) -> Arc<MemoryTrace> {
        let chunks = self.address_bits.div_ceil(4);
        let mut trace = TableTrace::new(self.addresses.len()).with_rows(64, |cycle| cycle % 64);
        for chunk in 0..chunks {
            let bits = (self.address_bits - 4 * chunk).min(4);
            trace = trace.with_column(bits, |cycle| {
                Some((self.addresses[cycle] >> (4 * chunk)) & ((1 << bits) - 1))
            });
        }
        for operand in 0..3 {
            trace = trace.with_row_column(5, |row| Some((7 * row + 11 * operand) % 32));
        }
        let trace = Arc::new(trace.with_column(0, |cycle| self.stores[cycle].then_some(0)));
        Arc::new(
            MemoryTrace::new(
                Configuration::RV64I,
                present_group(&trace, (0..chunks).collect()),
                present_group(&trace, (chunks..chunks + 3).collect()),
                optional_group(&trace, vec![chunks + 3]),
            )
            .unwrap(),
        )
    }
}

struct Fixture {
    accesses: Accesses,
    memory: Arc<MemoryTrace>,
    inc: Arc<Vec<F128>>,
    initial: Vec<(u64, u64)>,
    bit_point: Vec<F128>,
    weights: [F128; 64],
    lift: Arc<BitLinearMap<F128>>,
    cycle_point: Vec<F128>,
    challenges: Vec<F128>,
}

impl Fixture {
    fn new(log_t: usize, address_bits: usize) -> Self {
        Self::over(Accesses::new(log_t, address_bits))
    }

    fn edited(log_t: usize, address_bits: usize, edit: impl FnOnce(&mut Accesses)) -> Self {
        let mut accesses = Accesses::new(log_t, address_bits);
        edit(&mut accesses);
        Self::over(accesses)
    }

    fn over(accesses: Accesses) -> Self {
        let cycles = accesses.addresses.len();
        let (address_bits, log_t) = (accesses.address_bits, cycles.ilog2() as usize);
        let mut rng = rng(7104);
        let bit_point = point(6, &mut rng);
        let weights = std::array::from_fn(|bit| equality(&bit_point, bit));
        let mut initial = vec![(0, 7)];
        if address_bits > 1 {
            initial.push(((1 << address_bits) - 1, 11));
        }
        Self {
            memory: accesses.memory(),
            inc: Arc::new(
                (1..=cycles as u64)
                    .map(|cycle| {
                        weighted_bits(&weights, cycle.wrapping_mul(0x9e37_79b9_7f4a_7c15) | 1)
                    })
                    .collect(),
            ),
            initial,
            bit_point,
            lift: Arc::new(BitLinearMap::new(&weights)),
            weights,
            cycle_point: point(log_t, &mut rng),
            challenges: point(address_bits + log_t, &mut rng),
            accesses,
        }
    }

    fn core(&self, options: RamOptions) -> RamCore {
        RamCore::new(
            self.memory.clone(),
            self.inc.clone(),
            &self.initial,
            self.lift.clone(),
            &self.cycle_point,
            options,
        )
        .unwrap()
    }

    fn initial_state(&self) -> Vec<F128> {
        let mut state = vec![ZERO; 1 << self.accesses.address_bits];
        for &(index, word) in &self.initial {
            state[index as usize] = weighted_bits(&self.weights, word);
        }
        state
    }

    /// Cycle, whether it stores, and its address.
    fn cycles(&self) -> impl Iterator<Item = (usize, bool, usize)> + '_ {
        let accesses = self.accesses.stores.iter().zip(&self.accesses.addresses);
        accesses
            .enumerate()
            .map(|(cycle, (&store, &address))| (cycle, store, address))
    }

    /// Leaves: cycle equality, address selector, and the value before the cycle.
    fn relation(&self) -> Relation {
        let mut state = self.initial_state();
        let mut leaves = vec![Vec::new(); 3];
        for (cycle, store, address) in self.cycles() {
            let weight = equality(&self.cycle_point, cycle);
            leaves[0].extend(state.iter().map(|_| weight));
            leaves[1].extend((0..state.len()).map(|word| if word == address { ONE } else { ZERO }));
            leaves[2].extend_from_slice(&state);
            if store {
                state[address] += self.inc[cycle];
            }
        }
        Relation::product(leaves).with_prefix_degree(self.accesses.address_bits, 2)
    }

    /// The claim and both final values in one pass over the trace, for sizes the
    /// dense relation cannot reach.
    fn replay(&self) -> (F128, [F128; 2]) {
        let (address_point, cycle_point) = self.challenges.split_at(self.accesses.address_bits);
        let mut state = self.initial_state();
        let selectors = equalities(address_point);
        let mut bound: F128 = state.iter().zip(&selectors).map(|(&v, &s)| v * s).sum();
        let mut claim = ZERO;
        let mut values = [ZERO; 2];
        for (cycle, store, address) in self.cycles() {
            let weight = equality(cycle_point, cycle);
            claim += equality(&self.cycle_point, cycle) * state[address];
            values[0] += weight * selectors[address];
            values[1] += weight * bound;
            if store {
                state[address] += self.inc[cycle];
                bound += selectors[address] * self.inc[cycle];
            }
        }
        (claim, values)
    }

    fn check(&self, run: &Run, mut core: RamCore) {
        let address_bits = self.accesses.address_bits;
        let mut claim = run.claim;
        for round in 0..run.challenges.len() {
            claim = run.check_round(&mut core, round, claim);
            if round == address_bits {
                assert_eq!(Arc::strong_count(&self.memory), 1);
                assert_eq!(Arc::strong_count(&self.inc), 1);
            }
        }
        assert_eq!(claim, run.value);
        assert_eq!(core.final_values(), Err(RamError::NotFinished));
        core.finish_rounds(*run.challenges.last().unwrap()).unwrap();
        let values = Ok([run.leaf_values[1], run.leaf_values[2]]);
        assert_eq!(core.final_values(), values);
        assert!(core.finish_rounds(ZERO).is_err());
        assert_eq!(core.final_values(), values);
        let selectors = self.accesses.addresses.iter();
        let selectors: Vec<_> = selectors
            .map(|&address| equality(&run.challenges[..address_bits], address))
            .collect();
        assert_eq!(core.into_address_column().unwrap(), selectors);
    }
}

const fn options(phase_bits: usize, block_entries: usize) -> RamOptions {
    RamOptions {
        phase_bits,
        block_entries,
    }
}

// keep: (c) every phase width and block size sends the messages of the dense sum
#[test]
fn options_match_dense_sums() {
    on_pool(1, || {
        for (address_bits, log_t) in (1..=6).flat_map(|bits| (1..=6).map(move |t| (bits, t))) {
            let fixture = Fixture::new(log_t, address_bits);
            let run = fixture.relation().run(&fixture.challenges);
            for phase_bits in 1..=4 {
                for block_entries in 1..=8 {
                    fixture.check(&run, fixture.core(options(phase_bits, block_entries)));
                }
            }
        }
    });
}

// keep: (c) accesses that straddle groups, blocks, phases and cycle chunks match the dense sum on each pool
#[test]
fn boundary_shapes_match_dense_sums() {
    let groups = || {
        Fixture::edited(5, 6, |accesses| {
            accesses.addresses[3] = 13;
            accesses.addresses[5] = 37;
        })
    };
    // The last phase binds one bit.
    let tail = |address_bits: usize| {
        Fixture::edited(2, address_bits, |accesses| {
            accesses.addresses[3] = (1 << address_bits) - 1;
        })
    };
    let reads_only = Fixture::edited(5, 4, |accesses| {
        accesses.stores.fill(false);
        accesses.addresses.fill(0);
    });
    let block_edge = Fixture::edited(10, 1, |accesses| {
        accesses.addresses.fill(1);
        accesses.stores.fill(false);
        accesses.stores[511..=513].fill(true);
    });
    let cases = [
        (groups(), options(2, 3)),
        (groups(), options(2, usize::MAX)),
        (tail(9), options(8, 4096)),
        (tail(11), options(10, 4096)),
        (tail(13), options(12, 4096)),
        (reads_only, options(2, 3)),
        (
            Fixture::edited(5, 4, |accesses| accesses.stores.fill(true)),
            options(2, 3),
        ),
        (block_edge, options(1, 512)),
        (Fixture::new(13, 2), options(1, 512)),
    ];
    for (fixture, options) in &cases {
        let run = fixture.relation().run(&fixture.challenges);
        for threads in POOLS {
            on_pool(threads, || fixture.check(&run, fixture.core(*options)));
        }
    }
}

// keep: (c) zero and one cycle coordinates and a vanishing equality factor keep the messages exact
#[test]
fn degenerate_cycle_points_match_dense_sums() {
    let check = |edit: &dyn Fn(&mut Fixture)| {
        let mut fixture = Fixture::new(4, 3);
        edit(&mut fixture);
        let run = fixture.relation().run(&fixture.challenges);
        fixture.check(&run, fixture.core(options(2, 3)));
    };
    for value in [ZERO, ONE] {
        check(&|fixture| fixture.cycle_point.fill(value));
        check(&|fixture| fixture.cycle_point[2] = value);
    }
    check(&|fixture| fixture.challenges[3] = ONE + fixture.cycle_point[0]);
}

// keep: (c) protected ranges add each store's change to the value, across phase cuts and a zero increment
#[test]
fn protected_reads_match_dense_sums() {
    let gamma = F128::from_raw(57);
    for (address_bits, log_t) in [(3, 1), (3, 4), (7, 1), (7, 4)] {
        let mut fixture = Fixture::new(log_t, address_bits);
        Arc::make_mut(&mut fixture.inc)[1] = ZERO;
        let words = 1_u64 << address_bits;
        let ranges = [0..2, words / 2 - 1..words - 1];
        let mut relation = fixture.relation();
        let values = relation.leaves[2].chunks_exact_mut(words as usize);
        for ((cycle, store, _), values) in fixture.cycles().zip(values) {
            for (word, value) in (0..words).zip(values) {
                if store && ranges.iter().any(|range| range.contains(&word)) {
                    *value += gamma * fixture.inc[cycle];
                }
            }
        }
        for first_challenge in [ZERO, ONE, F128::from_raw(29)] {
            fixture.challenges[0] = first_challenge;
            let run = relation.run(&fixture.challenges);
            for phase_bits in [3, 4] {
                let core = RamCore::new_with_protection(
                    fixture.memory.clone(),
                    fixture.inc.clone(),
                    &fixture.initial,
                    fixture.lift.clone(),
                    &fixture.cycle_point,
                    options(phase_bits, 2),
                    (&ranges, gamma),
                );
                fixture.check(&run, core.unwrap());
            }
        }
    }
}

// keep: (e) the batch proof verifies and a changed coefficient fails the terminal relation
#[test]
fn batch_proof_verifies_and_rejects_tampering() {
    let fixture = Fixture::new(5, 3);
    let relation = fixture.relation();
    let mut core = fixture.core(options(2, 3));
    let proved = Batch::new(vec![(&relation, F128::from_raw(127))]).check(&mut [&mut core]);
    let leaves = relation.leaf_values(&proved.challenges);
    assert_eq!(core.final_values(), Ok([leaves[1], leaves[2]]));
}

// keep: (c) hand-computed first messages pin read-before-store and the equality's orientation
#[test]
fn smallest_messages_are_literal() {
    for (cycle_coordinate, claim, coefficients) in [(1, 2, [0, 0, 2]), (0, 0, [0, 0, 0])] {
        let mut fixture = Fixture::over(Accesses {
            address_bits: 1,
            addresses: vec![1, 1],
            stores: vec![true, false],
        });
        fixture.initial.clear();
        fixture.inc = Arc::new(vec![F128::from_raw(2), ZERO]);
        fixture.cycle_point = vec![F128::from_raw(cycle_coordinate)];
        let claim = F128::from_raw(claim);
        assert_eq!(fixture.relation().claim(), claim);
        let mut core = fixture.core(RamOptions::default());
        let message = core.prove_round(None, 0, claim).unwrap();
        assert_eq!(message.coefficients(), coefficients.map(F128::from_raw));
    }
}

// keep: (e) the constructor refuses each malformed option, initial list and length
#[test]
fn malformed_inputs_are_refused() {
    let fixture = Fixture::new(3, 2);
    let order = |previous, index| RamError::InitialOrder { previous, index };
    let default = RamOptions::default();
    for (inc, initial, coordinates, options, expected) in [
        (
            8,
            &[][..],
            3,
            options(0, 1),
            RamError::PhaseBits { bits: 0 },
        ),
        (8, &[], 3, options(13, 1), RamError::PhaseBits { bits: 13 }),
        (
            8,
            &[],
            3,
            options(1, 0),
            RamError::BlockEntries { entries: 0 },
        ),
        (
            8,
            &[(4, 1)],
            3,
            default,
            RamError::InitialIndex { index: 4, bound: 4 },
        ),
        (8, &[(1, 1), (1, 2)], 3, default, order(1, 1)),
        (8, &[(2, 1), (1, 2)], 3, default, order(2, 1)),
        (
            4,
            &[],
            3,
            default,
            RamError::IncLength {
                expected: 8,
                actual: 4,
            },
        ),
        (
            8,
            &[],
            2,
            default,
            RamError::PointLength {
                expected: 3,
                actual: 2,
            },
        ),
    ] {
        let core = RamCore::new(
            fixture.memory.clone(),
            Arc::new(vec![ZERO; inc]),
            initial,
            fixture.lift.clone(),
            &vec![ZERO; coordinates],
            options,
        );
        assert_eq!(core.err(), Some(expected));
    }
    let Fixture {
        memory, inc, lift, ..
    } = Fixture::new(0, 1);
    assert_eq!(
        RamCore::new(memory, inc, &[(0, 7)], lift, &[], default).err(),
        Some(RamError::Round(RoundError::EmptyPoint))
    );
}

fn allocation_sample(pool: &ThreadPool, log_t: usize, dense_initial: bool) -> usize {
    pool.install(|| {
        let mut fixture = Fixture::new(log_t, if dense_initial { 9 } else { 2 });
        if dense_initial {
            fixture.initial = (0..512).map(|index| (index, index * 17 + 1)).collect();
        }
        let (claim, values) = fixture.replay();
        let threads = pool.current_num_threads();
        let runtime_bytes = RAYON_WORKER_ALLOWANCE.bytes * threads;
        drain_drops(pool);
        let device = CountingAllocator::live_bytes();
        let mut core = fixture.core(options(1, 512));
        let measurement = AllocationMeasurement::begin();
        let _ = drive(&mut core, &fixture.challenges, claim);
        let stats = measurement.finish();
        drain_drops(pool);
        let column_bytes = (1 << log_t) * size_of::<F128>();
        assert!(
            CountingAllocator::live_bytes() <= device + column_bytes + runtime_bytes,
            "log_t {log_t}, dense initial {dense_initial}: finish retains bytes beyond the address column"
        );
        assert!(stats.peak_bytes >= stats.final_bytes);
        assert_eq!(core.final_values(), Ok(values));
        let column = core.into_address_column().unwrap();
        let column_bytes = column.capacity() * size_of::<F128>();
        assert!(CountingAllocator::live_bytes() <= device + column_bytes + runtime_bytes);
        if threads == 1 {
            // The first cycle round also builds the cycle cell's O(log T)
            // split equality tables.
            let bound = 16 * fixture.challenges.len() + 64 + 2 * log_t;
            assert!(stats.allocs <= bound, "{log_t}: {}", stats.allocs);
        }
        stats.allocs
    })
}

fn allocations(pool: &ThreadPool) {
    let threads = pool.current_num_threads();
    if threads == 1 {
        for (log_t, dense_initial) in [(8, false), (8, true), (14, false), (14, true)] {
            let _ = allocation_sample(pool, log_t, dense_initial);
        }
    } else {
        let small = allocation_sample(pool, 13, false);
        let large = allocation_sample(pool, 19, false);
        assert!(
            large <= small + 16 * 6 + RAYON_WORKER_ALLOWANCE.allocs * threads,
            "allocation growth {small} -> {large}"
        );
    }
}

// keep: (a) rounds bound the allocations and finishing releases all but the address column
allocation_tests! {
    allocation_bounds => allocations;
}
