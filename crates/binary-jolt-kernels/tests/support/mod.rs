//! Fixtures shared by every kernel: field helpers, the thread axis, a
//! table-backed trace source and the dense relation each kernel is checked against.

#[path = "../../benches/support/allocator.rs"]
pub mod allocator;
pub mod matrix;
pub mod proof;
pub mod relation;
pub mod shape;
pub mod trace;

use allocator::{CountingAllocator, RAYON_WORKER_ALLOWANCE};
use jolt_field::{Field, F128};
use jolt_sumcheck::ProveRounds;
use rand_chacha::rand_core::SeedableRng;
use rand_chacha::ChaCha20Rng;
use rayon::ThreadPoolBuilder;

pub const ZERO: F128 = F128::from_raw(0);
pub const ONE: F128 = F128::from_raw(1);

/// The pool sizes of every thread-dependent matrix.
pub const POOLS: [usize; 2] = [1, 12];

pub fn on_pool<R: Send>(threads: usize, run: impl FnOnce() -> R + Send) -> R {
    ThreadPoolBuilder::new()
        .num_threads(threads)
        .build()
        .unwrap()
        .install(run)
}

/// Runs `$check(pool)` as one test per pool size of [`POOLS`]. Allocation counts
/// need a process per pool, so this axis cannot be a loop.
macro_rules! allocation_tests {
    ($($name:ident => $check:expr;)+) => {
        $(mod $name {
            use super::*;

            #[test]
            fn one_thread() {
                $crate::support::allocator::with_allocation_pool(1, $check);
            }

            #[test]
            fn twelve_threads() {
                $crate::support::allocator::with_allocation_pool(12, $check);
            }
        })+
    };
}
pub(crate) use allocation_tests;

pub fn rng(seed: u64) -> ChaCha20Rng {
    ChaCha20Rng::seed_from_u64(seed)
}

pub fn point(length: usize, rng: &mut ChaCha20Rng) -> Vec<F128> {
    (0..length).map(|_| F128::random(rng)).collect()
}

/// `eq(point, vertex)` by its defining product, low bit first.
pub fn equality(point: &[F128], vertex: usize) -> F128 {
    point
        .iter()
        .enumerate()
        .map(|(bit, &value)| ONE + value + F128::from_raw(((vertex >> bit) & 1) as u128))
        .product()
}

/// `eq(point, v)` for every vertex `v`.
pub fn equalities(point: &[F128]) -> Vec<F128> {
    (0..1 << point.len())
        .map(|vertex| equality(point, vertex))
        .collect()
}

/// The literal sum of `weights[bit]` over the set bits of `word`.
pub fn weighted_bits(weights: &[F128], word: u64) -> F128 {
    weights
        .iter()
        .enumerate()
        .filter(|(bit, _)| word & (1 << bit) != 0)
        .map(|(_, &weight)| weight)
        .sum()
}

/// `table` with its low variable bound to `r`.
pub fn bound(table: &[F128], r: F128) -> Vec<F128> {
    let (pairs, _) = table.as_chunks::<2>();
    pairs
        .iter()
        .map(|[low, high]| *low + r * (*low + *high))
        .collect()
}

/// Proves every round without a dense definition, checking only that each message
/// sums to the running claim as the verifier does. Returns the terminal claim.
pub fn drive(core: &mut dyn ProveRounds<F128>, challenges: &[F128], mut claim: F128) -> F128 {
    for (round, &challenge) in challenges.iter().enumerate() {
        let bind = round.checked_sub(1).map(|previous| challenges[previous]);
        let message = core.prove_round(bind, round, claim).unwrap();
        assert_eq!(message.evaluate(ZERO) + message.evaluate(ONE), claim);
        claim = message.evaluate(challenge);
    }
    core.finish_rounds(*challenges.last().unwrap()).unwrap();
    claim
}

/// Live bytes are `expected`, up to the runtime state of each worker.
pub fn assert_live(expected: usize, threads: usize) {
    let live = CountingAllocator::live_bytes();
    assert!(
        (expected..=expected + RAYON_WORKER_ALLOWANCE.bytes * threads).contains(&live),
        "{live} live bytes, expected {expected}"
    );
}
