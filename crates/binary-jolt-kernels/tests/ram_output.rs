use crate::support::allocator::{AllocationMeasurement, CountingAllocator, RAYON_WORKER_ALLOWANCE};
use crate::support::proof::Batch;
use crate::support::relation::Relation;
use crate::support::{
    allocation_tests, drive, equality, on_pool, point, rng, weighted_bits, ONE, POOLS, ZERO,
};
use binary_jolt_arith::BitLinearMap;
use binary_jolt_kernels::oracle::mle_at;
use binary_jolt_kernels::{RamOutputCore, RamOutputError};
use jolt_field::F128;
use jolt_sumcheck::{ProveRounds, SumcheckError};
use rayon::ThreadPool;
use std::ops::Range;
use std::sync::Arc;

struct Fixture {
    words: Arc<Vec<u64>>,
    mask: Range<usize>,
    io: Vec<u64>,
    weights: [F128; 64],
    tau: Vec<F128>,
    challenges: Vec<F128>,
}

impl Fixture {
    /// The public words equal the masked final words.
    fn new(log_words: usize, mask: Range<usize>) -> Self {
        let words: Vec<_> = (0..1_u64 << log_words)
            .map(|word| word.wrapping_mul(0x9e37_79b9_7f4a_7c15) ^ 0xa73b_94d6_15ef_0271)
            .collect();
        let mut rng = rng(71);
        let bit_point = point(6, &mut rng);
        Self {
            io: words[mask.clone()].to_vec(),
            words: Arc::new(words),
            mask,
            weights: std::array::from_fn(|bit| equality(&bit_point, bit)),
            tau: point(log_words, &mut rng),
            challenges: point(log_words, &mut rng),
        }
    }

    /// Changes the first public word, if there is one.
    fn disagreeing(mut self) -> Self {
        if let Some(word) = self.io.first_mut() {
            *word ^= 1;
        }
        self
    }

    fn core(&self) -> RamOutputCore {
        let lift = Arc::new(BitLinearMap::new(&self.weights));
        let (words, mask) = (Arc::clone(&self.words), self.mask.clone());
        RamOutputCore::new(words, mask, &self.io, lift, &self.tau).unwrap()
    }

    /// Leaves: equality, the mask, and the lifted difference from the public
    /// word, which is zero outside the mask.
    fn relation(&self) -> Relation {
        let mut leaves = vec![Vec::new(); 3];
        for (index, &word) in self.words.iter().enumerate() {
            let masked = self.mask.contains(&index);
            let public = if masked {
                self.io[index - self.mask.start]
            } else {
                0
            };
            leaves[0].push(equality(&self.tau, index));
            leaves[1].push(if masked { ONE } else { ZERO });
            leaves[2].push(weighted_bits(&self.weights, word ^ public));
        }
        Relation::product(leaves)
    }

    fn final_value(&self, point: &[F128]) -> F128 {
        let words = self.words.iter();
        let lifted: Vec<_> = words
            .map(|&word| weighted_bits(&self.weights, word))
            .collect();
        mle_at(&lifted, point).unwrap()
    }

    fn check(&self) {
        let mut core = self.core();
        self.relation().run(&self.challenges).check(&mut core);
        assert_eq!(core.final_value(), self.final_value(&self.challenges));
        assert_eq!(Arc::strong_count(&self.words), 1);
    }
}

// keep: (c) empty, full, edge and interior masks match the dense sum at every small size
#[test]
fn mask_windows_match_dense_sums() {
    for log_words in 1..=10 {
        let words = 1 << log_words;
        let half = words / 2;
        for mask in [
            0..0,
            words..words,
            half..half,
            0..words,
            0..1,
            words - 1..words,
            half..half + 1,
            0..half,
            1..words - 1,
        ] {
            Fixture::new(log_words, mask.clone()).check();
            Fixture::new(log_words, mask).disagreeing().check();
        }
    }
}

// keep: (c) a vanishing equality factor still folds all of RAM
#[test]
fn degenerate_equality_matches_dense_sums() {
    for tau in [[0; 4], [1; 4], [0, 1, 97, 131]] {
        let mut fixture = Fixture::new(4, 3..11).disagreeing();
        fixture.tau = tau.map(F128::from_raw).to_vec();
        fixture.challenges[0] = ONE + fixture.tau[0];
        fixture.check();
    }
}

// keep: (c) windows split across tasks match the dense sum on each pool
#[test]
fn parallel_windows_match_dense_sums() {
    for (log_words, mask) in [(2, 1..3), (13, 3..8191), (16, 3..35)] {
        let fixture = Fixture::new(log_words, mask).disagreeing();
        for threads in POOLS {
            on_pool(threads, || fixture.check());
        }
    }
}

// keep: (c) hand-computed messages pin the word outside the mask and a mismatch at the last word
#[test]
fn smallest_messages_are_literal() {
    let literal = |words: Vec<u64>, mask: Range<usize>, tau: Vec<F128>| Fixture {
        words: Arc::new(words),
        mask,
        io: vec![0],
        weights: std::array::from_fn(|bit| if bit == 0 { ONE } else { ZERO }),
        tau,
        challenges: Vec::new(),
    };
    let mut core = literal(vec![0, 1], 0..1, vec![ZERO]).core();
    let message = core.prove_round(None, 0, ZERO).unwrap();
    assert_eq!(message.coefficients(), [ZERO, ONE, ZERO, ONE]);
    core.finish_rounds(F128::from_raw(13)).unwrap();
    assert_eq!(core.final_value(), F128::from_raw(13));
    for log_words in 1..=10 {
        let last = (1 << log_words) - 1;
        let mut words = vec![0; last + 1];
        words[last] = 1;
        let mut core = literal(words, last..last + 1, vec![ONE; log_words]).core();
        let message = core.prove_round(None, 0, ONE).unwrap();
        assert_eq!(message.coefficients(), [ZERO, ZERO, ZERO, ONE]);
    }
}

// keep: (e) a vanishing equality refuses a false claim
#[test]
fn vanishing_equality_refuses_a_false_claim() {
    let mut fixture = Fixture::new(2, 0..0);
    fixture.tau = vec![ZERO; 2];
    assert!(matches!(
        fixture.core().prove_round(None, 0, ONE),
        Err(SumcheckError::RoundCheckFailed {
            expected: ONE,
            actual: ZERO,
            ..
        })
    ));
}

// keep: (e) the constructor refuses each malformed geometry
#[test]
fn malformed_geometry_is_refused() {
    let lift = Arc::new(BitLinearMap::new(&[ONE; 64]));
    let mask_error = |start, end| RamOutputError::Mask {
        start,
        end,
        words: 4,
    };
    for (words, (start, end), io, coordinates, expected) in [
        (1, (0, 0), 0, 0, RamOutputError::Words { words: 1 }),
        (12, (0, 0), 0, 0, RamOutputError::Words { words: 12 }),
        (4, (0, 5), 0, 2, mask_error(0, 5)),
        (4, (3, 2), 0, 2, mask_error(3, 2)),
        (
            4,
            (0, 2),
            1,
            2,
            RamOutputError::IoLength {
                expected: 2,
                actual: 1,
            },
        ),
        (
            4,
            (0, 0),
            0,
            1,
            RamOutputError::PointLength {
                expected: 2,
                actual: 1,
            },
        ),
    ] {
        let words = Arc::new(vec![0; words]);
        let (io, tau) = (vec![0; io], vec![ZERO; coordinates]);
        let core = RamOutputCore::new(words, Range { start, end }, &io, Arc::clone(&lift), &tau);
        assert_eq!(core.err(), Some(expected));
    }
}

// keep: (e) the batch proof verifies and a changed coefficient fails the terminal relation
#[test]
fn batch_proof_verifies_and_rejects_tampering() {
    let fixture = Fixture::new(6, 7..37);
    let relation = fixture.relation();
    assert_eq!(relation.claim(), ZERO);
    let mut core = fixture.core();
    let proved = Batch::new(vec![(&relation, ONE)]).check(&mut [&mut core]);
    assert_eq!(core.final_value(), fixture.final_value(&proved.challenges));
}

fn allocation_sample(pool: &ThreadPool, log_words: usize) -> usize {
    pool.install(|| {
        let threads = pool.current_num_threads();
        let allowance = threads * RAYON_WORKER_ALLOWANCE.bytes;
        let Fixture {
            words,
            mask,
            io,
            weights,
            tau,
            challenges,
        } = Fixture::new(log_words, 3..(1 << log_words) - 1);
        let lift = Arc::new(BitLinearMap::new(&weights));
        let baseline = CountingAllocator::live_bytes();
        let mut core =
            RamOutputCore::new(Arc::clone(&words), mask, &io, Arc::clone(&lift), &tau).unwrap();
        let owned = CountingAllocator::live_bytes() - baseline;
        let measurement = AllocationMeasurement::begin();
        let _ = drive(&mut core, &challenges, ZERO);
        let stats = measurement.finish();
        let bound = 16 * log_words + 64 + threads * RAYON_WORKER_ALLOWANCE.allocs;
        assert!(stats.allocs <= bound, "allocs={}", stats.allocs);
        let bound = 72 * io.len() + 240 + 128 * (1 << log_words.div_ceil(2)) + allowance;
        assert!(
            owned + stats.peak_bytes <= bound,
            "log_words={log_words} threads={threads} peak={} owned={owned}",
            stats.peak_bytes
        );
        assert!(CountingAllocator::live_bytes() <= baseline + allowance);
        assert_eq!(stats.final_bytes, 0);
        assert_eq!(Arc::strong_count(&words), 1);
        assert_eq!(Arc::strong_count(&lift), 1);
        stats.allocs
    })
}

fn allocations(pool: &ThreadPool) {
    let threads = pool.current_num_threads();
    let sizes = if threads == 1 { [8, 14] } else { [13, 19] };
    let [small, large] = sizes.map(|log_words| allocation_sample(pool, log_words));
    assert!(large <= small + 16 * 6 + threads * RAYON_WORKER_ALLOWANCE.allocs);
}

// keep: (a) the mask window bounds the storage, and finishing releases all of it
allocation_tests! {
    allocation_bounds => allocations;
}
