use crate::support::allocator::{AllocationMeasurement, CountingAllocator, RAYON_WORKER_ALLOWANCE};
use crate::support::trace::TableTrace;
use crate::support::{allocation_tests, on_pool, point, rng, weighted_bits, ONE, POOLS, ZERO};
use binary_jolt_arith::{BitLinearMap, NibbleLinearMap};
use binary_jolt_kernels::packed::bits::{gather, moebius, BitsError};
use binary_jolt_kernels::packed::buckets::{
    BucketError, BucketPlacement, ByteBuckets, DigitHistogram, NibbleBuckets,
};
use binary_jolt_kernels::packed::pool::{PoolError, ScratchPool};
use binary_jolt_kernels::packed::scatter::{ScatterError, ScatterPlan};
use binary_jolt_kernels::par::CycleChunks;
use binary_jolt_kernels::reduction::{PackedBitsWeights, ReductionError};
use binary_jolt_kernels::source::ValidatedTrace;
use binary_jolt_kernels::synth::{SynthProfile, SyntheticTrace};
use jolt_field::F128;
use rand_chacha::rand_core::RngCore;
use rayon::prelude::*;
use rayon::ThreadPool;
use std::collections::HashSet;
use std::mem::size_of;
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::sync::Arc;

const HIGH: F128 = F128::from_raw((1_u128 << 127) | (1_u128 << 71) | 0x3b);

// keep: (a) tables updated at one value stay off the 4096-byte store-to-load aliasing stride
#[test]
fn equal_value_tables_do_not_alias() {
    let words = |placement: BucketPlacement, words, positions| -> Vec<usize> {
        (0..words)
            .flat_map(|word| {
                (0..positions)
                    .map(move |p| word * placement.word_entries() + placement.position_offset(p))
            })
            .collect()
    };
    for (offsets, values) in [
        (words(BucketPlacement::Byte, 1, 32), 256),
        (words(BucketPlacement::Byte, 9, 8), 256),
        (words(BucketPlacement::Nibble, 9, 16), 16),
    ] {
        for value in 0..values {
            let mut residues = HashSet::new();
            for offset in &offsets {
                assert!(residues.insert((offset + value) * size_of::<F128>() % 4096));
            }
        }
    }
}

// keep: (c) both word lifts are the literal sum of the set bits' weights
#[test]
fn lifts_equal_weighted_bits() {
    let mut rng = rng(73);
    let weights: [F128; 64] = point(64, &mut rng).try_into().unwrap();
    let bytes = BitLinearMap::new(&weights);
    let nibbles = NibbleLinearMap::new(&weights);
    for word in (0..64)
        .map(|bit| 1_u64 << bit)
        .chain([0, u64::MAX])
        .chain((0..10_000).map(|_| rng.next_u64()))
    {
        let expected = weighted_bits(&weights, word);
        assert_eq!(bytes.evaluate(word), expected);
        assert_eq!(nibbles.evaluate(word), expected);
    }
}

type Event = (usize, usize, F128);

/// The total weight of `events`, and for each bit the weight of the values that set it.
fn value_sums<'a>(
    events: impl Iterator<Item = &'a Event>,
    bits: usize,
    position: Option<usize>,
) -> (F128, Vec<F128>) {
    let mut total = ZERO;
    let mut sums = vec![ZERO; bits];
    for &(_, value, weight) in events.filter(|event| position.is_none_or(|p| p == event.0)) {
        total += weight;
        for (bit, sum) in sums.iter_mut().enumerate() {
            if value & (1 << bit) != 0 {
                *sum += weight;
            }
        }
    }
    (total, sums)
}

/// Fills two arrays from the halves of `events` and checks every read of their merge.
macro_rules! check_buckets {
    ($buckets:ident, $events:expr) => {{
        let (events, entries) = ($events, $buckets::ENTRIES_PER_POSITION);
        let scratch = ScratchPool::new(32 * entries).unwrap();
        let mut halves = [scratch.take().unwrap(), scratch.take().unwrap()];
        for (half, events) in halves.iter_mut().zip(events.chunks(5000)) {
            let mut buckets = $buckets::new(half).unwrap();
            for &(position, value, weight) in events {
                buckets.xor(position, value % entries, weight).unwrap();
            }
        }
        drop(halves);
        let mut merged = scratch.merge().unwrap();
        let mut buckets = $buckets::new(&mut merged).unwrap();
        for position in 0..32 {
            let bits = $buckets::BITS_PER_POSITION;
            let (total, sums) = value_sums(events.iter(), bits, Some(position));
            assert_eq!(buckets.total(position).unwrap(), total);
            assert_eq!(buckets.bits(position).unwrap().as_slice(), sums);
            let table = buckets.positions_mut()[position];
            assert_eq!($buckets::position_total(&table), total);
            assert_eq!($buckets::position_bits(&table).as_slice(), sums);
            for (bit, &sum) in sums.iter().enumerate() {
                assert_eq!($buckets::position_bit(&table, bit).unwrap(), sum);
            }
        }
    }};
}

// keep: (c) bucket and histogram reads after a merge equal sums over the events; a 32-position
// byte array spans two merge chunks
#[test]
fn buckets_and_histograms_equal_direct_sums() {
    let mut rng = rng(74);
    let events: Vec<Event> = point(10_000, &mut rng)
        .into_iter()
        .map(|weight| {
            let position = rng.next_u32() as usize % 32;
            (position, rng.next_u32() as usize % 4096, weight)
        })
        .collect();
    on_pool(2, || {
        check_buckets!(NibbleBuckets, &events);
        check_buckets!(ByteBuckets, &events);
        for bits in [4, 5, 8, 12] {
            let mut digits = vec![ZERO; 1 << bits];
            let scratch = ScratchPool::new(1 << bits).unwrap();
            let mut halves = [scratch.take().unwrap(), scratch.take().unwrap()];
            for (half, events) in halves.iter_mut().zip(events.chunks(5000)) {
                let mut histogram = DigitHistogram::new(half, bits).unwrap();
                for &(_, value, weight) in events {
                    histogram.xor(value % (1 << bits), weight).unwrap();
                    digits[value % (1 << bits)] += weight;
                }
            }
            drop(halves);
            let mut merged = scratch.merge().unwrap();
            let histogram = DigitHistogram::new(&mut merged, bits).unwrap();
            assert_eq!(histogram.sums(), digits);
            let (_, sums) = value_sums(events.iter(), bits, None);
            for (bit, &sum) in sums.iter().enumerate() {
                assert_eq!(DigitHistogram::sum_bit(&merged, bits, bit).unwrap(), sum);
            }
        }
    });
    assert_eq!(
        (
            NibbleBuckets::BITS_PER_POSITION,
            NibbleBuckets::ENTRIES_PER_POSITION,
            NibbleBuckets::POSITIONS_PER_WORD,
            NibbleBuckets::ELEMENTS_PER_WORD
        ),
        (4, 16, 16, 256)
    );
    assert_eq!(
        (
            ByteBuckets::BITS_PER_POSITION,
            ByteBuckets::ENTRIES_PER_POSITION,
            ByteBuckets::POSITIONS_PER_WORD,
            ByteBuckets::ELEMENTS_PER_WORD
        ),
        (8, 256, 8, 2048)
    );
}

// keep: (c) the Moebius transform is the subset sum and an involution; gather compacts strided bits
#[test]
fn transforms_equal_subset_sums_and_compaction() {
    let mut rng = rng(75);
    for word in [0, u64::MAX]
        .into_iter()
        .chain((0..100).map(|_| rng.next_u64()))
    {
        for k in 0..=6 {
            let mask = (1_usize << k) - 1;
            let mut expected = 0;
            for position in 0..64 {
                let low = position & mask;
                for subset in (0..=low).filter(|subset| subset & !low == 0) {
                    expected ^= ((word >> ((position & !mask) | subset)) & 1) << position;
                }
            }
            let transformed = moebius(word, k).unwrap();
            assert_eq!(transformed, expected);
            assert_eq!(moebius(transformed, k).unwrap(), word);

            let stride = 1 << k;
            let gathered =
                (0..64 / stride).fold(0, |sum, bit| sum | (((word >> (bit * stride)) & 1) << bit));
            assert_eq!(gather(word, k).unwrap(), gathered);
        }
    }
}

// keep: (c) a merge sums one array per worker and every reuse, and the next pass starts at zero
#[test]
fn scratch_merge_equals_direct_sums() {
    for workers in [1, 3, 5, 12] {
        on_pool(workers, || {
            let scratch = ScratchPool::new(37).unwrap();
            for pass in 0..2 {
                let value = |chunk: usize, entry: usize| {
                    F128::from_raw((pass * 10_000 + chunk * 37 + entry) as u128)
                };
                let add = |chunk: usize, array: &mut [F128]| {
                    for (entry, sum) in array.iter_mut().enumerate() {
                        *sum += value(chunk, entry);
                    }
                };
                // Holding every loan at once creates one array per worker.
                let mut guards: Vec<_> = (0..workers).map(|_| scratch.take().unwrap()).collect();
                for (chunk, guard) in guards.iter_mut().enumerate() {
                    add(chunk, guard);
                }
                drop(guards);
                (workers..64)
                    .into_par_iter()
                    .for_each(|chunk| add(chunk, &mut scratch.take().unwrap()));
                let expected: Vec<F128> = (0..37)
                    .map(|entry| (0..64).map(|chunk| value(chunk, entry)).sum())
                    .collect();
                assert_eq!(scratch.merge().unwrap(), expected);
            }
        });
    }
}

// keep: (a) refused loans and merges keep the lent contributions, also when a loan unwinds
#[test]
fn scratch_refusals_preserve_contributions() {
    on_pool(2, || {
        let scratch = ScratchPool::new(4).unwrap();
        let mut first = scratch.take().unwrap();
        first[0] = F128::from_raw(9);
        let second = scratch.take().unwrap();
        assert_eq!(scratch.take().err(), Some(PoolError::Exhausted));
        assert_eq!(scratch.merge(), Err(PoolError::MergeWhileLent { lent: 2 }));
        drop(second);
        drop(first);
        assert_eq!(
            scratch.merge().unwrap(),
            [F128::from_raw(9), ZERO, ZERO, ZERO]
        );
        assert!(scratch.take().unwrap().iter().all(|&entry| entry == ZERO));

        let scratch = ScratchPool::new(3).unwrap();
        let unwound = catch_unwind(AssertUnwindSafe(|| {
            let mut guard = scratch.take().unwrap();
            guard[1] = F128::from_raw(123);
            panic!("unwind with a scratch loan");
        }));
        assert!(unwound.is_err());
        assert_eq!(scratch.merge().unwrap(), [ZERO, F128::from_raw(123), ZERO]);
    });
}

// keep: (c) the direct and the fused scatter equal cycle-order summation, with rows below and
// above the 256 ranges, unvisited rows, and a row hot enough to split across workers
#[test]
fn scatter_equals_cycle_summation() {
    let mut rng = rng(176);
    for (cycles, rows, visited, hot) in [
        (1, 1, 1, false),
        (8192, 64, 16, false),
        (8192, 64, 64, false),
        (8192, 256, 16, false),
        (8192, 1 << 12, 1 << 12, false),
        (1 << 15, 1 << 12, 1 << 12, true),
        (1 << 16, 1 << 16, 1 << 16, false),
        (1 << 14, 1 << 20, 1 << 20, false),
        (1 << 20, 1 << 20, 1 << 20, false),
    ] {
        let trace = TableTrace::new(cycles).with_rows(rows, |cycle| {
            if hot && cycle % 2 == 0 {
                7
            } else {
                rng.next_u32() as usize % visited
            }
        });
        let weights = point(cycles, &mut rng);
        let initial = point(rows, &mut rng);
        let double = F128::from_raw(2);
        let mut expected = vec![ZERO; rows];
        let mut applied = initial.clone();
        for (&row, &weight) in trace.indices.iter().zip(&weights) {
            expected[row] += weight;
            applied[row] += weight;
        }
        let doubled: Vec<_> = expected.iter().map(|&sum| sum * double).collect();
        let trace = Arc::new(trace.validated());
        let ranges: Vec<_> = CycleChunks::new(cycles.ilog2() as usize, 0)
            .unwrap()
            .ranges()
            .collect();
        for threads in POOLS {
            on_pool(threads, || {
                let plan = ScatterPlan::new(Arc::clone(&trace)).unwrap();
                let sums = plan.scatter(|cycle| [weights[cycle], weights[cycle] * double]);
                assert_eq!(sums, [expected.as_slice(), &doubled]);

                let mut emitted = vec![ZERO; cycles];
                plan.emission_chunks(&mut emitted)
                    .unwrap()
                    .enumerate()
                    .for_each(|(chunk, (cycles, slots, emitted))| {
                        assert_eq!(cycles, ranges[chunk]);
                        assert_eq!(slots.len(), cycles.len());
                        assert_eq!(emitted.len(), cycles.len());
                        let mut seen = vec![false; emitted.len()];
                        for (cycle, &slot) in cycles.zip(slots) {
                            let slot = usize::from(slot);
                            assert!(!std::mem::replace(&mut seen[slot], true));
                            emitted[slot] = weights[cycle];
                        }
                    });
                let mut output = initial.clone();
                plan.apply_buffer(&emitted, &mut output).unwrap();
                assert_eq!(output, applied);
            });
        }
    }
}

// keep: (e) inexact buffers and oversized row domains are refused before any write
#[test]
fn scatter_rejects_malformed_buffers() {
    let trace = TableTrace::new(4).with_rows(2, |cycle| cycle % 2);
    let plan = ScatterPlan::new(Arc::new(trace.validated())).unwrap();
    let length = |buffer, expected, actual| ScatterError::BufferLength {
        buffer,
        expected,
        actual,
    };
    for actual in [0, 3, 5] {
        let mut weights = vec![HIGH; actual];
        assert_eq!(
            plan.emission_chunks(&mut weights).err(),
            Some(length("weights", 4, actual))
        );
        assert!(weights.iter().all(|&weight| weight == HIGH));
    }
    for (weights, outputs, error) in [
        (3, 2, length("weights", 4, 3)),
        (4, 1, length("output", 2, 1)),
    ] {
        let mut output = vec![HIGH; outputs];
        assert_eq!(
            plan.apply_buffer(&vec![HIGH; weights], &mut output),
            Err(error)
        );
        assert!(output.iter().all(|&sum| sum == HIGH));
    }
    let trace = TableTrace::new(16).with_rows(1 << 25, |_| 0).validated();
    assert_eq!(
        ScatterPlan::new(Arc::new(trace)).err(),
        Some(ScatterError::RowCount {
            rows: 1 << 25,
            limit: 1 << 24
        })
    );
}

// keep: (e) transform, bucket and scratch dimensions outside their domains name the offending value
#[test]
fn malformed_dimensions_are_rejected() {
    assert_eq!(moebius(0, 7), Err(BitsError::MoebiusBits { k: 7 }));
    assert_eq!(gather(0, 7), Err(BitsError::GatherBits { m: 7 }));
    assert_eq!(
        ScratchPool::new(usize::MAX).err(),
        Some(PoolError::Length { len: usize::MAX })
    );
    let wide = usize::BITS as usize;
    let mut storage = [ZERO; 16];
    let mut buckets = NibbleBuckets::new(&mut storage).unwrap();
    let position = BucketError::Position {
        position: 1,
        positions: 1,
    };
    let value = BucketError::Value {
        value: 16,
        bound: 16,
    };
    let bit = |bit, bits| BucketError::Bit { bit, bits };
    let length = |len, bound| BucketError::HistogramLength { len, bound };
    for (actual, expected) in [
        (buckets.xor(1, 0, ONE).err(), position),
        (buckets.xor(0, 16, ONE).err(), value),
        (buckets.bit(0, 4).err(), bit(4, 4)),
        (
            NibbleBuckets::new(&mut [ZERO; 17]).err(),
            BucketError::Length {
                len: 17,
                entries: 16,
            },
        ),
        (
            NibbleBuckets::position_bit(&[ZERO; 16], usize::MAX).err(),
            bit(usize::MAX, 4),
        ),
        (ByteBuckets::position_bit(&[ZERO; 256], 8).err(), bit(8, 8)),
        (DigitHistogram::sum_bit(&[ZERO; 32], 5, 5).err(), bit(5, 5)),
        (DigitHistogram::sum_bit(&[ZERO], 0, 0).err(), bit(0, 0)),
        (DigitHistogram::sum_bit(&[], 0, 0).err(), length(0, 1)),
        (
            DigitHistogram::sum_bit(&[ZERO; 16], 5, 0).err(),
            length(16, 32),
        ),
        (
            DigitHistogram::sum_bit(&[], wide, 0).err(),
            BucketError::Width { bits: wide },
        ),
        (
            DigitHistogram::new(&mut [ZERO; 16], wide).err(),
            BucketError::Width { bits: wide },
        ),
        (DigitHistogram::new(&mut [ZERO; 16], 3).err(), length(16, 8)),
    ] {
        assert_eq!(actual, Some(expected));
    }
}

// keep: (c) compiled byte tables hold the literal subset sums of exactly the active bytes
#[test]
fn bits_weights_match_literal_sums() {
    let zeros = |columns| [vec![ZERO; columns], vec![ZERO; columns]];
    let mut sparse = zeros(256);
    for column in [0, 7, 31, 32, 63, 64, 127, 128, 255] {
        sparse[0][column] = HIGH;
        sparse[1][column] = F128::from_raw(column as u128 + 1);
    }
    let dense = [1, 2].map(|offset| {
        (0..256)
            .map(|column| HIGH + F128::from_raw(column * 3 + offset))
            .collect()
    });
    let mut two_sheets = zeros(512);
    two_sheets[1][511] = HIGH;
    for (weights, sheets, active) in [
        (zeros(256), 1, vec![]),
        (sparse, 1, vec![0, 3, 4, 7, 8, 15, 16, 31]),
        (dense, 1, (0..32).collect()),
        (two_sheets, 2, vec![63]),
    ] {
        let compiled = PackedBitsWeights::new(&weights).unwrap();
        assert_eq!(compiled.sheets(), sheets);
        assert_eq!(compiled.bytes(), active);
        assert_eq!(compiled.tables().len(), active.len() * 256);
        for (&byte, table) in active.iter().zip(compiled.tables().chunks(256)) {
            let start = usize::from(byte) * 8;
            for (value, sums) in (0..).zip(table) {
                let expected = weights
                    .each_ref()
                    .map(|weights| weighted_bits(&weights[start..start + 8], value));
                assert_eq!(*sums, expected);
            }
        }
    }
}

// keep: (e) the first map must span one or two sheets, and the second must match it
#[test]
fn bits_weights_reject_malformed_maps() {
    let first = [0, 255, 257, 511, 513, 1024].map(|actual| (0, [actual, 256], actual));
    let second = [
        (256, 0),
        (256, 255),
        (256, 257),
        (256, 512),
        (512, 256),
        (512, 1024),
    ]
    .map(|(first, actual)| (1, [first, actual], actual));
    for (weight, lengths, actual) in first.into_iter().chain(second) {
        assert_eq!(
            PackedBitsWeights::new(&lengths.map(|length| vec![ZERO; length])).unwrap_err(),
            ReductionError::WeightLength { weight, actual }
        );
    }
}

fn prepared_passes_allocate_nothing(workers: &ThreadPool) {
    let threads = workers.current_num_threads();
    let runtime_allocs = RAYON_WORKER_ALLOWANCE.allocs * threads;
    let runtime_bytes = RAYON_WORKER_ALLOWANCE.bytes * threads;
    let check = |pass: &mut dyn FnMut()| {
        pass();
        let before = CountingAllocator::live_bytes();
        let measurement = AllocationMeasurement::begin();
        pass();
        let stats = measurement.finish();
        assert!(stats.allocs <= runtime_allocs);
        assert!(stats.peak_bytes <= runtime_bytes);
        assert!(stats.final_bytes <= runtime_bytes);
        assert!((before..=before + runtime_bytes).contains(&CountingAllocator::live_bytes()));
    };
    workers.install(|| {
        let source = Arc::new(SyntheticTrace::new(SynthProfile::AllRows, 17, 256, 81).unwrap());
        let plan = ScatterPlan::new(Arc::new(ValidatedTrace::new(source).unwrap())).unwrap();
        let mut weights = vec![ZERO; plan.cycles()];
        let mut output = vec![ZERO; plan.bytecode_rows()];
        check(&mut || {
            plan.emission_chunks(&mut weights)
                .unwrap()
                .for_each(|(cycles, slots, segment)| {
                    for (cycle, &slot) in cycles.zip(slots) {
                        segment[usize::from(slot)] = F128::from_raw(cycle as u128 + 1);
                    }
                });
            plan.apply_buffer(&weights, &mut output).unwrap();
        });

        let pool = ScratchPool::new(NibbleBuckets::ELEMENTS_PER_WORD).unwrap();
        let guards: Vec<_> = (0..threads).map(|_| pool.take().unwrap()).collect();
        drop(guards);
        let words: Vec<_> = (0..65536_u64)
            .map(|word| word.wrapping_mul(0x9e37_79b9_7f4a_7c15))
            .collect();
        check(&mut || {
            words.par_chunks(1024).for_each(|words| {
                let mut guard = pool.take().unwrap();
                let mut buckets = NibbleBuckets::new(&mut guard).unwrap();
                let (positions, _) = buckets.positions_mut().as_chunks_mut::<2>();
                for &word in words {
                    for (positions, byte) in positions.iter_mut().zip(word.to_le_bytes()) {
                        positions[0][usize::from(byte & 15)] += ONE;
                        positions[1][usize::from(byte >> 4)] += ONE;
                    }
                }
            });
        });
    });
}

// keep: (a) emission, application and scratch reuse stay allocation-free once prepared
allocation_tests! {
    allocations => prepared_passes_allocate_nothing;
}
