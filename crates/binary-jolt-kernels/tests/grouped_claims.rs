//! Packed endpoints and functional reads extracted in the native claims scatter.

use crate::support::trace::TableTrace;
use crate::support::{equalities, on_pool, ZERO};
use binary_jolt_kernels::packed::scatter::ScatterPlan;
use binary_jolt_kernels::router::claims::{
    claims_pass_with_grouped_reads, claims_pass_with_reads, GroupedReads, PackedReadGroup,
    PackedReadMask, MAX_PACKED_READ_BITS,
};
use binary_jolt_kernels::router::lift::RetainedWordLifts;
use binary_jolt_kernels::router::shape::RouterError;
use binary_jolt_kernels::source::ValidatedTrace;
use jolt_field::F128;
use std::sync::Arc;

const SEED: u128 = 0xfedc_ba98_7654_3210;

/// One trace word and one bytecode word over four rows, and the three packed
/// words that the groups read; the first packed word is the trace word.
struct Fixture {
    trace: Arc<ValidatedTrace<TableTrace>>,
    plan: ScatterPlan<TableTrace>,
    packed: [Vec<u64>; 3],
}

impl Fixture {
    fn new(log_t: usize) -> Self {
        let words: [fn(u64) -> u64; 3] = [
            |j| ((j & 127) << 3) | (((j * 45 + 13) & 127) << 21) | ((j & 3) << 62),
            |j| (j >> 2) & 31,
            |j| j.wrapping_mul(0x9e37_79b9_7f4a_7c15).rotate_left(11),
        ];
        let packed = words.map(|word| (0..1 << log_t).map(word).collect::<Vec<_>>());
        let source = TableTrace::new(1 << log_t)
            .with_word(|cycle| packed[0][cycle])
            .with_rows(4, |cycle| cycle % 4)
            .with_bytecode_word(bytecode_word);
        let trace = Arc::new(source.validated());
        Self {
            plan: ScatterPlan::new(trace.clone()).unwrap(),
            trace,
            packed,
        }
    }
}

fn bytecode_word(row: usize) -> u64 {
    (17 * row + 9) as u64
}

fn arbitrary(read: usize, cycle: usize) -> F128 {
    F128::from_raw((cycle as u128 + 1) * (read as u128 + 0x1234_5678_9abc))
}

fn cycle_point(log_t: usize, seed: u128) -> Vec<F128> {
    (0..log_t)
        .map(|bit| F128::from_raw(seed.wrapping_mul(bit as u128 + 1)))
        .collect()
}

fn weighted(weights: &[F128], value: impl Fn(usize) -> F128) -> F128 {
    let weights = weights.iter().enumerate();
    weights.map(|(cycle, &weight)| weight * value(cycle)).sum()
}

fn bit_claim(weights: &[F128], words: &[u64], bit: usize) -> F128 {
    weighted(weights, |cycle| {
        F128::from_raw(u128::from((words[cycle] >> bit) & 1))
    })
}

fn mask(start: usize, width: usize) -> PackedReadMask {
    PackedReadMask::new(start, width).unwrap()
}

// keep: (c) packed bits, reads, words and row weights equal their cycle sums at zero to 13 variables
#[test]
fn grouped_pass_matches_definition() {
    let masks = [mask(3, 7), mask(21, 7), mask(62, 2)];
    let next_word = [mask(0, 5)];
    let next_sheet = [mask(0, 7)];
    let groups = [&masks[..], &next_word, &next_sheet].map(|masks| PackedReadGroup { masks });
    let word_bits = (3..10).chain(21..28).chain(62..64).map(|bit| (0, bit));
    let bits: Vec<_> = word_bits
        .chain((0..5).map(|bit| (1, bit)))
        .chain((0..7).map(|bit| (2, bit)))
        .collect();
    for log_t in [0, 1, 2, 7, 13] {
        let Fixture {
            trace,
            plan,
            packed,
        } = &Fixture::new(log_t);
        let lifts =
            RetainedWordLifts::lift_columns(&[F128::from_raw(0x8234); 6], &[&packed[0]]).unwrap();
        for seed in [0, 1, SEED] {
            let point = cycle_point(log_t, seed);
            let weights = equalities(&point);
            let expected_bits: Vec<_> = bits
                .iter()
                .map(|&(word, bit)| bit_claim(&weights, &packed[word], bit))
                .collect();
            let expected_reads =
                [0, 1].map(|read| weighted(&weights, |cycle| arbitrary(read, cycle)));
            let trace_claim = weighted(&weights, |cycle| lifts.lift_word(packed[0][cycle]));
            let bytecode_claim =
                weighted(&weights, |cycle| lifts.lift_word(bytecode_word(cycle % 4)));
            let row_weights = [0, 1, 2, 3].map(|row| {
                weighted(&weights, |cycle| {
                    F128::from_raw(u128::from(cycle % 4 == row))
                })
            });
            for (words, trace_claims, read_count) in
                [(&[][..], &[][..], 0), (&[0][..], &[trace_claim][..], 2)]
            {
                let output = claims_pass_with_grouped_reads(
                    trace,
                    &lifts,
                    words,
                    plan,
                    &point,
                    &GroupedReads {
                        reads: &arbitrary,
                        read_count,
                        groups: &groups,
                        packed_words: &|group: usize, cycle: usize| packed[group][cycle],
                    },
                )
                .unwrap();
                assert_eq!(output.packed_bits, expected_bits);
                assert_eq!(output.reads, expected_reads[..read_count]);
                assert_eq!(output.output.trace_words, trace_claims);
                assert_eq!(output.output.row_weights, row_weights);
                assert_eq!(output.output.bytecode_words, [bytecode_claim]);
                let (low, high) = (output.equality.e_in(), output.equality.e_out());
                for (cycle, &weight) in weights.iter().enumerate() {
                    assert_eq!(low[cycle % low.len()] * high[cycle / low.len()], weight);
                }
            }
            let (_, reads, _) =
                claims_pass_with_reads(trace, &lifts, &[], plan, &point, &arbitrary, 2).unwrap();
            assert_eq!(reads, expected_reads);
        }
    }
}

// keep: (c) every mask width between empty groups equals the cycle sum for any worker partition
#[test]
fn mask_widths_match_definition_on_each_pool() {
    let Fixture {
        trace,
        plan,
        packed,
    } = &Fixture::new(14);
    let lifts = RetainedWordLifts::lift_columns(&[ZERO; 6], &[]).unwrap();
    let widths = 1..=MAX_PACKED_READ_BITS;
    let masks: Vec<_> = widths
        .clone()
        .map(|width| mask(3, width))
        .chain([mask(63, 1)])
        .collect();
    let groups = [&[][..], &masks, &[]].map(|masks| PackedReadGroup { masks });
    let point = cycle_point(14, SEED);
    let weights = equalities(&point);
    let expected: Vec<_> = widths
        .flat_map(|width| 3..3 + width)
        .chain([63])
        .map(|bit| bit_claim(&weights, &packed[0], bit))
        .collect();
    for threads in [1, 3, 4] {
        let output = on_pool(threads, || {
            let functional = GroupedReads {
                reads: &arbitrary,
                read_count: 0,
                groups: &groups,
                packed_words: &|group: usize, cycle: usize| {
                    assert_eq!(group, 1);
                    packed[0][cycle]
                },
            };
            claims_pass_with_grouped_reads(trace, &lifts, &[], plan, &point, &functional).unwrap()
        });
        assert_eq!(output.packed_bits, expected);
    }
}

// keep: (e) malformed masks and cycle points are refused
#[test]
fn rejects_malformed_masks_and_points() {
    for (start, width) in [
        (0, 0),
        (0, MAX_PACKED_READ_BITS + 1),
        (64, 1),
        (63, 2),
        (usize::MAX, MAX_PACKED_READ_BITS),
    ] {
        assert!(PackedReadMask::new(start, width).is_none());
    }
    assert!(PackedReadMask::new(64 - MAX_PACKED_READ_BITS, MAX_PACKED_READ_BITS).is_some());
    let Fixture { trace, plan, .. } = &Fixture::new(1);
    let lifts = RetainedWordLifts::lift_columns(&[ZERO; 6], &[]).unwrap();
    let masks = [mask(0, 7)];
    let functional = GroupedReads {
        reads: &arbitrary,
        read_count: 0,
        groups: &[PackedReadGroup { masks: &masks }],
        packed_words: &|_: usize, _: usize| 0_u64,
    };
    for actual in [0, 2] {
        let point = vec![ZERO; actual];
        assert_eq!(
            claims_pass_with_grouped_reads(trace, &lifts, &[], plan, &point, &functional).err(),
            Some(RouterError::PointLength {
                expected: 1,
                actual
            })
        );
    }
}
