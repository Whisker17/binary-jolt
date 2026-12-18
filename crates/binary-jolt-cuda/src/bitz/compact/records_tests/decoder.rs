use binary_jolt_arith::integer::{MOpcode, Record};
use binary_jolt_kernels::round::fold_adjacent;
use binary_jolt_verifier::{
    bitz::{
        bridge::weights::{Omega, OmegaTensor, TableBits},
        sparse::{decoder_source, DecoderWeights},
    },
    points::{eq_index, equality_table},
};
use jolt_field::{Zero, F128};
use std::collections::BTreeMap;

fn product_trials(
    sums: &mut [[F128; 3]],
    point: &[F128],
    mut left: Vec<F128>,
    mut right: Vec<F128>,
) {
    for (trials, &challenge) in sums.iter_mut().zip(point) {
        for (a, b) in left.as_chunks::<2>().0.iter().zip(right.as_chunks::<2>().0) {
            for (node, sum) in trials.iter_mut().enumerate() {
                let x = F128::from_raw(node as u128);
                let at = |&[lo, hi]: &[F128; 2]| lo + x * (lo + hi);
                *sum += at(a) * at(b);
            }
        }
        fold_adjacent(&mut left, challenge).unwrap();
        fold_adjacent(&mut right, challenge).unwrap();
    }
}

/// Trial nodes 0, 1 and 2 for the bit rounds followed by six position rounds.
pub(super) fn weighted_trials(
    weights: &DecoderWeights,
    records: &[Record],
    point: &[F128],
) -> Vec<[F128; 3]> {
    let width = weights.word_bits();
    let bits = width.ilog2() as usize;
    assert_eq!(point.len(), bits + 6);
    assert!(records.len() <= 1 << weights.log_records());
    let mut sums = vec![[F128::zero(); 3]; point.len()];
    let bit_mass = equality_table(&point[..bits]).unwrap();
    let public = weights.bit_rows().unwrap();
    let supports: Vec<_> = public.record_supports().collect();
    for group in public.coefficient_groups() {
        let support = &supports[group.factor];
        let masses = equality_table(support.point).unwrap();
        for (row, coefficients) in group.rows.iter().enumerate() {
            let mut bins = BTreeMap::new();
            for (high, &mass) in masses.iter().enumerate() {
                let rank = support.start + row + (high << support.low_log);
                let Some(record) = records.get(rank) else {
                    break;
                };
                let nibbles = bins
                    .entry(usize::from(record.position))
                    .or_insert_with(|| vec![[F128::zero(); 16]; width / 4]);
                for (index, counts) in nibbles.iter_mut().enumerate() {
                    let value = (record.advice >> (4 * index)) & 0xf;
                    counts[value as usize] += group.coefficient * mass;
                }
            }
            for (position, nibbles) in bins {
                let advice: Vec<F128> = (0..width)
                    .map(|bit| {
                        nibbles[bit / 4]
                            .iter()
                            .enumerate()
                            .filter_map(|(value, &mass)| {
                                ((value >> (bit % 4)) & 1 != 0).then_some(mass)
                            })
                            .sum()
                    })
                    .collect();
                let source = |k, bit| {
                    decoder_source(width, k, bit)
                        .filter(|&(kind, _)| kind == group.source)
                        .map_or_else(F128::zero, |(_, index)| coefficients[index])
                };
                let project = |values: &[F128]| {
                    values
                        .iter()
                        .zip(&bit_mass)
                        .map(|(&value, &mass)| value * mass)
                        .sum::<F128>()
                };
                let column = |k| (0..width).map(|bit| source(k, bit)).collect::<Vec<_>>();
                let mut selector = vec![F128::zero(); 64];
                selector[position] = project(&advice);
                product_trials(&mut sums[..bits], &point[..bits], advice, column(position));
                let projected = (0..64).map(|k| project(&column(k))).collect();
                product_trials(&mut sums[bits..], &point[bits..], selector, projected);
            }
        }
    }
    sums
}

fn vertex(value: usize, dimensions: usize) -> Vec<F128> {
    (0..dimensions)
        .map(|bit| F128::from_raw(((value >> bit) & 1) as u128))
        .collect()
}

// Sum the verifier's extension at every remaining Boolean suffix. The one-hot
// position selector fixes any position coordinates that are still unbound.
fn direct_trial(weights: &DecoderWeights, records: &[Record], prefix: &[F128]) -> F128 {
    let bits = weights.word_bits().ilog2() as usize;
    let mut total = F128::zero();
    for (rank, record) in records.iter().enumerate() {
        let index = vertex(rank, weights.log_records());
        let k = usize::from(record.position);
        let mut position = vertex(k, 6);
        let bound = prefix.len().saturating_sub(bits);
        position[..bound].copy_from_slice(&prefix[prefix.len() - bound..]);
        for suffix in 0..1 << bits.saturating_sub(prefix.len()) {
            let mut bit_point = prefix[..bits.min(prefix.len())].to_vec();
            bit_point.extend(vertex(suffix, bits - bit_point.len()));
            let word: F128 = equality_table(&bit_point)
                .unwrap()
                .into_iter()
                .enumerate()
                .filter_map(|(bit, mass)| ((record.advice >> bit) & 1 != 0).then_some(mass))
                .sum();
            if !word.is_zero() {
                total += word
                    * eq_index(&position, k).unwrap()
                    * weights.evaluate(&index, &bit_point, &position).unwrap();
            }
        }
    }
    total
}

// keep: (c) weighted nibble bins preserve each REM prefix polynomial on overlapping supports.
#[test]
fn rem_bins_match_direct_decoder_trials() {
    let field = |i: usize| F128::from_raw((i as u128 + 3) * 0x1234_5678_9abc_def1);
    let term = |start, high: &[usize], seed| {
        OmegaTensor::new(
            start,
            high.iter().copied().map(field).collect(),
            TableBits::Word,
            (seed..seed + 128).map(field).collect(),
        )
        .unwrap()
        .scaled(field(seed))
    };
    let q = Omega::tensors(vec![term(0, &[5, 5], 27)]).unwrap();
    let g = Omega::tensors(vec![term(0, &[7, 9], 31), term(4, &[13], 51)]).unwrap();
    let records = [
        (1, 0xfedc_ba98_7654_3210),
        (0, 0),
        (7, 0x88ff),
        (31, u64::MAX),
        (7, 0x88ff),
        (32, 0x8000_0001),
        (63, 0xabcd_4567_89ef_1234),
    ]
    .map(|(position, advice)| Record {
        position,
        advice,
        ..Record::default()
    });
    for opcode in [MOpcode::REM, MOpcode::REMW] {
        let width = opcode.width().bits() as usize;
        let weights = DecoderWeights::new(q.clone(), g.clone(), width, 3).unwrap();
        let point: Vec<_> = (0..width.ilog2() as usize + 6).map(field).collect();
        for live in [0, 1, records.len()] {
            let rows = &records[..live];
            for (round, actual) in weighted_trials(&weights, rows, &point).iter().enumerate() {
                let expected = std::array::from_fn(|node| {
                    let mut prefix = point[..round].to_vec();
                    prefix.push(F128::from_raw(node as u128));
                    direct_trial(&weights, rows, &prefix)
                });
                assert_eq!(*actual, expected, "{opcode:?} live={live} round={round}");
            }
        }
    }
}
