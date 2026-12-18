#![expect(clippy::unwrap_used, reason = "fixture failures fail the test")]

use super::super::{equality, HostedCyclesCapacity, HostedCyclesProgram, Relation};
use super::carryless::{private_link_bank_bytes, BinaryImageWeights};
use super::*;
use binary_jolt_arith::{FamilyKind, Mode};
use binary_jolt_isa::GfPairWords;
use binary_jolt_verifier::points::{eq_index, WordLift};
use jolt_field::Field;

const CYCLES: usize = 1 << 14;

fn value(i: usize) -> F128 {
    packed(i as u64 + 1, 7 * i as u64)
}

fn lanes(cycles: &[usize]) -> impl Iterator<Item = F128> + '_ {
    cycles.chunks(LANES).map(|lanes| {
        let lanes = lanes.iter().enumerate();
        F128::from_raw(lanes.map(|(i, &cycle)| (cycle as u128) << (32 * i)).sum())
    })
}

// keep: (c) split uploads reconstruct a flat device image, with shared cycle
// indices for pushed reads and distinct weights on identical sorted support.
#[test]
fn split_fills_match_the_flat_image() {
    let lift: Vec<_> = (0..5).map(value).collect();
    let rows = [BytecodeRow {
        imm: 9,
        ..BytecodeRow::default()
    }];
    let map: Vec<_> = (0..9001).map(|i| CYCLES - 1 - i).collect();
    let entries: Vec<_> = (0..260)
        .map(|i| (i * 2, i as u64 + 1))
        .chain([(CYCLES - 1, 13)])
        .collect();
    let support: Vec<_> = (0..9003).map(|i| (i + i / 3, value(i))).collect();
    let weights = SparseCycleColumn::new(14, support.clone()).unwrap();
    let second_values: Vec<_> = (0..support.len())
        .map(|i| value(i + support.len()))
        .collect();
    let second = SparseCycleColumn::new(
        14,
        support
            .iter()
            .zip(&second_values)
            .map(|(&(cycle, _), &value)| (cycle, value))
            .collect(),
    )
    .unwrap();

    let mut image = Builder::new(CYCLES, lift.clone(), rows.len());
    let sparse = CycleColumnSpec::Sparse {
        cycles: CYCLES,
        entries: &entries,
    };
    let projections = vec![
        image.projection(sparse, LIFT).unwrap().unwrap(),
        image.weights(&weights).unwrap(),
        image.weights(&second).unwrap(),
    ];
    let windows = vec![(1, 3), (4, 0), (7, 8190)];
    let at = image.pushed_cycles(&map, windows.clone()).unwrap();
    let full = image.pushed_cycles(&map, vec![(0, map.len())]).unwrap();
    let len = image.len;
    assert_eq!(image.pushed_cycles(&map, windows.clone()).unwrap(), at);
    let coverage = image.unit_weights(&map).unwrap();
    assert_eq!(
        coverage,
        descriptor(UNIT_WEIGHTS, map.len() as u32, u64::from(full))
    );
    assert_eq!(image.len, len);
    let scale = value(17);
    let scaled = image.push(Source::Scaled(&second_values, scale));
    let image = image.finish(projections.clone(), vec![value(3), coverage], 1);

    let offsets = |cycles: &[usize]| {
        let offsets = (0..=CYCLES / BUCKET_CYCLES)
            .map(|bucket| {
                cycles
                    .iter()
                    .take_while(|&&cycle| cycle < bucket * BUCKET_CYCLES)
                    .count()
            })
            .chain([cycles.len(); LANES - 1])
            .collect::<Vec<_>>();
        lanes(&offsets).collect::<Vec<_>>()
    };
    let mut flat = lift;
    assert_eq!(fetched(&rows[0]), packed(9, 0));
    assert_eq!(
        projections[0],
        descriptor(
            SPARSE_WORD | LIFT | BUCKETED,
            entries.len() as u32,
            (META_FIELDS + flat.len()) as u64
        )
    );
    flat.extend(
        entries
            .iter()
            .map(|&(cycle, word)| packed(cycle as u64, word)),
    );
    flat.extend(offsets(
        &entries.iter().map(|&(cycle, _)| cycle).collect::<Vec<_>>(),
    ));
    let (cycles, values): (Vec<_>, Vec<_>) = support.into_iter().unzip();
    let weights_at = META_FIELDS + flat.len();
    flat.extend(lanes(&cycles));
    flat.extend(offsets(&cycles));
    let values_at = META_FIELDS + flat.len();
    assert_eq!(
        projections[1],
        Builder::weighted(values.len(), weights_at as u32, values_at, BUCKETED).unwrap()
    );
    flat.extend(values);
    let values_at = META_FIELDS + flat.len();
    assert_eq!(
        projections[2],
        Builder::weighted(second_values.len(), weights_at as u32, values_at, BUCKETED).unwrap()
    );
    flat.extend_from_slice(&second_values);
    assert_eq!(META_FIELDS + flat.len(), at as usize);
    flat.extend(lanes(&[&map[1..4], &map[7..8197]].concat()));
    assert_eq!(META_FIELDS + flat.len(), full as usize);
    flat.extend(lanes(&map));
    assert_eq!(META_FIELDS + flat.len(), scaled);
    flat.extend(second_values.iter().map(|&field| field * scale));
    let tables = (META_FIELDS + flat.len()) as u64;
    let meta = [packed(tables, 3), packed(tables + 3, 2), packed(1, 1)];
    flat.extend(projections);
    flat.extend([value(3), coverage]);
    let flat = [&meta[..], &flat].concat();

    for slot in [1, 1021, FILL + 3, flat.len()] {
        let mut out = vec![value(0); flat.len()];
        for (i, fields) in out.chunks_mut(slot).enumerate() {
            image.fill(i * slot, fields).unwrap();
        }
        assert!(out == flat, "slots of {slot} fields");
    }
    assert!(image.fill(1, &mut vec![value(0); flat.len()]).is_err());
}

// keep: (a) host data that names a cycle outside the trace or a record outside
// its map never reaches the device.
#[test]
fn foreign_cycles_and_records_are_refused() {
    let map = [0, 1, CYCLES];
    let mut image = Builder::new(CYCLES, Vec::new(), 0);
    assert!(image.pushed_cycles(&map, vec![(0, 2)]).is_ok());
    for span in [(0, 3), (2, 1), (2, 2), (4, 0)] {
        assert!(image.pushed_cycles(&map, vec![span]).is_err(), "{span:?}");
    }
    for entries in [&[(1, 0), (1, 0)][..], &[(2, 0), (1, 0)], &[(CYCLES, 0)]] {
        let sparse = CycleColumnSpec::Sparse {
            cycles: CYCLES,
            entries,
        };
        assert!(image.projection(sparse, 0).is_err(), "{entries:?}");
    }
}

// keep: (c) the folded weight opening gives the record-order endpoint even
// when multiple record ranks point to the same cycle.
#[test]
fn weight_endpoint_uses_folded_cycle_weights() {
    let draws = [value(5), value(7), value(11)];
    let records = [(3, value(1)), (0, value(2)), (3, value(3)), (7, value(4))];
    let alpha = value(31);
    let mut weights = SparseCycleColumn::new(
        draws.len(),
        records
            .iter()
            .map(|&(cycle, weight)| (cycle, alpha * weight))
            .collect(),
    )
    .unwrap();
    let mut builder = Builder::new(1 << draws.len(), Vec::new(), 0);
    let offset = builder.len;
    let opening = CycleWeightOpening {
        column: 1,
        inverse: alpha.inverse().unwrap(),
    };
    assert!(builder.weight_endpoint(opening, 1).is_err());
    let endpoint = builder.weight_endpoint(opening, 2).unwrap();
    assert_eq!(endpoint, descriptor(WEIGHT_ENDPOINT, 3, offset as u64));
    let image = builder.finish(Vec::new(), vec![endpoint], 1);
    let mut inverse = [value(0)];
    image.fill(offset, &mut inverse).unwrap();

    let one = F128::from_raw(1);
    let expected: F128 = records
        .iter()
        .map(|&(cycle, weight)| {
            draws.iter().enumerate().fold(weight, |term, (bit, &r)| {
                term * if cycle & (1 << bit) == 0 { one + r } else { r }
            })
        })
        .sum();
    for draw in draws {
        weights.bind(draw).unwrap();
    }
    assert_eq!(inverse[0] * weights.value().unwrap(), expected);
}

// keep: (c) Zbc endpoints weight by record rank across bucket and packed flavour boundaries
#[test]
fn carryless_image_matches_record_order() {
    let rows = [BytecodeRow::default()];
    let r_bit = (1..7).map(value).collect::<Vec<_>>();
    for (rounds, live) in [(0, 0), (0, 1), (2, 3), (7, 99), (7, 128)] {
        let challenges = BinaryImageWeights {
            alpha: (7..12).map(value).collect(),
            r_link: (12..12 + rounds).map(value).collect(),
        };
        let calls: Vec<_> = (0..live).map(|i| (7 * i + 3, (i % 3) as u8)).collect();
        let capacity = HostedCyclesCapacity::carryless(10, rows.len(), 1 << rounds).unwrap();
        let program =
            HostedCyclesProgram::carryless(10, &rows, &r_bit, &challenges, &calls).unwrap();
        assert_eq!(program.geometry.relation, Relation::Carryless);
        assert_eq!((capacity.columns, program.wire_fields()), (6, 5));
        if live == 1 << rounds {
            assert_eq!(program.image.len(), capacity.input_fields);
        }
        let mut image = vec![value(0); program.image.len()];
        program.image.fill(0, &mut image).unwrap();
        let endpoints = image[1].to_raw() as usize;
        assert_eq!(image[endpoints + 3], descriptor(SOURCE_ENDPOINT, 6, 0));
        let indices = (image[endpoints + 4].to_raw() >> 64) as usize;
        assert_eq!(
            image[endpoints + 4],
            descriptor(UNIT_WEIGHTS, live as u32, indices as u64)
        );
        for (rank, &(cycle, flavour)) in calls.iter().enumerate() {
            let row = image[indices + rank / 4].to_raw() >> (32 * (rank % 4));
            assert_eq!(row as u32 as usize, cycle);
            let expected = eq_index(&challenges.r_link, rank).unwrap();
            for f in 0..3 {
                let base = (image[endpoints + f].to_raw() >> 96) as usize;
                let meta = image[base].to_raw();
                let bits = meta as u32;
                let tags = (meta >> 32) as u32 as usize;
                let eq = (meta >> 64) as usize;
                let tag = (image[tags + rank / 64].to_raw() >> (2 * (rank % 64))) as usize & 3;
                let weight = image[base + 1 + tag]
                    * image[eq + (rank & ((1 << bits) - 1))]
                    * image[eq + (1 << bits) + (rank >> bits)];
                assert_eq!(
                    weight,
                    if f == usize::from(flavour) {
                        expected
                    } else {
                        F128::from_raw(0)
                    }
                );
            }
        }
        for invalid in [&[(1024, 0)][..], &[(1, 3)], &[(3, 2), (3, 1)]] {
            assert!(
                HostedCyclesProgram::carryless(10, &rows, &r_bit, &challenges, invalid).is_err()
            );
        }
    }
}

// keep: (c) GF link images match record order, sparse high projections, and the direct GF polynomial
#[test]
fn gf_image_matches_record_order_and_direct_evaluation() {
    let rows = [BytecodeRow::default()];
    let r_bit = (1..7).map(value).collect::<Vec<_>>();
    let lift = WordLift::new(&r_bit).unwrap();
    for (rounds, live) in [(0, 1), (2, 3), (7, 99), (7, 128)] {
        let log_t = 10;
        let challenges = BinaryImageWeights {
            alpha: (7..15).map(value).collect(),
            r_link: (15..15 + rounds).map(value).collect(),
        };
        let calls: Vec<_> = (0..live).map(|i| (7 * i + 3, (i % 3) as u8)).collect();
        let pairs: Vec<_> = calls
            .iter()
            .enumerate()
            .map(|(i, &(cycle, _))| GfPairWords {
                cycle: cycle as u64,
                rs1_hi: if i == 1 { 0 } else { (i as u64 + 1) * 0x101 },
                rs2_hi: (i as u64 + 1) * 0x203,
                rd_hi_pre: (i as u64 + 1) * 0x405,
                rd_hi_post: 0,
            })
            .collect();
        let capacity = HostedCyclesCapacity::gf(log_t, rows.len(), 1 << rounds).unwrap();
        let program =
            HostedCyclesProgram::gf(log_t, &rows, &r_bit, &challenges, &calls, &pairs).unwrap();
        assert_eq!(program.geometry.relation, Relation::Carryless);
        assert_eq!((capacity.columns, program.wire_fields()), (9, 8));
        assert!(program.image.len() <= capacity.input_fields);

        let mut image = vec![value(0); program.image.len()];
        program.image.fill(0, &mut image).unwrap();
        let projs = image[0].to_raw() as usize;
        let endpoints = image[1].to_raw() as usize;
        assert_eq!(image[endpoints + 3], descriptor(SOURCE_ENDPOINT, 6, 0));
        assert_eq!(image[endpoints + 4], descriptor(SOURCE_ENDPOINT, 12, 0));
        assert_eq!(image[endpoints + 5], descriptor(SOURCE_ENDPOINT, 14, 0));
        assert_eq!(image[endpoints + 6], descriptor(SOURCE_ENDPOINT, 16, 0));
        let indices = (image[endpoints + 7].to_raw() >> 64) as usize;
        assert_eq!(
            image[endpoints + 7],
            descriptor(UNIT_WEIGHTS, live as u32, indices as u64)
        );

        let r3: Vec<F128> = (40..40 + log_t).map(value).collect();
        let eq_r3 = equality(&r3);
        let rs1: Vec<u64> = (0..1 << log_t).map(|c| c as u64 * 17 + 5).collect();
        let rs2: Vec<u64> = (0..1 << log_t).map(|c| c as u64 * 29 + 7).collect();
        let rd_pre: Vec<u64> = (0..1 << log_t).map(|c| c as u64 * 43 + 11).collect();
        let inc: Vec<u64> = (0..1 << log_t).map(|c| c as u64 * 61 + 13).collect();
        let imm: Vec<u64> = (0..1 << log_t).map(|c| c as u64 * 73 + 19).collect();
        let mut advice = vec![false; 1 << log_t];
        for &(cycle, _) in &calls {
            advice[cycle] = true;
        }
        let mut high_cols: [Vec<u64>; 3] = std::array::from_fn(|_| vec![0u64; 1 << log_t]);
        for pair in &pairs {
            let c = pair.cycle as usize;
            high_cols[0][c] = pair.rs1_hi;
            high_cols[1][c] = pair.rs2_hi;
            high_cols[2][c] = pair.rd_hi_pre;
        }
        let mle_word = |words: &[u64]| -> F128 {
            words
                .iter()
                .zip(&eq_r3)
                .map(|(&w, &e)| lift.evaluate(w) * e)
                .sum()
        };
        let eval_weight = |desc: F128| -> F128 {
            let base = (desc.to_raw() >> 96) as usize;
            let meta = image[base].to_raw();
            let bits = meta as u32;
            let tags = (meta >> 32) as u32 as usize;
            let eq = (meta >> 64) as usize;
            (0..live)
                .map(|rank| {
                    let row = image[indices + rank / 4].to_raw() >> (32 * (rank % 4));
                    let cycle = row as u32 as usize;
                    let tag = (image[tags + rank / 64].to_raw() >> (2 * (rank % 64))) as usize & 3;
                    let w = image[base + 1 + tag]
                        * image[eq + (rank & ((1 << bits) - 1))]
                        * image[eq + (1 << bits) + (rank >> bits)];
                    w * eq_r3[cycle]
                })
                .sum()
        };
        let source_openings = [
            mle_word(&rs1),
            mle_word(&rs2),
            mle_word(&rd_pre),
            mle_word(&inc),
            advice
                .iter()
                .zip(&eq_r3)
                .filter_map(|(&a, &e)| a.then_some(e))
                .sum(),
            mle_word(&imm),
            mle_word(&high_cols[0]),
            mle_word(&high_cols[1]),
            mle_word(&high_cols[2]),
        ];
        let image_final: F128 = (0..9)
            .map(|col| source_openings[col] * eval_weight(image[projs + 2 * col + 1]))
            .sum();

        let [a, b, c, lane, code, h0, h1, h2]: [F128; 8] =
            challenges.alpha.as_slice().try_into().unwrap();
        let [rs1, rs2, pre, inc, advice, imm, rs1_hi, rs2_hi, pre_hi] = source_openings;
        let expected: F128 = calls
            .iter()
            .enumerate()
            .map(|(rank, &(cycle, flavour))| {
                let low = match flavour {
                    0 => a * rs1 + b * rs2 + c * (pre + inc),
                    1 => a * rs1 + b * rs2 + c * inc,
                    _ => a * pre + b * rs1 + c * (rs2 + pre + inc),
                };
                let high = if flavour == 2 {
                    h0 * pre_hi + h1 * rs1_hi + h2 * rs2_hi
                } else {
                    h0 * rs1_hi + h1 * rs2_hi + h2 * pre_hi
                };
                let tag = lift.evaluate(u64::from(Mode::Gf(flavour).code()));
                let weight = eq_index(&challenges.r_link, rank).unwrap() * eq_r3[cycle];
                weight * (low + high + lane * advice + code * (imm + tag * advice))
            })
            .sum();
        assert_eq!(image_final, expected, "rounds {rounds} live {live}");
        for flavour in 0..3 {
            let expected: F128 = calls
                .iter()
                .enumerate()
                .filter(|(_, (_, tag))| usize::from(*tag) == flavour)
                .map(|(rank, &(cycle, _))| {
                    eq_index(&challenges.r_link, rank).unwrap() * eq_r3[cycle]
                })
                .sum();
            assert_eq!(eval_weight(image[endpoints + flavour]), expected);
        }

        // Reject mismatched pair count or cycle order.
        if !pairs.is_empty() {
            assert!(HostedCyclesProgram::gf(
                log_t,
                &rows,
                &r_bit,
                &challenges,
                &calls,
                &pairs[..pairs.len() - 1],
            )
            .is_err());
            let mut wrong = pairs.clone();
            wrong[0].cycle ^= 1;
            assert!(
                HostedCyclesProgram::gf(log_t, &rows, &r_bit, &challenges, &calls, &wrong).is_err()
            );
        }
    }
}

// keep: (b) private link bank sizing includes sparse folded parent key bytes even when live reaches capacity
#[test]
fn private_link_bank_bytes_includes_sparse_parent_keys() {
    // Edge case: log_t = 10, depth = 4, 64 GF calls occupying 63 parents at level 4
    // requires 63 * (16 * 7 + 4) + 32 * (16 * 7) = 7,308 + 3,584 = 10,892 bytes (not 10,752).
    let gf_64 = private_link_bank_bytes(10, FamilyKind::GfMultiply, 64, 4).unwrap();
    let required_63_parents = 63 * (16 * 7 + 4) + 32 * (16 * 7);
    assert_eq!(required_63_parents, 10_892);
    assert!(gf_64 >= required_63_parents, "got {gf_64}");
    assert_eq!(gf_64, 63 * (16 * 7 + 4) + 31 * (16 * 7 + 4));

    // When pigeonhole forces full density at both levels (live > 1024 - 16), key bytes drop to zero.
    let gf_full = private_link_bank_bytes(10, FamilyKind::GfMultiply, 1024, 4).unwrap();
    assert_eq!(gf_full, 64 * (16 * 7) + 32 * (16 * 7));

    // Carryless edge case at capacity and invalid inputs.
    let cl_64 = private_link_bank_bytes(10, FamilyKind::CarrylessMultiply, 64, 4).unwrap();
    assert_eq!(cl_64, 63 * (16 * 4 + 4) + 31 * (16 * 4 + 4));
    assert_eq!(
        private_link_bank_bytes(4, FamilyKind::GfMultiply, 16, 4).unwrap(),
        0
    );
    assert!(private_link_bank_bytes(10, FamilyKind::Keccak, 1, 4).is_err());
    assert!(private_link_bank_bytes(10, FamilyKind::GfMultiply, 1025, 4).is_err());
}
