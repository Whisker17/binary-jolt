#![expect(clippy::unwrap_used, reason = "fixed fixtures have valid moduli")]

use super::{add_columns, pair_sums, BitQuery, PrimeRecipe, SplitEq};
use crate::bitz::piop::ops::{byte_tables, can_accumulate_u128, RowTables};
use crate::bitz::piop::{QuadraticRounds, Witness};
use crate::bitz::witness::PackedLogical;
use binary_jolt_arith::integer::MOpcode;
use binary_jolt_integer::{Modulus, ProductSum};
use binary_jolt_kernels::round::recipe;
use binary_jolt_verifier::bitz::piop::IntegerLayout;

#[test]
fn leased_byte_lifts_match_weighted_bit_sums_at_modulus_edges() {
    for q in [(1 << 118) - 5, u128::MAX - 158] {
        Modulus::new(q)
            .unwrap()
            .with_lease(|fq| {
                let weights: Vec<_> = (0..13).map(|bit| fq.reduce_u128(q - 1 - bit)).collect();
                let tables = byte_tables(&fq, &weights);
                for (position, table) in tables.iter().enumerate() {
                    for (pattern, &actual) in table.iter().enumerate() {
                        let expected = weights
                            .iter()
                            .skip(position * 8)
                            .take(8)
                            .enumerate()
                            .filter(|&(bit, _)| pattern >> bit & 1 == 1)
                            .fold(fq.zero(), |sum, (_, &weight)| fq.add(sum, weight));
                        assert_eq!(actual, expected);
                    }
                }
            })
            .unwrap();
    }
}

#[test]
fn query_recipe_matches_product_defining_sum_at_modulus_edges() {
    for q in [
        (18_014_398_509_481_932 << 64) | 1,
        (1 << 118) - 5,
        u128::MAX - 158,
    ] {
        Modulus::new(q)
            .unwrap()
            .with_lease(|fq| {
                let pairs = [
                    ([q - 1, 7], [11, q - 2]),
                    ([23, 0], [0, 31]),
                    ([0, 37], [41, 0]),
                    ([43, 47], [53, 53]),
                ]
                .map(|(w, x)| (w.map(|v| fq.reduce_u128(v)), x.map(|v| fq.reduce_u128(v))));
                let sums = pairs
                    .iter()
                    .fold([ProductSum::default(); 2], |sums, &(w, x)| {
                        pair_sums(&fq, sums, w, x)
                    })
                    .map(|sum| sum.reduce(&fq));
                let evaluate = |r| {
                    pairs.iter().fold(fq.zero(), |sum, (w, x)| {
                        let bind =
                            |v: &[_; 2]| fq.add(fq.mul(fq.sub(fq.one(), r), v[0]), fq.mul(r, v[1]));
                        fq.add(sum, fq.mul(bind(w), bind(x)))
                    })
                };
                let claim = fq.add(evaluate(fq.zero()), evaluate(fq.one()));
                let [c0, c1, c2] = recipe::fq_query(&PrimeRecipe(&fq), claim, sums);
                for r in [fq.zero(), fq.one(), fq.from_u64(17), fq.reduce_u128(q - 1)] {
                    assert_eq!(
                        fq.add(c0, fq.mul(r, fq.add(c1, fq.mul(r, c2)))),
                        evaluate(r)
                    );
                }
                let bad_claim = fq.add(claim, fq.one());
                let [b0, b1, b2] = recipe::fq_query(&PrimeRecipe(&fq), bad_claim, sums);
                assert_eq!(fq.add(fq.add(b0, b0), fq.add(b1, b2)), bad_claim);
                assert_ne!(b1, c1);
            })
            .unwrap();
    }
}

// keep: (c) u128 overflow gate, bounded row projection, and fused BitQuery bind match unfused references
#[test]
fn bounded_u128_gate_and_fused_bind_match_unfused_reference() {
    assert!(can_accumulate_u128(256, (1 << 118) - 5));
    assert!(!can_accumulate_u128(256, (1 << 127) - 1));
    assert!(!can_accumulate_u128(256, u128::MAX - 158));
    assert!(can_accumulate_u128(1, u128::MAX - 158));
    assert!(!can_accumulate_u128(2, u128::MAX - 158));

    let mut witness = Witness::default();
    for (opcode, count) in [(MOpcode::MUL, 5), (MOpcode::DIVU, 1), (MOpcode::REMW, 9)] {
        witness.records[opcode as usize] = (0..count)
            .map(|i| opcode.encode(0x1234_5678_9abc_def0 ^ (i << 37), 0x0fed_cba9 + i))
            .collect();
    }
    let layout = IntegerLayout::new(&witness.counts()).unwrap();
    let logical = PackedLogical::new(&layout, &witness).unwrap();
    for q in [
        (18_014_398_509_481_932 << 64) | 1,
        (1 << 118) - 5,
        u128::MAX - 158,
    ] {
        Modulus::new(q)
            .unwrap()
            .with_lease(|fq| {
                fq.lease_pool(2).unwrap().install(|| {
                    let draw = |n: usize, salt: u64| {
                        (salt..salt + n as u64)
                            .map(|i| {
                                fq.reduce_u128(u128::from(i).wrapping_mul(0x9e37_79b9_7f4a_7c15))
                            })
                            .collect::<Vec<_>>()
                    };
                    for rect in layout.rectangles() {
                        let eq = draw(1 << rect.log_width, 11);
                        let rows = logical.rectangle(rect);
                        let fast = RowTables::new(&fq, &eq).project_rows(&fq, &rows);
                        let wide = RowTables::Wide(byte_tables(&fq, &eq)).project_rows(&fq, &rows);
                        assert_eq!(fast, wide);
                    }
                    let mut rho = draw(layout.log_slots(), 1);
                    if rho.len() > 2 {
                        rho[0] = fq.zero();
                        rho[2] = fq.one();
                    }
                    let lambdas = draw(3 * layout.equation_slots(), 50);
                    let challenges = draw(layout.log_bits(), 100);
                    let mut unfused = BitQuery::new(fq, &layout, &logical, &rho, &lambdas).unwrap();
                    let mut fused = BitQuery::new(fq, &layout, &logical, &rho, &lambdas).unwrap();
                    let claim = fq.from_u64(42);
                    let mut prev = None;
                    for (round, &r) in challenges.iter().enumerate() {
                        let expected = unfused.coefficients(round, claim).unwrap();
                        unfused.bind(r).unwrap();
                        let actual = match prev {
                            Some(bind) => fused.bind_and_coefficients(bind, round, claim).unwrap(),
                            None => fused.coefficients(round, claim).unwrap(),
                        };
                        assert_eq!(actual, expected, "q={q:#x} round={round}");
                        prev = Some(r);
                    }
                    if let Some(last) = prev {
                        fused.bind(last).unwrap();
                    }
                    assert_eq!(fused.value(), unfused.value());
                });
            })
            .unwrap();
    }
}

// keep: (c) nibble-tiled add_columns matches exact bit-by-bit weighted sum across widths and moduli
#[test]
fn nibble_tiled_add_columns_matches_bit_reference() {
    let mut witness = Witness::default();
    for (opcode, count) in [(MOpcode::MUL, 19), (MOpcode::DIV, 13), (MOpcode::REMU, 7)] {
        witness.records[opcode as usize] = (0..count)
            .map(|i| {
                opcode.encode(
                    0xf00d_cafe_1234_5678u64.wrapping_mul(i + 1) ^ (i << 29),
                    0x0102_0304_0506_0709u64.wrapping_add(i * 17),
                )
            })
            .collect();
    }
    let layout = IntegerLayout::new(&witness.counts()).unwrap();
    let logical = PackedLogical::new(&layout, &witness).unwrap();
    for q in [
        (18_014_398_509_481_932 << 64) | 1,
        (1 << 118) - 5,
        u128::MAX - 158,
    ] {
        Modulus::new(q)
            .unwrap()
            .with_lease(|fq| {
                fq.lease_pool(2).unwrap().install(|| {
                    for rect in layout.rectangles() {
                        let rows = logical.rectangle(rect);
                        let width = 1usize << rect.log_width;
                        let records: Vec<_> = (0..rows.live)
                            .map(|i| {
                                fq.reduce_u128((q - 1).wrapping_sub((i as u128).wrapping_mul(97)))
                            })
                            .collect();
                        let tail_mass = fq.reduce_u128(q - 13);
                        let mut actual = vec![fq.zero(); width];
                        let weights = SplitEq::from_flat(&fq, records.clone());
                        add_columns(&fq, &rows, &weights, &mut actual, tail_mass).unwrap();

                        let mut expected = vec![fq.zero(); width];
                        if rows.live < rows.capacity {
                            for (bit, slot) in expected.iter_mut().enumerate() {
                                if (rows.dummy_byte(bit / 8) >> (bit % 8)) & 1 == 1 {
                                    *slot = fq.add(*slot, tail_mass);
                                }
                            }
                        }
                        for (row, &rec) in records.iter().enumerate() {
                            for (bit, slot) in expected.iter_mut().enumerate() {
                                if (rows.byte(row, bit / 8) >> (bit % 8)) & 1 == 1 {
                                    *slot = fq.add(*slot, rec);
                                }
                            }
                        }
                        assert_eq!(actual, expected, "q={q:#x} width={width}");
                    }
                });
            })
            .unwrap();
    }
}

// keep: (c) A partial final tile must scale every live column by its high equality weight.
#[test]
fn split_column_weights_match_flat_prefix() {
    use crate::bitz::piop::ops::eq_table_prefix;

    let op = MOpcode::MUL;
    let mut input = Witness::default();
    input.records[op as usize] = (0..33_013).map(|i| op.encode(i, 17)).collect();
    let mut counts = input.counts();
    counts[op as usize] = 1 << 16;
    let mut layout = IntegerLayout::new(&counts).unwrap();
    layout
        .bind_bigint_counts(&input.counts(), &Default::default())
        .unwrap();
    let logical = PackedLogical::new(&layout, &input).unwrap();
    let rect = &layout.rectangles()[0];
    let rows = logical.rectangle(rect);
    Modulus::new((1 << 118) - 5)
        .unwrap()
        .with_lease(|fq| {
            fq.lease_pool(2).unwrap().install(|| {
                let rho: Vec<_> = (2..18).map(|v| fq.from_u64(v)).collect();
                let scale = fq.from_u64(19);
                let split = SplitEq::for_columns(&fq, scale, &rho, rows.live);
                let flat = SplitEq::from_flat(&fq, eq_table_prefix(&fq, scale, &rho, rows.live));
                let columns = |weights| {
                    let mut sums = vec![fq.zero(); 1 << rect.log_width];
                    add_columns(&fq, &rows, weights, &mut sums, fq.zero()).unwrap();
                    sums
                };
                assert!(split.e_out().len() > 1);
                assert_eq!(columns(&split), columns(&flat));
            });
        })
        .unwrap();
}
