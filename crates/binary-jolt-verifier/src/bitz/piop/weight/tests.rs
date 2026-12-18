//! Oracle tests of [`super`]: covers net to their intervals, plans equal the
//! folded coefficient tables, and `W(r)` equals the dense weight.

use binary_jolt_arith::integer::MOpcode;
use binary_jolt_integer::{with_modulus, ProofPrime, Residue};

use super::super::claims::{block_constant, eq_at_index, rectangle_coefficients};
use super::super::layout::{
    columns_for_width, BigintCounts, IntegerLayout, RecordCounts, Rectangle,
};
use super::super::query::{batched_claim, block_weights};
use super::generate::{cover, Block, Covers};
use super::plans::PLANS;
use super::{block_sums, coefficient_at};
use crate::bitz::plan::{plan_bigint_records, Part};

#[path = "tiles_tests.rs"]
mod tiles_tests;

const Q: u128 = (1 << 118) - 5;

/// [`cover`] with an empty memo.
fn fresh(height: usize, start: u64, low: u64, high: u64) -> Vec<Block> {
    cover(&mut Covers::new(), height, start, low, high)
}

/// Splitmix64 draws, two per residue.
struct Draws(u64);

impl Draws {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    fn residues<'q>(&mut self, fq: &ProofPrime<'q>, count: usize) -> Vec<Residue<'q>> {
        (0..count)
            .map(|_| fq.reduce_u128(u128::from(self.next()) << 64 | u128::from(self.next())))
            .collect()
    }
}

/// `table(point)`, folding coordinate 0 first.
fn multilinear_at<'q>(
    fq: &ProofPrime<'q>,
    mut table: Vec<Residue<'q>>,
    point: &[Residue<'q>],
) -> Residue<'q> {
    for &r in point {
        table = table
            .chunks(2)
            .map(|pair| fq.add(pair[0], fq.mul(r, fq.sub(pair[1], pair[0]))))
            .collect();
    }
    table[0]
}

/// Every interval of every node up to height 5, among them the empty
/// interval, single bits, the whole node and unaligned ends: the signed
/// blocks' net indicator is the interval's.
// keep: (c) Signed dyadic blocks reconstruct the interval
#[test]
fn cover_nets_to_the_interval() {
    for height in 0..=5 {
        let width = 1u64 << height;
        for low in 0..=width {
            for high in low..=width {
                let mut net = vec![0i64; width as usize];
                for (sign, h, start) in fresh(height, 0, low, high) {
                    assert_eq!(start % (1 << h), 0);
                    for t in start..start + (1 << h) {
                        net[t as usize] += sign;
                    }
                }
                let interval: Vec<i64> = (0..width)
                    .map(|t| i64::from(low <= t && t < high))
                    .collect();
                assert_eq!(net, interval, "[{low}, {high}) at height {height}");
            }
        }
    }
    // keep: (c) the shortest signed cover of [1,63) uses three aligned blocks
    assert_eq!(fresh(6, 0, 1, 63).len(), 3);
}

/// Every class part's plan against its `D_k` table, folded at random
/// points.
// keep: (c) Weight plans interpolate catalogue coefficients
#[test]
fn plans_match_the_rectangle_coefficients() {
    with_modulus(Q, |fq| {
        let mut draws = Draws(7);
        for (opcode, first_bit, plan) in &PLANS {
            let mut counts: RecordCounts = [0; MOpcode::ALL.len()];
            counts[*opcode as usize] = 1;
            let layout = IntegerLayout::new(&counts).unwrap();
            let rectangle = Rectangle {
                block: 0,
                first_bit: *first_bit,
                log_width: plan.log_width,
                log_size: plan.log_width,
                offset: 0,
            };
            for _ in 0..3 {
                let lambdas = draws.residues(&fq, 3 * layout.equation_slots());
                let point = draws.residues(&fq, plan.log_width);
                let table = rectangle_coefficients(&fq, &layout, &rectangle, &lambdas);
                let sums = block_sums(&fq, &point, plan.max_height());
                assert_eq!(
                    plan.evaluate(&fq, &lambdas, &sums, &point),
                    multilinear_at(&fq, table, &point),
                    "{opcode:?} from bit {first_bit}"
                );
            }
        }
    })
    .unwrap();
}

/// `W(r)` against the dense table `W(offset_k + t + 2^j i) =
/// eq(rho, offset_c + i) D_k(t)`, folded at random points,
/// on layouts with padding, split rectangles and a single record.
// keep: (c) Integer coefficient evaluation agrees with the dense weight
#[test]
fn coefficient_at_matches_the_dense_weight() {
    let instances: [&[(MOpcode, u64)]; 4] = [
        &[
            (MOpcode::MUL, 5),
            (MOpcode::MULHU, 9),
            (MOpcode::DIV, 3),
            (MOpcode::REMU, 7),
            (MOpcode::MULW, 1),
            (MOpcode::DIVW, 2),
        ],
        &[(MOpcode::REM, 1)],
        &[(MOpcode::DIV, 2), (MOpcode::MULW, 6), (MOpcode::REMW, 1)],
        &[
            (MOpcode::MULH, 2),
            (MOpcode::MULHSU, 1),
            (MOpcode::DIVUW, 4),
            (MOpcode::REMUW, 3),
        ],
    ];
    let mut split = false;
    with_modulus(Q, |fq| {
        let mut draws = Draws(11);
        for instance in instances {
            let mut counts: RecordCounts = [0; MOpcode::ALL.len()];
            for &(opcode, records) in instance {
                counts[opcode as usize] = records;
            }
            let layout = IntegerLayout::new(&counts).unwrap();
            split |= layout.rectangles().iter().any(|rectangle| {
                let width = layout.blocks()[rectangle.block].kind.logical_bits();
                columns_for_width(width, Part::Whole).unwrap().1 != rectangle.log_width
            });
            for _ in 0..2 {
                let rho = draws.residues(&fq, layout.log_slots());
                let lambdas = draws.residues(&fq, 3 * layout.equation_slots());
                let point = draws.residues(&fq, layout.log_bits());
                let mut dense = vec![fq.zero(); 1 << layout.log_bits()];
                for rectangle in layout.rectangles() {
                    let block = &layout.blocks()[rectangle.block];
                    let table = rectangle_coefficients(&fq, &layout, rectangle, &lambdas);
                    for i in 0..1u64 << block.log_capacity {
                        let slot = eq_at_index(&fq, &rho, block.offset + i);
                        for (t, &coefficient) in table.iter().enumerate() {
                            let position = rectangle.offset + t as u64 + (i << rectangle.log_width);
                            dense[position as usize] = fq.mul(slot, coefficient);
                        }
                    }
                }
                let weights = block_weights(&fq, &layout, &rho);

                assert_eq!(
                    coefficient_at(&fq, &layout, &weights, &rho, &lambdas, &point),
                    multilinear_at(&fq, dense, &point),
                    "{instance:?}"
                );
            }
        }
    })
    .unwrap();
    assert!(split, "no instance splits a class");
}

// keep: (c) Bigint coefficient evaluation agrees with the dense weight
#[test]
fn bigint_fixture_weight_matches_the_dense_weight() {
    let mut m = RecordCounts::default();
    m[MOpcode::DIVU as usize] = 1;
    let mut bigint = BigintCounts::default();
    bigint[8] = 3;
    bigint[9] = 2;
    let plan = plan_bigint_records(&m, &bigint, 7).unwrap().unwrap();
    assert!(plan
        .layout
        .rectangles
        .iter()
        .any(|rect| rect.part != Part::Whole));
    let mixed = IntegerLayout::from_bigint_plan(&m, &bigint, &plan.layout).unwrap();
    let mut mul = RecordCounts::default();
    mul[MOpcode::MUL as usize] = 1;
    let mut mulmod = BigintCounts::default();
    mulmod[0] = 3;
    let slots = plan_bigint_records(&mul, &mulmod, 7).unwrap().unwrap();
    for layout in [
        IntegerLayout::new_bigint(3).unwrap(),
        mixed,
        IntegerLayout::from_bigint_plan(&mul, &mulmod, &slots.layout).unwrap(),
        IntegerLayout::new_bigint(511).unwrap(),
    ] {
        with_modulus(Q, |fq| {
            let mut draws = Draws(13);
            let rho = draws.residues(&fq, layout.log_slots());
            let lambdas = draws.residues(&fq, 3 * layout.equation_slots());
            let r = draws.residues(&fq, layout.log_bits());
            let mut dense = vec![fq.zero(); 1 << layout.log_bits()];
            for rectangle in layout.rectangles() {
                let block = &layout.blocks()[rectangle.block];
                let table = rectangle_coefficients(&fq, &layout, rectangle, &lambdas);
                for (slot, row) in dense[rectangle.offset as usize..]
                    .chunks_exact_mut(table.len())
                    .take(1 << block.log_capacity)
                    .enumerate()
                {
                    let weight = eq_at_index(&fq, &rho, block.offset + slot as u64);
                    for (column, &coefficient) in row.iter_mut().zip(&table) {
                        *column = fq.mul(weight, coefficient);
                    }
                }
            }
            let weights = block_weights(&fq, &layout, &rho);
            let constants = layout.blocks().iter().fold(fq.zero(), |sum, block| {
                let constant = block_constant(&fq, &layout, block, &lambdas);
                (0..1 << block.log_capacity).fold(sum, |sum, i| {
                    fq.sub(
                        sum,
                        fq.mul(eq_at_index(&fq, &rho, block.offset + i), constant),
                    )
                })
            });
            assert_eq!(
                batched_claim(
                    &fq,
                    &layout,
                    &weights,
                    &lambdas,
                    &vec![fq.zero(); lambdas.len()]
                ),
                constants
            );
            assert_eq!(
                coefficient_at(&fq, &layout, &weights, &rho, &lambdas, &r),
                multilinear_at(&fq, dense, &r)
            );
        })
        .unwrap();
    }
}
