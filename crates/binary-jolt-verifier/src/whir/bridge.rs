//! The bit transposition and tensor recurrence of the commitment bridge.
//! See `docs/book/src/02-commitment.md`.

use super::error::{WhirError, WhirPart};
use super::field::{OpeningElement, OpeningField};
use crate::commitment::{BitsGeometry, FaceClaim};
use binary_jolt_arith::{LOG_SHEET_COLUMNS, SHEET_COLUMNS};
use jolt_field::{Zero, F128};

/// Derives the 128 partial claims from the request after validating its geometry
/// and all three lengths. The retained-state caller checks geometry equality.
pub fn slice_claims(
    opening: &FaceClaim<'_>,
    geometry: BitsGeometry,
) -> Result<[F128; 128], WhirError> {
    let log_rows = geometry.log_rows;
    geometry.validate()?;
    for (part, expected, actual) in [
        (
            WhirPart::ColumnPoint,
            LOG_SHEET_COLUMNS,
            opening.column_point.len(),
        ),
        (WhirPart::RowPoint, log_rows, opening.row_point.len()),
        (WhirPart::Columns, SHEET_COLUMNS, opening.columns.len()),
    ] {
        if actual != expected {
            return Err(WhirError::Shape {
                part,
                expected,
                actual,
            });
        }
    }
    let first = opening
        .column_point
        .last()
        .copied()
        .ok_or(WhirError::Shape {
            part: WhirPart::ColumnPoint,
            expected: LOG_SHEET_COLUMNS,
            actual: opening.column_point.len(),
        })?;
    let mut slices = [F128::zero(); 128];
    for ((slice, low), high) in slices
        .iter_mut()
        .zip(opening.columns.iter().take(128))
        .zip(opening.columns.iter().skip(128))
    {
        *slice = low.add_product(first, *low + *high);
    }
    Ok(slices)
}

/// Transposes the raw bits of the slice claims into the packed-symbol basis and
/// batches the columns by Horner's rule, with exactly 127 products in `OpeningElement`.
/// The transposition runs on the four 64 by 64 blocks of the bit matrix.
pub fn tau(slices: &[F128; 128], alpha: OpeningElement) -> OpeningElement {
    // `blocks[c][r][i]` holds bits `[64c, 64c + 64)` of `s_(64r + i)`; after the block
    // transposes, `blocks[c][r][j]` holds bits `[64r, 64r + 64)` of `t_(64c + j)`.
    let mut blocks = [[[0u64; 64]; 2]; 2];
    let [low_columns, high_columns] = &mut blocks;
    for ((low, high), rows) in low_columns
        .iter_mut()
        .zip(high_columns.iter_mut())
        .zip(slices.as_chunks::<64>().0)
    {
        for ((low, high), slice) in low.iter_mut().zip(high.iter_mut()).zip(rows) {
            let raw = slice.to_raw();
            *low = raw as u64;
            *high = (raw >> 64) as u64;
        }
    }
    for block in blocks.as_flattened_mut() {
        transpose64(block);
    }
    let mut descending = blocks
        .iter()
        .flat_map(|[low, high]| low.iter().zip(high))
        .map(|(low, high)| OpeningElement::from_raw(u128::from(*low) | (u128::from(*high) << 64)))
        .rev();
    let leading = descending.next().unwrap_or_default();
    descending.fold(leading, |value, coefficient| {
        value.horner_step(alpha, coefficient)
    })
}

/// Transposes a 64 by 64 bit matrix in place: bit `j` of row `i` moves to bit `i` of row `j`.
fn transpose64(rows: &mut [u64; 64]) {
    swap_blocks::<32>(rows, 0x0000_0000_ffff_ffff);
    swap_blocks::<16>(rows, 0x0000_ffff_0000_ffff);
    swap_blocks::<8>(rows, 0x00ff_00ff_00ff_00ff);
    swap_blocks::<4>(rows, 0x0f0f_0f0f_0f0f_0f0f);
    swap_blocks::<2>(rows, 0x3333_3333_3333_3333);
    swap_blocks::<1>(rows, 0x5555_5555_5555_5555);
}

/// Swaps, within every `2J` by `2J` aligned block, the bits of rows `[0, J)` in the
/// columns `[J, 2J)` with the bits of rows `[J, 2J)` in the columns `[0, J)`.
/// `low_columns` selects the columns `[0, J)` of each block.
fn swap_blocks<const J: usize>(rows: &mut [u64; 64], low_columns: u64) {
    for pair in rows.as_chunks_mut::<J>().0.as_chunks_mut::<2>().0 {
        let [top, bottom] = pair;
        for (top, bottom) in top.iter_mut().zip(bottom) {
            let difference = ((*top >> J) ^ *bottom) & low_columns;
            *top ^= difference << J;
            *bottom ^= difference;
        }
    }
}

/// A value in `F ⊗_{F_2} F`, initially one, whose updates multiply by
/// `(1 + q_l) ⊗ 1 + 1 ⊗ r_l`. It is held in the CRT basis
/// `F ⊗ F ≅ F^n`, `a ⊗ b ↦ (a·b^(2^i))_{i<n}`, where the update is componentwise.
pub struct BridgeWeight<F: OpeningField = OpeningElement> {
    /// `Π_l (1 + q_l + r_l^(2^i))` over the non-Boolean `r_l`, for `i < F::BINARY_BITS`.
    components: [F; 128],
    /// `Π_l (1 + q_l + r_l)` over the Boolean `r_l`, a factor of every component.
    shared: F,
}

impl<F: OpeningField> Default for BridgeWeight<F> {
    fn default() -> Self {
        Self {
            components: [F::one(); 128],
            shared: F::one(),
        }
    }
}

impl<F: OpeningField> BridgeWeight<F> {
    /// `F::BINARY_BITS`, the number of components in use, checked when either method
    /// is instantiated.
    const WIDTH: usize = {
        assert!(
            F::BINARY_BITS.is_power_of_two() && F::BINARY_BITS <= 128,
            "the bridge needs a power-of-two width of at most 128 bits"
        );
        F::BINARY_BITS
    };

    /// Starts the tensor product before any coordinate is absorbed.
    pub fn new() -> Self {
        Self::default()
    }

    /// Absorbs one pair of coordinates. Each costs `F::BINARY_BITS` products and squarings,
    /// or one product when `r_l ∈ {0, 1}`, whose conjugates all equal `r_l`.
    pub fn absorb(&mut self, r_l: F, q_l: F) {
        let scale = F::one() + q_l;
        if r_l == F::zero() || r_l == F::one() {
            self.shared *= scale + r_l;
            return;
        }
        let mut conjugate = r_l;
        let (components, _) = self.components.split_at_mut(Self::WIDTH);
        for component in components {
            *component *= scale + conjugate;
            conjugate = conjugate.square();
        }
    }

    /// Applies the `F`-linear map `x^h ↦ alpha^h` after the tensor product: the value at
    /// `alpha` of the polynomial of degree below `n` whose value at the root `θ_i = x^(2^i)`
    /// of the modulus `m` is component `i`, `P_i`. Lagrange interpolation gives
    /// `Σ_i P_i·Π_{k≠i} e_k` with `e_k = (alpha + θ_k)·m'(θ_k)`: the weights `1/m'(θ_i)`
    /// become the factors `m'(θ_k)`, `k ≠ i`, since `Π_k m'(θ_k)`, the norm of `m'(x) ≠ 0`,
    /// is one. At a root every term but one vanishes, so the sum needs no special case.
    pub fn finish(self, alpha: F) -> F {
        // `n = 2^k` (`WIDTH`), so `k` squarings of `x` give `x^n`, the low part of `m`; `m'` keeps
        // its odd-degree terms, each lowered by one. An odd `n` would add `x^(n-1)` to `m'`.
        let mut low = F::from_raw_bits(2);
        for _ in 0..Self::WIDTH.trailing_zeros() {
            low = low.square();
        }
        let mut derivative =
            F::from_raw_bits((low.raw_bits() >> 1) & 0x5555_5555_5555_5555_5555_5555_5555_5555);
        let mut root = F::from_raw_bits(2);
        let mut prefix = F::one();
        let mut sum = F::zero();
        let (components, _) = self.components.split_at(Self::WIDTH);
        for component in components {
            let factor = (alpha + root) * derivative;
            sum = sum.horner_step(factor, *component * prefix);
            prefix *= factor;
            root = root.square();
            derivative = derivative.square();
        }
        self.shared * sum
    }
}

#[cfg(test)]
#[expect(
    clippy::indexing_slicing,
    clippy::unwrap_used,
    reason = "tests use fixed dimensions and assert validated request results"
)]
mod tests {
    use super::{slice_claims, tau, BridgeWeight};
    use crate::commitment::{BitsClaim, BitsGeometry, BitsOpening, FaceClaim};
    use crate::whir::error::{WhirError, WhirPart};
    use crate::whir::field::OpeningField;
    use jolt_field::{One, Zero, F128, F8};

    fn packed(low: u64, high: u64) -> F128 {
        F128::from_raw(u128::from(low) | (u128::from(high) << 64))
    }

    fn random_raw(seed: &mut u128) -> u128 {
        *seed ^= *seed << 13;
        *seed ^= *seed >> 7;
        *seed ^= *seed << 17;
        *seed
    }

    fn random_e(seed: &mut u128) -> F128 {
        F128::from_raw(random_raw(seed))
    }

    fn phi_by_bits<F: OpeningField>(value: F, alpha: F) -> F {
        let mut power = F::one();
        let mut result = F::zero();
        for h in 0..F::BINARY_BITS {
            if (value.raw_bits() >> h) & 1 != 0 {
                result += power;
            }
            power *= alpha;
        }
        result
    }

    fn eq<F: OpeningField>(point: &[F], index: usize) -> F {
        point.iter().enumerate().fold(F::one(), |v, (l, r)| {
            v * if (index >> l) & 1 == 0 {
                F::one() + *r
            } else {
                *r
            }
        })
    }

    fn cube_sum<F: OpeningField>(r: &[F], q: &[F], alpha: F) -> F {
        (0..1 << r.len())
            .map(|z| eq(q, z) * phi_by_bits(eq(r, z), alpha))
            .sum()
    }

    fn bridge<F: OpeningField>(r: &[F], q: &[F]) -> BridgeWeight<F> {
        let mut bridge = BridgeWeight::new();
        for (r_l, q_l) in r.iter().zip(q) {
            bridge.absorb(*r_l, *q_l);
        }
        bridge
    }

    /// `x^(2^j)`, the `j`-th root of the modulus.
    fn conjugate<F: OpeningField>(j: usize) -> F {
        (0..j).fold(F::from_raw_bits(2), |root, _| root * root)
    }

    /// Random, Boolean, repeated, and mixed Boolean and random coordinates.
    fn points<F: OpeningField>(mu: usize, kind: usize, seed: &mut u128) -> (Vec<F>, Vec<F>) {
        let random = |seed: &mut u128| F::from_raw_bits(random_raw(seed));
        let repeated = random(seed);
        let r = (0..mu)
            .map(|l| match kind {
                0 => random(seed),
                1 => F::from_raw_bits((l % 2) as u128),
                2 => repeated,
                _ if l % 3 == 0 => F::from_raw_bits((l % 2) as u128),
                _ => random(seed),
            })
            .collect();
        let q = (0..mu)
            .map(|l| {
                if kind == 1 {
                    F::from_raw_bits((l % 2) as u128)
                } else {
                    random(seed)
                }
            })
            .collect();
        (r, q)
    }

    // keep: (c) Bridge tau agrees with bit-matrix transposition
    #[test]
    fn bridge_tau_matches_transposition_definition() {
        let mut seed = 0x3c6e_f372_fe94_f82b_a54f_f53a_5f1d_36f1;
        for _ in 0..8 {
            let slices: [F128; 128] = std::array::from_fn(|_| random_e(&mut seed));
            let alpha = random_e(&mut seed);
            let mut power = F128::one();
            let mut expected = F128::zero();
            for h in 0..128 {
                let mut t_h = F128::zero();
                for (b, slice) in slices.iter().enumerate() {
                    if (slice.to_raw() >> h) & 1 != 0 {
                        t_h += F128::from_raw(1 << b);
                    }
                }
                expected += t_h * power;
                power *= alpha;
            }
            assert_eq!(tau(&slices, alpha), expected);
        }
    }

    // keep: (c) Bridge tau agrees with independently evaluated bit slices
    #[test]
    fn bridge_tau_matches_bitwise_table_claims() {
        let mut seed = 0xe7e9_d80a_af50_6ea1_2934_4839_2132_8705;
        for mu in 1..=10 {
            let r: Vec<_> = (0..mu)
                .map(|_| F128::from_raw(random_raw(&mut seed)))
                .collect();
            let alpha = random_e(&mut seed);
            let mut slices = [F128::zero(); 128];
            let mut expected = F128::zero();
            for z in 0..1 << mu {
                let words = [random_raw(&mut seed) as u64, random_raw(&mut seed) as u64];
                let equality = eq(&r, z);
                for (b, slice) in slices.iter_mut().enumerate() {
                    if (words[b / 64] >> (b % 64)) & 1 != 0 {
                        *slice += equality;
                    }
                }
                expected += packed(words[0], words[1]) * phi_by_bits(equality, alpha);
            }
            assert_eq!(tau(&slices, alpha), expected);
        }
    }

    // keep: (c) Bridge recurrence agrees with direct cube sums over GF(256)
    #[test]
    fn bridge_recurrence_matches_direct_cube_sum_at_every_gf256_point() {
        let mut seed = 0x0b1d_5c4e_93a7_2f68_d0e1_7c35_4a96_b2f8;
        for mu in 0..=4 {
            for kind in 0..4 {
                let (r, q) = points::<F8>(mu, kind, &mut seed);
                for alpha in (0..=u8::MAX).map(F8::from_raw) {
                    assert_eq!(
                        bridge(&r, &q).finish(alpha),
                        cube_sum(&r, &q, alpha),
                        "mu={mu}, kind={kind}, alpha={alpha}"
                    );
                }
            }
        }
    }

    // keep: (c) F128 bridge agrees with the cube sum at empty and special evaluation points
    #[test]
    fn bridge_recurrence_matches_direct_cube_sum() {
        let mut seed = 0x7dd6_e9c6_3b5d_7b92_5358_4708_1490_0ad7;
        for (mu, kind) in [(0, 0), (2, 0), (2, 1)] {
            let (r, q) = points::<F128>(mu, kind, &mut seed);
            for alpha in [F128::zero(), F128::one(), conjugate(127)] {
                assert_eq!(
                    bridge(&r, &q).finish(alpha),
                    cube_sum(&r, &q, alpha),
                    "mu={mu}, kind={kind}, alpha={alpha}"
                );
            }
        }
    }

    // keep: (c) A zero Boolean factor annihilates the bridge polynomial
    #[test]
    fn bridge_boolean_zero_factor_vanishes_at_every_gf256_point() {
        let mut seed = 0x9e37_79b9_7f4a_7c15_f39c_c060_5ced_c834;
        for (zero_r, zero_q) in [(F8::zero(), F8::one()), (F8::one(), F8::zero())] {
            for position in 0..4 {
                let (mut r, mut q) = points::<F8>(4, 0, &mut seed);
                r[position] = zero_r;
                q[position] = zero_q;
                for alpha in (0..=u8::MAX).map(F8::from_raw) {
                    assert_eq!(cube_sum(&r, &q, alpha), F8::zero());
                    assert_eq!(bridge(&r, &q).finish(alpha), F8::zero(), "alpha={alpha}");
                }
            }
        }
    }

    // keep: (c) Bridge recurrence agrees with reduced tensor monomials
    #[test]
    fn bridge_recurrence_matches_direct_tensor_multiplication() {
        let mut seed = 0x5191_559e_6407_671b_09ae_0b36_2854_56c3;
        let mut coefficients = [F128::zero(); 128];
        coefficients[0] = F128::one();
        let mut r = Vec::new();
        let mut q = Vec::new();
        for step in 0..10 {
            r.push(F128::from_raw(random_raw(&mut seed)));
            q.push(random_e(&mut seed));
            let mut product = [F128::zero(); 128];
            for (i, coefficient) in coefficients.iter().enumerate() {
                product[i] += *coefficient * (F128::one() + q[step]);
                // Independently reduce each monomial x^(i+j).
                for j in 0..128 {
                    if (r[step].to_raw() >> j) & 1 == 0 {
                        continue;
                    }
                    let mut monomial = 1u128;
                    for _ in 0..i + j {
                        let carry = monomial >> 127;
                        monomial <<= 1;
                        if carry != 0 {
                            monomial ^= 0x87;
                        }
                    }
                    for (h, destination) in product.iter_mut().enumerate() {
                        if (monomial >> h) & 1 != 0 {
                            *destination += *coefficient;
                        }
                    }
                }
            }
            coefficients = product;
            for alpha in [random_e(&mut seed), conjugate(step * 11)] {
                let mut power = F128::one();
                let mut expected = F128::zero();
                for coefficient in coefficients {
                    expected += coefficient * power;
                    power *= alpha;
                }
                assert_eq!(bridge(&r, &q).finish(alpha), expected, "step={step}");
            }
        }
    }

    // keep: (c) A changed slice induces a nonzero discrepancy polynomial
    #[test]
    fn bridge_changed_slice_has_explicit_nonzero_discrepancy_polynomial() {
        let mut slices = [F128::zero(); 128];
        slices[67] = F128::from_raw(1u128 << 127);
        // The discrepancy polynomial is exactly nu_67 * alpha^127, so its
        // degree is 127 and zero is its only root in the opening field.
        assert_eq!(tau(&slices, F128::zero()), F128::zero());
        assert_eq!(tau(&slices, F128::one()), packed(0, 8));
        let mut seed = 0xc0f4_0910_886c_718c_5173_b1d5_5bb7_9c09;
        for _ in 0..128 {
            let alpha = random_e(&mut seed);
            assert_ne!(alpha, F128::zero());
            let mut power = F128::one();
            for _ in 0..127 {
                power *= alpha;
            }
            let discrepancy = packed(0, 8) * power;
            assert_ne!(discrepancy, F128::zero());
            assert_eq!(tau(&slices, alpha), discrepancy);
        }
    }

    // keep: (c) Slice claims reconstruct the packed opening value
    #[test]
    fn bridge_slice_claims_reconstruct_opening_value() {
        let mut seed = 0x5778_fba3_75af_f792_f748_54cd_ea43_aa15;
        for t in 1..=10 {
            let point: Vec<_> = (0..8)
                .map(|_| F128::from_raw(random_raw(&mut seed)))
                .collect();
            let cycles = vec![F128::one(); t];
            let columns: Vec<_> = (0..256)
                .map(|_| F128::from_raw(random_raw(&mut seed)))
                .collect();
            let opening = BitsOpening {
                geometry: BitsGeometry { log_rows: t },
                column_point: &point,
                row_point: &cycles,
                columns: &columns,
            };
            let slices = slice_claims(
                &FaceClaim {
                    row_point: opening.row_point,
                    column_point: opening.column_point,
                    columns: opening.columns,
                },
                opening.geometry,
            )
            .unwrap();
            let value: F128 = slices
                .iter()
                .enumerate()
                .map(|(b, s)| eq(&point[..7], b) * *s)
                .sum();
            assert_eq!(value, opening.value());
            for b in 0..128 {
                assert_eq!(
                    slices[b],
                    (F128::one() + point[7]) * columns[b] + point[7] * columns[b + 128]
                );
            }
        }
    }

    // keep: (e) Packed bit claims reject incompatible point dimensions
    #[test]
    fn bridge_bits_claim_rejects_incorrect_point_length() {
        let partials = [F128::zero(); 128];
        let claim = BitsClaim {
            column_point_high: F128::one(),
            row_point: &[F128::zero()],
            partials: &partials,
        };
        assert_eq!(
            claim.validate_geometry(BitsGeometry { log_rows: 2 }),
            Err(WhirError::Shape {
                part: WhirPart::RowPoint,
                expected: 2,
                actual: 1,
            })
        );
        for log_rows in [0, 33, usize::MAX] {
            assert_eq!(
                claim.validate_geometry(BitsGeometry { log_rows }),
                Err(WhirError::UnsupportedGeometry { log_rows })
            );
        }
        let opening = BitsOpening {
            geometry: BitsGeometry { log_rows: 2 },
            column_point: &[F128::zero(); 8],
            row_point: claim.row_point,
            columns: &[F128::zero(); 256],
        };
        let mut output = [F128::one(); 128];
        assert!(matches!(
            opening.claim(&mut output),
            Err(WhirError::Shape {
                part: WhirPart::RowPoint,
                expected: 2,
                actual: 1,
            })
        ));
        assert_eq!(output, [F128::one(); 128]);
    }

    // keep: (e) Slice claims reject malformed requests
    #[test]
    fn bridge_slice_claims_reject_malformed_requests() {
        let point = [F128::zero(); 8];
        let cycles = [F128::zero(); 1];
        let columns = [F128::zero(); 256];
        for t in [0, 33, usize::MAX] {
            let request = BitsOpening {
                geometry: BitsGeometry { log_rows: t },
                column_point: &point,
                row_point: &cycles,
                columns: &columns,
            };
            assert_eq!(
                slice_claims(
                    &FaceClaim {
                        row_point: request.row_point,
                        column_point: request.column_point,
                        columns: request.columns
                    },
                    request.geometry
                ),
                Err(WhirError::UnsupportedGeometry { log_rows: t })
            );
        }
        for (column_point, row_point, columns, part, expected, actual) in [
            (
                &point[..7],
                &cycles[..],
                &columns[..],
                WhirPart::ColumnPoint,
                8,
                7,
            ),
            (
                &point[..],
                &cycles[..0],
                &columns[..],
                WhirPart::RowPoint,
                1,
                0,
            ),
            (
                &point[..],
                &cycles[..],
                &columns[..255],
                WhirPart::Columns,
                256,
                255,
            ),
        ] {
            let request = BitsOpening {
                geometry: BitsGeometry { log_rows: 1 },
                column_point,
                row_point,
                columns,
            };
            assert_eq!(
                slice_claims(
                    &FaceClaim {
                        row_point: request.row_point,
                        column_point: request.column_point,
                        columns: request.columns
                    },
                    request.geometry
                ),
                Err(WhirError::Shape {
                    part,
                    expected,
                    actual
                })
            );
        }
    }
}
