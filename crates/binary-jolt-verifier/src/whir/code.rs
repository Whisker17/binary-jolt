//! The additive domain and novel polynomial basis of
//! `docs/book/src/02-commitment.md`.

#[cfg(any(test, feature = "test-utils"))]
use super::error::checked_product;
use super::error::{try_vec, WhirError, WhirPart};
use super::field::{OpeningElement, OpeningField};
use super::params::MAX_DOMAIN_VARIABLES;
use super::sample::sample_coordinates;
use jolt_field::{Field, One, Zero};

mod positions;
pub(super) use positions::domain_coordinate;

/// The triangular constants `Ŵ_l(β_i)`, excluding the implicit zeroes below
/// the diagonal and ones on it. A call owns this table; it has no cache.
#[derive(Debug)]
pub struct DomainTable<F: OpeningField = OpeningElement> {
    c: usize,
    d: usize,
    rows: Vec<Vec<F>>,
}

impl<F: OpeningField> DomainTable<F> {
    /// Builds constants for `0 <= c_0 <= d_0 <= MAX_DOMAIN_VARIABLES`; `u32` positions fit dimension 32.
    pub fn new(c_0: usize, d_0: usize) -> Result<Self, WhirError> {
        Self::check_dimensions(c_0, d_0)?;
        let mut rows = try_vec(WhirPart::Levels, c_0)?;
        let mut evaluations = [F::zero(); MAX_DOMAIN_VARIABLES];
        for (i, value) in evaluations.iter_mut().take(d_0).enumerate() {
            *value = F::from_raw_bits(1u128 << i);
        }
        for l in 0..c_0 {
            let denominator = evaluations.get(l).copied().ok_or(WhirError::Shape {
                part: WhirPart::Levels,
                expected: d_0,
                actual: l,
            })?;
            let inverse = denominator.inverse().ok_or(WhirError::Shape {
                part: WhirPart::Levels,
                expected: 1,
                actual: 0,
            })?;
            let mut row = try_vec(WhirPart::Levels, d_0 - l - 1)?;
            for value in evaluations.iter_mut().take(d_0).skip(l + 1) {
                row.push(*value * inverse);
                *value *= *value + denominator;
            }
            rows.push(row);
        }
        Ok(Self {
            c: c_0,
            d: d_0,
            rows,
        })
    }

    pub(crate) fn check_dimensions(c: usize, d: usize) -> Result<(), WhirError> {
        if d > MAX_DOMAIN_VARIABLES.min(F::BINARY_BITS) {
            return Err(WhirError::Shape {
                part: WhirPart::Levels,
                expected: MAX_DOMAIN_VARIABLES.min(F::BINARY_BITS),
                actual: d,
            });
        }
        if c > d {
            return Err(WhirError::Shape {
                part: WhirPart::Levels,
                expected: d,
                actual: c,
            });
        }
        Ok(())
    }

    /// Checks that this table covers a level's message and domain dimensions.
    pub fn validate_dimensions(&self, c: usize, d: usize) -> Result<(), WhirError> {
        Self::check_covered(self.c, self.d, c, d)
    }

    /// The checks of [`Self::validate_dimensions`] for a table of dimensions
    /// `(c_0, d_0)`, without building it.
    pub(crate) fn check_covered(
        c_0: usize,
        d_0: usize,
        c: usize,
        d: usize,
    ) -> Result<(), WhirError> {
        Self::check_dimensions(c, d)?;
        if c > c_0 {
            return Err(WhirError::Shape {
                part: WhirPart::Levels,
                expected: c_0,
                actual: c,
            });
        }
        if d > d_0 {
            return Err(WhirError::Shape {
                part: WhirPart::Levels,
                expected: d_0,
                actual: d,
            });
        }
        Ok(())
    }

    fn contains_position(&self, x: u32) -> bool {
        self.d == MAX_DOMAIN_VARIABLES || u64::from(x) < (1u64 << self.d)
    }

    /// Evaluates `Ŵ_l(x)` by linearity over `F_2`. Callers validate the level
    /// with [`Self::validate_dimensions`]; an uncovered argument returns zero.
    pub fn w_hat(&self, l: usize, x: u32) -> F {
        let Some(row) = self.rows.get(l) else {
            return F::zero();
        };
        if !self.contains_position(x) {
            return F::zero();
        }
        let bits = u64::from(x) >> l;
        let mut result = F::from_raw_bits(u128::from(bits & 1));
        for (i, constant) in row.iter().enumerate() {
            if (bits >> (i + 1)) & 1 != 0 {
                result += *constant;
            }
        }
        result
    }
}

/// `κ_l = 1/(Ŵ_l(β_{l+1})·(Ŵ_l(β_{l+1}) + 1))` in the production field, `l < 32`.
/// Since `s_{l+1} = s_l·(s_l + s_l(β_l))`, `Ŵ_{l+1}(x) = κ_l·Ŵ_l(x)·(Ŵ_l(x) + 1)`.
/// These constants depend only on the field and the basis `β_i = 2^i`. The
/// prover's `DomainTable::w_hat` stays the table form; the verifier keeps no
/// table, and tests check both against the subspace-polynomial definition.
/// `κ_31` serves only the 33-variable samples of a `log_rows = 32` level 0.
pub(super) const STEPS: [u128; 32] = [
    0x7fff_ffff_ffff_ffff_ffff_ffff_ffff_ffc1,
    0x1249_2492_4924_9249_2492_4924_9249_249b,
    0xc081_0204_0810_2040_8102_0408_1020_40e3,
    0x96be_2d7c_5af8_b5f1_6be2_d7c5_af8b_5f5e,
    0xe837_f19a_d06f_e335_a0df_c66b_41bf_8ca0,
    0xf020_c28f_22ce_a7d0_e041_851e_459d_4fdb,
    0xdd50_2148_d716_99fc_18f6_5e4e_ea81_0a2a,
    0x066d_d771_4d08_ceda_169c_205b_90ef_f1c0,
    0x90e9_0d15_6a6d_3037_5546_479e_de92_f94a,
    0xca4c_aba0_022b_56b9_de5e_c97b_929c_4a92,
    0x8bec_cec2_ec82_fa24_c699_0e05_b133_be33,
    0xe161_9f35_b62a_5f90_a132_1522_6e7f_88d3,
    0x37da_4060_5f56_c7f6_c9b2_4b2f_e80f_3207,
    0xe303_edd2_dd2b_c98e_b787_902f_01bc_5555,
    0x800d_8695_ae6d_15d3_e53b_ede8_b786_c43e,
    0xbfcd_6ed2_3bb5_879e_4d56_95f6_6d7b_feed,
    0x98c0_5dae_a022_fe18_1f05_df6e_39cb_d9b5,
    0x4ed2_e219_297a_ddd6_90b7_9737_e3bb_a3ba,
    0xa030_4b5f_6adc_7788_0004_af95_ab19_e440,
    0xffca_f3b9_0a57_5a85_ee89_af8a_7c37_b1fa,
    0xfbbf_8ebf_f4d7_2ffe_5176_9f1a_595e_e7e5,
    0x4772_f7a2_1f8f_fb01_6512_3de9_3705_e3a2,
    0x4888_8afa_c796_26c9_3aa2_e77c_88a5_d383,
    0xe27c_332d_2a01_ca4d_8607_788a_8774_86f0,
    0x4888_330c_0fc4_ff10_52bf_72b6_939d_021d,
    0x4a1e_bed5_b393_693c_561a_a08f_9b08_9374,
    0xb7d6_c84c_f65d_bc3e_28da_6ef6_327c_1b0c,
    0x2436_b757_7ae1_9a55_9f3c_662b_a63b_cbfb,
    0x4539_b1ee_a372_9517_3525_8e77_1f25_7bf6,
    0x7d2d_d48e_3e0f_f768_a879_cb4d_bf6e_1c9f,
    0xf586_7203_6deb_8ea0_2153_f11d_2cb9_95c1,
    0x7691_0f32_42dc_4d5b_a17d_8da7_7513_d42d,
];

/// `s_l(β_l)` in the production field for the unnormalized subspace
/// polynomials `s_0(x) = x`, `s_{l+1}(x) = s_l(x)·(s_l(x) + s_l(β_l))`, so that
/// `Ŵ_l = s_l/s_l(β_l)` and `κ_l = s_l(β_l)^2/s_{l+1}(β_{l+1})`.
const SUBSPACE_AT_BASIS: [u128; 32] = [
    0x0000_0000_0000_0000_0000_0000_0000_0001,
    0x0000_0000_0000_0000_0000_0000_0000_0006,
    0x0000_0000_0000_0000_0000_0000_0000_0168,
    0x0000_0000_0000_0000_0000_0000_0116_6880,
    0x0000_0000_0000_0001_0116_1668_6880_8000,
    0x0116_1668_1668_6880_6880_8087_8087_8c62,
    0xe4e9_9706_977d_cfa5_977d_cfde_ca57_63a3,
    0xd738_e365_b46a_bbf3_b9db_1ae2_35f9_7b78,
    0xdb3f_8356_fe4c_8aae_030f_7590_9af7_1f18,
    0xd8e6_a10e_f60e_4734_7206_f70a_338f_4695,
    0x8ee9_519c_d234_66ce_51dd_7ada_c28a_6297,
    0xfbd6_1fe2_66c8_2bf2_5ff0_7b8f_5c1f_9d6a,
    0x8f4a_1c96_f72d_eb13_88c3_d85b_6c32_f957,
    0x83ad_3f8a_aaa6_e6a2_0a79_d985_8273_d54c,
    0x69a7_98e7_7cf5_b06e_48d8_ee13_015f_698e,
    0x8ee5_4c8e_8ae2_97ba_e06b_a446_8e8c_21cc,
    0x267d_a383_a0b4_a6ec_aaa2_b913_20af_4f9a,
    0x30f5_56da_177d_94c8_2d24_3095_79f5_02ec,
    0x4a07_9304_6f3e_66c0_517c_d50c_fd16_7ed4,
    0x1399_f4f9_afb5_6ae0_fb14_b88a_da74_7186,
    0x836a_410c_ea83_84d2_781b_54b7_ed1d_b6cb,
    0xb1c2_01bd_fda6_af9d_7458_fdfb_343d_809f,
    0x0637_9afc_27b1_cb40_cde3_753a_43aa_9865,
    0xf8bd_0542_e9d1_c09b_d119_d7ce_1e4d_e8bd,
    0xe19b_1423_499f_5bdd_8447_841a_c1ef_b10c,
    0x99ba_f0a3_2c6f_9cb9_d889_34c2_e6fe_7c14,
    0xc8a3_ee15_7876_27e0_dcb4_f9b2_6cd8_65b8,
    0xde2a_33f8_3833_1e7c_b64b_d5f8_acb8_dbc1,
    0x916f_7d65_8430_ba75_eb7a_1fbb_f20a_aa6f,
    0x79d0_6d5f_044e_0e1f_54e2_cc44_5948_5d3d,
    0x1226_5f9b_8d88_68b2_25f1_ddcb_d160_7b0d,
    0xb396_1d2b_903d_11cd_5716_9cef_f233_5d55,
];

/// `Ŵ_0(x), …, Ŵ_{m−1}(x)` into `y` of length `m <= 32` at a position `x`,
/// whose domain point is `β(x) = x`; see [`sample_coordinates`].
pub(crate) fn coordinates(x: usize, y: &mut [OpeningElement]) {
    sample_coordinates(OpeningElement::from_raw(x as u128), y);
}

/// The multilinear extensions `W~_x(q) = Π_{l<c} (1 + q_l + q_l·Ŵ_l(x))` of
/// the query weights at one low-variable-first point `q`, `c <= 32`. With
/// `s_l` of [`SUBSPACE_AT_BASIS`], a factor with `q_l ≠ 0` is
/// `(q_l/s_l(β_l))·(r_l + s_l(x))` with `r_l = (1 + q_l)·s_l(β_l)/q_l`, and a
/// factor with `q_l = 0` is 1. One inversion gives the `r_l` and the scale
/// `Π q_l/s_l(β_l)`; a weight then costs one product per nonzero `q_l` and
/// one per step of `s_l(x)` below the last nonzero `q_l`, at most `2c − 1`.
/// When every `q_l` below the last nonzero one is nonzero, the steps test no
/// bits.
pub(crate) struct QueryWeights {
    scale: OpeningElement,
    offsets: [OpeningElement; 32],
    nonzero: u32,
    top: u8,
    dense: bool,
}

impl QueryWeights {
    /// `None` when `q` has more than 32 coordinates.
    pub(crate) fn new(q: &[OpeningElement]) -> Option<Self> {
        if q.len() > SUBSPACE_AT_BASIS.len() {
            return None;
        }
        let at_basis = |l: usize| {
            OpeningElement::from_raw(SUBSPACE_AT_BASIS.get(l).copied().unwrap_or_default())
        };
        let mut nonzero = 0u32;
        // before[l] = Π q_j over nonzero q_j with j < l.
        let mut before = [OpeningElement::one(); 32];
        let mut product = OpeningElement::one();
        let mut basis = OpeningElement::one();
        for (l, (q_l, slot)) in q.iter().zip(before.iter_mut()).enumerate() {
            *slot = product;
            if *q_l != OpeningElement::zero() {
                nonzero |= 1 << l;
                product *= *q_l;
                basis *= at_basis(l);
            }
        }
        // From `1/(Π q_l·Π s_l(β_l))`: the scale, then each `1/q_l` from the top.
        let mut inverse = (product * basis).inverse()?;
        let scale = product * product * inverse;
        inverse *= basis;
        let mut offsets = [OpeningElement::zero(); 32];
        for (l, ((q_l, slot), before)) in q
            .iter()
            .zip(offsets.iter_mut())
            .zip(before)
            .enumerate()
            .rev()
        {
            if (nonzero >> l) & 1 != 0 {
                *slot = (OpeningElement::one() + *q_l) * at_basis(l) * (inverse * before);
                inverse *= *q_l;
            }
        }
        let top = nonzero.bit_width() as u8;
        let dense = nonzero.count_ones() as u8 == top;
        Some(Self {
            scale,
            offsets,
            nonzero,
            top,
            dense,
        })
    }

    /// `W~_x(q)` for the point of [`Self::new`].
    pub(crate) fn at(&self, x: u32) -> OpeningElement {
        let top = usize::from(self.top);
        let Some((last, offsets)) = self.offsets.get(..top).and_then(<[_]>::split_last) else {
            return self.scale;
        };
        let mut s = OpeningElement::from_raw(u128::from(x));
        let mut weight = self.scale;
        let steps = offsets.iter().zip(SUBSPACE_AT_BASIS.iter());
        if self.dense {
            for (offset, basis) in steps {
                weight *= *offset + s;
                s *= s + OpeningElement::from_raw(*basis);
            }
        } else {
            for (l, (offset, basis)) in steps.enumerate() {
                if (self.nonzero >> l) & 1 != 0 {
                    weight *= *offset + s;
                }
                s *= s + OpeningElement::from_raw(*basis);
            }
        }
        weight * (*last + s)
    }
}

/// The code of the final message at `positions` of `S_d`, in their order, by
/// the additive transform of Lin, Chung and Han pruned to the blocks that hold
/// a position. On a coset `α + S_c`, level `l` maps a block at offset `P` by
/// `(a, b) → (a + t·b, a + t·b + b)` with `t = Ŵ_l(P)`, since `Ŵ_l` is constant
/// on `P + S_l` and `Ŵ_l(P + β_l) = t + 1`; the half that holds `x` is
/// `a + Ŵ_l(x)·b`. Levels run from `c − 1` down while a block holds two
/// distinct positions, at `2^l` products for one half and the same for both.
/// A block of `2^m` values that holds one position `x` is then the
/// multilinear sum `Σ_w g_w·Π_{l∈w} Ŵ_l(x)`, folded low variable first in
/// `2^m − 1` products. A position costs at most `2^c − 1` products and
/// `2(c − 1)` for its `Ŵ_l(x)`. Positions of one coset with non-decreasing
/// offsets share their blocks; `draw_positions` returns ascending positions,
/// so each coset is visited once. The prover's transform (`binary-jolt-pcs`,
/// `ntt.rs`) reads a `DomainTable` that the verifier does not build; tests
/// check both against the definition.
pub(crate) fn final_code(
    c: usize,
    d: usize,
    positions: &[usize],
    message: &[OpeningElement],
) -> Result<Vec<OpeningElement>, WhirError> {
    DomainTable::<OpeningElement>::check_dimensions(c, d)?;
    let size = 1usize
        .checked_shl(c as u32)
        .ok_or(WhirError::LengthOverflow {
            part: WhirPart::FinalValues,
        })?;
    if message.len() != size {
        return Err(WhirError::Shape {
            part: WhirPart::FinalValues,
            expected: size,
            actual: message.len(),
        });
    }
    if let Some(&position) = positions.iter().find(|&&x| (x as u64) >> d != 0) {
        return Err(WhirError::FinalCodeMismatch { position });
    }
    let mut code = try_vec(WhirPart::FinalValues, positions.len())?;
    // The blocks on one path down the levels take fewer than `2^(c+1)` values.
    let mut scratch = try_vec(WhirPart::FinalValues, 2 * size)?;
    scratch.resize(2 * size, OpeningElement::zero());
    let mut coordinates_of_first = [OpeningElement::zero(); 32];
    let y = coordinates_of_first
        .get_mut(..c)
        .ok_or(WhirError::LengthOverflow {
            part: WhirPart::FinalValues,
        })?;
    for run in positions.chunk_by(|a, b| (*a as u64 ^ *b as u64) >> c == 0 && a <= b) {
        if let Some(&first) = run.first() {
            coordinates(first, y);
            descend(message, run, y, &mut scratch, &mut code)?;
        }
    }
    Ok(code)
}

/// One block of [`final_code`]: `values` has `2^m` entries, the positions of
/// `run` ascend and agree above bit `m` and in their coset, and `y`, of length
/// `m`, holds `Ŵ_l` of the first of them. `y` is overwritten.
fn descend(
    values: &[OpeningElement],
    run: &[usize],
    y: &mut [OpeningElement],
    scratch: &mut [OpeningElement],
    code: &mut Vec<OpeningElement>,
) -> Result<(), WhirError> {
    let shape = || WhirError::LengthOverflow {
        part: WhirPart::FinalValues,
    };
    let (Some(&first), Some(&last)) = (run.first(), run.last()) else {
        return Ok(());
    };
    let Some((&mut twiddle, y)) = y.split_last_mut().filter(|_| first != last) else {
        let value = fold_tree(values, y, scratch, |low, high, w| low.add_product(w, high))
            .ok_or_else(shape)?;
        code.extend(run.iter().map(|_| value));
        return Ok(());
    };
    let top = y.len();
    let (low, high) = values.split_at_checked(1 << top).ok_or_else(shape)?;
    let split = run.partition_point(|x| (x >> top) & 1 == 0);
    let (Some(run_low), Some(run_high)) = (
        run.get(..split).filter(|part| !part.is_empty()),
        run.get(split..).filter(|part| !part.is_empty()),
    ) else {
        // Every position lies in one half, and `Ŵ_top` of the first selects it.
        let (out, rest) = scratch.split_at_mut_checked(low.len()).ok_or_else(shape)?;
        select(out, low, high, twiddle);
        return descend(out, run, y, rest, code);
    };
    let (out, rest) = scratch
        .split_at_mut_checked(values.len())
        .ok_or_else(shape)?;
    let (out_low, out_high) = out.split_at_mut(low.len());
    spread(out_low, out_high, low, high, twiddle);
    descend(out_low, run_low, y, rest, code)?;
    coordinates(run_high.first().copied().ok_or_else(shape)?, y);
    descend(out_high, run_high, y, rest, code)
}

/// `a + t·b` for the half of a level of [`descend`] that holds every position.
/// Out of line, so that the loop has the registers to itself.
#[inline(never)]
fn select(
    out: &mut [OpeningElement],
    low: &[OpeningElement],
    high: &[OpeningElement],
    twiddle: OpeningElement,
) {
    for ((u, a), b) in out.iter_mut().zip(low).zip(high) {
        *u = a.add_product(twiddle, *b);
    }
}

/// `(a + t·b, a + t·b + b)` for both halves of a level of [`descend`]. Out of
/// line, so that the loop has the registers to itself.
#[inline(never)]
fn spread(
    out_low: &mut [OpeningElement],
    out_high: &mut [OpeningElement],
    low: &[OpeningElement],
    high: &[OpeningElement],
    twiddle: OpeningElement,
) {
    for (((u, v), a), b) in out_low
        .iter_mut()
        .zip(out_high.iter_mut())
        .zip(low)
        .zip(high)
    {
        *u = a.add_product(twiddle, *b);
        *v = *u + *b;
    }
}

/// Folds `values`, of length `2^n` for `n = point.len() <= 32`, low variable
/// first by `combine(v_{2j}, v_{2j+1}, p_l)` at level `l`: `2^n − 1`
/// combinations. Three levels fold eight values in registers per step, from
/// `values` into the first eighth of `scratch` and then back and forth
/// between that eighth and the rest. With `combine = low + p·high` this is
/// the monomial sum `Σ_w v_w Π_{l∈w} p_l`. Returns `None` on a wrong length or
/// when `scratch` is too short: with `len = 2^n`, it needs `len/8 + len/64`
/// entries when `n ≥ 6`, `len/8` when `3 ≤ n ≤ 5`, and none when `n < 3`.
pub(crate) fn fold_tree(
    values: &[OpeningElement],
    point: &[OpeningElement],
    scratch: &mut [OpeningElement],
    combine: impl Fn(OpeningElement, OpeningElement, OpeningElement) -> OpeningElement,
) -> Option<OpeningElement> {
    let size = 1usize.checked_shl(u32::try_from(point.len()).ok()?)?;
    if values.len() != size || point.len() > 32 {
        return None;
    }
    let Some((low, mut point)) = point.split_first_chunk::<3>() else {
        return fold_tail(values, point, &combine);
    };
    let (mut held, mut free) = scratch.split_at_mut_checked(size >> 3)?;
    for (slot, block) in held.iter_mut().zip(values.as_chunks::<8>().0) {
        *slot = fold8(block, low, &combine);
    }
    while let Some((low, upper)) = point.split_first_chunk::<3>() {
        let (out, _) = std::mem::take(&mut free).split_at_mut_checked(held.len() >> 3)?;
        for (slot, block) in out.iter_mut().zip(held.as_chunks::<8>().0) {
            *slot = fold8(block, low, &combine);
        }
        free = std::mem::replace(&mut held, out);
        point = upper;
    }
    fold_tail(held, point, &combine)
}

/// Three levels of [`fold_tree`]. Inlined so that the partial sums stay in
/// registers; each value and coordinate is read where it is used.
#[inline(always)]
fn fold8(
    [a0, a1, a2, a3, a4, a5, a6, a7]: &[OpeningElement; 8],
    [p0, p1, p2]: &[OpeningElement; 3],
    combine: &impl Fn(OpeningElement, OpeningElement, OpeningElement) -> OpeningElement,
) -> OpeningElement {
    let low = combine(combine(*a0, *a1, *p0), combine(*a2, *a3, *p0), *p1);
    let high = combine(combine(*a4, *a5, *p0), combine(*a6, *a7, *p0), *p1);
    combine(low, high, *p2)
}

/// The last levels of [`fold_tree`], if any: `values` has `2^n` entries for
/// `n = point.len() <= 2`.
fn fold_tail(
    values: &[OpeningElement],
    point: &[OpeningElement],
    combine: &impl Fn(OpeningElement, OpeningElement, OpeningElement) -> OpeningElement,
) -> Option<OpeningElement> {
    match (values, point) {
        (&[a0, a1, a2, a3], &[p0, p1]) => {
            Some(combine(combine(a0, a1, p0), combine(a2, a3, p0), p1))
        }
        (&[a0, a1], &[p0]) => Some(combine(a0, a1, p0)),
        (&[a0], []) => Some(a0),
        _ => None,
    }
}

/// Direct polynomial evaluation of position-major lanes. This definition
/// uses products over the roots of each subspace polynomial, independently
/// of the triangular table and the additive transform.
#[cfg(any(test, feature = "test-utils"))]
pub fn encode_by_definition<F: OpeningField>(
    message: &[F],
    c: usize,
    d: usize,
    lanes: usize,
) -> Result<Vec<F>, WhirError> {
    DomainTable::<F>::check_dimensions(c, d)?;
    if lanes == 0 || !lanes.is_power_of_two() {
        return Err(WhirError::Shape {
            part: WhirPart::LaneValues,
            expected: lanes.checked_next_power_of_two().unwrap_or(usize::MAX),
            actual: lanes,
        });
    }
    let message_positions = 1usize
        .checked_shl(c as u32)
        .ok_or(WhirError::LengthOverflow {
            part: WhirPart::FinalValues,
        })?;
    let domain_positions = 1usize
        .checked_shl(d as u32)
        .ok_or(WhirError::LengthOverflow {
            part: WhirPart::Leaves,
        })?;
    let expected = checked_product(WhirPart::FinalValues, &[message_positions, lanes])?;
    if message.len() != expected {
        return Err(WhirError::Shape {
            part: WhirPart::FinalValues,
            expected,
            actual: message.len(),
        });
    }
    let len = checked_product(WhirPart::Leaves, &[domain_positions, lanes])?;
    let mut out = try_vec(WhirPart::Leaves, len)?;
    let mut inverses = try_vec(WhirPart::Levels, c)?;
    for l in 0..c {
        let beta = F::from_raw_bits(1u128 << l);
        let denominator = (0..(1u64 << l)).fold(F::one(), |value, root| {
            value * (beta + F::from_raw_bits(u128::from(root)))
        });
        inverses.push(denominator.inverse().ok_or(WhirError::Shape {
            part: WhirPart::Levels,
            expected: 1,
            actual: 0,
        })?);
    }
    let mut weights = try_vec(WhirPart::Levels, c)?;
    let mut position = try_vec(WhirPart::LaneValues, lanes)?;
    position.resize(lanes, F::zero());
    for x in 0..domain_positions {
        weights.clear();
        for (l, inverse) in inverses.iter().enumerate() {
            let subspace = (0..(1u64 << l)).fold(F::one(), |value, root| {
                value * F::from_raw_bits(u128::from(x as u64 ^ root))
            });
            weights.push(subspace * *inverse);
        }
        position.fill(F::zero());
        for (w, values) in message.chunks_exact(lanes).enumerate() {
            let basis = weights
                .iter()
                .enumerate()
                .fold(F::one(), |value, (l, weight)| {
                    if (w >> l) & 1 != 0 {
                        value * *weight
                    } else {
                        value
                    }
                });
            for (sum, coefficient) in position.iter_mut().zip(values) {
                *sum += *coefficient * basis;
            }
        }
        out.extend_from_slice(&position);
    }
    Ok(out)
}

#[cfg(test)]
#[expect(
    clippy::indexing_slicing,
    clippy::unwrap_used,
    reason = "tests use fixed small dimensions and assert successful constructors"
)]
mod tests;
