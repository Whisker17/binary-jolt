//! Direct digit-packed round-0 kernels for [`super::ChunkCycleWalk`].
//!
//! Reads `u8` chunk digits directly into packed `u64` words instead of
//! gathering all `F128` pairs into an intermediate tile, replacing 128-bit
//! equality checks and table lookups on constant runs with integer compares.

use super::super::host_dense::DenseSums;
use super::super::rounds::{factor_quadratic, nodes, product_points, NODES};
use super::super::{TERM_LANES, ZERO};
use super::digits::ChunkDigits;
use super::lanes::{BlockSums, ChunkSums, RAM_TERMS};
use super::weight::RoundWeights;
use crate::chunk_mirror::{FirstRound, MirrorRound};
use crate::round::{linear_at_nodes, quadratic_at_nodes};
use binary_jolt_arith::MAX_CHUNKS;
use jolt_field::{Accumulator, F128Accumulator, F128};
use jolt_kernel_algorithms::lazy_ra::LazyRaBranches;
use jolt_poly::GruenSplitEqPolynomial;
use std::ops::Range;

const FIRST_TILE: usize = 32;
const DIGIT_RAM_PAIR_SLOTS: usize = 32;

#[inline(always)]
fn flush_ram_pair_quad<const N: usize>(
    block: &mut BlockSums,
    quad: &mut [[F128Accumulator; 3]; RAM_TERMS],
    p_high: &[F128; MAX_CHUNKS],
    p_high_at_one: F128,
    at_one: [bool; RAM_TERMS],
) {
    for term in 0..RAM_TERMS {
        let [q0, q1, q2] = quad[term].each_mut().map(|a| std::mem::take(a).reduce());
        if q0 == ZERO && q1 == ZERO && q2 == ZERO {
            continue;
        }
        let sums = &mut block.ram[term];
        if q0 != ZERO && p_high[0] != ZERO {
            sums[0].fmadd(q0, p_high[0]);
        }
        if q2 != ZERO && p_high[1] != ZERO {
            sums[1].fmadd(q2, p_high[1]);
        }
        if N > 0 {
            let vals = if q2 == ZERO {
                if q1 == ZERO {
                    [q0; NODES]
                } else {
                    nodes::<NODES>(q0, q0 + q1, linear_at_nodes([q0, q1]))
                }
            } else {
                nodes::<NODES>(q0, q0 + q1 + q2, quadratic_at_nodes([q0, q1, q2]))
            };
            for i in 0..N {
                sums[2 + i].fmadd(vals[i], p_high[2 + i]);
            }
        }
        if at_one[term] {
            block.at_one[term].fmadd(q0 + q1 + q2, p_high_at_one);
        }
    }
}

#[inline(always)]
fn load_word<const C: usize>(row: &[u8]) -> u128 {
    if C == 8 {
        let arr: [u8; 8] = [
            row[0], row[1], row[2], row[3], row[4], row[5], row[6], row[7],
        ];
        return u128::from(u64::from_le_bytes(arr));
    }
    if C == 7 {
        let arr: [u8; 8] = [row[0], row[1], row[2], row[3], row[4], row[5], row[6], 0];
        return u128::from(u64::from_le_bytes(arr));
    }
    let mut v = 0u128;
    for (i, &b) in row[..C].iter().enumerate() {
        v |= u128::from(b) << (8 * i);
    }
    v
}

/// Bytecode rows whose high chunks `1..D` are constant at `high_word`:
/// accumulates `[w0 * v0, w1 * v1, (w0 + w1) * (v0 + v1)]` unreduced and
/// recovers `[q0, q1 = q_at_1 + q0 + q2, q2]` once on flush.
#[derive(Default)]
struct DigitBytecodeRun1 {
    active: bool,
    high_word: u128,
    product: F128,
    high2_valid: bool,
    high2_word: u128,
    high2_product: F128,
    q0: F128Accumulator,
    q_at_1: F128Accumulator,
    q2: F128Accumulator,
}

impl DigitBytecodeRun1 {
    #[inline(always)]
    fn flush(&mut self, sums: &mut DenseSums) {
        if !self.active {
            return;
        }
        self.active = false;
        let product = self.product;
        let s0 = std::mem::take(&mut self.q0).reduce();
        let s_at_1 = std::mem::take(&mut self.q_at_1).reduce();
        let s2 = std::mem::take(&mut self.q2).reduce();
        let s1 = s_at_1 + s0 + s2;
        sums.quadratic[0].fmadd(s0, product);
        sums.quadratic[1].fmadd(s1, product);
        if s2 != ZERO {
            sums.quadratic[2].fmadd(s2, product);
        }
    }
}

#[derive(Default)]
struct DigitBytecodeRun {
    active: bool,
    high_word: u128,
    product: F128,
    nodes: [F128Accumulator; TERM_LANES],
    quadratic: [F128Accumulator; 3],
}

impl DigitBytecodeRun {
    #[inline(always)]
    fn flush(&mut self, sums: &mut DenseSums, nodes: usize) {
        if !self.active {
            return;
        }
        self.active = false;
        let product = self.product;
        sums.nodes[0].fmadd(std::mem::take(&mut self.nodes[0]).reduce(), product);
        for (sum, node) in sums.nodes[2..2 + nodes]
            .iter_mut()
            .zip(&mut self.nodes[2..2 + nodes])
        {
            sum.fmadd(std::mem::take(node).reduce(), product);
        }
        for (sum, quadratic) in sums.quadratic.iter_mut().zip(&mut self.quadratic) {
            sum.fmadd(std::mem::take(quadratic).reduce(), product);
        }
    }
}

#[derive(Default)]
struct DigitRamHighCache {
    valid: bool,
    high_word: u128,
    product: F128,
}

impl DigitRamHighCache {
    #[inline(always)]
    fn product<const D: usize>(&mut self, high_word: u128, tables: &[Vec<F128>]) -> F128 {
        if !self.valid || self.high_word != high_word {
            let mut p = tables[2][(high_word & 0xff) as usize];
            for c in 3..D {
                p *= tables[c][((high_word >> (8 * (c - 2))) & 0xff) as usize];
            }
            self.high_word = high_word;
            self.product = p;
            self.valid = true;
        }
        self.product
    }
}

#[derive(Default)]
struct DigitRamRun {
    active: bool,
    word: u128,
    product: F128,
    weights: [F128; RAM_TERMS],
}

impl DigitRamRun {
    #[inline(always)]
    fn flush(&mut self, quadratic: &mut [[F128Accumulator; 3]; RAM_TERMS]) {
        if !self.active {
            return;
        }
        self.active = false;
        for (quad, weight) in quadratic.iter_mut().zip(std::mem::take(&mut self.weights)) {
            quad[0].fmadd(weight, self.product);
        }
    }
}

#[derive(Default)]
struct DigitRamHighRun {
    active: bool,
    high_word: u128,
    product: F128,
    quadratic: [[F128Accumulator; 3]; RAM_TERMS],
}

impl DigitRamHighRun {
    #[inline(always)]
    fn flush(&mut self, quadratic: &mut [[F128Accumulator; 3]; RAM_TERMS]) {
        if !self.active {
            return;
        }
        self.active = false;
        let product = self.product;
        for (dst, src) in quadratic.iter_mut().zip(&mut self.quadratic) {
            for (d, s) in dst.iter_mut().zip(src) {
                let value = std::mem::take(s).reduce();
                if value != ZERO {
                    d.fmadd(value, product);
                }
            }
        }
    }
}

#[inline(always)]
fn bytecode_digit_tile<const D: usize, const N: usize, const S: usize>(
    sums: &mut DenseSums,
    run1: &mut DigitBytecodeRun1,
    run: &mut DigitBytecodeRun,
    bytes: &[u8],
    tables: &[Vec<F128>],
    weights: &[[F128; 2]],
    mut mirror: Option<MirrorTile<'_>>,
) {
    let t0 = &tables[0];
    let t1 = &tables[1];
    for (i, &[low, high]) in weights.iter().enumerate() {
        let base = 2 * i * D;
        let lo_w = load_word::<D>(&bytes[base..]);
        let hi_w = load_word::<D>(&bytes[base + D..]);
        if let Some(mirror) = &mut mirror {
            mirror.add::<D>(i, lo_w, hi_w);
        }
        let lo_hi1 = lo_w >> 8;
        if lo_hi1 == (hi_w >> 8) {
            if !run1.active || run1.high_word != lo_hi1 {
                run1.flush(sums);
                let prod = if D > 2 {
                    let h2 = lo_hi1 >> 8;
                    if !run1.high2_valid || run1.high2_word != h2 {
                        let mut p2 = tables[2][(h2 & 0xff) as usize];
                        for c in 3..D {
                            p2 *= tables[c][((h2 >> (8 * (c - 2))) & 0xff) as usize];
                        }
                        run1.high2_word = h2;
                        run1.high2_product = p2;
                        run1.high2_valid = true;
                    }
                    t1[(lo_hi1 & 0xff) as usize] * run1.high2_product
                } else {
                    t1[(lo_hi1 & 0xff) as usize]
                };
                run1.high_word = lo_hi1;
                run1.product = prod;
                run1.active = true;
            }
            let d0_lo = (lo_w & 0xff) as usize;
            let d0_hi = (hi_w & 0xff) as usize;
            let v0 = t0[d0_lo];
            if d0_lo == d0_hi {
                run1.q0.fmadd(low, v0);
                run1.q_at_1.fmadd(high, v0);
            } else {
                let v1 = t0[d0_hi];
                run1.q0.fmadd(low, v0);
                run1.q_at_1.fmadd(high, v1);
                if low != high {
                    run1.q2.fmadd(low + high, v0 + v1);
                }
            }
            continue;
        }
        let weight = [low, low + high];
        let lo_hi = lo_w >> 16;
        if D > 2 && lo_hi == (hi_w >> 16) {
            if !run.active || run.high_word != lo_hi {
                run.flush(sums, N);
                let mut prod = tables[2][(lo_hi & 0xff) as usize];
                for c in 3..D {
                    prod *= tables[c][((lo_hi >> (8 * (c - 2))) & 0xff) as usize];
                }
                run.high_word = lo_hi;
                run.product = prod;
                run.active = true;
            }
            let d0_lo = (lo_w & 0xff) as usize;
            let d0_hi = (hi_w & 0xff) as usize;
            let d1_lo = ((lo_w >> 8) & 0xff) as usize;
            let d1_hi = ((hi_w >> 8) & 0xff) as usize;
            if d0_lo == d0_hi {
                let v1 = t1[d1_lo];
                let q = factor_quadratic(weight, [v1, v1 + t1[d1_hi]]);
                let v0 = t0[d0_lo];
                run.quadratic[0].fmadd(q[0], v0);
                run.quadratic[1].fmadd(q[1], v0);
                if q[2] != ZERO {
                    run.quadratic[2].fmadd(q[2], v0);
                }
            } else {
                let v0 = t0[d0_lo];
                let v1 = t1[d1_lo];
                let factors = [weight, [v0, v0 + t0[d0_hi]], [v1, v1 + t1[d1_hi]]];
                let (left, right, _) = product_points::<N, S>(&factors, 3);
                run.nodes[0].fmadd(left[0], right[0]);
                for k in 2..2 + N {
                    run.nodes[k].fmadd(left[k], right[k]);
                }
            }
            continue;
        }
        let mut factors = [[ZERO; 2]; S];
        let mut varying = 0usize;
        let mut scale: Option<F128> = None;
        for (c, table) in tables.iter().enumerate().take(D) {
            let dl = ((lo_w >> (8 * c)) & 0xff) as usize;
            let dh = ((hi_w >> (8 * c)) & 0xff) as usize;
            let vl = table[dl];
            if dl == dh {
                scale = Some(scale.map_or(vl, |s| s * vl));
            } else {
                let slope = vl + table[dh];
                if slope == ZERO {
                    scale = Some(scale.map_or(vl, |s| s * vl));
                } else {
                    factors[1 + varying] = [vl, slope];
                    varying += 1;
                }
            }
        }
        match varying {
            0 => {
                let s = scale.unwrap_or(ZERO);
                sums.quadratic[0].fmadd(weight[0], s);
                sums.quadratic[1].fmadd(weight[1], s);
            }
            1 => {
                let q = factor_quadratic(weight, factors[1]);
                for (sum, coefficient) in sums.quadratic.iter_mut().zip(q) {
                    match scale {
                        Some(s) => sum.fmadd(coefficient, s),
                        None => sum.add(coefficient),
                    }
                }
            }
            _ => {
                factors[0] = scale.map_or(weight, |s| [weight[0] * s, weight[1] * s]);
                let (left, right, _) = product_points::<N, S>(&factors, varying + 1);
                sums.nodes[0].fmadd(left[0], right[0]);
                if varying == D {
                    sums.nodes[1].fmadd(left[1], right[1]);
                }
                for k in 2..2 + N {
                    sums.nodes[k].fmadd(left[k], right[k]);
                }
            }
        }
    }
}

#[derive(Default)]
struct DigitRamPairSlot {
    high_lo: u128,
    high_hi: u128,
    p_high: [F128; MAX_CHUNKS],
    p_high_at_one: F128,
    quad: [[F128Accumulator; 3]; RAM_TERMS],
}

/// Direct-mapped table keyed by `(high_lo, high_hi)` digits for varying-high
/// RAM pairs in round 0, amortizing the high-chunk product across all rows
/// sharing the same page transition within a block.
struct DigitRamPairTable {
    slots: Box<[DigitRamPairSlot; DIGIT_RAM_PAIR_SLOTS]>,
    valid: u32,
    dirty: u32,
}

impl Default for DigitRamPairTable {
    fn default() -> Self {
        Self {
            slots: Box::new(std::array::from_fn(|_| DigitRamPairSlot::default())),
            valid: 0,
            dirty: 0,
        }
    }
}

impl DigitRamPairTable {
    #[inline(always)]
    fn slot_index(high_lo: u128, high_hi: u128) -> usize {
        let a = (high_lo as u64) ^ ((high_lo >> 64) as u64);
        let b = (high_hi as u64) ^ ((high_hi >> 64) as u64);
        let h = a.wrapping_mul(0x9e37_79b9_7f4a_7c15) ^ b.rotate_left(17);
        ((h ^ (h >> 16) ^ (h >> 32)) as usize) & (DIGIT_RAM_PAIR_SLOTS - 1)
    }

    #[inline(always)]
    fn eval_high<const D: usize, const N: usize, const S: usize>(
        high_lo: u128,
        high_hi: u128,
        tables: &[Vec<F128>],
    ) -> ([F128; MAX_CHUNKS], F128) {
        let mut at_one = tables[2][(high_hi & 0xff) as usize];
        for c in 3..D {
            at_one *= tables[c][((high_hi >> (8 * (c - 2))) & 0xff) as usize];
        }
        let mut factors = [[ZERO; 2]; S];
        let mut varying = 0usize;
        let mut scale: Option<F128> = None;
        for (c, table) in tables.iter().enumerate().take(D).skip(2) {
            let dl = ((high_lo >> (8 * (c - 2))) & 0xff) as usize;
            let dh = ((high_hi >> (8 * (c - 2))) & 0xff) as usize;
            let vl = table[dl];
            if dl == dh {
                scale = Some(scale.map_or(vl, |s| s * vl));
            } else {
                let slope = vl + table[dh];
                if slope == ZERO {
                    scale = Some(scale.map_or(vl, |s| s * vl));
                } else {
                    factors[varying] = [vl, slope];
                    varying += 1;
                }
            }
        }
        let mut out = [ZERO; MAX_CHUNKS];
        match varying {
            0 => {
                let s = scale.unwrap_or(ZERO);
                out[0] = s;
                for slot in &mut out[2..2 + N] {
                    *slot = s;
                }
            }
            1 => {
                let f = scale.map_or(factors[0], |s| [factors[0][0] * s, factors[0][1] * s]);
                out[0] = f[0];
                if D - 2 == 1 {
                    out[1] = f[1];
                }
                let vals = nodes::<NODES>(f[0], f[0] + f[1], linear_at_nodes(f));
                out[2..2 + N].copy_from_slice(&vals[..N]);
            }
            2 => {
                let f0 = scale.map_or(factors[0], |s| [factors[0][0] * s, factors[0][1] * s]);
                let q = factor_quadratic(f0, factors[1]);
                out[0] = q[0];
                if D - 2 == 2 {
                    out[1] = q[2];
                }
                let vals = if q[2] == ZERO {
                    if q[1] == ZERO {
                        [q[0]; NODES]
                    } else {
                        nodes::<NODES>(q[0], q[0] + q[1], linear_at_nodes([q[0], q[1]]))
                    }
                } else {
                    nodes::<NODES>(q[0], q[0] + q[1] + q[2], quadratic_at_nodes(q))
                };
                out[2..2 + N].copy_from_slice(&vals[..N]);
            }
            _ => {
                if let Some(s) = scale {
                    factors[0] = [factors[0][0] * s, factors[0][1] * s];
                }
                let (left, right, groups) = product_points::<N, S>(&factors, varying);
                out[0] = if groups > 1 {
                    left[0] * right[0]
                } else {
                    left[0]
                };
                if varying == D - 2 {
                    out[1] = if groups > 1 {
                        left[1] * right[1]
                    } else {
                        left[1]
                    };
                }
                for i in 0..N {
                    out[2 + i] = if groups > 1 {
                        left[2 + i] * right[2 + i]
                    } else {
                        left[2 + i]
                    };
                }
            }
        }
        (out, at_one)
    }

    #[inline(always)]
    fn accumulate<const D: usize, const N: usize, const S: usize>(
        &mut self,
        block: &mut BlockSums,
        lo_w: u128,
        hi_w: u128,
        tables: &[Vec<F128>],
        weight: [F128; RAM_TERMS],
        at_one: [bool; RAM_TERMS],
    ) {
        let high_lo = lo_w >> 16;
        let high_hi = hi_w >> 16;
        let idx = Self::slot_index(high_lo, high_hi);
        let bit = 1u32 << idx;
        let slot = &mut self.slots[idx];
        if (self.valid & bit) == 0 || slot.high_lo != high_lo || slot.high_hi != high_hi {
            if (self.dirty & bit) != 0 {
                flush_ram_pair_quad::<N>(
                    block,
                    &mut slot.quad,
                    &slot.p_high,
                    slot.p_high_at_one,
                    at_one,
                );
            }
            let (p_high, p_high_at_one) = Self::eval_high::<D, N, S>(high_lo, high_hi, tables);
            slot.high_lo = high_lo;
            slot.high_hi = high_hi;
            slot.p_high = p_high;
            slot.p_high_at_one = p_high_at_one;
            self.valid |= bit;
        }
        self.dirty |= bit;
        let d0_lo = (lo_w & 0xff) as usize;
        let d0_hi = (hi_w & 0xff) as usize;
        let d1_lo = ((lo_w >> 8) & 0xff) as usize;
        let d1_hi = ((hi_w >> 8) & 0xff) as usize;
        let c0 = d0_lo == d0_hi;
        let c1 = d1_lo == d1_hi;
        let t0 = &tables[0];
        let t1 = &tables[1];
        if c0 && c1 {
            let prod = t0[d0_lo] * t1[d1_lo];
            for (quad, w) in slot.quad.iter_mut().zip(weight) {
                quad[0].fmadd(prod, w);
            }
        } else if c0 || c1 {
            let (low, slope) = if c0 {
                let fixed = t0[d0_lo];
                let vl = t1[d1_lo];
                (vl * fixed, (vl + t1[d1_hi]) * fixed)
            } else {
                let fixed = t1[d1_lo];
                let vl = t0[d0_lo];
                (vl * fixed, (vl + t0[d0_hi]) * fixed)
            };
            for (quad, w) in slot.quad.iter_mut().zip(weight) {
                quad[0].fmadd(low, w);
                quad[1].fmadd(slope, w);
            }
        } else {
            let v0 = t0[d0_lo];
            let v1 = t1[d1_lo];
            let q = factor_quadratic([v0, v0 + t0[d0_hi]], [v1, v1 + t1[d1_hi]]);
            for (quad, w) in slot.quad.iter_mut().zip(weight) {
                quad[0].fmadd(q[0], w);
                quad[1].fmadd(q[1], w);
                quad[2].fmadd(q[2], w);
            }
        }
    }

    fn flush_block(&mut self, block: &mut BlockSums, n: usize, at_one: [bool; RAM_TERMS]) {
        let mut mask = self.dirty;
        if mask == 0 {
            return;
        }
        self.dirty = 0;
        macro_rules! flush_at {
            ($n:literal) => {
                while mask != 0 {
                    let idx = mask.trailing_zeros() as usize;
                    mask &= mask - 1;
                    let slot = &mut self.slots[idx];
                    flush_ram_pair_quad::<$n>(
                        block,
                        &mut slot.quad,
                        &slot.p_high,
                        slot.p_high_at_one,
                        at_one,
                    );
                }
            };
        }
        match n {
            0 => flush_at!(0),
            1 => flush_at!(1),
            2 => flush_at!(2),
            3 => flush_at!(3),
            4 => flush_at!(4),
            5 => flush_at!(5),
            6 => flush_at!(6),
            7 => flush_at!(7),
            8 => flush_at!(8),
            9 => flush_at!(9),
            _ => flush_at!(10),
        }
    }
}

#[inline(always)]
#[expect(
    clippy::too_many_arguments,
    reason = "inner tile kernel keeps digit-run state in registers"
)]
fn ram_digit_tile<const D: usize, const N: usize, const S: usize>(
    block: &mut BlockSums,
    run: &mut DigitRamRun,
    high_run: &mut DigitRamHighRun,
    high_cache: &mut DigitRamHighCache,
    pair_table: &mut DigitRamPairTable,
    bytes: &[u8],
    tables: &[Vec<F128>],
    weights: [&[F128]; RAM_TERMS],
    at_one: [bool; RAM_TERMS],
    mut mirror: Option<MirrorTile<'_>>,
) {
    let t0 = &tables[0];
    let t1 = &tables[1];
    for (i, (&w0, &w1)) in weights[0].iter().zip(weights[1].iter()).enumerate() {
        let weight = [w0, w1];
        let base = 2 * i * D;
        let lo_w = load_word::<D>(&bytes[base..]);
        let hi_w = load_word::<D>(&bytes[base + D..]);
        if let Some(mirror) = &mut mirror {
            mirror.add::<D>(i, lo_w, hi_w);
        }
        if lo_w == hi_w {
            if !run.active || run.word != lo_w {
                run.flush(&mut block.quadratic);
                let lo0 = t0[(lo_w & 0xff) as usize];
                let lo1 = t1[((lo_w >> 8) & 0xff) as usize];
                run.product = if D > 2 {
                    lo0 * lo1 * high_cache.product::<D>(lo_w >> 16, tables)
                } else {
                    lo0 * lo1
                };
                run.word = lo_w;
                run.active = true;
            }
            run.weights[0] += weight[0];
            run.weights[1] += weight[1];
            continue;
        }
        let lo_hi = lo_w >> 16;
        if D > 2 && lo_hi == (hi_w >> 16) {
            if !high_run.active || high_run.high_word != lo_hi {
                high_run.flush(&mut block.quadratic);
                high_run.product = high_cache.product::<D>(lo_hi, tables);
                high_run.high_word = lo_hi;
                high_run.active = true;
            }
            let d0_lo = (lo_w & 0xff) as usize;
            let d0_hi = (hi_w & 0xff) as usize;
            let d1_lo = ((lo_w >> 8) & 0xff) as usize;
            let d1_hi = ((hi_w >> 8) & 0xff) as usize;
            let c0 = d0_lo == d0_hi;
            let c1 = d1_lo == d1_hi;
            if c0 || c1 {
                let (low, slope) = if c0 {
                    let fixed = t0[d0_lo];
                    let vl = t1[d1_lo];
                    (vl * fixed, (vl + t1[d1_hi]) * fixed)
                } else {
                    let fixed = t1[d1_lo];
                    let vl = t0[d0_lo];
                    (vl * fixed, (vl + t0[d0_hi]) * fixed)
                };
                for (quad, w) in high_run.quadratic.iter_mut().zip(weight) {
                    quad[0].fmadd(low, w);
                    quad[1].fmadd(slope, w);
                }
            } else {
                let v0 = t0[d0_lo];
                let v1 = t1[d1_lo];
                let q = factor_quadratic([v0, v0 + t0[d0_hi]], [v1, v1 + t1[d1_hi]]);
                for (quad, w) in high_run.quadratic.iter_mut().zip(weight) {
                    quad[0].fmadd(q[0], w);
                    quad[1].fmadd(q[1], w);
                    quad[2].fmadd(q[2], w);
                }
            }
            continue;
        }
        if D > 2 {
            pair_table.accumulate::<D, N, S>(block, lo_w, hi_w, tables, weight, at_one);
            continue;
        }
        let d0_lo = (lo_w & 0xff) as usize;
        let d0_hi = (hi_w & 0xff) as usize;
        let d1_lo = ((lo_w >> 8) & 0xff) as usize;
        let d1_hi = ((hi_w >> 8) & 0xff) as usize;
        let v0 = t0[d0_lo];
        let v0_hi = t0[d0_hi];
        let v1 = t1[d1_lo];
        let v1_hi = t1[d1_hi];
        let q = factor_quadratic([v0, v0 + v0_hi], [v1, v1 + v1_hi]);
        for (sums, w) in block.ram.iter_mut().zip(weight) {
            sums[0].fmadd(q[0], w);
            if q[2] != ZERO {
                sums[1].fmadd(q[2], w);
            }
        }
        if at_one.contains(&true) {
            let high = v0_hi * v1_hi;
            for ((sum, w), _) in block
                .at_one
                .iter_mut()
                .zip(weight)
                .zip(at_one)
                .filter(|(_, need)| *need)
            {
                sum.fmadd(high, w);
            }
        }
    }
}

struct MirrorTile<'a> {
    digits: &'a ChunkDigits,
    pairs: &'a [Vec<F128>],
    base: usize,
    leading: &'a mut [F128],
}

impl MirrorTile<'_> {
    // Equal digits have zero leading coefficient. Read the differing bytes
    // directly from the two address words already packed for the product.
    #[inline(always)]
    fn add<const D: usize>(&mut self, row: usize, lo: u128, hi: u128) {
        for word in 0..D.div_ceil(8) {
            let a = (lo >> (64 * word)) as u64;
            let b = (hi >> (64 * word)) as u64;
            let mut diff = a ^ b;
            while diff != 0 {
                let shift = diff.trailing_zeros() & !7;
                diff &= !(0xff_u64 << shift);
                let col = self.base + 8 * word + (shift as usize / 8);
                if let Some((k, width)) = self.digits.chunk_mirror(col) {
                    let dl = ((a >> shift) & 0xff) as usize;
                    let dh = ((b >> shift) & 0xff) as usize;
                    self.leading[row] += self.pairs[k][(dl << width) | dh];
                }
            }
        }
    }
}

/// Runs round 0 directly over packed `u8` digits when `d_bc` and `d_ram` fit in `2..=12`.
#[inline(never)]
#[expect(
    clippy::too_many_arguments,
    reason = "round-0 block driver mirrors Rows::blocks inputs directly"
)]
pub(super) fn run_blocks(
    sums: &mut ChunkSums,
    first: &FirstRound,
    branches: &LazyRaBranches<F128, ChunkDigits>,
    weights: &RoundWeights<'_>,
    blocks: Range<usize>,
    prefix: usize,
    block_len: usize,
    d_bc: usize,
    d_ram: usize,
    ram_eq: [&GruenSplitEqPolynomial<F128>; RAM_TERMS],
    mirror_eq: &GruenSplitEqPolynomial<F128>,
    mode: MirrorRound<'_>,
    at_one: [bool; RAM_TERMS],
) {
    let digits = branches.source();
    let tables = branches.tables();
    let (bc_all, _) = digits.group_bytes(0);
    let (ram_all, _) = digits.group_bytes(1);
    let (pos_all, pos_cols) = digits.group_bytes(2);
    let bc_tables = &tables[..d_bc];
    let ram_tables = &tables[d_bc..d_bc + d_ram];
    let pair_tables = first.tables();
    let do_mirror = matches!(mode, MirrorRound::First);
    let mut tile_weights = [[ZERO; 2]; FIRST_TILE];
    let mut bc_run1 = DigitBytecodeRun1::default();
    let mut bc_run = DigitBytecodeRun::default();
    let mut ram_high_cache = DigitRamHighCache::default();
    let mut ram_pair_table = Box::<DigitRamPairTable>::default();

    for block in blocks {
        let block_start = block * block_len;
        let block_end = (block_start + block_len).min(prefix);
        let block_weights = weights.block(block);
        let mut block_sums = BlockSums::default();
        let mut ram_run = DigitRamRun::default();
        let mut ram_high_run = DigitRamHighRun::default();
        let mut row = block_start;
        while row < block_end {
            let len = (block_end - row).min(FIRST_TILE);
            let w_tile = &mut tile_weights[..len];
            let offset = row - block_start;
            block_weights.fill_tile(offset, w_tile);

            let mut leading = [ZERO; FIRST_TILE];
            let lead = &mut leading[..len];
            let bc_slice = &bc_all[2 * row * d_bc..2 * (row + len) * d_bc];
            macro_rules! dispatch_bc {
                ($d:literal, $n:literal, $s:literal) => {
                    bytecode_digit_tile::<$d, $n, $s>(
                        &mut sums.bytecode,
                        &mut bc_run1,
                        &mut bc_run,
                        bc_slice,
                        bc_tables,
                        w_tile,
                        do_mirror.then_some(MirrorTile {
                            digits,
                            pairs: pair_tables,
                            base: 0,
                            leading: lead,
                        }),
                    )
                };
            }
            match d_bc {
                2 => dispatch_bc!(2, 1, 9),
                3 => dispatch_bc!(3, 2, 9),
                4 => dispatch_bc!(4, 3, 9),
                5 => dispatch_bc!(5, 4, 9),
                6 => dispatch_bc!(6, 5, 9),
                7 => dispatch_bc!(7, 6, 9),
                8 => dispatch_bc!(8, 7, 9),
                9 => dispatch_bc!(9, 8, 13),
                10 => dispatch_bc!(10, 9, 13),
                11 => dispatch_bc!(11, 10, 13),
                _ => dispatch_bc!(12, 11, 13),
            }

            let ram_slice = &ram_all[2 * row * d_ram..2 * (row + len) * d_ram];
            let inner = offset..offset + len;
            let ram_w = ram_eq.map(|eq| &eq.e_in_current()[inner.clone()]);
            macro_rules! dispatch_ram {
                ($d:literal, $n:literal, $s:literal) => {
                    ram_digit_tile::<$d, $n, $s>(
                        &mut block_sums,
                        &mut ram_run,
                        &mut ram_high_run,
                        &mut ram_high_cache,
                        &mut ram_pair_table,
                        ram_slice,
                        ram_tables,
                        ram_w,
                        at_one,
                        do_mirror.then_some(MirrorTile {
                            digits,
                            pairs: pair_tables,
                            base: d_bc,
                            leading: lead,
                        }),
                    )
                };
            }
            match d_ram {
                2 => dispatch_ram!(2, 0, 8),
                3 => dispatch_ram!(3, 1, 8),
                4 => dispatch_ram!(4, 2, 8),
                5 => dispatch_ram!(5, 3, 8),
                6 => dispatch_ram!(6, 4, 8),
                7 => dispatch_ram!(7, 5, 8),
                8 => dispatch_ram!(8, 6, 8),
                9 => dispatch_ram!(9, 7, 12),
                10 => dispatch_ram!(10, 8, 12),
                11 => dispatch_ram!(11, 9, 12),
                _ => dispatch_ram!(12, 10, 12),
            }

            if do_mirror {
                if pos_cols > 0 {
                    let pos_slice = &pos_all[2 * row * pos_cols..2 * (row + len) * pos_cols];
                    for (out, pair) in lead.iter_mut().zip(pos_slice.chunks_exact(2 * pos_cols)) {
                        let (lo, hi) = pair.split_at(pos_cols);
                        for (c, (&dl, &dh)) in lo.iter().zip(hi).enumerate() {
                            if dl != dh {
                                if let Some((k, width)) = digits.chunk_mirror(d_bc + d_ram + c) {
                                    *out += pair_tables[k]
                                        [(usize::from(dl) << width) | usize::from(dh)];
                                }
                            }
                        }
                    }
                }
                let mirror_w = &mirror_eq.e_in_current()[inner];
                for (&value, &weight) in lead.iter().zip(mirror_w) {
                    if value != ZERO {
                        block_sums.mirror[1].fmadd(value, weight);
                    }
                }
            }
            row += len;
        }
        ram_run.flush(&mut block_sums.quadratic);
        ram_high_run.flush(&mut block_sums.quadratic);
        ram_pair_table.flush_block(&mut block_sums, d_ram.saturating_sub(2), at_one);
        let outer = ram_eq.map(|eq| eq.e_out_current()[block]);
        sums.flush(
            block_sums,
            outer,
            mirror_eq.e_out_current()[block],
            d_ram.saturating_sub(2),
            at_one,
            false,
        );
    }
    bc_run1.flush(&mut sums.bytecode);
    bc_run.flush(&mut sums.bytecode, d_bc - 1);
}
