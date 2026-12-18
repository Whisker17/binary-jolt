//! Per-row kernels of the walk's lanes over a tile of gathered `(lo, hi)` pairs.
//! Address columns precede the certified flips. A factor is
//! `[lo, lo + hi]`, its value at zero and its slope.

use super::super::host_dense::DenseSums;
use super::super::rounds::{factor_quadratic, nodes, product_points, NODES};
use super::super::{TERM_LANES, ZERO};
use super::MAX_COLUMNS;
use crate::chunk_mirror::MAX_MIRROR_CHUNKS;
use crate::round::{linear_at_nodes, quadratic_at_nodes};
use binary_jolt_arith::MAX_CHUNKS;
use jolt_field::{Accumulator, F128Accumulator, F128};

pub(super) type Pair = (F128, F128);

/// The RAM lane's equality terms.
pub(super) const RAM_TERMS: usize = 2;

/// Cached product of constant high RAM columns `2..D`, reused across rows and blocks.
#[derive(Default)]
pub(super) struct RamHighCache {
    high: Option<[F128; MAX_CHUNKS - 2]>,
    product: F128,
}

impl RamHighCache {
    #[inline(always)]
    fn product<const D: usize>(&mut self, row: &[Pair]) -> F128 {
        let hit = self.high.as_ref().is_some_and(|stored| {
            stored[..D - 2]
                .iter()
                .zip(&row[2..D])
                .all(|(&s, &(lo, _))| s == lo)
        });
        if !hit {
            let mut high = [ZERO; MAX_CHUNKS - 2];
            for (value, &(lo, _)) in high.iter_mut().zip(&row[2..D]) {
                *value = lo;
            }
            self.product = high[1..D - 2]
                .iter()
                .fold(high[0], |product, &value| product * value);
            self.high = Some(high);
        }
        self.product
    }
}

/// Per-chunk `(last_a, last_b, last_a * last_b)` cache for constant mirror rows.
/// `(0, 0, 0)` is an exact identity on entry.
pub(super) struct MirrorChunkCache {
    entries: [(F128, F128, F128); MAX_MIRROR_CHUNKS],
}

impl Default for MirrorChunkCache {
    fn default() -> Self {
        Self {
            entries: [(ZERO, ZERO, ZERO); MAX_MIRROR_CHUNKS],
        }
    }
}

/// Consecutive all-constant mirror rows within one equality block sharing one
/// combined mirror value: their inner weights sum before one multiplication.
#[derive(Default)]
struct MirrorBlockRun {
    value: F128,
    weight: F128,
    active: bool,
}

impl MirrorBlockRun {
    #[inline(always)]
    fn flush(&mut self, mirror: &mut [F128Accumulator; 3], singular: bool) {
        if !self.active {
            return;
        }
        self.active = false;
        let weight = self.weight;
        mirror[0].fmadd(self.value, weight);
        if singular {
            mirror[2].fmadd(self.value, weight);
        }
    }
}

/// RAM rows within one equality block whose high columns `2..D` are constant
/// at the run's values: their quadratic coefficients in columns `0..2`, summed
/// under each RAM term's inner equality weight before one multiplication by
/// the run's high product.
#[derive(Default)]
struct RamHighRun {
    high: Option<[F128; MAX_CHUNKS - 2]>,
    product: F128,
    quadratic: [[F128Accumulator; 3]; RAM_TERMS],
}

impl RamHighRun {
    #[inline(always)]
    fn flush(&mut self, quadratic: &mut [[F128Accumulator; 3]; RAM_TERMS]) {
        if self.high.take().is_none() {
            return;
        }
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

    #[inline(always)]
    fn enter<const D: usize>(
        &mut self,
        high_cache: &mut RamHighCache,
        row: &[Pair],
        quadratic: &mut [[F128Accumulator; 3]; RAM_TERMS],
    ) {
        let hit = self.high.as_ref().is_some_and(|stored| {
            stored[..D - 2]
                .iter()
                .zip(&row[2..D])
                .all(|(&s, &(lo, _))| s == lo)
        });
        if !hit {
            self.flush(quadratic);
            let mut high = [ZERO; MAX_CHUNKS - 2];
            for (value, &(lo, _)) in high.iter_mut().zip(&row[2..D]) {
                *value = lo;
            }
            self.product = high_cache.product::<D>(row);
            self.high = Some(high);
        }
    }
}

/// One equality block's unweighted-by-`e_out` sums of the RAM and mirror lanes.
#[derive(Default)]
pub(super) struct BlockSums {
    pub(super) ram: [[F128Accumulator; MAX_CHUNKS]; RAM_TERMS],
    pub(super) quadratic: [[F128Accumulator; 3]; RAM_TERMS],
    /// The RAM product's high row, `q(1)`, of the rows outside `quadratic`.
    pub(super) at_one: [F128Accumulator; RAM_TERMS],
    run: RamRun,
    high_run: RamHighRun,
    mirror_run: MirrorBlockRun,
    pub(super) mirror: [F128Accumulator; 3],
}

/// One parallel task's sums: the bytecode product's nodes, each equality lane
/// weighted by `e_out`, and per-task constant-chunk caches.
#[derive(Default)]
pub(super) struct ChunkSums {
    pub(super) bytecode: DenseSums,
    pub(super) run1: BytecodeRun1,
    pub(super) run: BytecodeRun,
    pub(super) ram_high: RamHighCache,
    pub(super) mirror_cache: MirrorChunkCache,
    pub(super) ram: [[F128Accumulator; MAX_CHUNKS]; RAM_TERMS],
    /// `q(1)` of each RAM term that reads it, over the prefix.
    pub(super) at_one: [F128Accumulator; RAM_TERMS],
    pub(super) mirror: [F128Accumulator; 3],
}

impl ChunkSums {
    /// Adds `block` at the RAM terms' and the mirror's outer weights. Degree-<=2
    /// RAM products (when `D > 2`) have no leading coefficient: they add to `q(0)`,
    /// the `count` interpolation nodes and, for the terms in `at_one`, `q(1)`.
    pub(super) fn flush(
        &mut self,
        mut block: BlockSums,
        outer: [F128; RAM_TERMS],
        mirror: F128,
        count: usize,
        at_one: [bool; RAM_TERMS],
        mirror_singular: bool,
    ) {
        block.run.flush(&mut block.quadratic);
        block.high_run.flush(&mut block.quadratic);
        block.mirror_run.flush(&mut block.mirror, mirror_singular);
        for term in 0..RAM_TERMS {
            let [c0, c1, c2] = block.quadratic[term].map(Accumulator::reduce);
            let inner = &mut block.ram[term];
            inner[0].add(c0);
            if count > 0 {
                let values = if c2 == ZERO {
                    nodes::<NODES>(c0, c0 + c1, linear_at_nodes([c0, c1]))
                } else {
                    nodes::<NODES>(c0, c0 + c1 + c2, quadratic_at_nodes([c0, c1, c2]))
                };
                for (sum, node) in inner[2..2 + count].iter_mut().zip(values) {
                    sum.add(node);
                }
            }
            for (total, inner) in self.ram[term].iter_mut().zip(inner).take(count + 2) {
                total.fmadd(inner.reduce(), outer[term]);
            }
            if at_one[term] {
                let high = block.at_one[term].reduce() + c0 + c1 + c2;
                self.at_one[term].fmadd(high, outer[term]);
            }
        }
        for (total, inner) in self.mirror.iter_mut().zip(block.mirror) {
            total.fmadd(inner.reduce(), mirror);
        }
    }

    /// Adds `right`'s sums. The caches are per-task scratch and stay as they are.
    pub(super) fn merge(&mut self, right: &Self) {
        let left = self
            .bytecode
            .nodes
            .iter_mut()
            .chain(&mut self.bytecode.quadratic)
            .chain(self.ram.as_flattened_mut())
            .chain(&mut self.at_one)
            .chain(&mut self.mirror);
        let right = right
            .bytecode
            .nodes
            .iter()
            .chain(&right.bytecode.quadratic)
            .chain(right.ram.as_flattened())
            .chain(&right.at_one)
            .chain(&right.mirror);
        for (left, right) in left.zip(right) {
            left.merge(*right);
        }
    }
}

/// Bytecode rows whose high columns `1..D` are constant at the run's values:
/// accumulates `[w0 * v0, w1 * v1, (w0 + w1) * (v0 + v1)]` unreduced and
/// recovers `[q0, q1 = q_at_1 + q0 + q2, q2]` once on flush.
#[derive(Default)]
pub(super) struct BytecodeRun1 {
    high: Option<[F128; MAX_CHUNKS - 1]>,
    product: F128,
    q0: F128Accumulator,
    q_at_1: F128Accumulator,
    q2: F128Accumulator,
}

impl BytecodeRun1 {
    pub(super) fn flush(&mut self, sums: &mut DenseSums) {
        if self.high.take().is_none() {
            return;
        }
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

/// Bytecode rows whose high columns `2..D` are constant at the run's values:
/// their products with the low columns, summed before one multiplication by
/// the run's high product.
#[derive(Default)]
pub(super) struct BytecodeRun {
    high: Option<[F128; MAX_CHUNKS - 2]>,
    product: F128,
    nodes: [F128Accumulator; TERM_LANES],
    quadratic: [F128Accumulator; 3],
}

impl BytecodeRun {
    /// Adds the run to `sums`, whose products have `nodes` interior nodes.
    pub(super) fn flush(&mut self, sums: &mut DenseSums, nodes: usize) {
        if self.high.take().is_none() {
            return;
        }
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

/// RAM rows whose columns are all constant at the run's values: their inner
/// weights, summed before one multiplication by the run's product.
#[derive(Default)]
pub(super) struct RamRun {
    values: Option<[F128; MAX_CHUNKS]>,
    product: F128,
    weights: [F128; RAM_TERMS],
}

impl RamRun {
    fn flush(&mut self, quadratic: &mut [[F128Accumulator; 3]; RAM_TERMS]) {
        if self.values.take().is_none() {
            return;
        }
        for (quad, weight) in quadratic.iter_mut().zip(std::mem::take(&mut self.weights)) {
            quad[0].fmadd(weight, self.product);
        }
    }
}

/// Moves the factors with a nonzero slope of the `D` columns of `row`
/// to `factors[first..]`, and returns their count and the product of the
/// others' constant values.
#[inline(always)]
fn split<const D: usize>(
    row: &[Pair],
    factors: &mut [[F128; 2]],
    first: usize,
) -> (usize, Option<F128>) {
    let mut varying = 0;
    let mut scale = None;
    for &(lo, hi) in row.iter().take(D) {
        let slope = lo + hi;
        if slope == ZERO {
            scale = Some(scale.map_or(lo, |scale| scale * lo));
        } else {
            factors[first + varying] = [lo, slope];
            varying += 1;
        }
    }
    (varying, scale)
}

#[inline(always)]
fn scaled(factor: [F128; 2], scale: Option<F128>) -> [F128; 2] {
    scale.map_or(factor, |scale| [factor[0] * scale, factor[1] * scale])
}

/// The bytecode product `W(X) prod_c A_c(X)` over `D` columns, `N = D - 1`
/// interior nodes in `S >= D + 1` slots: a quadratic in `W` and at most one
/// varying column, else its values at the nodes, with the degree-`D+1`
/// coefficient only when every column varies. Rows with constant high
/// columns join `run`.
#[inline(always)]
pub(super) fn bytecode_tile<const D: usize, const N: usize, const S: usize>(
    sums: &mut DenseSums,
    run1: &mut BytecodeRun1,
    run: &mut BytecodeRun,
    tile: &[[Pair; MAX_COLUMNS]],
    weights: &[[F128; 2]],
) {
    for (row, &[low, high]) in tile.iter().zip(weights) {
        if D == 1 {
            let (lo, hi) = row[0];
            sums.nodes[0].fmadd(low, lo);
            sums.nodes[1].fmadd(low + high, lo + hi);
            continue;
        }
        if D > 2 && (2..D).all(|column| row[column].0 == row[column].1) {
            if row[1].0 == row[1].1 {
                let hit = run1.high.as_ref().is_some_and(|stored| {
                    stored[..D - 1]
                        .iter()
                        .zip(&row[1..D])
                        .all(|(&s, &(lo, _))| s == lo)
                });
                if !hit {
                    let mut high_vals = [ZERO; MAX_CHUNKS - 1];
                    for (value, &(lo, _)) in high_vals.iter_mut().zip(&row[1..D]) {
                        *value = lo;
                    }
                    run1.flush(sums);
                    run1.product = high_vals[1..D - 1]
                        .iter()
                        .fold(high_vals[0], |product, &value| product * value);
                    run1.high = Some(high_vals);
                }
                let (v0, v1) = row[0];
                run1.q0.fmadd(low, v0);
                run1.q_at_1.fmadd(high, v1);
                if v0 != v1 && low != high {
                    run1.q2.fmadd(low + high, v0 + v1);
                }
                continue;
            }
            let weight = [low, low + high];
            let hit = run.high.as_ref().is_some_and(|stored| {
                stored[..D - 2]
                    .iter()
                    .zip(&row[2..D])
                    .all(|(&s, &(lo, _))| s == lo)
            });
            if !hit {
                let mut high = [ZERO; MAX_CHUNKS - 2];
                for (value, &(lo, _)) in high.iter_mut().zip(&row[2..D]) {
                    *value = lo;
                }
                run.flush(sums, N);
                run.product = high[1..D - 2]
                    .iter()
                    .fold(high[0], |product, &value| product * value);
                run.high = Some(high);
            }
            let ((lo, hi), (next_lo, next_hi)) = (row[0], row[1]);
            if lo == hi {
                let q = factor_quadratic(weight, [next_lo, next_lo + next_hi]);
                run.quadratic[0].fmadd(q[0], lo);
                run.quadratic[1].fmadd(q[1], lo);
                if q[2] != ZERO {
                    run.quadratic[2].fmadd(q[2], lo);
                }
            } else {
                let factors = [weight, [lo, lo + hi], [next_lo, next_lo + next_hi]];
                let (left, right, _) = product_points::<N, S>(&factors, 3);
                run.nodes[0].fmadd(left[0], right[0]);
                for i in 2..2 + N {
                    run.nodes[i].fmadd(left[i], right[i]);
                }
            }
            continue;
        }
        let weight = [low, low + high];
        let mut factors = [[ZERO; 2]; S];
        let (varying, scale) = split::<D>(row, &mut factors, 1);
        match varying {
            0 => {
                let scale = scale.unwrap_or(ZERO);
                sums.quadratic[0].fmadd(weight[0], scale);
                sums.quadratic[1].fmadd(weight[1], scale);
            }
            1 => {
                let q = factor_quadratic(weight, factors[1]);
                for (sum, coefficient) in sums.quadratic.iter_mut().zip(q) {
                    match scale {
                        Some(scale) => sum.fmadd(coefficient, scale),
                        None => sum.add(coefficient),
                    }
                }
            }
            _ => {
                factors[0] = scaled(weight, scale);
                let (left, right, _) = product_points::<N, S>(&factors, varying + 1);
                sums.nodes[0].fmadd(left[0], right[0]);
                if varying == D {
                    sums.nodes[1].fmadd(left[1], right[1]);
                }
                for i in 2..2 + N {
                    sums.nodes[i].fmadd(left[i], right[i]);
                }
            }
        }
    }
}

/// The RAM product `prod_c A_c(X)` over `D` columns, `N = D - 2` interior
/// nodes in `S >= D` slots, under each term's inner equality weight: linear
/// products apart, with the degree-`D` coefficient only when every column
/// varies. Constant rows join `run`, and constant high columns `2..D` reuse
/// `high_cache`. The terms in `at_one` also take the product of the high row.
#[inline(always)]
pub(super) fn ram_tile<const D: usize, const N: usize, const S: usize>(
    block: &mut BlockSums,
    high_cache: &mut RamHighCache,
    tile: &[[Pair; MAX_COLUMNS]],
    offset: usize,
    weights: [&[F128]; RAM_TERMS],
    at_one: [bool; RAM_TERMS],
) {
    for (index, row) in tile.iter().enumerate() {
        let row = &row[offset..];
        let weight = weights.map(|weights| weights[index]);
        let high_constant = D > 2 && (2..D).all(|column| row[column].0 == row[column].1);
        if high_constant {
            let ((lo0, hi0), (lo1, hi1)) = (row[0], row[1]);
            let c0 = lo0 == hi0;
            let c1 = lo1 == hi1;
            if c0 && c1 {
                let run = &mut block.run;
                let hit = run.values.as_ref().is_some_and(|stored| {
                    stored[..D]
                        .iter()
                        .zip(&row[..D])
                        .all(|(&s, &(lo, _))| s == lo)
                });
                if !hit {
                    let high_product = high_cache.product::<D>(row);
                    let mut values = [ZERO; MAX_CHUNKS];
                    for (value, &(lo, _)) in values.iter_mut().zip(&row[..D]) {
                        *value = lo;
                    }
                    run.flush(&mut block.quadratic);
                    run.product = lo0 * lo1 * high_product;
                    run.values = Some(values);
                }
                for (sum, weight) in run.weights.iter_mut().zip(weight) {
                    *sum += weight;
                }
                continue;
            }
            block
                .high_run
                .enter::<D>(high_cache, row, &mut block.quadratic);
            if c0 || c1 {
                let (var_lo, var_hi, fixed) = if c0 { (lo1, hi1, lo0) } else { (lo0, hi0, lo1) };
                let low = var_lo * fixed;
                let slope = (var_lo + var_hi) * fixed;
                for (quad, weight) in block.high_run.quadratic.iter_mut().zip(weight) {
                    quad[0].fmadd(low, weight);
                    quad[1].fmadd(slope, weight);
                }
                continue;
            }
            let q = factor_quadratic([lo0, lo0 + hi0], [lo1, lo1 + hi1]);
            for (quad, weight) in block.high_run.quadratic.iter_mut().zip(weight) {
                quad[0].fmadd(q[0], weight);
                quad[1].fmadd(q[1], weight);
                quad[2].fmadd(q[2], weight);
            }
            continue;
        }
        if (0..D).all(|column| row[column].0 == row[column].1) {
            let run = &mut block.run;
            let hit = run.values.as_ref().is_some_and(|stored| {
                stored[..D]
                    .iter()
                    .zip(&row[..D])
                    .all(|(&s, &(lo, _))| s == lo)
            });
            if !hit {
                let mut values = [ZERO; MAX_CHUNKS];
                for (value, &(lo, _)) in values.iter_mut().zip(&row[..D]) {
                    *value = lo;
                }
                run.flush(&mut block.quadratic);
                run.product = values[1..D]
                    .iter()
                    .fold(values[0], |product, &value| product * value);
                run.values = Some(values);
            }
            for (sum, weight) in run.weights.iter_mut().zip(weight) {
                *sum += weight;
            }
            continue;
        }
        let mut factors = [[ZERO; 2]; S];
        let (varying, scale) = split::<D>(row, &mut factors, 0);
        factors[0] = scaled(factors[0], scale);
        if varying == 1 && D > 1 {
            for (quad, weight) in block.quadratic.iter_mut().zip(weight) {
                quad[0].fmadd(factors[0][0], weight);
                quad[1].fmadd(factors[0][1], weight);
            }
            continue;
        }
        if varying == 2 && D > 2 {
            let q = factor_quadratic(factors[0], factors[1]);
            for (quad, weight) in block.quadratic.iter_mut().zip(weight) {
                quad[0].fmadd(q[0], weight);
                quad[1].fmadd(q[1], weight);
                quad[2].fmadd(q[2], weight);
            }
            continue;
        }
        let (left, right, groups) = product_points::<N, S>(&factors, varying);
        let q0 = if groups > 1 {
            left[0] * right[0]
        } else {
            left[0]
        };
        let q1 = if varying == D {
            if groups > 1 {
                left[1] * right[1]
            } else {
                left[1]
            }
        } else {
            ZERO
        };
        let mut q_nodes = [ZERO; N];
        for i in 0..N {
            q_nodes[i] = if groups > 1 {
                left[2 + i] * right[2 + i]
            } else {
                left[2 + i]
            };
        }
        for (sums, weight) in block.ram.iter_mut().zip(weight) {
            sums[0].fmadd(q0, weight);
            if varying == D {
                sums[1].fmadd(q1, weight);
            }
            for (sum, &value) in sums[2..2 + N].iter_mut().zip(&q_nodes) {
                sum.fmadd(value, weight);
            }
        }
        if at_one.contains(&true) {
            let high = (1..D).fold(row[0].1, |product, column| product * row[column].1);
            for ((sum, weight), _) in block
                .at_one
                .iter_mut()
                .zip(weight)
                .zip(at_one)
                .filter(|(_, at_one)| *at_one)
            {
                sum.fmadd(high, weight);
            }
        }
    }
}

/// The mirror's `[q(0), leading coefficient, q(1)]`, the first `SUMS` of them,
/// over the column pairs of `chunks` under the inner equality weights. Each
/// flipped column already carries its chunk's coefficient.
#[inline(always)]
pub(super) fn mirror_tile<const SUMS: usize>(
    block: &mut BlockSums,
    cache: &mut MirrorChunkCache,
    tile: &[[Pair; MAX_COLUMNS]],
    chunks: &[(usize, usize)],
    weights: &[F128],
) {
    for (row, &weight) in tile.iter().zip(weights) {
        let mut sums = [F128Accumulator::default(); SUMS];
        let mut const_sum = ZERO;
        let mut any_varying = false;
        let mut any_slope = false;
        for (slot, &(direct, flip)) in chunks.iter().enumerate() {
            let ((a_lo, a_hi), (b_lo, b_hi)) = (row[direct], row[flip]);
            if a_lo == a_hi {
                if b_lo == b_hi {
                    let cached = &mut cache.entries[slot];
                    if cached.0 != a_lo || cached.1 != b_lo {
                        *cached = (a_lo, b_lo, a_lo * b_lo);
                    }
                    const_sum += cached.2;
                } else {
                    any_varying = true;
                    sums[0].fmadd(a_lo, b_lo);
                    if SUMS == 3 {
                        sums[2].fmadd(a_hi, b_hi);
                    }
                }
            } else {
                any_varying = true;
                sums[0].fmadd(a_lo, b_lo);
                if b_lo != b_hi {
                    any_slope = true;
                    sums[1].fmadd(a_lo + a_hi, b_lo + b_hi);
                }
                if SUMS == 3 {
                    sums[2].fmadd(a_hi, b_hi);
                }
            }
        }
        if !any_varying {
            if block.mirror_run.active && block.mirror_run.value == const_sum {
                block.mirror_run.weight += weight;
            } else {
                block.mirror_run.flush(&mut block.mirror, SUMS == 3);
                block.mirror_run.value = const_sum;
                block.mirror_run.weight = weight;
                block.mirror_run.active = true;
            }
        } else {
            block.mirror[0].fmadd(sums[0].reduce() + const_sum, weight);
            if any_slope {
                block.mirror[1].fmadd(sums[1].reduce(), weight);
            }
            if SUMS == 3 {
                block.mirror[2].fmadd(sums[2].reduce() + const_sum, weight);
            }
        }
    }
}
