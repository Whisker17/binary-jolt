//! Fused strided in-place AoS `[F128; 8]` selector storage and verified
//! constant-tail tracking for `router.cycles`.

use super::{
    router_table_error, AdditiveBits, DenseRoundPlan, Recipe, RoundSums, SourceLayout,
    WeightedRecipe, WeightedRoles, ZERO,
};
use crate::fold::DenseFoldPlan;
use crate::round::bind_pair;
use crate::source::OptionalGroup;
use jolt_field::{Zero, F128};
use jolt_kernel_algorithms::lazy_ra::{
    ChunkIndexSource, LazyFoldedRa, LazyRaBranches, LazyRaError, RoundReader,
};
use jolt_sumcheck::SumcheckError;
use jolt_utils::unsafe_allocate_zero_vec;
use rayon::prelude::*;
use std::ops::Add;

#[repr(transparent)]
#[derive(Clone, Copy)]
pub(super) struct AosRow(pub(super) [F128; 8]);

impl Add for AosRow {
    type Output = Self;
    fn add(self, other: Self) -> Self {
        Self(std::array::from_fn(|i| self.0[i] + other.0[i]))
    }
}

impl Zero for AosRow {
    fn zero() -> Self {
        Self([ZERO; 8])
    }
    fn is_zero(&self) -> bool {
        self.0.iter().all(|&v| v == ZERO)
    }
}

/// Verified constant suffix across all participating sources, selector columns,
/// and active additive flags. Every row `>= start` in the current domain holds
/// the exact values stored here (and stays constant with the same values after
/// every low-to-high bind, advancing `start = start.div_ceil(2)`).
#[derive(Clone, Debug)]
pub(super) struct ConstantTail {
    pub(super) start: usize,
    pub(super) sources: Vec<F128>,
    pub(super) selectors: [F128; 8],
    pub(super) selector_count: usize,
    pub(super) additive: Option<F128>,
}

impl ConstantTail {
    /// Constant values for each shape as a `[lo, lo + hi] = [v, 0]` pair.
    pub(super) fn source_pairs(&self) -> Vec<[F128; 2]> {
        self.sources.iter().map(|&v| [v, ZERO]).collect()
    }

    /// Constant selector values as `(lo, hi) = (v, v)` pairs.
    pub(super) fn selector_pairs(&self) -> [(F128, F128); 8] {
        std::array::from_fn(|c| {
            let v = if c < self.selector_count {
                self.selectors[c]
            } else {
                ZERO
            };
            (v, v)
        })
    }

    /// Evaluates the single constant pair's weighted constant `q(0) = q(1) = q(2) = q(3)`
    /// (on a constant pair every slope is zero, so `q_inf = 0`).
    pub(super) fn weighted_constant(
        &self,
        roles: &WeightedRoles,
        additive_active: Option<usize>,
    ) -> F128 {
        let sources = self.source_pairs();
        let selectors = self.selector_pairs();
        let mut val = roles.nodes_with::<false, false>(&sources, &selectors)[0];
        if let (Some(shape), Some(add)) = (additive_active, self.additive) {
            if add != ZERO {
                val += self.sources[shape] * add;
            }
        }
        val
    }

    /// Adds the verified constant-tail contribution for `total_tail_weight` into `sums`.
    pub(super) fn apply_round_sums<const GROUP: bool, const SINGULAR: bool>(
        &self,
        total_tail_weight: F128,
        weighted: Option<&WeightedRecipe>,
        recipe: &Recipe,
        active_add_shape: Option<usize>,
        sums: &mut [RoundSums],
    ) {
        if GROUP {
            if let Some(weighted) = weighted {
                let c = self.weighted_constant(&weighted.roles, active_add_shape);
                let add = total_tail_weight * c;
                sums[0].nodes[0] += add;
                sums[0].nodes[2] += add;
                sums[0].nodes[3] += add;
                if SINGULAR {
                    *sums[0].endpoint.get_or_insert(ZERO) += add;
                }
            }
        } else {
            for (shape, (cols, &degree)) in recipe.columns.iter().zip(&recipe.degrees).enumerate() {
                let mut sel = F128::from_raw(1);
                for &col in cols {
                    sel *= self.selectors[col];
                }
                if active_add_shape == Some(shape) {
                    sel += self.additive.unwrap_or(ZERO);
                }
                let add = total_tail_weight * self.sources[shape] * sel;
                sums[shape].nodes[0] += add;
                for node in 2..degree {
                    sums[shape].nodes[node] += add;
                }
                if SINGULAR {
                    *sums[shape].endpoint.get_or_insert(ZERO) += add;
                }
            }
        }
    }
}

/// Computes the equality weight sum over the constant tail pairs `[live_pairs..chunk_pairs)`
/// within one chunk.
#[inline]
pub(super) fn chunk_tail_weight(
    chunk_pair_start: usize,
    live_pairs: usize,
    chunk_pairs: usize,
    block_len: usize,
    inner_weights: &[F128],
    outer_weights: &[F128],
    e_in_sum: F128,
) -> F128 {
    let mut weight = ZERO;
    let first_block = chunk_pair_start / block_len;
    let partial_block = live_pairs / block_len;
    let partial_offset = live_pairs % block_len;
    let full_start = if partial_offset != 0 {
        let rem: F128 = inner_weights[partial_offset..].iter().copied().sum();
        weight += outer_weights[first_block + partial_block] * rem;
        partial_block + 1
    } else {
        partial_block
    };
    let total_blocks = chunk_pairs / block_len;
    if full_start < total_blocks {
        let outer_sum: F128 = outer_weights[first_block + full_start..first_block + total_blocks]
            .iter()
            .copied()
            .sum();
        weight += outer_sum * e_in_sum;
    }
    weight
}

/// Per-chunk constant-tail clamping state for in-place reads and binds.
#[derive(Clone, Copy)]
pub(super) struct ChunkTail {
    pub(super) pre: usize,
    pub(super) post: usize,
    pub(super) selectors: [F128; 8],
    pub(super) additive: F128,
}

#[inline(always)]
pub(super) fn read_source_pair<const BIND: bool>(
    values: &mut [F128],
    local_pair: usize,
    challenge: F128,
    local_tail_pre: usize,
    tail_val: F128,
) -> [F128; 2] {
    if BIND {
        let s = 4 * local_pair;
        if s + 3 < local_tail_pre {
            DenseRoundPlan::pair::<true>(values, local_pair, challenge)
        } else {
            let at = |i: usize| {
                if i < local_tail_pre {
                    values[i]
                } else {
                    tail_val
                }
            };
            let lo = bind_pair(at(s), at(s + 1), challenge);
            let hi = bind_pair(at(s + 2), at(s + 3), challenge);
            values[2 * local_pair] = lo;
            values[2 * local_pair + 1] = hi;
            [lo, hi]
        }
    } else {
        let s = 2 * local_pair;
        if s + 1 < local_tail_pre {
            DenseRoundPlan::pair::<false>(values, local_pair, challenge)
        } else {
            let lo = if s < local_tail_pre {
                values[s]
            } else {
                tail_val
            };
            let hi = if s + 1 < local_tail_pre {
                values[s + 1]
            } else {
                tail_val
            };
            [lo, hi]
        }
    }
}

#[inline(always)]
pub(super) fn read_aos_pair(
    rows: &mut [AosRow],
    cols: usize,
    bind_cols: bool,
    local_pair: usize,
    challenge: F128,
    tail: ChunkTail,
    out: &mut [(F128, F128); 8],
) {
    if bind_cols {
        let s = 4 * local_pair;
        let (r0, r1, r2, r3) = if s + 3 < tail.pre {
            (rows[s].0, rows[s + 1].0, rows[s + 2].0, rows[s + 3].0)
        } else {
            let at = |i: usize| {
                if i < tail.pre {
                    rows[i].0
                } else {
                    tail.selectors
                }
            };
            (at(s), at(s + 1), at(s + 2), at(s + 3))
        };
        #[cfg(all(
            any(
                target_arch = "x86_64",
                all(target_arch = "aarch64", target_feature = "aes")
            ),
            not(feature = "binary-mul-count")
        ))]
        if cols >= 4 {
            let mut lo = crate::simd::bind(r0, r1, challenge);
            let mut hi = crate::simd::bind(r2, r3, challenge);
            lo[cols..].fill(ZERO);
            hi[cols..].fill(ZERO);
            for c in 0..cols {
                out[c] = (lo[c], hi[c]);
            }
            rows[2 * local_pair] = AosRow(lo);
            rows[2 * local_pair + 1] = AosRow(hi);
            return;
        }
        let mut lo = [ZERO; 8];
        let mut hi = [ZERO; 8];
        for c in 0..cols {
            let v0 = if r0[c] == r1[c] {
                r0[c]
            } else {
                bind_pair(r0[c], r1[c], challenge)
            };
            let v1 = if r2[c] == r3[c] {
                r2[c]
            } else {
                bind_pair(r2[c], r3[c], challenge)
            };
            lo[c] = v0;
            hi[c] = v1;
            out[c] = (v0, v1);
        }
        rows[2 * local_pair] = AosRow(lo);
        rows[2 * local_pair + 1] = AosRow(hi);
    } else {
        let s = 2 * local_pair;
        let r0 = if s < tail.post {
            rows[s].0
        } else {
            tail.selectors
        };
        let r1 = if s + 1 < tail.post {
            rows[s + 1].0
        } else {
            tail.selectors
        };
        for c in 0..cols {
            out[c] = (r0[c], r1[c]);
        }
    }
}

#[inline(always)]
pub(super) fn read_dense_additive_pair(
    values: &mut [F128],
    bind_add: bool,
    local_pair: usize,
    challenge: F128,
    tail: ChunkTail,
) -> (F128, F128) {
    let [lo, hi] = if bind_add {
        read_source_pair::<true>(values, local_pair, challenge, tail.pre, tail.additive)
    } else {
        read_source_pair::<false>(values, local_pair, challenge, tail.post, tail.additive)
    };
    (lo, hi)
}

/// Scans backwards from `cycles - 1` in parallel exponential windows to find the
/// verified start of a constant suffix in `OptionalGroup`, distinguishing
/// terminal stalls from continuation `PAD` automatically.
pub(super) fn selector_tail_start(group: &OptionalGroup) -> usize {
    let cycles = group.cycles();
    if cycles < 128 {
        return cycles;
    }
    let cols = group.num_columns();
    if cols == 0 {
        return 0;
    }
    let bytes = group.bytes();
    let last = cycles - 1;
    let last_row = &bytes[last * cols..(last + 1) * cols];
    if &bytes[(last - 1) * cols..last * cols] != last_row {
        return cycles;
    }
    let scan_chunk = |start: usize, end: usize| -> Option<usize> {
        let slice = &bytes[start * cols..end * cols];
        if cols == 8 {
            let expected = u64::from_ne_bytes([
                last_row[0],
                last_row[1],
                last_row[2],
                last_row[3],
                last_row[4],
                last_row[5],
                last_row[6],
                last_row[7],
            ]);
            let (rows, _) = slice.as_chunks::<8>();
            rows.iter()
                .rposition(|r| u64::from_ne_bytes(*r) != expected)
                .map(|i| start + i + 1)
        } else {
            slice
                .chunks_exact(cols)
                .rposition(|row| row != last_row)
                .map(|i| start + i + 1)
        }
    };
    let row_eq = |cycle: usize| &bytes[cycle * cols..(cycle + 1) * cols] == last_row;
    let mut step = 1_usize;
    let mut lo = 0_usize;
    let mut hi = last - 1;
    while step < last {
        let probe = last - 1 - step;
        if !row_eq(probe) {
            lo = probe;
            break;
        }
        hi = probe;
        step <<= 1;
    }
    let guess = if !row_eq(lo) {
        let mut l = lo;
        let mut r = hi;
        while l + 1 < r {
            let mid = l + (r - l) / 2;
            if row_eq(mid) {
                r = mid;
            } else {
                l = mid;
            }
        }
        r
    } else {
        0
    };
    if cycles - guess < 64 {
        return cycles;
    }

    const CHUNK: usize = 16384;
    let span = last - guess;
    let chunk_count = span.div_ceil(CHUNK);
    let found = if chunk_count <= 1 {
        scan_chunk(guess, last)
    } else {
        (0..chunk_count)
            .into_par_iter()
            .map(|i| {
                let cs = guess + i * CHUNK;
                let ce = (cs + CHUNK).min(last);
                scan_chunk(cs, ce)
            })
            .reduce(|| None, Ord::max)
    };
    found.unwrap_or(guess)
}

/// Scans backwards from `cycles - 1` to find the verified start of a constant
/// suffix in `AdditiveBits` (distinguishing continuation `PAD` where exit flags
/// flip to `true` from terminal stalls where they stay `false`).
pub(super) fn additive_tail_start(flags: &[bool]) -> usize {
    let cycles = flags.len();
    if cycles < 128 {
        return cycles;
    }
    let last_val = flags[cycles - 1];
    if flags[cycles - 2] != last_val {
        return cycles;
    }
    flags[..cycles - 1]
        .iter()
        .rposition(|&v| v != last_val)
        .map_or(0, |i| i + 1)
}

/// Scans backwards from `cycles - 1` across dense source tables.
pub(super) fn dense_sources_tail(tables: &[Vec<F128>]) -> (usize, Option<Vec<F128>>) {
    let Some(first) = tables.first() else {
        return (0, None);
    };
    let cycles = first.len();
    if cycles < 128 {
        return (cycles, None);
    }
    let last = cycles - 1;
    let last_vals: Vec<F128> = tables.iter().map(|t| t[last]).collect();
    let matches = |cycle: usize| tables.iter().zip(&last_vals).all(|(t, &v)| t[cycle] == v);
    if !matches(last - 1) {
        return (cycles, None);
    }
    let mut start = last - 1;
    while start > 0 && matches(start - 1) {
        start -= 1;
    }
    if cycles - start < 64 {
        (cycles, None)
    } else {
        (start, Some(last_vals))
    }
}

/// Pre-padded branch tables for cycle-major zero-skipping gathers in R2/R3
/// (`width` in `4, 8`, `cols <= 8`). Entry `0` of each branch slice is `ZERO`
/// so encoded digits (`0` = absent, `d + 1` = digit `d`) index directly.
pub(super) struct FastLazyGather<'a> {
    opt: &'a OptionalGroup,
    width: usize,
    cols: usize,
    offsets: [usize; 8],
    strides: [usize; 8],
    data: Vec<F128>,
}

impl<'a> FastLazyGather<'a> {
    pub(super) fn new(branches: &'a LazyRaBranches<F128, OptionalGroup>) -> Option<Self> {
        let cols = branches.tables().len();
        let width = branches.width();
        if cols == 0 || cols > 8 || width == 0 {
            return None;
        }
        let mut offsets = [0_usize; 8];
        let mut strides = [0_usize; 8];
        let mut total = 0_usize;
        for (c, table) in branches.tables().iter().enumerate() {
            let stride = table.len() / width;
            let pstride = stride + 1;
            offsets[c] = total;
            strides[c] = pstride;
            total += width * pstride;
        }
        let mut data = vec![ZERO; total];
        for (c, table) in branches.tables().iter().enumerate() {
            let stride = table.len() / width;
            let pstride = strides[c];
            let base = offsets[c];
            for b in 0..width {
                data[base + b * pstride + 1..base + b * pstride + 1 + stride]
                    .copy_from_slice(&table[b * stride..(b + 1) * stride]);
            }
        }
        Some(Self {
            opt: branches.source(),
            width,
            cols,
            offsets,
            strides,
            data,
        })
    }

    #[inline(always)]
    fn sum_half(&self, bytes: &[u8]) -> [F128; 8] {
        let mut acc = [ZERO; 8];
        let cols = self.cols;
        let data = self.data.as_slice();
        if cols == 8 {
            let (rows, _) = bytes.as_chunks::<8>();
            // The canonical layout starts with Variant and both position
            // digits. Padded entry zero also handles absent or reordered factors.
            for (b, row) in rows.iter().enumerate() {
                for c in 0..3 {
                    acc[c] += data[self.offsets[c] + b * self.strides[c] + usize::from(row[c])];
                }
                let mut rest = u64::from_le_bytes(*row) >> 24;
                while rest != 0 {
                    let tz = rest.trailing_zeros() & !7;
                    let c = 3 + (tz >> 3) as usize;
                    let byte = ((rest >> tz) & 0xFF) as usize;
                    acc[c] += data[self.offsets[c] + b * self.strides[c] + byte];
                    rest &= !(0xFF_u64 << tz);
                }
            }
        } else {
            for (b, row) in bytes.chunks_exact(cols).enumerate() {
                for c in 0..cols {
                    let byte = row[c];
                    if byte != 0 {
                        acc[c] += data[self.offsets[c] + b * self.strides[c] + usize::from(byte)];
                    }
                }
            }
        }
        acc
    }

    #[inline(always)]
    pub(super) fn lo_hi_all(&self, pair: usize, out: &mut [(F128, F128); 8]) {
        let half_bytes = self.width * self.cols;
        let base = 2 * pair * half_bytes;
        let slice = &self.opt.bytes()[base..base + 2 * half_bytes];
        let (lo_bytes, hi_bytes) = slice.split_at(half_bytes);
        let lo = self.sum_half(lo_bytes);
        let hi = if lo_bytes == hi_bytes {
            lo
        } else {
            self.sum_half(hi_bytes)
        };
        for c in 0..self.cols {
            out[c] = (lo[c], hi[c]);
        }
    }
}

/// AoS `[F128; 8]` bank for up to 8 materialized selector columns.
/// Aligned chunk-for-chunk with `CycleTables::sources` and bound in place
/// inside `accumulate` without SoA allocations.
pub(super) struct AosColumns {
    pub(super) rows: Vec<AosRow>,
    pub(super) cols: usize,
    pub(super) layout: SourceLayout,
}

impl AosColumns {
    /// Materializes `branches` (width 8, `cols <= 8`) bound by `challenge`
    /// directly into contiguous AoS `[F128; 8]` rows, pre-scaling branch
    /// tables by `(1 + challenge)` and `challenge` so the per-row loop performs
    /// zero field multiplications, and skipping any verified constant tail.
    fn materialize(
        branches: &LazyRaBranches<F128, OptionalGroup>,
        challenge: F128,
        new_domain: usize,
        _chunk_rows: usize,
        materialize_len: usize,
    ) -> Result<Self, LazyRaError> {
        let cols = branches.tables().len();
        debug_assert!(cols <= 8);
        let mut rows: Vec<AosRow> = unsafe_allocate_zero_vec(new_domain);
        let limit = materialize_len.min(new_domain);
        let tables = branches.tables();
        let width = branches.width();
        let source = branches.source();
        let one_plus_r = F128::from_raw(1) + challenge;
        let span = 2 * width;
        let mut offsets = [0_usize; 8];
        let mut strides = [0_usize; 8];
        let mut total = 0_usize;
        for (c, table) in tables.iter().enumerate() {
            let stride = table.len() / width;
            let pstride = stride + 1;
            offsets[c] = total;
            strides[c] = pstride;
            total += span * pstride;
        }
        let mut scaled = vec![ZERO; total];
        for (c, table) in tables.iter().enumerate() {
            let stride = table.len() / width;
            let pstride = strides[c];
            let base = offsets[c];
            let (lo_half, hi_half) =
                scaled[base..base + span * pstride].split_at_mut(width * pstride);
            for b in 0..width {
                let src = &table[b * stride..(b + 1) * stride];
                let lo_dst = &mut lo_half[b * pstride + 1..b * pstride + 1 + stride];
                let hi_dst = &mut hi_half[b * pstride + 1..b * pstride + 1 + stride];
                for ((lo, hi), &v) in lo_dst.iter_mut().zip(hi_dst.iter_mut()).zip(src) {
                    *lo = one_plus_r * v;
                    *hi = challenge * v;
                }
            }
        }
        let opt_bytes = source.bytes();
        let row_bytes = span * cols;
        let threads = rayon::current_num_threads().max(1);
        let mat_chunk = (limit / (threads * 8)).clamp(512, 4096);
        let gather = FastLazyGather {
            opt: source,
            width: span,
            cols,
            offsets,
            strides,
            data: scaled,
        };
        rows[..limit]
            .par_chunks_mut(mat_chunk)
            .enumerate()
            .for_each(|(chunk, out)| {
                let start = chunk * mat_chunk;
                for (offset, dst) in out.iter_mut().enumerate() {
                    let base = (start + offset) * row_bytes;
                    let slice = &opt_bytes[base..base + row_bytes];
                    *dst = AosRow(gather.sum_half(slice));
                }
            });
        Ok(Self {
            rows,
            cols,
            layout: SourceLayout::Dense,
        })
    }

    pub(super) fn compact_with_plan(
        &mut self,
        plan: DenseRoundPlan,
        compact_now: bool,
    ) -> Result<(), SumcheckError<F128>> {
        let plan = if compact_now {
            plan.compact_now()
        } else {
            plan
        };
        if matches!(plan.next_layout(), SourceLayout::Dense) {
            if let Ok(fold) = DenseFoldPlan::new(self.rows.len(), plan.stride(), plan.prefix(), 1) {
                fold.compact(&mut self.rows)
                    .map_err(SumcheckError::backend)?;
            }
        }
        self.layout = plan.next_layout();
        Ok(())
    }
}

/// Selector storage: lazy branch tables for early rounds (R0..R3) or >8
/// columns, transitioning to fused in-place AoS `[F128; 8]` at R4.
pub(super) enum SelectorColumns {
    Lazy(LazyFoldedRa<F128, OptionalGroup>),
    Aos(AosColumns),
}

impl SelectorColumns {
    pub(super) fn new(lazy: LazyFoldedRa<F128, OptionalGroup>) -> Self {
        Self::Lazy(lazy)
    }

    pub(super) fn num_polys(&self) -> usize {
        match self {
            Self::Lazy(lazy) => lazy.num_polys(),
            Self::Aos(aos) => aos.cols,
        }
    }

    pub(super) fn is_lazy(&self) -> bool {
        matches!(self, Self::Lazy(LazyFoldedRa::Lazy(_)))
    }

    pub(super) fn try_scale_initial_polynomials(
        &mut self,
        scales: &[(usize, F128)],
    ) -> Result<bool, LazyRaError> {
        match self {
            Self::Lazy(lazy) => lazy.try_scale_initial_polynomials(scales),
            Self::Aos(_) => Ok(false),
        }
    }

    pub(super) fn value(&self, col: usize, row: usize) -> Result<F128, LazyRaError> {
        match self {
            Self::Lazy(lazy) => lazy.value(col, row),
            Self::Aos(aos) => Ok(aos.rows[row].0[col]),
        }
    }

    /// Prepares selectors for a round. Returns `true` when `Aos` should be
    /// bound in place fused inside `accumulate`, and `false` when already bound.
    pub(super) fn prepare_round(
        &mut self,
        bind: Option<F128>,
        new_domain: usize,
        chunk_rows: usize,
        tail_post: Option<usize>,
    ) -> Result<bool, LazyRaError> {
        let Some(challenge) = bind else {
            return Ok(false);
        };
        match self {
            Self::Lazy(lazy) => {
                let transition_to_aos = lazy
                    .lazy_branches()
                    .is_ok_and(|b| b.width() == 8 && b.tables().len() <= 8 && new_domain >= 2);
                if transition_to_aos {
                    let branches = lazy.lazy_branches()?;
                    let materialize_len = tail_post.unwrap_or(new_domain);
                    let aos = AosColumns::materialize(
                        branches,
                        challenge,
                        new_domain,
                        chunk_rows,
                        materialize_len,
                    )?;
                    *self = Self::Aos(aos);
                } else {
                    lazy.bind(challenge)?;
                }
                Ok(false)
            }
            Self::Aos(_) => Ok(true),
        }
    }

    pub(super) fn finish_bind(
        &mut self,
        challenge: F128,
        tail: Option<&ConstantTail>,
    ) -> Result<(), LazyRaError> {
        match self {
            Self::Lazy(lazy) => lazy.bind(challenge),
            Self::Aos(aos) => {
                let tail_pre = tail.map_or(usize::MAX, |t| t.start);
                let tail_row = tail.map_or([ZERO; 8], |t| t.selectors);
                let r0 = if tail_pre == 0 {
                    tail_row
                } else {
                    aos.rows[0].0
                };
                let r1 = if tail_pre <= 1 {
                    tail_row
                } else {
                    aos.rows[1].0
                };
                for c in 0..aos.cols {
                    aos.rows[0].0[c] = bind_pair(r0[c], r1[c], challenge);
                }
                Ok(())
            }
        }
    }
}

/// Additive flag column storage: lazy through R3, then in-place strided
/// `Vec<F128>` bound fused inside `accumulate`.
pub(super) enum AdditiveStorage {
    Lazy(LazyFoldedRa<F128, AdditiveBits>),
    Dense {
        values: Vec<F128>,
        layout: SourceLayout,
    },
}

impl AdditiveStorage {
    pub(super) fn new(lazy: LazyFoldedRa<F128, AdditiveBits>) -> Self {
        Self::Lazy(lazy)
    }

    pub(super) fn lazy_branches(&self) -> Option<&LazyRaBranches<F128, AdditiveBits>> {
        match self {
            Self::Lazy(lazy) => lazy.lazy_branches().ok(),
            Self::Dense { .. } => None,
        }
    }

    pub(super) fn try_scale_initial_polynomials(
        &mut self,
        scales: &[(usize, F128)],
    ) -> Result<bool, LazyRaError> {
        match self {
            Self::Lazy(lazy) => lazy.try_scale_initial_polynomials(scales),
            Self::Dense { .. } => Ok(false),
        }
    }

    pub(super) fn value(&self, row: usize) -> Result<F128, LazyRaError> {
        match self {
            Self::Lazy(lazy) => lazy.value(0, row),
            Self::Dense { values, .. } => Ok(values[row]),
        }
    }

    pub(super) fn prepare_round(
        &mut self,
        bind: Option<F128>,
        active: bool,
        new_domain: usize,
        chunk_rows: usize,
        tail_post: Option<usize>,
    ) -> Result<bool, LazyRaError> {
        let Some(challenge) = bind else {
            return Ok(false);
        };
        match self {
            Self::Lazy(lazy) => {
                let transition = active
                    && lazy
                        .lazy_branches()
                        .is_ok_and(|b| b.width() == 8 && new_domain >= 2);
                if transition {
                    let branches = lazy.lazy_branches()?;
                    let mut values: Vec<F128> = unsafe_allocate_zero_vec(new_domain);
                    let limit = tail_post.unwrap_or(new_domain).min(new_domain);
                    let tables = branches.tables();
                    let width = branches.width();
                    let source = branches.source();
                    values[..limit]
                        .par_chunks_mut(chunk_rows.max(1))
                        .enumerate()
                        .try_for_each(|(chunk, out)| {
                            let start = chunk * chunk_rows.max(1);
                            let span = 2 * width;
                            let mut pair = [(ZERO, ZERO); 1];
                            for (offset, dst) in out.iter_mut().enumerate() {
                                let row = start + offset;
                                let base = row * span;
                                if !source.0[base..base + span].iter().any(|&flag| flag) {
                                    continue;
                                }
                                source.gather_pairs(tables, width, row, &mut pair)?;
                                *dst = bind_pair(pair[0].0, pair[0].1, challenge);
                            }
                            Ok::<_, LazyRaError>(())
                        })?;
                    *self = Self::Dense {
                        values,
                        layout: SourceLayout::Dense,
                    };
                } else {
                    lazy.bind(challenge)?;
                }
                Ok(false)
            }
            Self::Dense { .. } => Ok(true),
        }
    }

    pub(super) fn finish_bind(
        &mut self,
        challenge: F128,
        tail: Option<&ConstantTail>,
    ) -> Result<(), LazyRaError> {
        match self {
            Self::Lazy(lazy) => lazy.bind(challenge),
            Self::Dense { values, .. } => {
                let tail_pre = tail.map_or(usize::MAX, |t| t.start);
                let tail_val = tail.and_then(|t| t.additive).unwrap_or(ZERO);
                let v0 = if tail_pre == 0 { tail_val } else { values[0] };
                let v1 = if tail_pre <= 1 { tail_val } else { values[1] };
                values[0] = bind_pair(v0, v1, challenge);
                Ok(())
            }
        }
    }

    pub(super) fn compact_with_plan(
        &mut self,
        plan: DenseRoundPlan,
        compact_now: bool,
    ) -> Result<(), SumcheckError<F128>> {
        let Self::Dense { values, layout } = self else {
            return Ok(());
        };
        let plan = if compact_now {
            plan.compact_now()
        } else {
            plan
        };
        if matches!(plan.next_layout(), SourceLayout::Dense) {
            if let Ok(fold) = DenseFoldPlan::new(values.len(), plan.stride(), plan.prefix(), 1) {
                fold.compact(values).map_err(SumcheckError::backend)?;
            }
        }
        *layout = plan.next_layout();
        Ok(())
    }

    pub(super) fn round_reader(
        &self,
        expected_len: usize,
    ) -> Result<RoundReader<'_, F128, AdditiveBits>, SumcheckError<F128>> {
        match self {
            Self::Lazy(lazy) => lazy
                .round_reader(expected_len, 1)
                .map_err(router_table_error),
            Self::Dense { .. } => Err(SumcheckError::MissingEvaluationSource {
                kind: "dense additive column",
            }),
        }
    }
}
