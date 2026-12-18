//! Early-round (`width == 1` in R0, `width == 2` in R1) algebraic bucketing
//! for `WeightedRecipe` in `router.cycles`.
//!
//! Variant, Branch, and optional Additive source endpoints accumulate into L1D
//! buckets keyed by raw selector/flag tuples before contracting once per
//! occupied bucket per block. Shift, Compare, and Memory skip selector gathers
//! whenever their own factor digits are absent on the pair.

use super::{additive_terms, AdditiveBits, Partial, WeightedRoles, ZERO};
use crate::round::{linear_at_nodes, quadratic, quadratic_at_nodes};
use crate::source::OptionalGroup;
use jolt_field::{Accumulator, F128Accumulator, F128};
use jolt_kernel_algorithms::lazy_ra::{ChunkIndexSource, LazyRaBranches};

const MAX_VAR_BUCKETS: usize = 128;
const MAX_BR_BUCKETS: usize = 256;
const MAX_ADD_BUCKETS: usize = 16;

/// Whether the early-round bucketed specialization applies to this weighted pass.
pub(super) fn can_use_early_buckets(
    roles: &WeightedRoles,
    branches: &LazyRaBranches<F128, OptionalGroup>,
    additive: Option<(usize, &LazyRaBranches<F128, AdditiveBits>)>,
) -> bool {
    let width = branches.width();
    if width != 1 && width != 2 {
        return false;
    }
    if branches.source().num_columns() != 8 {
        return false;
    }
    let cols = roles.columns();
    let tables = branches.tables();
    if tables[cols[0]].len() > MAX_VAR_BUCKETS {
        return false;
    }
    if tables[cols[6]].len() != width || tables[cols[7]].len() != width {
        return false;
    }
    if let Some((_, add)) = additive {
        if add.width() != width || add.tables()[0].len() != width {
            return false;
        }
    }
    true
}

/// Per-worker L1D scratch buffers reused across blocks; only occupied slots are
/// contracted and cleared at the end of each block. AoS layout keeps each
/// bucket's accumulators on a single cache line.
pub(super) struct EarlyScratch {
    var: [[F128; 3]; MAX_VAR_BUCKETS],
    var_occ: [u64; 2],
    br: [[F128; 2]; MAX_BR_BUCKETS],
    br_occ: [u64; 4],
    add: [[F128; 2]; MAX_ADD_BUCKETS],
    add_occ: u16,
}

impl Default for EarlyScratch {
    fn default() -> Self {
        Self {
            var: [[ZERO; 3]; MAX_VAR_BUCKETS],
            var_occ: [0; 2],
            br: [[ZERO; 2]; MAX_BR_BUCKETS],
            br_occ: [0; 4],
            add: [[ZERO; 2]; MAX_ADD_BUCKETS],
            add_occ: 0,
        }
    }
}

/// Cached per-tile `OptionalGroup` rows and `AdditiveBits` keys populated once
/// during mask extraction and reused across `EarlyScratch::push_tile_cached`.
#[derive(Default)]
pub(super) struct TileOptRows {
    rows: [u64; 32],
    any: [u64; 16],
    add_keys: [u8; 16],
    add_any: u8,
    period_masks: Option<[u32; 5]>,
}

impl TileOptRows {
    /// Reads the `OptionalGroup` and optional `AdditiveBits` rows for
    /// `pair_start..pair_start + pair_count` (`2 * WIDTH * pair_count <= 32`)
    /// once into `self` and returns the per-shape row bitmasks.
    #[inline]
    pub(super) fn fill<const WIDTH: usize>(
        &mut self,
        roles: &WeightedRoles,
        opt: &OptionalGroup,
        additive: Option<(usize, &LazyRaBranches<F128, AdditiveBits>)>,
        pair_start: usize,
        pair_count: usize,
    ) -> [u32; 5] {
        debug_assert_eq!(opt.num_columns(), 8);
        debug_assert!(pair_count <= 16 && 2 * WIDTH * pair_count <= 32);
        let cols = roles.columns();
        let sources = roles.sources();
        let active = roles.active();
        let mut masks = [0_u32; 5];
        let stride = 2 * WIDTH;
        let cyc_start = pair_start * stride;
        let (opt_rows, _) = opt.bytes().as_chunks::<8>();
        let count = pair_count * stride;
        for (dst, &src) in self
            .rows
            .iter_mut()
            .zip(&opt_rows[cyc_start..cyc_start + count])
        {
            *dst = u64::from_le_bytes(src);
        }
        self.add_any = 0;
        if let Some((add_shape, add_branches)) = additive {
            let add_src = add_branches.source();
            let mut any_add = 0_u8;
            for p in 0..pair_count {
                let base = cyc_start + p * stride;
                let key = if WIDTH == 1 {
                    let a0 = u8::from(add_src.index(0, base).is_some());
                    let a1 = u8::from(add_src.index(0, base + 1).is_some());
                    a0 | (a1 << 1)
                } else {
                    let a0 = u8::from(add_src.index(0, base).is_some());
                    let a1 = u8::from(add_src.index(0, base + 1).is_some());
                    let a2 = u8::from(add_src.index(0, base + 2).is_some());
                    let a3 = u8::from(add_src.index(0, base + 3).is_some());
                    a0 | (a1 << 1) | (a2 << 2) | (a3 << 3)
                };
                self.add_keys[p] = key;
                if key != 0 {
                    any_add |= key;
                    masks[add_shape] |= 3_u32 << (2 * p);
                }
            }
            self.add_any = any_add;
        }
        let periodic = self.add_any == 0 && count == 32 && self.rows[8..] == self.rows[..24];
        let pairs = if periodic { 8 / stride } else { pair_count };
        for p in 0..pairs {
            let dst = p * stride;
            let mut combined = self.rows[dst] | self.rows[dst + 1];
            if WIDTH == 2 {
                combined |= self.rows[dst + 2] | self.rows[dst + 3];
            }
            self.any[p] = combined;
            if combined == 0 {
                continue;
            }
            let pair_bits = 3_u32 << (2 * p);
            if active[0] && row_byte(combined, cols[0]) != 0 {
                masks[sources[0]] |= pair_bits;
            }
            if row_byte(combined, cols[1]) != 0 {
                if active[3] && row_byte(combined, cols[5]) != 0 {
                    masks[sources[3]] |= pair_bits;
                }
                if row_byte(combined, cols[2]) != 0 {
                    if active[1] && row_byte(combined, cols[3]) != 0 {
                        masks[sources[1]] |= pair_bits;
                    }
                    if active[2] && row_byte(combined, cols[4]) != 0 {
                        masks[sources[2]] |= pair_bits;
                    }
                }
            }
            if active[4] && row_byte(combined, cols[6]) != 0 && row_byte(combined, cols[7]) != 0 {
                masks[sources[4]] |= pair_bits;
            }
        }
        self.period_masks = periodic.then_some(masks);
        if periodic {
            for mask in &mut masks {
                *mask |= *mask << (2 * pairs);
                *mask |= *mask << (4 * pairs);
            }
        }
        masks
    }
}

#[inline(always)]
fn row_byte(row: u64, col: usize) -> u8 {
    (row >> (col << 3)) as u8
}

#[inline(always)]
fn gather_col_w1_fast(table: &[F128], b0: u8, b1: u8) -> (F128, F128) {
    let lo = if b0 != 0 {
        table[usize::from(b0 - 1)]
    } else {
        ZERO
    };
    let hi = if b1 != 0 {
        table[usize::from(b1 - 1)]
    } else {
        ZERO
    };
    (lo, hi)
}

#[inline(always)]
fn gather_col_w2_fast(table: &[F128], b0: u8, b1: u8, b2: u8, b3: u8) -> (F128, F128) {
    let stride = table.len() / 2;
    let mut lo = ZERO;
    if b0 != 0 {
        lo += table[usize::from(b0 - 1)];
    }
    if b1 != 0 {
        lo += table[stride + usize::from(b1 - 1)];
    }
    let mut hi = ZERO;
    if b2 != 0 {
        hi += table[usize::from(b2 - 1)];
    }
    if b3 != 0 {
        hi += table[stride + usize::from(b3 - 1)];
    }
    (lo, hi)
}

#[inline(always)]
fn mask_value_w2(table: &[F128], mask: usize) -> F128 {
    let mut val = ZERO;
    if mask & 1 != 0 {
        val += table[0];
    }
    if mask & 2 != 0 {
        val += table[1];
    }
    val
}

impl EarlyScratch {
    /// Rayon inlines the fold state into every splitter frame; keeping this
    /// out-of-line avoids placing the ~15 KB scratch struct on worker stacks.
    #[inline(never)]
    pub(super) fn boxed() -> Box<Self> {
        Box::default()
    }

    /// Contracts the occupied early buckets for a block and folds `stack_inner`
    /// into `stack_totals` weighted by `outer`.
    #[inline]
    #[expect(
        clippy::too_many_arguments,
        reason = "inlined early-round block flush into stack totals"
    )]
    pub(super) fn flush_into_totals<const SINGULAR: bool>(
        &mut self,
        early_width: usize,
        roles: &WeightedRoles,
        branches: &LazyRaBranches<F128, OptionalGroup>,
        additive: Option<(usize, &LazyRaBranches<F128, AdditiveBits>)>,
        outer: F128,
        stack_inner: &mut [Partial; 5],
        stack_totals: &mut [Partial; 5],
    ) {
        if early_width == 1 {
            self.flush_block::<SINGULAR, 1>(roles, branches, additive, stack_inner);
        } else {
            self.flush_block::<SINGULAR, 2>(roles, branches, additive, stack_inner);
        }
        for (total, inner) in stack_totals[..4].iter_mut().zip(&stack_inner[..4]) {
            let v = inner.0.reduce();
            if v != ZERO {
                total.0.fmadd(v, outer);
            }
        }
        if SINGULAR {
            let v = stack_inner[4].0.reduce();
            if v != ZERO {
                stack_totals[4].0.fmadd(v, outer);
            }
        }
    }

    /// Accumulates one pair's Variant, Branch, Additive, and Shift/Compare/Memory
    /// terms using raw selector digits. `raw_sources[shape]` is `[s0, s1]`
    /// (raw endpoints, not `[s0, s0 + s1]`).
    #[inline]
    #[expect(
        clippy::too_many_arguments,
        reason = "inlined early-round inner-loop kernel with fixed stack tables"
    )]
    pub(super) fn push_pair<const SINGULAR: bool, const WIDTH: usize>(
        &mut self,
        roles: &WeightedRoles,
        branches: &LazyRaBranches<F128, OptionalGroup>,
        additive: Option<(usize, &LazyRaBranches<F128, AdditiveBits>)>,
        pair: usize,
        weight: F128,
        raw_sources: &[[F128; 2]; 5],
        inner: &mut [Partial; 5],
    ) {
        let (rows, _) = branches.source().bytes().as_chunks::<8>();
        let (r0, r1, r2, r3, any) = if WIDTH == 1 {
            let base = 2 * pair;
            let r0 = u64::from_le_bytes(rows[base]);
            let r1 = u64::from_le_bytes(rows[base + 1]);
            (r0, r1, 0_u64, 0_u64, r0 | r1)
        } else {
            let base = 4 * pair;
            let r0 = u64::from_le_bytes(rows[base]);
            let r1 = u64::from_le_bytes(rows[base + 1]);
            let r2 = u64::from_le_bytes(rows[base + 2]);
            let r3 = u64::from_le_bytes(rows[base + 3]);
            (r0, r1, r2, r3, r0 | r1 | r2 | r3)
        };
        let (add_shape, add_key) = match additive {
            Some((shape, add_branches)) => {
                let add_src = add_branches.source();
                let key = if WIDTH == 1 {
                    let a0 = u8::from(add_src.index(0, 2 * pair).is_some());
                    let a1 = u8::from(add_src.index(0, 2 * pair + 1).is_some());
                    a0 | (a1 << 1)
                } else {
                    let base = 4 * pair;
                    let a0 = u8::from(add_src.index(0, base).is_some());
                    let a1 = u8::from(add_src.index(0, base + 1).is_some());
                    let a2 = u8::from(add_src.index(0, base + 2).is_some());
                    let a3 = u8::from(add_src.index(0, base + 3).is_some());
                    a0 | (a1 << 1) | (a2 << 2) | (a3 << 3)
                };
                (Some(shape), key)
            }
            None => (None, 0),
        };
        self.push_pair_rows::<SINGULAR, WIDTH>(
            roles,
            branches.tables(),
            add_shape,
            add_key,
            (r0, r1, r2, r3, any),
            weight,
            |s| raw_sources[s],
            inner,
        );
    }

    /// Accumulates an entire tile of pairs from pre-cached `TileOptRows` and
    /// L1D `tile_out` buffers without re-reading `OptionalGroup` or `AdditiveBits`.
    #[inline]
    #[expect(
        clippy::too_many_arguments,
        reason = "inlined early-round tiled inner-loop kernel with pre-cached selector rows"
    )]
    pub(super) fn push_tile_cached<const SINGULAR: bool, const WIDTH: usize, const TILE: usize>(
        &mut self,
        roles: &WeightedRoles,
        branches: &LazyRaBranches<F128, OptionalGroup>,
        add_shape: Option<usize>,
        cached: &TileOptRows,
        weights: &[F128],
        tile_out: &mut [[F128; TILE]; 5],
        inner: &mut [Partial; 5],
    ) {
        let tables = branches.tables();
        let active_add = if cached.add_any != 0 { add_shape } else { None };
        let stride = 2 * WIDTH;
        // Identical selectors make each node linear in the source pair.
        // Contract only the live rows, after the caller has cached the original tile.
        let weights = if let Some(masks) = cached.period_masks {
            let pairs = 8 / stride;
            for (values, mut mask) in tile_out.iter_mut().zip(masks) {
                while mask != 0 {
                    let row = mask.trailing_zeros() as usize;
                    mask &= mask - 1;
                    let mut sum = F128Accumulator::default();
                    for period in 0..4 {
                        let i = row + period * 2 * pairs;
                        sum.fmadd(weights[i / 2], values[i]);
                    }
                    values[row] = sum.reduce();
                }
            }
            &[F128::from_raw(1); 4][..pairs]
        } else {
            weights
        };
        for (local_p, &weight) in weights.iter().enumerate() {
            let any = cached.any[local_p];
            let add_key = if active_add.is_some() {
                cached.add_keys[local_p]
            } else {
                0
            };
            if any == 0 && add_key == 0 {
                continue;
            }
            let base = local_p * stride;
            let (r0, r1, r2, r3) = if WIDTH == 1 {
                (cached.rows[base], cached.rows[base + 1], 0_u64, 0_u64)
            } else {
                (
                    cached.rows[base],
                    cached.rows[base + 1],
                    cached.rows[base + 2],
                    cached.rows[base + 3],
                )
            };
            let row = 2 * local_p;
            self.push_pair_rows::<SINGULAR, WIDTH>(
                roles,
                tables,
                active_add,
                add_key,
                (r0, r1, r2, r3, any),
                weight,
                |s| [tile_out[s][row], tile_out[s][row + 1]],
                inner,
            );
        }
    }

    #[inline(always)]
    #[expect(
        clippy::too_many_arguments,
        reason = "inlined early-round inner-loop kernel with pre-loaded selector words"
    )]
    fn push_pair_rows<const SINGULAR: bool, const WIDTH: usize>(
        &mut self,
        roles: &WeightedRoles,
        tables: &[Vec<F128>],
        add_shape: Option<usize>,
        add_key: u8,
        (r0, r1, r2, r3, any): (u64, u64, u64, u64, u64),
        weight: F128,
        source_at: impl Fn(usize) -> [F128; 2],
        inner: &mut [Partial; 5],
    ) {
        let cols = roles.columns();
        let sources = roles.sources();
        let active = roles.active();

        // 1. Variant role (role 0): bucket raw endpoints by branch-digit slot.
        if active[0] && row_byte(any, cols[0]) != 0 {
            let [s0, s1] = source_at(sources[0]);
            let col = cols[0];
            let ws0 = weight * s0;
            let ws1 = weight * s1;
            if WIDTH == 1 {
                let b0 = row_byte(r0, col);
                let b1 = row_byte(r1, col);
                if b0 == b1 {
                    let v = usize::from(b0 - 1);
                    self.var_occ[v >> 6] |= 1_u64 << (v & 63);
                    let slot = &mut self.var[v];
                    slot[0] += ws0;
                    slot[1] += ws1;
                    slot[2] += ws0 + ws1;
                } else {
                    if b0 != 0 {
                        let v = usize::from(b0 - 1);
                        self.var_occ[v >> 6] |= 1_u64 << (v & 63);
                        let slot = &mut self.var[v];
                        slot[0] += ws0;
                        slot[2] += ws1;
                    }
                    if b1 != 0 {
                        let v = usize::from(b1 - 1);
                        self.var_occ[v >> 6] |= 1_u64 << (v & 63);
                        let slot = &mut self.var[v];
                        slot[1] += ws1;
                        slot[2] += ws0;
                    }
                }
            } else {
                let stride = tables[col].len() / 2;
                let b00 = row_byte(r0, col);
                let b01 = row_byte(r1, col);
                let b10 = row_byte(r2, col);
                let b11 = row_byte(r3, col);
                if b00 != 0 {
                    let v = usize::from(b00 - 1);
                    self.var_occ[v >> 6] |= 1_u64 << (v & 63);
                    let slot = &mut self.var[v];
                    slot[0] += ws0;
                    slot[2] += ws1;
                }
                if b01 != 0 {
                    let v = stride + usize::from(b01 - 1);
                    self.var_occ[v >> 6] |= 1_u64 << (v & 63);
                    let slot = &mut self.var[v];
                    slot[0] += ws0;
                    slot[2] += ws1;
                }
                if b10 != 0 {
                    let v = usize::from(b10 - 1);
                    self.var_occ[v >> 6] |= 1_u64 << (v & 63);
                    let slot = &mut self.var[v];
                    slot[1] += ws1;
                    slot[2] += ws0;
                }
                if b11 != 0 {
                    let v = stride + usize::from(b11 - 1);
                    self.var_occ[v >> 6] |= 1_u64 << (v & 63);
                    let slot = &mut self.var[v];
                    slot[1] += ws1;
                    slot[2] += ws0;
                }
            }
        }

        // 2. Branch role (role 4): bucket raw endpoints by raw (branch, should_branch) bit tuple.
        if active[4] && row_byte(any, cols[6]) != 0 && row_byte(any, cols[7]) != 0 {
            let (c6, c7) = (cols[6], cols[7]);
            let key = if WIDTH == 1 {
                let b0 = usize::from(row_byte(r0, c6) != 0);
                let b1 = usize::from(row_byte(r1, c6) != 0);
                let sb0 = usize::from(row_byte(r0, c7) != 0);
                let sb1 = usize::from(row_byte(r1, c7) != 0);
                b0 | (b1 << 1) | (sb0 << 2) | (sb1 << 3)
            } else {
                let b_lo =
                    usize::from(row_byte(r0, c6) != 0) | (usize::from(row_byte(r1, c6) != 0) << 1);
                let b_hi =
                    usize::from(row_byte(r2, c6) != 0) | (usize::from(row_byte(r3, c6) != 0) << 1);
                let sb_lo =
                    usize::from(row_byte(r0, c7) != 0) | (usize::from(row_byte(r1, c7) != 0) << 1);
                let sb_hi =
                    usize::from(row_byte(r2, c7) != 0) | (usize::from(row_byte(r3, c7) != 0) << 1);
                b_lo | (b_hi << 2) | (sb_lo << 4) | (sb_hi << 6)
            };
            let [s0, s1] = source_at(sources[4]);
            self.br_occ[key >> 6] |= 1_u64 << (key & 63);
            let slot = &mut self.br[key];
            slot[0] += weight * s0;
            slot[1] += weight * s1;
        }

        // 3. Additive column (optional exit flag): bucket raw endpoints by flag tuple.
        if let Some(add_shape) = add_shape {
            if add_key != 0 {
                let key = usize::from(add_key);
                let [s0, s1] = source_at(add_shape);
                self.add_occ |= 1_u16 << key;
                let slot = &mut self.add[key];
                slot[0] += weight * s0;
                slot[1] += weight * s1;
            }
        }

        // 4. Shift (role 1), Compare (role 2), Memory (role 3): test `any`
        // register first so absent pairs skip all F128 table gathers.
        if row_byte(any, cols[1]) == 0 {
            return;
        }
        let has_shift = active[1] && row_byte(any, cols[3]) != 0;
        let has_cmp = active[2] && row_byte(any, cols[4]) != 0;
        let has_mem = active[3] && row_byte(any, cols[5]) != 0;
        if !(has_shift || has_cmp || has_mem) {
            return;
        }
        let has_p1 = (has_shift || has_cmp) && row_byte(any, cols[2]) != 0;
        if !has_p1 && !has_mem {
            return;
        }
        let gather = |col: usize| -> (F128, F128) {
            if WIDTH == 1 {
                gather_col_w1_fast(&tables[col], row_byte(r0, col), row_byte(r1, col))
            } else {
                gather_col_w2_fast(
                    &tables[col],
                    row_byte(r0, col),
                    row_byte(r1, col),
                    row_byte(r2, col),
                    row_byte(r3, col),
                )
            }
        };
        let shift_pair = if has_p1 && has_shift {
            gather(cols[3])
        } else {
            (ZERO, ZERO)
        };
        let cmp_pair = if has_p1 && has_cmp {
            gather(cols[4])
        } else {
            (ZERO, ZERO)
        };
        let mem_pair = if has_mem {
            gather(cols[5])
        } else {
            (ZERO, ZERO)
        };
        let p0_pair = gather(cols[1]);
        let p1_pair = if shift_pair != (ZERO, ZERO) || cmp_pair != (ZERO, ZERO) {
            gather(cols[2])
        } else {
            (ZERO, ZERO)
        };
        let shift_on = shift_pair != (ZERO, ZERO);
        let cmp_on = cmp_pair != (ZERO, ZERO);
        let mem_on = mem_pair != (ZERO, ZERO);
        if !(shift_on || cmp_on || mem_on) || p0_pair == (ZERO, ZERO) {
            return;
        }
        let f1 = [p0_pair.0, p0_pair.0 + p0_pair.1];
        let mut cubic = [ZERO; 4];
        let mut trio_present = false;
        if (shift_on || cmp_on) && p1_pair != (ZERO, ZERO) {
            trio_present = true;
            let mut trio = [ZERO; 3];
            if shift_on {
                let [s0, s1] = source_at(sources[1]);
                let f3 = [shift_pair.0, shift_pair.0 + shift_pair.1];
                let term = quadratic([s0, s0 + s1], f3);
                trio[0] += term[0];
                trio[1] += term[1];
                trio[2] += term[2];
            }
            if cmp_on {
                let [s0, s1] = source_at(sources[2]);
                let f4 = [cmp_pair.0, cmp_pair.0 + cmp_pair.1];
                let term = quadratic([s0, s0 + s1], f4);
                trio[0] += term[0];
                trio[1] += term[1];
                trio[2] += term[2];
            }
            let f2 = [p1_pair.0, p1_pair.0 + p1_pair.1];
            let nodes = quadratic_at_nodes(trio);
            let p1 = linear_at_nodes(f2);
            cubic = [
                trio[0] * f2[0],
                trio[2] * f2[1],
                nodes[0] * p1[0],
                nodes[1] * p1[1],
            ];
        }
        if mem_on {
            let [s0, s1] = source_at(sources[3]);
            let f5 = [mem_pair.0, mem_pair.0 + mem_pair.1];
            let mem = quadratic([s0, s0 + s1], f5);
            let nodes = quadratic_at_nodes(mem);
            cubic[0] += mem[0];
            cubic[2] += nodes[0];
            cubic[3] += nodes[1];
        }
        if trio_present || mem_on {
            // Fold `weight` into the outer linear factor `f1` once so each node
            // accumulates via a single deferred `fmadd` without intermediate reductions.
            let wf0 = if f1[0] == ZERO { ZERO } else { weight * f1[0] };
            let wf1 = if f1[1] == f1[0] {
                wf0
            } else if f1[1] == ZERO {
                ZERO
            } else {
                weight * f1[1]
            };
            let wp0 = linear_at_nodes([wf0, wf1]);
            if cubic[0] != ZERO && wf0 != ZERO {
                inner[0].0.fmadd(cubic[0], wf0);
            }
            if trio_present && cubic[1] != ZERO && wf1 != ZERO {
                inner[1].0.fmadd(cubic[1], wf1);
            }
            if cubic[2] != ZERO && wp0[0] != ZERO {
                inner[2].0.fmadd(cubic[2], wp0[0]);
            }
            if cubic[3] != ZERO && wp0[1] != ZERO {
                inner[3].0.fmadd(cubic[3], wp0[1]);
            }
            if SINGULAR {
                let mut v4 = ZERO;
                if trio_present {
                    let shared = p0_pair.1 * p1_pair.1;
                    if shift_on {
                        v4 += source_at(sources[1])[1] * shift_pair.1 * shared;
                    }
                    if cmp_on {
                        v4 += source_at(sources[2])[1] * cmp_pair.1 * shared;
                    }
                }
                if mem_on {
                    v4 += source_at(sources[3])[1] * mem_pair.1 * p0_pair.1;
                }
                if v4 != ZERO {
                    inner[4].0.fmadd(v4, weight);
                }
            }
        }
    }

    /// Contracts all occupied Variant, Branch, and Additive buckets into `inner`
    /// once at the end of a block, clearing only occupied slots.
    pub(super) fn flush_block<const SINGULAR: bool, const WIDTH: usize>(
        &mut self,
        roles: &WeightedRoles,
        branches: &LazyRaBranches<F128, OptionalGroup>,
        additive: Option<(usize, &LazyRaBranches<F128, AdditiveBits>)>,
        inner: &mut [Partial; 5],
    ) {
        let cols = roles.columns();
        let tables = branches.tables();

        // 1. Contract Variant buckets (degree 2: leading slot 1 stays 0).
        if (self.var_occ[0] | self.var_occ[1]) != 0 {
            let var_table = &tables[cols[0]];
            let mut m00 = F128Accumulator::default();
            let mut m11 = F128Accumulator::default();
            let mut mc = F128Accumulator::default();
            for (word_idx, occ) in self.var_occ.iter_mut().enumerate() {
                let mut bits = *occ;
                *occ = 0;
                while bits != 0 {
                    let bit = bits.trailing_zeros() as usize;
                    bits &= bits - 1;
                    let slot = word_idx * 64 + bit;
                    let t = var_table[slot];
                    let [u0, u1, uc] = self.var[slot];
                    self.var[slot] = [ZERO; 3];
                    if u0 != ZERO {
                        m00.fmadd(t, u0);
                    }
                    if u1 != ZERO {
                        m11.fmadd(t, u1);
                    }
                    if uc != ZERO {
                        mc.fmadd(t, uc);
                    }
                }
            }
            let (m00, m11, mc) = (m00.reduce(), m11.reduce(), mc.reduce());
            let nodes = quadratic_at_nodes([m00, mc, m00 + mc + m11]);
            inner[0].0.add(m00);
            inner[2].0.add(nodes[0]);
            inner[3].0.add(nodes[1]);
            if SINGULAR {
                inner[4].0.add(m11);
            }
        }

        // 2. Contract Branch buckets (degree 3: leading slot 1 stays 0).
        if (self.br_occ[0] | self.br_occ[1] | self.br_occ[2] | self.br_occ[3]) != 0 {
            let t6 = &tables[cols[6]];
            let t7 = &tables[cols[7]];
            for (word_idx, occ) in self.br_occ.iter_mut().enumerate() {
                let mut bits = *occ;
                *occ = 0;
                while bits != 0 {
                    let bit = bits.trailing_zeros() as usize;
                    bits &= bits - 1;
                    let key = word_idx * 64 + bit;
                    let [s0, s1] = self.br[key];
                    self.br[key] = [ZERO; 2];
                    let (f6_lo, f6_hi, f7_lo, f7_hi) = if WIDTH == 1 {
                        (
                            if key & 1 != 0 { t6[0] } else { ZERO },
                            if key & 2 != 0 { t6[0] } else { ZERO },
                            if key & 4 != 0 { t7[0] } else { ZERO },
                            if key & 8 != 0 { t7[0] } else { ZERO },
                        )
                    } else {
                        (
                            mask_value_w2(t6, key & 3),
                            mask_value_w2(t6, (key >> 2) & 3),
                            mask_value_w2(t7, (key >> 4) & 3),
                            mask_value_w2(t7, (key >> 6) & 3),
                        )
                    };
                    let f6 = [f6_lo, f6_lo + f6_hi];
                    let f7 = [f7_lo, f7_lo + f7_hi];
                    let branch = quadratic([s0, s0 + s1], f7);
                    let nodes = quadratic_at_nodes(branch);
                    let kind = linear_at_nodes(f6);
                    if branch[0] != ZERO && f6[0] != ZERO {
                        inner[0].0.fmadd(branch[0], f6[0]);
                    }
                    if nodes[0] != ZERO && kind[0] != ZERO {
                        inner[2].0.fmadd(nodes[0], kind[0]);
                    }
                    if nodes[1] != ZERO && kind[1] != ZERO {
                        inner[3].0.fmadd(nodes[1], kind[1]);
                    }
                    if SINGULAR && s1 != ZERO && f6_hi != ZERO && f7_hi != ZERO {
                        inner[4].0.fmadd(s1, f6_hi * f7_hi);
                    }
                }
            }
        }

        // 3. Contract Additive buckets (degree 2: leading slot 1 stays 0).
        if self.add_occ != 0 {
            if let Some((_, add_branches)) = additive {
                let t_add = &add_branches.tables()[0];
                let mut bits = self.add_occ;
                self.add_occ = 0;
                while bits != 0 {
                    let key = bits.trailing_zeros() as usize;
                    bits &= bits - 1;
                    let [s0, s1] = self.add[key];
                    self.add[key] = [ZERO; 2];
                    let flags = if WIDTH == 1 {
                        (
                            if key & 1 != 0 { t_add[0] } else { ZERO },
                            if key & 2 != 0 { t_add[0] } else { ZERO },
                        )
                    } else {
                        (
                            mask_value_w2(t_add, key & 3),
                            mask_value_w2(t_add, (key >> 2) & 3),
                        )
                    };
                    let terms = additive_terms::<SINGULAR>([s0, s0 + s1], flags, 4);
                    inner[0].0.add(terms[0]);
                    inner[2].0.add(terms[2]);
                    inner[3].0.add(terms[3]);
                    if SINGULAR {
                        inner[4].0.add(terms[4]);
                    }
                }
            }
        }
    }
}

#[cfg(test)]
#[expect(clippy::unwrap_used, reason = "valid synthetic fixtures")]
mod tests {
    use super::{can_use_early_buckets, EarlyScratch, TileOptRows};
    use crate::router::cycle::weighted::WeightedRecipe;
    use crate::router::cycle::{additive_terms, AdditiveBits, Partial, Recipe, ZERO};
    use crate::source::{GroupPlan, OptionalGroup};
    use jolt_field::{Accumulator, F128};
    use jolt_kernel_algorithms::lazy_ra::LazyFoldedRa;
    use jolt_sumcheck::GroupMemberInput;

    // keep: (c) early-round Variant/Branch/Additive bucketing matches WeightedRoles::nodes_with on cross terms, missing digits, and singular q(1)
    #[test]
    fn early_bucketing_matches_weighted_nodes_on_cross_terms_and_missing_digits() {
        for (cycles, flags) in [(16, true), (32, true), (32, false)] {
            check::<1>(cycles, flags);
            check::<2>(cycles, flags);
        }
    }

    fn check<const WIDTH: usize>(cycles: usize, flags: bool) {
        let shape_cols: Vec<Vec<usize>> = vec![
            vec![0],
            vec![1, 2, 3],
            vec![1, 2, 4],
            vec![1, 5],
            vec![6, 7],
        ];
        let recipe = Recipe::new(shape_cols).unwrap();
        let inputs: Vec<_> = (0..5)
            .map(|slot| GroupMemberInput {
                slot,
                coefficient: F128::from_raw((slot as u128 + 2) * 0x101),
                input_claim: ZERO,
            })
            .collect();
        let weighted = WeightedRecipe::new(&recipe, &inputs).unwrap();

        let widths = [3, 2, 2, 1, 1, 1, 0, 0];
        let plan = GroupPlan::new((0..8).collect(), &widths, cycles, 8).unwrap();
        // Exercise missing digits (0), cross terms s=(0,1) f=(1,0), and occupied combinations.
        let mut bytes = vec![0_u8; cycles * 8];
        for c in 0..cycles {
            if c % 2 == 0 {
                bytes[c * 8] = ((c % 7) + 1) as u8;
                bytes[c * 8 + 6] = 1;
                bytes[c * 8 + 7] = 1;
            }
            if c % 3 == 1 {
                bytes[c * 8 + 1] = ((c % 4) + 1) as u8;
                bytes[c * 8 + 2] = ((c % 4) + 1) as u8;
                bytes[c * 8 + 3] = 1;
                bytes[c * 8 + 5] = 2;
            }
            if c == 4 || c == 9 {
                bytes[c * 8 + 4] = 2;
            }
        }
        if cycles == 32 {
            bytes.copy_within(..64, 64);
            bytes.copy_within(..128, 128);
        }
        let group = OptionalGroup::from_bytes(plan, bytes).unwrap();
        let tables: Vec<Vec<F128>> = widths
            .iter()
            .enumerate()
            .map(|(col, &w)| {
                (0..(1_usize << w))
                    .map(|i| F128::from_raw(((col + 1) * 31 + i + 1) as u128))
                    .collect()
            })
            .collect();
        let mut lazy = LazyFoldedRa::try_new(tables, group).unwrap();
        assert!(lazy
            .try_scale_initial_polynomials(&weighted.scales)
            .unwrap());
        let add_flags: Vec<bool> = (0..cycles)
            .map(|c| flags && matches!(c, 0 | 5 | 12))
            .collect();
        let mut add =
            LazyFoldedRa::try_new(vec![vec![F128::from_raw(0x777)]], AdditiveBits(add_flags))
                .unwrap();

        if WIDTH == 2 {
            let r = F128::from_raw(0x1234_5679);
            lazy.bind(r).unwrap();
            add.bind(r).unwrap();
        }
        let pairs = cycles / (2 * WIDTH);
        let branches = lazy.lazy_branches().unwrap();
        let add_branches = add.lazy_branches().unwrap();
        assert!(can_use_early_buckets(
            &weighted.roles,
            branches,
            Some((4, add_branches))
        ));
        let reader = lazy.round_reader(2 * pairs, 8).unwrap();
        let add_reader = add.round_reader(2 * pairs, 1).unwrap();

        let mut expected = [Partial::default(); 5];
        let mut actual = [Partial::default(); 5];
        let mut scratch = EarlyScratch::default();
        let mut tile = [[ZERO; 32]; 5];
        let mut weights = Vec::new();
        let additive = Some((4, add_branches));
        for pair in 0..pairs {
            let weight = F128::from_raw((pair as u128 + 1) * 0x9e37);
            // Force s=(0, 1) on pair 0 to test exact cross term with f=(1, 0).
            let raw_sources: [[F128; 2]; 5] = if pair == 0 {
                [[ZERO, F128::from_raw(1)]; 5]
            } else {
                std::array::from_fn(|s| {
                    [
                        F128::from_raw(((pair * 5 + s) * 13 + 3) as u128),
                        F128::from_raw(((pair * 5 + s) * 17 + 5) as u128),
                    ]
                })
            };
            let mut cached = [(ZERO, ZERO); 8];
            reader.lo_hi_all(pair, &mut cached);
            let slopes = raw_sources.map(|[lo, hi]| [lo, lo + hi]);
            let vals = weighted.roles.nodes_with::<true, true>(&slopes, &cached);
            for (sum, v) in expected.iter_mut().zip(vals) {
                sum.0.fmadd(v, weight);
            }
            let aflags = add_reader.lo_hi(0, pair);
            if aflags != (ZERO, ZERO) {
                let terms = additive_terms::<true>(slopes[4], aflags, 4);
                for (sum, v) in expected.iter_mut().zip(terms) {
                    sum.0.fmadd(v, weight);
                }
            }
            weights.push(weight);
            for (row, values) in tile.iter_mut().zip(raw_sources) {
                row[2 * pair..2 * pair + 2].copy_from_slice(&values);
            }
            scratch.push_pair::<true, WIDTH>(
                &weighted.roles,
                branches,
                additive,
                pair,
                weight,
                &raw_sources,
                &mut actual,
            );
        }
        scratch.flush_block::<true, WIDTH>(&weighted.roles, branches, additive, &mut actual);
        let mut cached = TileOptRows::default();
        let masks = cached.fill::<WIDTH>(&weighted.roles, branches.source(), additive, 0, pairs);
        for (source, mask) in tile.iter_mut().zip(masks) {
            for (i, value) in source.iter_mut().enumerate() {
                if mask & (1 << i) == 0 {
                    *value = ZERO;
                }
            }
        }
        let mut tiled = [Partial::default(); 5];
        scratch.push_tile_cached::<true, WIDTH, 32>(
            &weighted.roles,
            branches,
            Some(4),
            &cached,
            &weights,
            &mut tile,
            &mut tiled,
        );
        scratch.flush_block::<true, WIDTH>(&weighted.roles, branches, additive, &mut tiled);
        assert_eq!(tiled.map(|p| p.0.reduce()), expected.map(|p| p.0.reduce()));
        assert_eq!(
            actual.map(|p| p.0.reduce()),
            expected.map(|p| p.0.reduce()),
            "width={WIDTH}"
        );
    }
}
