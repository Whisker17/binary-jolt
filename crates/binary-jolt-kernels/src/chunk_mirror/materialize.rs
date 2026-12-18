//! Grouped-width row-major materialization and paired-branch gathers for mixed-width
//! lazy one-hot selector families.

use super::MirrorDigits;
use crate::round::bind_pair;
use jolt_field::F128;
use jolt_kernel_algorithms::lazy_ra::{
    ChunkIndexSource, LazyBind, LazyFoldedRa, LazyRaError, RetainedMemoryPolicy, DEFAULT_MAX_WIDTH,
};
use jolt_kernel_algorithms::mem::{drop_in_background_thread, purge_retained_memory};
use jolt_utils::unsafe_allocate_zero_vec;
use rayon::prelude::*;
use std::alloc::Layout;

const ZERO: F128 = F128::from_raw(0);
const ONE: F128 = F128::from_raw(1);

/// Maximum base-table length eligible for adjacent-branch pairing (4-bit chunks).
/// A 5-bit chunk (32x32) would expand its paired table 4x and blow cache/budget.
const PAIRED_MAX_STRIDE: usize = 16;
/// Total byte cap across all paired branch tables built for one pass.
const PAIRED_MAX_BYTES: usize = 2 * 1024 * 1024;
/// Minimum rows per paired-state entry to amortize table construction.
const PAIRED_MIN_ROWS_PER_STATE: usize = 16;
/// Minimum rows per parallel Rayon work chunk during row-major materialization.
const ROW_MAJOR_MIN_CHUNK: usize = 256;

/// One column's lookup table at `branches` bound branches.
pub(crate) enum ColumnTable {
    /// Always-present power-of-two digit domain (`stride = 1 << bits <= 16`),
    /// indexed by `pair * (1 << (2 * bits)) + ((lo << bits) | hi)`.
    PairedPow2 {
        bits: u32,
        pair_stride: usize,
        entries: Vec<F128>,
    },
    /// Optional-absence domain (`radix = stride + 1`, `None` encoded as `stride`),
    /// indexed by `pair * (radix * radix) + lo * radix + hi`.
    PairedOptional {
        stride: usize,
        radix: usize,
        pair_stride: usize,
        entries: Vec<F128>,
    },
    /// Direct nonpaired branch table, indexed by `branch * stride + index`.
    Direct { stride: usize, entries: Vec<F128> },
}

impl ColumnTable {
    fn build_paired(
        table: &[F128],
        input_branches: usize,
        branches: usize,
        stride: usize,
        challenge: Option<(F128, F128)>,
        mask: Option<usize>,
        allow_absence: bool,
    ) -> Self {
        let pairs = branches / 2;
        let fill_branch = |branch: usize, dst: &mut [F128; PAIRED_MAX_STRIDE]| {
            let src_branch = branch % input_branches;
            let slice = &table[src_branch * stride..(src_branch + 1) * stride];
            match (challenge, mask) {
                (Some((r, one_r)), Some(m)) => {
                    let scale = if branch < input_branches { one_r } else { r };
                    for d in 0..stride {
                        dst[d] = scale * slice[d ^ m];
                    }
                }
                (Some((r, one_r)), None) => {
                    let scale = if branch < input_branches { one_r } else { r };
                    for d in 0..stride {
                        dst[d] = scale * slice[d];
                    }
                }
                (None, Some(m)) => {
                    for d in 0..stride {
                        dst[d] = slice[d ^ m];
                    }
                }
                (None, None) => dst[..stride].copy_from_slice(slice),
            }
        };
        let mut lo_buf = [ZERO; PAIRED_MAX_STRIDE];
        let mut hi_buf = [ZERO; PAIRED_MAX_STRIDE];
        if !allow_absence && stride.is_power_of_two() {
            let bits = stride.trailing_zeros();
            let pair_stride = stride * stride;
            let mut entries = Vec::with_capacity(pairs * pair_stride);
            for pair in 0..pairs {
                fill_branch(2 * pair, &mut lo_buf);
                fill_branch(2 * pair + 1, &mut hi_buf);
                for &lo in &lo_buf[..stride] {
                    for &hi in &hi_buf[..stride] {
                        entries.push(lo + hi);
                    }
                }
            }
            Self::PairedPow2 {
                bits,
                pair_stride,
                entries,
            }
        } else {
            let radix = stride + 1;
            let pair_stride = radix * radix;
            let mut entries = Vec::with_capacity(pairs * pair_stride);
            for pair in 0..pairs {
                fill_branch(2 * pair, &mut lo_buf);
                fill_branch(2 * pair + 1, &mut hi_buf);
                for lo in lo_buf[..stride].iter().copied().chain([ZERO]) {
                    for hi in hi_buf[..stride].iter().copied().chain([ZERO]) {
                        entries.push(lo + hi);
                    }
                }
            }
            Self::PairedOptional {
                stride,
                radix,
                pair_stride,
                entries,
            }
        }
    }

    fn build_direct(
        table: &[F128],
        input_branches: usize,
        stride: usize,
        challenge: Option<(F128, F128)>,
        mask: Option<usize>,
    ) -> Self {
        let entries = match challenge {
            Some((r, one_r)) => {
                let mut next = Vec::with_capacity(table.len() * 2);
                for scale in [one_r, r] {
                    for branch in 0..input_branches {
                        let slice = &table[branch * stride..(branch + 1) * stride];
                        if let Some(m) = mask {
                            for d in 0..stride {
                                next.push(scale * slice[d ^ m]);
                            }
                        } else {
                            next.extend(slice.iter().map(|&v| scale * v));
                        }
                    }
                }
                next
            }
            None => {
                if let Some(m) = mask {
                    let mut permuted = Vec::with_capacity(table.len());
                    for branch in 0..input_branches {
                        let slice = &table[branch * stride..(branch + 1) * stride];
                        for d in 0..stride {
                            permuted.push(slice[d ^ m]);
                        }
                    }
                    permuted
                } else {
                    table.to_vec()
                }
            }
        };
        Self::Direct { stride, entries }
    }
}

/// Per-column grouped tables for a mixed-width branch set.
pub(crate) struct GroupedBranchTables {
    branches: usize,
    columns: Vec<ColumnTable>,
    any_paired: bool,
}

impl GroupedBranchTables {
    /// Builds grouped tables from already-bound branch tables at `branches`.
    /// When `challenge` is `Some(r)`, doubles each column from `branches / 2`
    /// to `branches` first. `complement_mask(col)` optionally bakes `digit ^ mask`
    /// into column `col`'s table so packed gathers need no per-digit XOR.
    ///
    /// When `challenge` is `None` (lazy read-time pairing), checks eligibility
    /// across all columns before cloning or permuting any table so callers that
    /// discard unpaired groups pay zero allocations.
    pub(crate) fn build(
        tables: &[Vec<F128>],
        branches: usize,
        rows: usize,
        challenge: Option<F128>,
        allow_absence: bool,
        complement_mask: impl Fn(usize) -> Option<usize>,
    ) -> Self {
        let input_branches = if challenge.is_some() {
            branches / 2
        } else {
            branches
        };
        let mut paired_bytes = 0usize;
        let mut any_paired = false;
        let mut plan = Vec::with_capacity(tables.len());
        let can_pair_branches = branches.is_multiple_of(2) && branches >= 2;
        for table in tables {
            let stride = table.len() / input_branches;
            let radix = if !allow_absence && stride.is_power_of_two() {
                stride
            } else {
                stride + 1
            };
            let states = radix.saturating_mul(radix);
            let entry_bytes = (branches / 2)
                .saturating_mul(states)
                .saturating_mul(size_of::<F128>());
            let use_paired = can_pair_branches
                && stride > 0
                && stride <= PAIRED_MAX_STRIDE
                && rows >= PAIRED_MIN_ROWS_PER_STATE.saturating_mul(states)
                && paired_bytes.saturating_add(entry_bytes) <= PAIRED_MAX_BYTES;
            if use_paired {
                paired_bytes += entry_bytes;
                any_paired = true;
            }
            plan.push((stride, use_paired));
        }

        if challenge.is_none() && !any_paired {
            return Self {
                branches,
                columns: Vec::new(),
                any_paired: false,
            };
        }

        let challenge_pair = challenge.map(|r| (r, ONE + r));
        let mut columns = Vec::with_capacity(tables.len());
        for (col, (table, &(stride, use_paired))) in tables.iter().zip(&plan).enumerate() {
            let mask = complement_mask(col);
            let built = if use_paired {
                ColumnTable::build_paired(
                    table,
                    input_branches,
                    branches,
                    stride,
                    challenge_pair,
                    mask,
                    allow_absence,
                )
            } else {
                ColumnTable::build_direct(table, input_branches, stride, challenge_pair, mask)
            };
            columns.push(built);
        }

        Self {
            branches,
            columns,
            any_paired,
        }
    }

    pub(crate) fn branches(&self) -> usize {
        self.branches
    }

    pub(crate) fn columns(&self) -> &[ColumnTable] {
        &self.columns
    }

    pub(crate) fn into_columns(self) -> Vec<ColumnTable> {
        self.columns
    }

    pub(crate) fn any_paired(&self) -> bool {
        self.any_paired
    }
}

/// Source-specific hooks for row-major materialization; defaults handle any
/// [`ChunkIndexSource`] including optional absence and truncated column counts.
pub(crate) trait RowMajorSource: ChunkIndexSource {
    /// Whether `index()` may return `None`. Always-present packed digit sources
    /// return `false` so paired tables omit the cold sentinel slot.
    fn allows_absence(&self) -> bool {
        true
    }

    /// Optional complement mask baked into `column`'s table when packed gathers
    /// read the direct column's raw digit for both direct and flipped columns.
    fn packed_complement_mask(&self, _column: usize) -> Option<usize> {
        None
    }

    /// Materializes `rows` row-major rows of `grouped.columns().len()` columns
    /// into `out` (`out.len() == rows * polys`).
    fn fill_row_major_doubled(&self, grouped: &GroupedBranchTables, rows: usize, out: &mut [F128]) {
        fill_generic_doubled(self, grouped, rows, out);
    }

    /// Materializes `rows` row-major rows by gathering pairs at `width` branches
    /// and binding each pair with `challenge`, without doubling branch tables.
    fn fill_row_major_fused(
        &self,
        tables: &[Vec<F128>],
        width: usize,
        challenge: F128,
        rows: usize,
        out: &mut [F128],
    ) {
        fill_generic_fused(self, tables, width, challenge, rows, out);
    }
}

/// Generic row-major materializer supporting mixed widths, optional absence,
/// truncated column prefixes, and paired/nonpaired column groups.
pub(crate) fn fill_generic_doubled<S: ChunkIndexSource + ?Sized>(
    source: &S,
    grouped: &GroupedBranchTables,
    rows: usize,
    out: &mut [F128],
) {
    let polys = grouped.columns.len();
    if rows == 0 || polys == 0 {
        return;
    }
    let branches = grouped.branches;
    let pairs = branches / 2;
    out.par_chunks_exact_mut(polys)
        .enumerate()
        .with_min_len(ROW_MAJOR_MIN_CHUNK)
        .for_each(|(row, dst)| {
            let base = row * branches;
            for (col, (slot, table)) in dst.iter_mut().zip(&grouped.columns).enumerate() {
                let mut sum = ZERO;
                match table {
                    ColumnTable::PairedPow2 {
                        bits,
                        pair_stride,
                        entries,
                    } => {
                        for pair in 0..pairs {
                            let lo = source.index(col, base + 2 * pair).unwrap_or(0);
                            let hi = source.index(col, base + 2 * pair + 1).unwrap_or(0);
                            sum += entries[pair * pair_stride + ((lo << bits) | hi)];
                        }
                    }
                    ColumnTable::PairedOptional {
                        stride,
                        radix,
                        pair_stride,
                        entries,
                    } => {
                        for pair in 0..pairs {
                            let lo = source.index(col, base + 2 * pair).unwrap_or(*stride);
                            let hi = source.index(col, base + 2 * pair + 1).unwrap_or(*stride);
                            sum += entries[pair * pair_stride + lo * radix + hi];
                        }
                    }
                    ColumnTable::Direct { stride, entries } => {
                        for branch in 0..branches {
                            if let Some(index) = source.index(col, base + branch) {
                                sum += entries[branch * stride + index];
                            }
                        }
                    }
                }
                *slot = sum;
            }
        });
}

/// Generic fused-bind row-major materializer (no branch-table expansion).
pub(crate) fn fill_generic_fused<S: ChunkIndexSource + ?Sized>(
    source: &S,
    tables: &[Vec<F128>],
    width: usize,
    challenge: F128,
    rows: usize,
    out: &mut [F128],
) {
    let polys = tables.len();
    if rows == 0 || polys == 0 {
        return;
    }
    out.par_chunks_exact_mut(polys)
        .enumerate()
        .with_min_len(ROW_MAJOR_MIN_CHUNK)
        .for_each(|(row, dst)| {
            let lo_base = (2 * row) * width;
            let hi_base = (2 * row + 1) * width;
            for (col, (slot, table)) in dst.iter_mut().zip(tables).enumerate() {
                let stride = table.len() / width;
                let mut lo = ZERO;
                let mut hi = ZERO;
                for branch in 0..width {
                    if let Some(index) = source.index(col, lo_base + branch) {
                        lo += table[branch * stride + index];
                    }
                    if let Some(index) = source.index(col, hi_base + branch) {
                        hi += table[branch * stride + index];
                    }
                }
                *slot = bind_pair(lo, hi, challenge);
            }
        });
}

/// Binds `columns` by `challenge`, intercepting the lazy-to-dense materialization
/// boundary so mixed-width families always materialize into row-major
/// [`LazyFoldedRa::Rows`] instead of column-major `LazyRaPrefix`/`LazyRaDense`.
pub(crate) fn bind_lazy_row_major<S: RowMajorSource>(
    columns: &mut LazyFoldedRa<F128, S>,
    challenge: F128,
    policy: RetainedMemoryPolicy,
) -> Result<(), LazyRaError> {
    let step = match columns {
        LazyFoldedRa::Lazy(branches) if branches.factors() == 1 => {
            let cycles = branches.source().cycles();
            let width = branches.width();
            if width >= cycles {
                return columns.bind_with_memory_policy(challenge, policy);
            }
            let plan = LazyBind::new::<F128>(
                width,
                DEFAULT_MAX_WIDTH,
                1,
                cycles,
                branches.tables().iter().map(Vec::len),
            )?;
            if plan == LazyBind::Double {
                None
            } else {
                Some(plan)
            }
        }
        _ => None,
    };

    let Some(plan) = step else {
        return columns.bind_with_memory_policy(challenge, policy);
    };

    // Capture the constant suffix before dropping the lazy branches.
    let tail = columns.tail_values().to_vec();
    let LazyFoldedRa::Lazy(branches) = columns else {
        unreachable!("checked lazy variant above");
    };
    let width = branches.width();
    let next_width = width * 2;
    let source = branches.source();
    let cycles = source.cycles();
    let cycles_after = cycles / next_width;
    let materialized_rows = source
        .constant_suffix_start()
        .div_ceil(next_width)
        .min(cycles_after);
    let polys = branches.tables().len();
    let Some(entries) = materialized_rows
        .checked_mul(polys)
        .filter(|&entries| Layout::array::<F128>(entries).is_ok())
    else {
        return columns.bind_with_memory_policy(challenge, policy);
    };
    let mut values = if entries == 0 {
        Vec::new()
    } else {
        unsafe_allocate_zero_vec(entries)
    };

    match plan {
        LazyBind::Double => unreachable!("handled above"),
        LazyBind::DoubleThenMaterialize => {
            if materialized_rows > 0 {
                let grouped = GroupedBranchTables::build(
                    branches.tables(),
                    next_width,
                    materialized_rows,
                    Some(challenge),
                    source.allows_absence(),
                    |col| source.packed_complement_mask(col),
                );
                source.fill_row_major_doubled(&grouped, materialized_rows, &mut values);
            }
        }
        LazyBind::FusedMaterialize => {
            if materialized_rows > 0 {
                source.fill_row_major_fused(
                    branches.tables(),
                    width,
                    challenge,
                    materialized_rows,
                    &mut values,
                );
            }
        }
    }

    let log_t = cycles.ilog2() as usize;
    let old = std::mem::replace(
        columns,
        LazyFoldedRa::from_rows(values, tail, cycles_after)?,
    );
    drop_in_background_thread(old);
    if policy == RetainedMemoryPolicy::Purge {
        purge_retained_memory(log_t);
    }
    Ok(())
}

/// Evaluates one packed byte-column at `offset` within `columns`-wide `bytes`.
#[inline(always)]
pub(crate) fn eval_single_packed(
    table: &ColumnTable,
    bytes: &[u8],
    columns: usize,
    offset: usize,
    branches: usize,
) -> F128 {
    let mut sum = ZERO;
    match table {
        ColumnTable::PairedPow2 {
            bits,
            pair_stride,
            entries,
        } => {
            for pair in 0..branches / 2 {
                let lo = usize::from(bytes[(2 * pair) * columns + offset]);
                let hi = usize::from(bytes[(2 * pair + 1) * columns + offset]);
                sum += entries[pair * pair_stride + ((lo << bits) | hi)];
            }
        }
        ColumnTable::PairedOptional {
            radix,
            pair_stride,
            entries,
            ..
        } => {
            for pair in 0..branches / 2 {
                let lo = usize::from(bytes[(2 * pair) * columns + offset]);
                let hi = usize::from(bytes[(2 * pair + 1) * columns + offset]);
                sum += entries[pair * pair_stride + lo * radix + hi];
            }
        }
        ColumnTable::Direct { stride, entries } => {
            for branch in 0..branches {
                let digit = usize::from(bytes[branch * columns + offset]);
                sum += entries[branch * stride + digit];
            }
        }
    }
    sum
}

/// Evaluates a `(direct, optional flip)` column pair sharing one packed byte stream
/// whose flipped column already has its complement mask baked into `flip`.
#[inline(always)]
pub(crate) fn eval_pair_packed<const BRANCHES: usize>(
    direct: &ColumnTable,
    flip: Option<&ColumnTable>,
    bytes: &[u8],
    columns: usize,
    offset: usize,
) -> (F128, F128) {
    match (direct, flip) {
        (
            ColumnTable::PairedPow2 {
                bits,
                pair_stride,
                entries: a,
            },
            Some(ColumnTable::PairedPow2 { entries: b, .. }),
        ) => {
            let mut a_sum = ZERO;
            let mut b_sum = ZERO;
            for pair in 0..BRANCHES / 2 {
                let lo = usize::from(bytes[(2 * pair) * columns + offset]);
                let hi = usize::from(bytes[(2 * pair + 1) * columns + offset]);
                let idx = pair * pair_stride + ((lo << bits) | hi);
                a_sum += a[idx];
                b_sum += b[idx];
            }
            (a_sum, b_sum)
        }
        (
            ColumnTable::Direct { stride, entries: a },
            Some(ColumnTable::Direct { entries: b, .. }),
        ) => {
            let mut a_sum = ZERO;
            let mut b_sum = ZERO;
            for branch in 0..BRANCHES {
                let digit = usize::from(bytes[branch * columns + offset]);
                let idx = branch * stride + digit;
                a_sum += a[idx];
                b_sum += b[idx];
            }
            (a_sum, b_sum)
        }
        (direct, Some(flip)) => (
            eval_single_packed(direct, bytes, columns, offset, BRANCHES),
            eval_single_packed(flip, bytes, columns, offset, BRANCHES),
        ),
        (direct, None) => (
            eval_single_packed(direct, bytes, columns, offset, BRANCHES),
            ZERO,
        ),
    }
}

impl MirrorDigits {
    #[inline]
    pub(super) fn gather_grouped_pairs(
        &self,
        grouped: &GroupedBranchTables,
        row: usize,
        out: &mut [(F128, F128)],
    ) {
        let branches = grouped.branches();
        match branches {
            4 => self.gather_grouped_pairs_at::<4>(grouped.columns(), row, out),
            8 => self.gather_grouped_pairs_at::<8>(grouped.columns(), row, out),
            _ => self.gather_grouped_pairs_dyn(grouped.columns(), branches, row, out),
        }
    }

    #[inline(always)]
    fn gather_grouped_pairs_at<const BRANCHES: usize>(
        &self,
        tables: &[ColumnTable],
        row: usize,
        out: &mut [(F128, F128)],
    ) {
        let chunks = self.widths().len();
        let side = BRANCHES * chunks;
        let bytes = &self.bytes[2 * row * side..(2 * row + 2) * side];
        let (lo_bytes, hi_bytes) = bytes.split_at(side);
        for (chunk, (pair_tables, output)) in tables
            .as_chunks::<2>()
            .0
            .iter()
            .zip(out.as_chunks_mut::<2>().0)
            .enumerate()
        {
            let (a_lo, b_lo) = eval_pair_packed::<BRANCHES>(
                &pair_tables[0],
                Some(&pair_tables[1]),
                lo_bytes,
                chunks,
                chunk,
            );
            let (a_hi, b_hi) = eval_pair_packed::<BRANCHES>(
                &pair_tables[0],
                Some(&pair_tables[1]),
                hi_bytes,
                chunks,
                chunk,
            );
            output[0] = (a_lo, a_hi);
            output[1] = (b_lo, b_hi);
        }
        let columns = tables.len().min(out.len());
        if !columns.is_multiple_of(2) {
            let col = columns - 1;
            out[col] = (
                eval_single_packed(&tables[col], lo_bytes, chunks, col / 2, BRANCHES),
                eval_single_packed(&tables[col], hi_bytes, chunks, col / 2, BRANCHES),
            );
        }
    }

    fn gather_grouped_pairs_dyn(
        &self,
        tables: &[ColumnTable],
        branches: usize,
        row: usize,
        out: &mut [(F128, F128)],
    ) {
        let chunks = self.widths().len();
        let side = branches * chunks;
        let bytes = &self.bytes[2 * row * side..(2 * row + 2) * side];
        let (lo_bytes, hi_bytes) = bytes.split_at(side);
        let columns = tables.len().min(out.len());
        for (col, (table, slot)) in tables[..columns]
            .iter()
            .zip(&mut out[..columns])
            .enumerate()
        {
            *slot = (
                eval_single_packed(table, lo_bytes, chunks, col / 2, branches),
                eval_single_packed(table, hi_bytes, chunks, col / 2, branches),
            );
        }
    }

    #[inline(always)]
    fn fill_rows_const<const BRANCHES: usize>(&self, tables: &[ColumnTable], out: &mut [F128]) {
        let chunks = self.widths().len();
        let polys = tables.len();
        let span = BRANCHES * chunks;
        out.par_chunks_exact_mut(polys)
            .enumerate()
            .with_min_len(ROW_MAJOR_MIN_CHUNK)
            .for_each(|(row, dst)| {
                let bytes = &self.bytes[row * span..(row + 1) * span];
                for (chunk, (pair_tables, output)) in tables
                    .as_chunks::<2>()
                    .0
                    .iter()
                    .zip(dst.as_chunks_mut::<2>().0)
                    .enumerate()
                {
                    let (a, b) = eval_pair_packed::<BRANCHES>(
                        &pair_tables[0],
                        Some(&pair_tables[1]),
                        bytes,
                        chunks,
                        chunk,
                    );
                    output[0] = a;
                    output[1] = b;
                }
                if !polys.is_multiple_of(2) {
                    let col = polys - 1;
                    dst[col] = eval_single_packed(&tables[col], bytes, chunks, col / 2, BRANCHES);
                }
            });
    }
}

impl RowMajorSource for MirrorDigits {
    fn allows_absence(&self) -> bool {
        false
    }

    fn packed_complement_mask(&self, column: usize) -> Option<usize> {
        (!column.is_multiple_of(2)).then(|| self.complement_mask(column / 2))
    }

    fn fill_row_major_doubled(&self, grouped: &GroupedBranchTables, rows: usize, out: &mut [F128]) {
        if rows == 0 || grouped.columns().is_empty() {
            return;
        }
        let tables = grouped.columns();
        match grouped.branches() {
            2 => self.fill_rows_const::<2>(tables, out),
            4 => self.fill_rows_const::<4>(tables, out),
            8 => self.fill_rows_const::<8>(tables, out),
            16 => self.fill_rows_const::<16>(tables, out),
            branches => {
                let chunks = self.widths().len();
                let polys = tables.len();
                let span = branches * chunks;
                out.par_chunks_exact_mut(polys)
                    .enumerate()
                    .with_min_len(ROW_MAJOR_MIN_CHUNK)
                    .for_each(|(row, dst)| {
                        let bytes = &self.bytes[row * span..(row + 1) * span];
                        for (col, (table, slot)) in tables.iter().zip(dst.iter_mut()).enumerate() {
                            *slot = eval_single_packed(table, bytes, chunks, col / 2, branches);
                        }
                    });
            }
        }
    }

    fn fill_row_major_fused(
        &self,
        tables: &[Vec<F128>],
        width: usize,
        challenge: F128,
        rows: usize,
        out: &mut [F128],
    ) {
        let polys = tables.len();
        if rows == 0 || polys == 0 {
            return;
        }
        out.par_chunks_exact_mut(polys)
            .enumerate()
            .with_min_len(ROW_MAJOR_MIN_CHUNK)
            .for_each_init(
                || vec![(ZERO, ZERO); polys],
                |pairs, (row, dst)| {
                    let _ = self.gather_pairs(tables, width, row, pairs);
                    for (slot, &(lo, hi)) in dst.iter_mut().zip(pairs.iter()) {
                        *slot = bind_pair(lo, hi, challenge);
                    }
                },
            );
    }
}
