use super::banks::BankRecipe;
use super::materialize::phi_bit_mask;
use super::sources::{project_tile_words_with_scratch, TileBucketScratch, ZeroInterval};
use binary_jolt_arith::{family::segments::Rect, BitsRow, LOG_SHEET_COLUMNS, SHEET_COLUMNS};
use binary_jolt_kernels::round::quadratic as pair_quadratic;
use binary_jolt_verifier::points::{eq_index, equality_table, PointsError};
use binary_jolt_verifier::stages::reduce::cycles::family::{
    TensorRead, Window, MAX_TABLE_VARIABLES,
};
use jolt_field::{Accumulator, F128Accumulator, One, Zero, F128};
use jolt_kernels::KernelError;
use jolt_poly::bind_prefix_rows_in_place;
use jolt_sumcheck::SumcheckError;
use rayon::prelude::*;
use std::borrow::Cow;
use std::collections::BTreeMap;
use std::ops::Range;
#[cfg(test)]
use std::sync::atomic::{AtomicUsize, Ordering};

#[derive(Clone, Copy)]
pub(super) enum BankGeometry {
    FoldBoolean,
    Device,
    MOnly,
}

fn is_boolean(point: &[F128]) -> bool {
    point.iter().all(|x| x.is_zero() || *x == F128::one())
}

fn trailing_vertex_bits(suffix: &[Window]) -> Option<usize> {
    matches!(suffix.last(), Some(Window::Vertex(_))).then(|| {
        suffix
            .iter()
            .rev()
            .take_while(|window| matches!(window, Window::Vertex(_)))
            .map(Window::variables)
            .sum()
    })
}

pub(super) struct CompiledRead<'a> {
    pub(super) read: &'a TensorRead,
    table: PublicTable<'a>,
    pub(super) fixed: usize,
    pub(super) point: Vec<F128>,
    pub(super) column_records: Option<(usize, Vec<F128>)>,
    pub(super) slot_bits: usize,
    log_t: usize,
    dynamic_end: Option<usize>,
    fixed_columns: Option<Range<usize>>,
}

impl<'a> CompiledRead<'a> {
    #[cfg(test)]
    pub(super) fn new(read: &'a TensorRead, log_t: usize) -> Option<Self> {
        Self::with_geometry(read, log_t, BankGeometry::FoldBoolean, true)
    }

    pub(super) fn with_geometry(
        read: &'a TensorRead,
        log_t: usize,
        geometry: BankGeometry,
        materialize: bool,
    ) -> Option<Self> {
        let rect = read.rect;
        let column_bits = rect.log_columns as usize;
        let width = 1usize.checked_shl(rect.log_columns)?;
        let height = rect.log_rows as usize;
        let rows = 1u64.checked_shl(rect.log_rows)?;
        let end = rect.row.checked_add(rows - 1)?;
        if column_bits > LOG_SHEET_COLUMNS
            || log_t >= usize::BITS as usize
            || !rect.column.is_multiple_of(width)
            || rect.column.checked_add(width)? > SHEET_COLUMNS
            || !rect.row.is_multiple_of(rows)
            || (height <= log_t && rect.row >> log_t != end >> log_t)
        {
            return None;
        }
        let prefix = read
            .windows
            .iter()
            .rposition(|window| {
                matches!(
                    window,
                    Window::Table(_) | Window::SharedTable(_) | Window::AffineEq { .. }
                )
            })
            .map_or(0, |index| index + 1);
        let windows = &read.windows[..prefix];
        let table = PublicTable::new(windows, materialize)?;
        let mut suffix = &read.windows[prefix..];
        // M advice ends in a dynamic opening point and a fixed Boolean
        // record-window selector; Bigint and empty advice end in fixed
        // `Window::Vertex` selectors. Pointer certificates and tiled binary
        // reads instead place their fixed cell selector before a `PlacedEq`.
        let fixed_tail = match geometry {
            BankGeometry::FoldBoolean => None,
            BankGeometry::MOnly => match suffix {
                [Window::Eq(_), Window::Eq(fixed)] => {
                    if !is_boolean(fixed) {
                        return None;
                    }
                    Some(fixed.len())
                }
                _ => trailing_vertex_bits(suffix),
            },
            BankGeometry::Device => match suffix {
                [Window::Eq(_), Window::Eq(fixed)] if is_boolean(fixed) => Some(fixed.len()),
                _ => trailing_vertex_bits(suffix),
            },
        };
        let mut selector = Vec::new();
        // Only Boolean equality windows before a non-fixed tail become offsets.
        // Dynamic advice points stay factors even when all coordinates are Boolean.
        if prefix != 0 && fixed_tail.is_none() {
            while suffix.len() > 1 {
                let Window::Eq(point) = &suffix[0] else {
                    break;
                };
                if !is_boolean(point) {
                    break;
                }
                selector.extend_from_slice(point);
                suffix = &suffix[1..];
            }
        }
        let mut point = Vec::new();
        for window in suffix {
            match window {
                Window::Eq(values) => point.extend_from_slice(values),
                Window::Vertex(vertex) => point.extend(vertex.coordinates()),
                Window::SharedEq(values) => point.extend_from_slice(values),
                Window::PlacedEq(eq) => point.extend_from_slice(eq.point()),
                Window::Table(_) | Window::SharedTable(_) | Window::AffineEq { .. } => return None,
            }
        }
        let owner_bits = (table.len().ilog2() as usize).checked_add(selector.len())?;
        if owner_bits >= usize::BITS as usize {
            return None;
        }
        let slot_bits = owner_bits.saturating_sub(column_bits);
        let column_record_bits = column_bits.saturating_sub(owner_bits);
        let (column_point, row_point) = point.split_at_checked(column_record_bits)?;
        if slot_bits.checked_add(row_point.len())? != height {
            return None;
        }
        let dynamic_end = match geometry {
            BankGeometry::FoldBoolean => None,
            BankGeometry::Device | BankGeometry::MOnly => {
                Some(row_point.len().saturating_sub(fixed_tail.unwrap_or(0)))
            }
        };
        let fixed_column_bits = fixed_tail.unwrap_or(0).saturating_sub(row_point.len());
        let fixed_columns = (fixed_column_bits != 0).then(|| {
            let free = column_bits - fixed_column_bits;
            let fixed = vertex_offset(&column_point[column_point.len() - fixed_column_bits..]);
            let first = rect.column + ((fixed as usize) << free);
            first..first + (1 << free)
        });
        let column_records = if column_point.is_empty() {
            None
        } else {
            let equalities = if materialize {
                equality_table(column_point).ok()?
            } else {
                Vec::new()
            };
            Some((owner_bits, equalities))
        };
        let fixed = selector.iter().enumerate().fold(0, |bits, (i, value)| {
            bits | (usize::from(*value == F128::one()) << i)
        }) << table.len().ilog2();
        Some(Self {
            read,
            table,
            fixed,
            point: row_point.to_vec(),
            column_records,
            slot_bits,
            log_t,
            dynamic_end,
            fixed_columns,
        })
    }

    pub(super) fn table_len(&self) -> usize {
        self.table.len()
    }

    pub(super) fn coefficient(&self, index: usize) -> F128 {
        self.table.coefficient(index)
    }

    pub(super) fn bank_slot_bits(&self) -> usize {
        self.slot_bits.min(self.log_t)
    }

    pub(super) fn bank_point(&self) -> &[F128] {
        &self.point[..self
            .point
            .len()
            .min(self.log_t.saturating_sub(self.slot_bits))]
    }

    pub(super) fn sheet(&self, rect: Rect) -> Result<(usize, F128), PointsError> {
        let sheet = (rect.row - self.read.rect.row) as usize >> self.log_t;
        let high_slots = self.slot_bits.saturating_sub(self.log_t);
        let slot = sheet & ((1 << high_slots) - 1);
        let weight = eq_index(&self.point[self.bank_point().len()..], sheet >> high_slots)?;
        Ok((slot, weight))
    }

    /// Each bank's rectangle, its folded rectangle and its folded row point. Folding moves the
    /// point's top Boolean coordinates into the rectangle: `eq(p, x)` vanishes off `x_i = p_i`
    /// for a Boolean `p_i`, so a bank whose point is Boolean weighs one row and proves as a
    /// collapsed bank.
    pub(super) fn banks(&self) -> impl Iterator<Item = (Rect, Rect, Vec<F128>)> + '_ {
        let slot_bits = self.bank_slot_bits();
        let point = self.bank_point();
        let kept = self.dynamic_end.map_or_else(
            || {
                point
                    .iter()
                    .rposition(|x| *x != F128::zero() && *x != F128::one())
                    .map_or(0, |index| index + 1)
            },
            |end| end.min(point.len()),
        );
        let offset = vertex_offset(&point[kept..]);
        let log_rows = slot_bits + kept;
        self.bank_rects().filter_map(move |rect| {
            if self.dynamic_end.is_some_and(|end| !self.reaches(rect, end)) {
                return None;
            }
            Some((
                rect,
                Rect {
                    row: rect.row + (offset << log_rows),
                    log_rows: log_rows as u32,
                    ..rect
                },
                point[..kept].to_vec(),
            ))
        })
    }

    fn reaches(&self, rect: Rect, dynamic_end: usize) -> bool {
        if self
            .fixed_columns
            .as_ref()
            .is_some_and(|columns| rect.column + 64 <= columns.start || columns.end <= rect.column)
        {
            return false;
        }
        let local = rect.row - self.read.rect.row;
        let fixed_start = dynamic_end.max(self.bank_point().len());
        let fixed = &self.point[fixed_start..];
        if !fixed.is_empty() && local >> (self.slot_bits + fixed_start) != vertex_offset(fixed) {
            return false;
        }
        if self.slot_bits <= self.log_t {
            return true;
        }
        // A sheet can also lie in the high bits of a pointer's fixed cell selector.
        let width_bits = self.read.rect.log_columns as usize;
        let start = ((local as usize) & ((1 << self.slot_bits) - 1)) << width_bits;
        let end = start + (1 << (self.log_t + width_bits));
        start < self.fixed + self.table.len() && self.fixed < end
    }

    pub(super) fn bank_rects(&self) -> impl Iterator<Item = Rect> + '_ {
        let width = 1 << self.read.rect.log_columns;
        let (first, end) = if self.column_records.is_none() {
            let first = self.read.rect.column + (self.fixed & (width - 1));
            (first, first + self.table.len().min(width))
        } else {
            (self.read.rect.column, self.read.rect.column + width)
        };
        let sheets = 1usize << (self.read.rect.log_rows as usize).saturating_sub(self.log_t);
        (0..sheets).flat_map(move |sheet| {
            (first / 64 * 64..end).step_by(64).map(move |column| Rect {
                column,
                row: self.read.rect.row + ((sheet as u64) << self.log_t),
                log_columns: 6,
                log_rows: self.read.rect.log_rows.min(self.log_t as u32),
            })
        })
    }
}

fn vertex_offset(point: &[F128]) -> u64 {
    point
        .iter()
        .enumerate()
        .fold(0, |bits, (i, x)| bits | (u64::from(*x == F128::one()) << i))
}

enum PublicTable<'a> {
    Cached(Cow<'a, [F128]>),
    Factored {
        windows: &'a [Window],
        variables: usize,
    },
}

impl<'a> PublicTable<'a> {
    fn new(windows: &'a [Window], materialize: bool) -> Option<Self> {
        let mut variables = 0usize;
        for window in windows {
            if window
                .table_entries()
                .is_some_and(|values| !values.len().is_power_of_two())
            {
                return None;
            }
            variables = variables.checked_add(window.variables())?;
        }
        let len = 1usize.checked_shl(u32::try_from(variables).ok()?)?;
        if let [window] = windows {
            if let Some(values) = window.table_entries() {
                return Some(Self::Cached(Cow::Borrowed(values)));
            }
        }
        let factored = Self::Factored { windows, variables };
        if !materialize || variables > MAX_TABLE_VARIABLES {
            return Some(factored);
        }
        Some(Self::Cached(Cow::Owned(
            (0..len).map(|index| factored.coefficient(index)).collect(),
        )))
    }

    fn len(&self) -> usize {
        match self {
            Self::Cached(values) => values.len(),
            Self::Factored { variables, .. } => 1 << variables,
        }
    }

    fn coefficient(&self, mut index: usize) -> F128 {
        match self {
            Self::Cached(values) => values.get(index).copied().unwrap_or_default(),
            Self::Factored { windows, .. } => {
                if index >= self.len() {
                    return F128::zero();
                }
                windows
                    .iter()
                    .map(|window| {
                        let bits = window.variables();
                        let value = window.at_vertex(index & ((1 << bits) - 1));
                        index >>= bits;
                        value
                    })
                    .product()
            }
        }
    }
}

/// A source is one word of an immutable committed sheet.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub(super) struct SourceKey {
    pub(super) sheet: usize,
    pub(super) word: usize,
}

pub(super) struct SourceSchedule {
    pub(super) key: SourceKey,
    pub(super) first_collapse: usize,
    pub(super) max_slots: usize,
    pub(super) cut: usize,
}

pub(super) fn group_banks(
    recipes: Vec<BankRecipe>,
    log_t: usize,
    retain_zero: bool,
) -> impl Iterator<Item = (SourceSchedule, Vec<BankRecipe>)> {
    let mut sources: BTreeMap<SourceKey, Vec<BankRecipe>> = BTreeMap::new();
    for recipe in recipes {
        if !retain_zero && recipe.phi.iter().flatten().all(Zero::is_zero) {
            continue;
        }
        let key = SourceKey {
            sheet: recipe.rect.row as usize >> log_t,
            word: recipe.rect.column / 64,
        };
        sources.entry(key).or_default().push(recipe);
    }
    sources.into_iter().map(move |(key, banks)| {
        let first_collapse = banks
            .iter()
            .map(|bank| bank.rect.log_rows as usize)
            .min()
            .unwrap_or(log_t);
        let max_slots = banks.iter().map(|bank| bank.slot_bits).max().unwrap_or(0);
        let cut = 12.max(max_slots).max(first_collapse).min(log_t);
        (
            SourceSchedule {
                key,
                first_collapse,
                max_slots,
                cut,
            },
            banks,
        )
    })
}

/// Reuses low-coordinate weights across all exact source reads at one round.
/// Above 12 variables, each tile's high-coordinate product scales its 64 marginals.
/// The source-basis, sibling and hull projection spans bound the number of products
/// used to scale bit sums and form dot products. Constant tiles assign the scale directly.
pub(super) struct ProjectionPrefix<'a> {
    tile: Vec<F128>,
    high: &'a [F128],
}

impl<'a> ProjectionPrefix<'a> {
    pub(super) fn new(point: &'a [F128]) -> Result<Self, PointsError> {
        let (low, high) = point.split_at(point.len().min(12));
        Ok(Self {
            tile: equality_table(low)?,
            high,
        })
    }

    pub(super) fn project(
        &self,
        word_at: impl Fn(usize) -> u64 + Sync,
    ) -> Result<[F128; 64], PointsError> {
        self.project_masked(u64::MAX, word_at)
    }

    fn project_masked(
        &self,
        mask: u64,
        word_at: impl Fn(usize) -> u64 + Sync,
    ) -> Result<[F128; 64], PointsError> {
        self.project_masked_with_scratch(&mut TileBucketScratch::default(), mask, word_at)
    }

    pub(super) fn project_masked_with_scratch(
        &self,
        scratch: &mut TileBucketScratch,
        mask: u64,
        word_at: impl Fn(usize) -> u64 + Sync,
    ) -> Result<[F128; 64], PointsError> {
        #[cfg(test)]
        let _ = PROJECTED_ROWS.fetch_add(self.tile_count() * self.tile.len(), Ordering::Relaxed);
        let tile_count = self.tile_count();
        if self.high.is_empty() {
            let first = word_at(0) & mask;
            if (1..self.tile.len()).all(|row| word_at(row) & mask == first) {
                return Ok(std::array::from_fn(|bit| {
                    if first >> bit & 1 == 0 {
                        F128::zero()
                    } else {
                        F128::one()
                    }
                }));
            }
            return Ok(project_tile_words_with_scratch(
                scratch, &self.tile, mask, 0, &word_at,
            ));
        }
        // A worker waiting for a stolen half runs other tasks above this
        // reduction's splits, so each split keeps its sums on the heap and the
        // tile work stays out of line. `vec!` writes the sums to the heap
        // directly, where `Box::new` would build the array on the stack first.
        let totals = (0..tile_count)
            .into_par_iter()
            .try_fold(
                || {
                    (
                        vec![F128Accumulator::default(); 64],
                        TileBucketScratch::default(),
                    )
                },
                |(mut acc, mut scratch), tile| {
                    self.add_tile(&mut acc, &mut scratch, tile, mask, &word_at)?;
                    Ok::<_, PointsError>((acc, scratch))
                },
            )
            .map(|res| res.map(|(acc, _)| acc))
            .try_reduce_with(|mut left, right| {
                for (a, b) in left.iter_mut().zip(right) {
                    a.merge(b);
                }
                Ok(left)
            })
            .transpose()?
            .unwrap_or_default();
        let mut projected = [F128::zero(); 64];
        for (out, sum) in projected.iter_mut().zip(totals) {
            *out = sum.reduce();
        }
        Ok(projected)
    }

    /// Adds one tile's 64 bit sums at the tile's high-coordinate scale.
    #[inline(never)]
    fn add_tile(
        &self,
        acc: &mut [F128Accumulator],
        scratch: &mut TileBucketScratch,
        tile: usize,
        mask: u64,
        word_at: &impl Fn(usize) -> u64,
    ) -> Result<(), PointsError> {
        let scale = eq_index(self.high, tile)?;
        let start = tile * self.tile.len();
        let first = word_at(start) & mask;
        if (1..self.tile.len()).all(|row| word_at(start + row) & mask == first) {
            let mut bits = first;
            while bits != 0 {
                acc[bits.trailing_zeros() as usize].add(scale);
                bits &= bits - 1;
            }
            return Ok(());
        }
        let projected = project_tile_words_with_scratch(scratch, &self.tile, mask, start, word_at);
        for (slot, value) in acc.iter_mut().zip(projected) {
            slot.fmadd(value, scale);
        }
        Ok(())
    }

    pub(super) fn tile_count(&self) -> usize {
        1 << self.high.len()
    }
}

#[cfg(test)]
pub(super) static PROJECTED_ROWS: AtomicUsize = AtomicUsize::new(0);

pub(super) struct SourceRestriction {
    pub(super) schedule: SourceSchedule,
    mask: u64,
    block_masks: Vec<u64>,
    basis: Option<Vec<F128>>,
}

pub(super) fn dot_phi(phi: &[F128; 64], projected: &[F128]) -> F128 {
    let mut acc = F128Accumulator::default();
    for (&a, &b) in phi.iter().zip(projected) {
        acc.fmadd(a, b);
    }
    acc.reduce()
}

pub(super) fn dot_phi_masked(phi: &[F128; 64], projected: &[F128; 64], mask: u64) -> F128 {
    if mask == 0 {
        return F128::zero();
    }
    if mask.count_ones() <= 16 {
        let mut acc = F128Accumulator::default();
        let mut bits = mask;
        while bits != 0 {
            let bit = bits.trailing_zeros() as usize;
            acc.fmadd(phi[bit], projected[bit]);
            bits &= bits - 1;
        }
        return acc.reduce();
    }
    dot_phi(phi, projected)
}

impl SourceRestriction {
    pub(super) fn new(schedule: SourceSchedule, recipes: &[BankRecipe], log_t: usize) -> Self {
        let cut = schedule.cut;
        let blocks = 1 << (log_t - cut);
        let mut edges = vec![[0u64; 2]; blocks + 1];
        let mut mask = 0;
        for recipe in recipes {
            let bits = recipe.phi.iter().fold(0, |m, slot| m | phi_bit_mask(slot));
            mask |= bits;
            // From the cut on, a bank reads exactly the siblings outside its
            // aligned rectangle (rounded up to one block for a smaller bank).
            let start = (recipe.rect.row as usize >> cut) & (blocks - 1);
            let end = start + (1 << (recipe.rect.log_rows as usize).saturating_sub(cut));
            edges[start][0] |= bits;
            edges[end][1] |= bits;
        }
        let mut block_masks = vec![0; blocks];
        let mut right = 0;
        for (block, &[start, _]) in block_masks.iter_mut().zip(&edges).rev() {
            *block = right;
            right |= start;
        }
        let mut left = 0;
        for (block, [_, end]) in block_masks.iter_mut().zip(edges) {
            left |= end;
            *block |= left;
        }
        Self {
            schedule,
            mask,
            block_masks,
            basis: None,
        }
    }

    pub(super) fn prepare(
        &mut self,
        rows: &[BitsRow],
        prefix: &ProjectionPrefix<'_>,
        log_t: usize,
    ) -> Result<(), PointsError> {
        let key = self.schedule.key;
        let sheet_start = key.sheet << log_t;
        let masks = std::mem::take(&mut self.block_masks);
        let blocks = masks.len();
        let active = masks.iter().filter(|&&mask| mask != 0).count();
        let block_rows = 1 << self.schedule.cut;
        let _span = tracing::info_span!(
            "mext.reduce_cycles.source_basis",
            sheet = key.sheet,
            word = key.word,
            cut = self.schedule.cut,
            source_words = active * block_rows,
            source_bits = self.mask.count_ones(),
            packed_projection_jobs = active * prefix.tile_count(),
            projection_products = if prefix.tile_count() == 1 {
                0
            } else {
                64 * active * prefix.tile_count()
            },
            retained_fields = 64 * blocks,
        )
        .entered();
        let mut basis = vec![F128::zero(); 64 * blocks];
        basis
            .par_chunks_exact_mut(64)
            .zip(rows[sheet_start..sheet_start + (1 << log_t)].par_chunks_exact(block_rows))
            .zip(masks)
            .try_for_each_init(
                TileBucketScratch::default,
                |scratch, ((out, rows), mask)| -> Result<(), PointsError> {
                    if mask != 0 {
                        out.copy_from_slice(&prefix.project_masked_with_scratch(
                            scratch,
                            mask,
                            |i| rows[i][key.word],
                        )?);
                    }
                    Ok(())
                },
            )?;
        self.basis = Some(basis);
        Ok(())
    }

    pub(super) fn bind(&mut self, challenge: F128) {
        let Some(basis) = &mut self.basis else { return };
        let fields = basis.len() / 2;
        let _span = tracing::info_span!(
            "mext.reduce_cycles.source_basis.bind",
            products = fields,
            retained_capacity = basis.capacity(),
        )
        .entered();
        let _ = bind_prefix_rows_in_place(basis, challenge, &[F128::zero(); 64]);
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "masked sibling projection extends sibling_values with scratch and active bitmask"
    )]
    pub(super) fn sibling_values_masked(
        &self,
        scratch: &mut TileBucketScratch,
        rows: &[BitsRow],
        log_t: usize,
        prefix: &ProjectionPrefix<'_>,
        round: usize,
        sibling: usize,
        mask: u64,
    ) -> Result<[F128; 64], SumcheckError<F128>> {
        let start = (self.schedule.key.sheet << log_t) + (sibling << round);
        let _span = tracing::debug_span!(
            "mext.reduce_cycles.sibling",
            source_words = 1usize << round,
            packed_projection_jobs = prefix.tile_count(),
            projection_products = 64
                + if prefix.tile_count() == 1 {
                    0
                } else {
                    64 * prefix.tile_count()
                },
        )
        .entered();
        prefix
            .project_masked_with_scratch(scratch, mask & self.mask, |i| {
                rows[start + i][self.schedule.key.word]
            })
            .map_err(SumcheckError::backend)
    }

    pub(super) fn sibling_values(
        &self,
        rows: &[BitsRow],
        log_t: usize,
        prefix: Option<&ProjectionPrefix<'_>>,
        round: usize,
        sibling: usize,
    ) -> Result<[F128; 64], SumcheckError<F128>> {
        if round >= self.schedule.cut {
            let start = 64 * sibling;
            let row = self
                .basis
                .as_ref()
                .and_then(|basis| basis.get(start..start + 64))
                .ok_or_else(|| {
                    SumcheckError::backend(KernelError::<F128>::InvariantViolation {
                        reason: "family source restriction has no sibling at the current round",
                    })
                })?;
            return row.try_into().map_err(SumcheckError::backend);
        }
        let prefix = prefix.ok_or_else(|| {
            SumcheckError::backend(KernelError::<F128>::InvariantViolation {
                reason: "family sibling has no prefix projection",
            })
        })?;
        self.sibling_values_masked(
            &mut TileBucketScratch::default(),
            rows,
            log_t,
            prefix,
            round,
            sibling,
            self.mask,
        )
    }
}

/// `scale·eq(point[bound..], x)` on the unchanged full-sheet cube.
#[derive(Clone)]
pub(super) struct EqualityWeight {
    pub(super) point: Vec<F128>,
    records: usize,
    start: usize,
    pub(super) bound: usize,
    pub(super) scale: F128,
}

impl EqualityWeight {
    pub(super) fn new(rect: Rect, slot_bits: usize, mut point: Vec<F128>, log_t: usize) -> Self {
        let records = point.len();
        let start = (rect.row as usize & ((1 << log_t) - 1)) >> slot_bits;
        point.extend((rect.log_rows as usize..log_t).map(|bit| {
            if rect.row >> bit & 1 == 1 {
                F128::one()
            } else {
                F128::zero()
            }
        }));
        Self {
            point,
            records,
            start,
            bound: 0,
            scale: F128::one(),
        }
    }

    pub(super) fn bind(&mut self, challenge: F128) {
        self.scale *= F128::one() + self.point[self.bound] + challenge;
        self.bound += 1;
    }

    pub(super) fn hull_coefficients(
        &self,
        intervals: &[ZeroInterval],
        boxes: &[ConstantCube],
    ) -> Result<[F128; 3], SumcheckError<F128>> {
        if self.scale.is_zero() {
            return Ok([F128::zero(); 3]);
        }
        let point = &self.point[self.bound..];
        let (support_start, support_end) = self.support();
        let mut sums = [F128::zero(); 2];
        for interval in intervals {
            let start = (interval.start / 2).max(support_start);
            let end = (interval.start + interval.values.len())
                .div_ceil(2)
                .min(support_end);
            if start >= end {
                continue;
            }
            let pairs = end - start;
            let _span = tracing::debug_span!(
                "mext.reduce_cycles.hull.pairs",
                supported_pairs = pairs,
                products = 2 * pairs,
            )
            .entered();
            let tile_bits = (pairs.ilog2() as usize).min(12);
            let (low, high) = point[1..].split_at(tile_bits);
            let low = equality_table(low).map_err(SumcheckError::backend)?;
            let width = low.len();
            let tile_start = start / width;
            let tile_end = end.div_ceil(width);
            let iv_start = interval.start;
            let iv_end = iv_start + interval.values.len();
            let eval_tile = |tile: usize| -> Result<[F128; 2], SumcheckError<F128>> {
                let scale = eq_index(high, tile).map_err(SumcheckError::backend)?;
                if scale.is_zero() {
                    return Ok([F128::zero(); 2]);
                }
                let base = tile * width;
                let lo = start.saturating_sub(base);
                let hi = width.min(end - base);
                let mut sums = [F128Accumulator::default(); 2];
                let first_elem = 2 * (base + lo);
                let last_elem = 2 * (base + hi);
                if first_elem >= iv_start && last_elem <= iv_end {
                    let slice = &interval.values[first_elem - iv_start..last_elem - iv_start];
                    for (&weight, &[a, b]) in low[lo..hi].iter().zip(slice.as_chunks::<2>().0) {
                        sums[0].fmadd(weight, a);
                        sums[1].fmadd(weight, a + b);
                    }
                } else {
                    for (offset, &weight) in low[lo..hi].iter().enumerate() {
                        let index = 2 * (base + lo + offset);
                        let (a, b) = (interval.at(index), interval.at(index + 1));
                        sums[0].fmadd(weight, a);
                        sums[1].fmadd(weight, a + b);
                    }
                }
                Ok(sums.map(|sum| scale * sum.reduce()))
            };
            let pair_sums = if tile_end - tile_start > 1 && pairs >= 4096 {
                (tile_start..tile_end)
                    .into_par_iter()
                    .map(eval_tile)
                    .try_reduce(
                        || [F128::zero(); 2],
                        |left, right| Ok([left[0] + right[0], left[1] + right[1]]),
                    )?
            } else {
                let mut acc = [F128::zero(); 2];
                for tile in tile_start..tile_end {
                    let part = eval_tile(tile)?;
                    acc[0] += part[0];
                    acc[1] += part[1];
                }
                acc
            };
            sums[0] += pair_sums[0];
            sums[1] += pair_sums[1];
        }
        for cube in boxes {
            let [low, high] = cube.sums(&point[1..]);
            sums[0] += low;
            sums[1] += low + high;
        }
        Ok(pair_quadratic([F128::one() + point[0], F128::one()], sums)
            .map(|coefficient| self.scale * coefficient))
    }

    /// Fuses `interval.bind(challenge)` with pair evaluation into a single pass.
    pub(super) fn bind_and_hull_coefficients(
        &self,
        challenge: F128,
        intervals: &mut [ZeroInterval],
        boxes: &[ConstantCube],
    ) -> Result<[F128; 3], SumcheckError<F128>> {
        let point = &self.point[self.bound..];
        let support = self.support();
        let mut sums = [F128::zero(); 2];
        for interval in intervals {
            let new_start = interval.start / 2;
            let new_len = (interval.start + interval.values.len()).div_ceil(2) - new_start;
            let start = (new_start / 2).max(support.0);
            let end = (new_start + new_len).div_ceil(2).min(support.1);
            if start >= end {
                interval.bind(challenge);
                continue;
            }
            let pairs = end - start;
            let tile_bits = (pairs.ilog2() as usize).min(12);
            let (low, high) = point[1..].split_at(tile_bits);
            let low = equality_table(low).map_err(SumcheckError::backend)?;
            let pair_sums = interval.bind_and_sum_pairs(challenge, support, &low, high)?;
            sums[0] += pair_sums[0];
            sums[1] += pair_sums[1];
        }
        for cube in boxes {
            let [low, high] = cube.sums(&point[1..]);
            sums[0] += low;
            sums[1] += low + high;
        }
        Ok(pair_quadratic([F128::one() + point[0], F128::one()], sums)
            .map(|coefficient| self.scale * coefficient))
    }

    pub(super) fn support(&self) -> (usize, usize) {
        let start = self.start >> self.bound;
        let len = 1 << self.records.saturating_sub(self.bound);
        (start / 2, (start + len).div_ceil(2))
    }
}

/// `value·∏_{i in fixed}eq(vertex_i, x_i)`; other coordinates are free.
pub(super) struct ConstantCube {
    pub(super) fixed: usize,
    pub(super) vertex: usize,
    pub(super) value: F128,
}

impl ConstantCube {
    pub(super) fn bind(&mut self, challenge: F128) {
        if self.fixed & 1 != 0 {
            self.value *= if self.vertex & 1 == 1 {
                challenge
            } else {
                F128::one() + challenge
            };
        }
        self.fixed >>= 1;
        self.vertex >>= 1;
    }

    pub(super) fn sums(&self, tail: &[F128]) -> [F128; 2] {
        let mut value = self.value;
        for (bit, &z) in tail.iter().enumerate() {
            if self.fixed >> (bit + 1) & 1 != 0 {
                value *= if self.vertex >> (bit + 1) & 1 == 1 {
                    z
                } else {
                    F128::one() + z
                };
            }
        }
        if self.fixed & 1 == 0 {
            [value, value]
        } else if self.vertex & 1 == 0 {
            [value, F128::zero()]
        } else {
            [F128::zero(), value]
        }
    }
}
