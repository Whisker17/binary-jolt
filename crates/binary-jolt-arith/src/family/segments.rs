//! The segment allocator: a pure function of the layout,
//! `log T` and the segments' size exponents, recomputed by the verifier.
//!
//! The committed table is `P_C·T` rows of 256 columns, sheet-major: rows
//! `p·T .. (p + 1)·T` are committed sheet `p`. The trace occupies the layout's
//! trace sheets; committed sheets above them hold segments only.

mod free_rects;
#[cfg(test)]
mod tests;

use crate::family::planner::{compile, Mode, Plan, PlannerError, Shape};
use crate::layout::{Layout, LOG_SHEET_COLUMNS, SHEET_COLUMNS};
use free_rects::FreeRects;
use std::{convert::Infallible, ops::ControlFlow};
use thiserror::Error;

/// The largest committed row exponent, `log T + log P_C ≤ 32`.
pub const MAX_LOG_ROWS: usize = 32;

/// Whether committed sheets extend beyond the native trace sheets.
pub fn has_growth(log_committed_sheets: usize, log_trace_sheets: usize) -> bool {
    log_committed_sheets > log_trace_sheets
}

/// A placement the commitment cannot receive.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Error)]
pub enum SegmentError {
    #[error("committed table needs 2^{log_rows} rows, above 2^{MAX_LOG_ROWS}")]
    RowExponentTooLarge { log_rows: usize },
}

/// A selected plan that cannot be compiled into its declared placement.
#[derive(Clone, Debug, PartialEq, Eq, Error)]
pub enum PlannerPlacementError {
    #[error(transparent)]
    Planner(#[from] PlannerError),
    #[error(transparent)]
    Segment(#[from] SegmentError),
    #[error("plan native geometry disagrees with its canonical compiler")]
    NativeMismatch,
    #[error("plan family geometry disagrees with its canonical compiler")]
    ChoicesMismatch,
    #[error("plan declares {declared} committed sheets; placement requires {actual}")]
    SheetCount { declared: u64, actual: u64 },
    #[error("plan placement integer arithmetic overflow")]
    Overflow,
    #[error("tile {tile} has invalid dyadic geometry or lies outside available space")]
    TileGeometry { tile: usize },
    #[error("tiles {first} and {second} overlap")]
    Overlap { first: usize, second: usize },
    #[error("placement has {actual} tiles; expected {expected}")]
    TileCount { expected: usize, actual: usize },
}

/// The `2^log_columns` columns from in-sheet column `column` by the
/// `2^log_rows` table rows from `row`: a subcube of the table's variables.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Rect {
    pub column: usize,
    pub row: u64,
    pub log_columns: u32,
    pub log_rows: u32,
}

impl Rect {
    /// The table cell `(column, row)` of local index `x`: local bits below
    /// `log_columns` are column bits, the rest row bits.
    pub fn cell(&self, x: u64) -> (usize, u64) {
        let mask = (1u64 << self.log_columns) - 1;
        (
            self.column + (x & mask) as usize,
            self.row + (x >> self.log_columns),
        )
    }

    /// Whether the rectangle holds table cell `(column, row)`.
    pub fn contains(&self, column: usize, row: u64) -> bool {
        (self.column..self.column + (1 << self.log_columns)).contains(&column)
            && (self.row..self.row + (1u64 << self.log_rows)).contains(&row)
    }

    /// Exclusive column and row bounds, if both extents are representable.
    pub fn checked_end(&self) -> Option<(usize, u64)> {
        Some((
            self.column
                .checked_add(1usize.checked_shl(self.log_columns)?)?,
            self.row.checked_add(1u64.checked_shl(self.log_rows)?)?,
        ))
    }

    pub fn intersects(&self, other: &Self) -> Option<bool> {
        let (right, top) = self.checked_end()?;
        let (other_right, other_top) = other.checked_end()?;
        Some(
            self.column < other_right
                && other.column < right
                && self.row < other_top
                && other.row < top,
        )
    }

    pub(crate) fn fits_in(&self, log_rows: usize) -> bool {
        let rows = u32::try_from(log_rows)
            .ok()
            .and_then(|bits| 1u64.checked_shl(bits));
        self.column.trailing_zeros() >= self.log_columns
            && self.row.trailing_zeros() >= self.log_rows
            && self
                .checked_end()
                .zip(rows)
                .is_some_and(|((right, top), rows)| right <= SHEET_COLUMNS && top <= rows)
    }

    /// Validate an imported rectangle list once, before building table views.
    pub fn valid_set(rects: &[Self], log_rows: usize) -> bool {
        if log_rows > MAX_LOG_ROWS || !rects.iter().all(|r| r.fits_in(log_rows)) {
            return false;
        }
        if rects.len() <= 16 {
            return rects.iter().enumerate().all(|(i, a)| {
                rects.iter().take(i).all(|b| {
                    a.column + (1 << a.log_columns) <= b.column
                        || b.column + (1 << b.log_columns) <= a.column
                        || a.row + (1 << a.log_rows) <= b.row
                        || b.row + (1 << b.log_rows) <= a.row
                })
            });
        }
        let mut order: Vec<_> = rects.iter().collect();
        order.sort_unstable_by_key(|r| r.row);
        let mut ends = [0; SHEET_COLUMNS];
        for rect in order {
            let Some(columns) = ends.get_mut(rect.column..rect.column + (1 << rect.log_columns))
            else {
                return false;
            };
            for end in columns {
                if *end > rect.row {
                    return false;
                }
                *end = rect.row + (1 << rect.log_rows);
            }
        }
        true
    }

    fn size(&self) -> u32 {
        self.log_columns + self.log_rows
    }
}

/// The committed sheet count and one rectangle per segment.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Placement {
    log_committed_sheets: usize,
    log_rows: usize,
    rects: Vec<Rect>,
}

const MAX_SIZE: usize = MAX_LOG_ROWS + LOG_SHEET_COLUMNS;
const ORDER_KEYS: usize = MAX_SIZE + 2;

/// Input indices grouped by priority and descending exponent, stable within each run.
pub(crate) struct SegmentOrder {
    indices: Vec<usize>,
    ends: [usize; 2 * ORDER_KEYS],
    present: [u64; 2],
}

impl SegmentOrder {
    pub(crate) fn new(exponents: &[u32]) -> Self {
        Self::from_exponents(exponents.len(), exponents.iter().copied())
    }

    pub(crate) fn from_exponents(len: usize, exponents: impl Iterator<Item = u32> + Clone) -> Self {
        Self::count(len, exponents.zip(std::iter::repeat(0)))
    }

    pub(crate) fn with_leading(
        len: usize,
        exponents: impl Iterator<Item = u32> + Clone,
        words: &[(usize, u32)],
    ) -> Self {
        let mut words = words.iter().peekable();
        let groups =
            (0..len).map(move |j| usize::from(words.next_if(|&&(index, _)| index == j).is_none()));
        Self::count(len, exponents.zip(groups))
    }

    #[expect(
        clippy::indexing_slicing,
        reason = "group and key are bounded by construction, and each run owns its slice of indices"
    )]
    fn count(len: usize, keys: impl Iterator<Item = (u32, usize)> + Clone) -> Self {
        let key = |s: u32| (MAX_SIZE + 1).saturating_sub(s as usize);
        let mut ends = [0; 2 * ORDER_KEYS];
        let mut present = [0; 2];
        for (s, g) in keys.clone() {
            ends[g * ORDER_KEYS + key(s)] += 1;
        }

        let mut start = 0;
        let (counts_by_group, _) = ends.as_chunks_mut::<ORDER_KEYS>();
        for (group, counts) in present.iter_mut().zip(counts_by_group) {
            for (k, end) in counts.iter_mut().enumerate() {
                let count = *end;
                *end = start;
                start += count;
                *group |= u64::from(count != 0) << k;
            }
        }
        let mut indices = vec![0; len];
        for (j, (s, g)) in keys.enumerate() {
            let end = &mut ends[g * ORDER_KEYS + key(s)];
            indices[*end] = j;
            *end += 1;
        }
        Self {
            indices,
            ends,
            present,
        }
    }
}

/// Cells covered by segments of the given local-variable exponents, saturating.
pub fn segment_area(exponents: &[u32]) -> u64 {
    exponents.iter().fold(0, |area: u64, &s| {
        area.saturating_add(1u64.checked_shl(s).unwrap_or(u64::MAX))
    })
}

/// The free space a layout offers segments at `log T`: its trace sheets' spare
/// rectangles. Every segment list placed over one layout starts from the same site.
#[derive(Clone, Debug)]
pub struct Site {
    log_sheets: usize,
    log_t: usize,
    spare: Vec<Rect>,
    spare_area: u64,
}

impl Site {
    #[inline(never)]
    pub fn new(layout: &Layout, log_t: usize) -> Result<Self, SegmentError> {
        let log_rows = log_t.saturating_add(layout.log_sheets());
        if log_rows > MAX_LOG_ROWS {
            return Err(SegmentError::RowExponentTooLarge { log_rows });
        }
        let spare = Placement::spare(layout, log_t);
        Ok(Self {
            log_sheets: layout.log_sheets(),
            log_t,
            spare_area: spare.iter().map(|rect| 1u64 << rect.size()).sum(),
            spare,
        })
    }

    pub(super) fn single(used: usize, log_t: usize) -> Self {
        Self {
            log_sheets: 0,
            log_t,
            spare: Placement::single_spare(used, log_t),
            spare_area: ((SHEET_COLUMNS - used) as u64) << log_t,
        }
    }

    /// A lower bound on [`Placement::committed_sheets`] for segments covering `area` cells,
    /// or `None` when placing them must exceed [`MAX_LOG_ROWS`]. Placed rectangles are
    /// disjoint inside the spare rectangles and the rectangles that growth adds; growing
    /// from `P` to `2P` sheets adds `256·T·P` cells.
    #[inline(never)]
    pub fn least_sheets(&self, area: u64) -> Option<u64> {
        let sheet_bits = self.log_t + LOG_SHEET_COLUMNS;
        let deficit = area.saturating_sub(self.spare_area);
        let additional =
            (deficit >> sheet_bits) + u64::from(deficit & ((1_u64 << sheet_bits) - 1) != 0);
        let sheets = ((1_u64 << self.log_sheets) + additional).checked_next_power_of_two()?;
        (self.log_t + sheets.ilog2() as usize <= MAX_LOG_ROWS).then_some(sheets)
    }

    /// For descending-size placement below a fixed committed row ceiling,
    /// the total demand from tiles of exponent at least each threshold must
    /// fit in the bins of at least that exponent.
    #[cfg(any(test, feature = "test-utils"))]
    pub fn packing_limits(&self, log_rows: usize) -> Option<Vec<(u32, u64)>> {
        let native_rows = self.log_t + self.log_sheets;
        if !(native_rows..=MAX_LOG_ROWS).contains(&log_rows) {
            return None;
        }
        let mut bins = [0; MAX_SIZE + 1];
        for size in self
            .spare
            .iter()
            .map(Rect::size)
            .chain((native_rows..log_rows).map(|rows| (rows + LOG_SHEET_COLUMNS) as u32))
        {
            *bins.get_mut(size as usize)? += 1u64 << size;
        }
        // Carving a tile leaves bins of at least that tile's size. Previous
        // larger requests can therefore be deducted without tracking positions.
        let mut remaining: u64 = bins.iter().sum();
        let mut limits = vec![(0, remaining)];
        for (size, space) in bins
            .into_iter()
            .enumerate()
            .filter(|&(_, space)| space != 0)
        {
            remaining -= space;
            limits.push((size as u32 + 1, remaining));
        }
        Some(limits)
    }

    /// Places the segments; [`Placement::new`] over this site's layout.
    pub fn place(&self, exponents: &[u32]) -> Result<Placement, SegmentError> {
        self.place_in_order(&SegmentOrder::new(exponents))
    }

    pub(crate) fn place_in_order(&self, order: &SegmentOrder) -> Result<Placement, SegmentError> {
        Placement::allocate(self.log_sheets, self.log_t, order, &self.spare)
    }

    pub(crate) fn place_until<B>(
        &self,
        order: &SegmentOrder,
        visit: impl FnMut(Rect, &[usize]) -> ControlFlow<B>,
    ) -> Result<ControlFlow<B, Placement>, SegmentError> {
        Placement::allocate_until(self.log_sheets, self.log_t, order, &self.spare, visit)
    }
}

impl Placement {
    pub(crate) fn from_admitted_rects(
        log_t: usize,
        log_committed_sheets: usize,
        rects: &[Rect],
    ) -> Result<Self, SegmentError> {
        let log_rows = log_t.saturating_add(log_committed_sheets);
        if log_rows > MAX_LOG_ROWS {
            return Err(SegmentError::RowExponentTooLarge { log_rows });
        }
        Ok(Self {
            log_committed_sheets,
            log_rows,
            rects: rects.to_vec(),
        })
    }

    /// Places segments of `exponents[j]` local variables, in key order, at
    /// `log T = log_t`: largest first, ties in list order, each in the free
    /// rectangle with the largest width, then the least size, the lower row and
    /// the lower column. When nothing fits the committed sheets double.
    pub fn new(layout: &Layout, log_t: usize, exponents: &[u32]) -> Result<Self, SegmentError> {
        Site::new(layout, log_t)?.place(exponents)
    }

    fn allocate(
        log_sheets: usize,
        log_t: usize,
        order: &SegmentOrder,
        spare: &[Rect],
    ) -> Result<Self, SegmentError> {
        match Self::allocate_until(log_sheets, log_t, order, spare, |_, _| {
            ControlFlow::<Infallible>::Continue(())
        })? {
            ControlFlow::Continue(placement) => Ok(placement),
            ControlFlow::Break(never) => match never {},
        }
    }

    #[expect(
        clippy::indexing_slicing,
        reason = "keys come from counting order and delimit consecutive runs in the index array"
    )]
    fn allocate_until<B>(
        mut log_sheets: usize,
        log_t: usize,
        order: &SegmentOrder,
        spare: &[Rect],
        mut visit: impl FnMut(Rect, &[usize]) -> ControlFlow<B>,
    ) -> Result<ControlFlow<B, Self>, SegmentError> {
        let too_large = |log_sheets: usize| SegmentError::RowExponentTooLarge {
            log_rows: log_t + log_sheets,
        };
        if log_t + log_sheets > MAX_LOG_ROWS {
            return Err(too_large(log_sheets));
        }
        let mut rects = vec![
            Rect {
                column: 0,
                row: 0,
                log_columns: 0,
                log_rows: 0,
            };
            order.indices.len()
        ];
        if !rects.is_empty() {
            let mut free = FreeRects::new(spare);
            let mut start = 0;
            for (group, mut present) in order.present.into_iter().enumerate() {
                let last_group = group == 1 || order.present[1] == 0;
                while present != 0 {
                    let key = present.trailing_zeros() as usize;
                    present &= present - 1;
                    let size = (MAX_SIZE + 1 - key) as u32;
                    let end = order.ends[group * ORDER_KEYS + key];
                    let mut run = &order.indices[start..end];
                    while !run.is_empty() {
                        let rect = if let Some(rect) = free.take(size) {
                            rect
                        } else {
                            loop {
                                let log_rows = log_t + log_sheets;
                                if log_rows == MAX_LOG_ROWS {
                                    return Err(too_large(log_sheets + 1));
                                }
                                let rect = Rect {
                                    column: 0,
                                    row: 1u64 << log_rows,
                                    log_columns: LOG_SHEET_COLUMNS as u32,
                                    log_rows: log_rows as u32,
                                };
                                log_sheets += 1;
                                if rect.size() >= size {
                                    break rect;
                                }
                                free.insert(rect);
                            }
                        };
                        let remaining = last_group.then_some(order.indices.len() - end + run.len());
                        match free.carve(rect, size, run, remaining, &mut rects, &mut visit) {
                            ControlFlow::Continue(count) => run = &run[count..],
                            ControlFlow::Break(reason) => return Ok(ControlFlow::Break(reason)),
                        }
                    }
                    start = end;
                }
            }
        }
        Ok(ControlFlow::Continue(Self {
            log_committed_sheets: log_sheets,
            log_rows: log_t + log_sheets,
            rects,
        }))
    }

    /// Canonically compiles selected digits and places their tiles in one validated path.
    pub fn compile(
        shape: &Shape,
        bytecode_digits: u8,
        ram_digits: u8,
        selected: &[(u8, Mode)],
    ) -> Result<(Plan, Self), PlannerPlacementError> {
        let plan = compile(shape, bytecode_digits, ram_digits, selected)?;
        let placement = Self::from_compiled(shape, &plan)?;
        Ok((plan, placement))
    }

    /// Compiles the model's tiles through the same allocator as [`Self::new`].
    /// Tile order is fixed tiles, then each pointer's tiles in registered model order.
    pub fn for_plan(shape: &Shape, plan: &Plan) -> Result<Self, PlannerPlacementError> {
        let selected: Vec<_> = plan.choices.iter().map(|c| (c.digits, c.mode)).collect();
        let canonical = compile(
            shape,
            plan.native.bytecode_digits,
            plan.native.ram_digits,
            &selected,
        )?;
        if canonical.native != plan.native {
            return Err(PlannerPlacementError::NativeMismatch);
        }
        if canonical.choices != plan.choices {
            return Err(PlannerPlacementError::ChoicesMismatch);
        }
        if canonical.sheets != plan.sheets {
            return Err(PlannerPlacementError::SheetCount {
                declared: plan.sheets,
                actual: canonical.sheets,
            });
        }
        Self::from_compiled(shape, &canonical)
    }

    fn from_compiled(shape: &Shape, plan: &Plan) -> Result<Self, PlannerPlacementError> {
        let exponents: Vec<_> = shape
            .fixed
            .iter()
            .chain(plan.choices.iter().flat_map(|c| &c.segments))
            .map(|&s| u32::from(s))
            .collect();
        let log_t = usize::from(shape.trace_bits);
        let spare = plan.native.spare_rects(shape.trace_bits)?;
        let placement = Self::allocate(
            plan.native.trace_sheets.ilog2() as usize,
            log_t,
            &SegmentOrder::new(&exponents),
            &spare,
        )?;
        if placement.committed_sheets() != plan.sheets {
            return Err(PlannerPlacementError::SheetCount {
                declared: plan.sheets,
                actual: placement.committed_sheets(),
            });
        }
        placement.validate_plan_tiles(plan, shape.trace_bits, &spare, &exponents)?;
        Ok(placement)
    }

    fn validate_plan_tiles(
        &self,
        plan: &Plan,
        trace_bits: u8,
        spare: &[Rect],
        exponents: &[u32],
    ) -> Result<(), PlannerPlacementError> {
        if self.rects.len() != exponents.len() {
            return Err(PlannerPlacementError::TileCount {
                expected: exponents.len(),
                actual: self.rects.len(),
            });
        }
        let trace_rows = plan
            .native
            .trace_sheets
            .checked_shl(u32::from(trace_bits))
            .ok_or(PlannerPlacementError::Overflow)?;
        let total_rows = plan
            .sheets
            .checked_shl(u32::from(trace_bits))
            .ok_or(PlannerPlacementError::Overflow)?;
        for (tile, (rect, &exponent)) in self.rects.iter().zip(exponents).enumerate() {
            let (right, top) = rect.checked_end().ok_or(PlannerPlacementError::Overflow)?;
            let in_spare = spare.iter().any(|free| {
                let width = 1_usize << free.log_columns;
                let height = 1_u64 << free.log_rows;
                rect.column >= free.column
                    && right <= free.column + width
                    && rect.row >= free.row
                    && top <= free.row + height
            });
            if rect.log_columns + rect.log_rows != exponent
                || !rect.column.is_multiple_of(right - rect.column)
                || !rect.row.is_multiple_of(top - rect.row)
                || right > SHEET_COLUMNS
                || top > total_rows
                || (rect.row < trace_rows && !in_spare)
            {
                return Err(PlannerPlacementError::TileGeometry { tile });
            }
            for (second, other) in self.rects.iter().enumerate().skip(tile + 1) {
                if rect
                    .intersects(other)
                    .ok_or(PlannerPlacementError::Overflow)?
                {
                    return Err(PlannerPlacementError::Overlap {
                        first: tile,
                        second,
                    });
                }
            }
        }
        Ok(())
    }

    fn single_spare(mut column: usize, log_t: usize) -> Vec<Rect> {
        let mut spare = Vec::with_capacity((SHEET_COLUMNS - column).count_ones() as usize);
        while column < SHEET_COLUMNS {
            let log_columns = column.trailing_zeros().min(LOG_SHEET_COLUMNS as u32);
            spare.push(Rect {
                column,
                row: 0,
                log_columns,
                log_rows: log_t as u32,
            });
            column += 1 << log_columns;
        }
        spare
    }

    /// The initial free list: the trace sheets' spare columns `[used, 256·P_T)`
    /// and any sheet-padding gap, split greedily from the lowest column into
    /// maximal aligned power-of-two runs inside one sheet, each `T` rows high.
    pub fn spare(layout: &Layout, log_t: usize) -> Vec<Rect> {
        let end = layout.columns();
        if layout.log_sheets() == 0 {
            return Self::single_spare(layout.used_columns(), log_t);
        }
        // `O = [0, 66) ∪ Direct`. Only layouts spanning sheets can have a gap inside O.
        let direct = layout.direct_columns();
        let mut out = Vec::new();
        let mut c = layout.jalr_low_bit() + 1;
        while c < end {
            if direct.contains(&c) {
                c += 1;
                continue;
            }
            let sheet_end = (c / SHEET_COLUMNS + 1) * SHEET_COLUMNS;
            let last = (c..sheet_end)
                .find(|column| direct.contains(column))
                .unwrap_or(sheet_end);
            while c < last {
                let k = if last == sheet_end {
                    c.trailing_zeros().min(LOG_SHEET_COLUMNS as u32)
                } else {
                    c.trailing_zeros().min((last - c).ilog2())
                };
                out.push(Rect {
                    column: c % SHEET_COLUMNS,
                    row: ((c / SHEET_COLUMNS) as u64) << log_t,
                    log_columns: k,
                    log_rows: log_t as u32,
                });
                c += 1 << k;
            }
        }
        out
    }

    /// `P_C`, a power of two.
    pub fn committed_sheets(&self) -> u64 {
        1 << self.log_committed_sheets
    }

    pub fn log_committed_sheets(&self) -> usize {
        self.log_committed_sheets
    }

    /// `log T + log P_C`, the commitment's row exponent.
    pub fn log_rows(&self) -> usize {
        self.log_rows
    }

    /// One rectangle per segment, in the order of the exponents.
    pub fn rects(&self) -> &[Rect] {
        &self.rects
    }
}
