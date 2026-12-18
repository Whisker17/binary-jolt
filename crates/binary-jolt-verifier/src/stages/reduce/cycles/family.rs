//! The family linear member of batch `reduce.cycles`.
//!
//! A family leaves tensor claims `v_i = Σ_x ω_i(x) f_i(x)` on its segments,
//! where `f_i` is the committed bit table restricted to the claim's rectangle.
//! Lifted to the table, each weight is `ω̂_i(x, z)` over the cycle coordinates
//! `x` and the Boolean column-and-sheet coordinates `z`, zero off the
//! rectangle and on masked columns. With independent `γ_i` the claims form one
//! member `Σ_x Σ_z Ω(x, z) Bits(x, z) = Σ_i γ_i v_i` of `log T` rounds of
//! degree 2, ending at the batch point `r_6`. Growth moves the residual to
//! `open.columns`. Otherwise the in-trace route checks a linear form of the
//! trace column vector `C`.
//!
//! The member is hosted by `reduce.cycles`: [`HostedFamily`] is
//! its view for the host batch, and [`FamilyMember::closure`] reads its endpoint.

use crate::error::BinaryJoltVerifierError;
use crate::stages::reduce::ports::DeferredPortFamily;
use binary_jolt_arith::family::segments::Rect;
use binary_jolt_arith::SHEET_COLUMNS;
use jolt_field::{One, Zero, F128};
use jolt_verifier::VerifierError;
use std::ops::Range;
use std::sync::Arc;

mod claims;
mod hosted;
mod pieces;
pub(crate) use pieces::RecordPieces;
pub(in crate::stages::reduce) mod terminal;
pub use claims::FamilyClaims;
pub(crate) use claims::FamilyTerminalPlan;
pub use hosted::{Closure, FamilyMember, HostedFamily};

/// The member's degree in each cycle round: a multilinear weight times the bit extension.
pub const FAMILY_DEGREE: usize = 2;

/// Variables of the largest public table window.
pub const MAX_TABLE_VARIABLES: usize = 12;

fn failure(reason: impl Into<String>) -> BinaryJoltVerifierError {
    VerifierError::StageClaimSumcheckFailed {
        stage: "reduce.cycles".to_owned(),
        reason: reason.into(),
    }
    .into()
}

fn boolean(bit: bool) -> F128 {
    if bit {
        F128::one()
    } else {
        F128::zero()
    }
}

/// `eq(b, x)` for a Boolean `b`.
fn eq_bit(bit: bool, x: F128) -> F128 {
    if bit {
        x
    } else {
        F128::one() + x
    }
}

/// A checked slice of a public table shared by multiple windows.
/// When `offset != 0` or `range.len() != len`, the logical table of length
/// `len` is zero outside `offset..offset + range.len()`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SharedTable {
    table: Arc<Vec<F128>>,
    start: u32,
    src_len: u32,
    offset: u32,
    len: u32,
}

impl SharedTable {
    pub(crate) fn new(table: &Arc<Vec<F128>>, range: Range<usize>) -> Option<Self> {
        let len = range.len();
        Self::padded(table, range, 0, len)
    }

    pub(crate) fn padded(
        table: &Arc<Vec<F128>>,
        range: Range<usize>,
        offset: usize,
        len: usize,
    ) -> Option<Self> {
        if range.start > range.end
            || range.end > table.len()
            || offset.checked_add(range.len()).is_none_or(|end| end > len)
        {
            return None;
        }
        Some(Self {
            table: Arc::clone(table),
            start: u32::try_from(range.start).ok()?,
            src_len: u32::try_from(range.len()).ok()?,
            offset: u32::try_from(offset).ok()?,
            len: u32::try_from(len).ok()?,
        })
    }

    #[inline(always)]
    pub(crate) fn is_dense(&self) -> bool {
        self.offset == 0 && self.src_len == self.len
    }

    #[inline(always)]
    pub(crate) fn len(&self) -> usize {
        self.len as usize
    }

    #[inline(always)]
    pub(crate) fn offset(&self) -> usize {
        self.offset as usize
    }

    #[expect(
        clippy::indexing_slicing,
        reason = "the constructor checks the range against an immutable table"
    )]
    #[inline(always)]
    pub(crate) fn slice(&self) -> &[F128] {
        let start = self.start as usize;
        &self.table[start..start + self.src_len as usize]
    }

    #[expect(
        clippy::indexing_slicing,
        reason = "the constructor checks the range against an immutable table"
    )]
    pub(crate) fn entries(&self) -> &[F128] {
        let start = self.start as usize;
        &self.table[start..start + self.src_len as usize]
    }

    #[expect(
        clippy::indexing_slicing,
        reason = "the constructor checks offset + range.len() <= len"
    )]
    pub(crate) fn to_dense_vec(&self) -> Vec<F128> {
        let mut out = vec![F128::zero(); self.len as usize];
        let src = self.slice();
        let off = self.offset as usize;
        out[off..off + src.len()].copy_from_slice(src);
        out
    }
}

#[derive(Debug, PartialEq, Eq)]
enum RecordPoints {
    Independent(Vec<Vec<F128>>),
    Prefixes(Vec<F128>),
}

impl RecordPoints {
    fn get(&self, index: usize) -> Option<&[F128]> {
        match self {
            Self::Independent(points) => points.get(index).map(Vec::as_slice),
            Self::Prefixes(point) => point.get(..index),
        }
    }
}

/// Record points and the index of the point used by each admitted rectangle.
#[derive(Debug, PartialEq, Eq)]
pub(crate) struct RecordWindows {
    points: RecordPoints,
    segments: Vec<(Rect, usize)>,
    scales: Arc<Vec<F128>>,
    span_count: usize,
    /// Minimum `1 << log_rows` covering every aligned segment rectangle when
    /// prevalidated at construction, enabling O(1) fused `TensorRead::check`.
    max_row_end: Option<u64>,
    /// Common local prefix width per logical segment when prevalidated.
    segment_widths: Vec<u16>,
    /// Optional deferred port family payload carried through a sentinel `TensorClaim`.
    deferred: Option<Box<DeferredPortFamily>>,
}

impl RecordWindows {
    pub(crate) fn new(points: Vec<Vec<F128>>, segments: Vec<(Rect, usize)>) -> Arc<Self> {
        Arc::new(Self {
            points: RecordPoints::Independent(points),
            segments,
            scales: Arc::new(Vec::new()),
            span_count: 1,
            max_row_end: None,
            segment_widths: Vec::new(),
            deferred: None,
        })
    }

    pub(crate) fn deferred_sentinel(family: DeferredPortFamily) -> TensorClaim {
        let geometry = Arc::new(Self {
            points: RecordPoints::Independent(Vec::new()),
            segments: Vec::new(),
            scales: Arc::new(Vec::new()),
            span_count: 0,
            max_row_end: None,
            segment_widths: Vec::new(),
            deferred: Some(Box::new(family)),
        });
        TensorClaim {
            reads: vec![TensorRead {
                rect: Rect {
                    column: 0,
                    row: 0,
                    log_columns: 0,
                    log_rows: 0,
                },
                windows: vec![Window::PlacedEq(PlacedEq {
                    geometry,
                    segment: 0,
                    point_index: 0,
                    fused: false,
                })],
                omitted: Vec::new(),
            }],
            value: F128::zero(),
        }
    }

    pub(crate) fn take_deferred(claim: TensorClaim) -> Result<DeferredPortFamily, TensorClaim> {
        let is_sentinel = claim.reads.len() == 1
            && claim.reads.first().is_some_and(|read| {
                matches!(
                    read.windows.as_slice(),
                    [Window::PlacedEq(eq)] if eq.geometry.deferred.is_some()
                )
            });
        if !is_sentinel {
            return Err(claim);
        }
        let mut reads = claim.reads;
        let Some(read) = reads.pop() else {
            return Err(TensorClaim {
                reads,
                value: claim.value,
            });
        };
        let mut windows = read.windows;
        let Some(Window::PlacedEq(eq)) = windows.pop() else {
            return Err(TensorClaim {
                reads: vec![TensorRead {
                    rect: read.rect,
                    windows,
                    omitted: read.omitted,
                }],
                value: claim.value,
            });
        };
        match Arc::try_unwrap(eq.geometry) {
            Ok(mut inner) => match inner.deferred.take() {
                Some(fam) => Ok(*fam),
                None => Err(TensorClaim {
                    reads: Vec::new(),
                    value: claim.value,
                }),
            },
            Err(arc) => match &arc.deferred {
                Some(fam) => Ok((**fam).clone()),
                None => Err(TensorClaim {
                    reads: Vec::new(),
                    value: claim.value,
                }),
            },
        }
    }

    pub(crate) fn window(self: &Arc<Self>, segment: usize) -> Option<Window> {
        let &(_, point) = self.segments.get(segment)?;
        let _ = self.points.get(point)?;
        Some(Window::PlacedEq(PlacedEq {
            geometry: Arc::clone(self),
            segment: u32::try_from(segment).ok()?,
            point_index: u32::try_from(point).ok()?,
            fused: false,
        }))
    }

    pub(crate) fn fused_window(self: &Arc<Self>, first_segment: usize) -> Option<Window> {
        let end = first_segment.checked_add(self.span_count)?;
        if end > self.segments.len() || self.span_count == 0 {
            return None;
        }
        let &(_, first_point) = self.segments.get(first_segment)?;
        if self.segment_widths.is_empty() {
            for span in 0..self.span_count {
                let &(_, point) = self.segments.get(first_segment + span)?;
                let _ = self.points.get(point)?;
            }
        }
        Some(Window::PlacedEq(PlacedEq {
            geometry: Arc::clone(self),
            segment: u32::try_from(first_segment).ok()?,
            point_index: u32::try_from(first_point).ok()?,
            fused: self.span_count > 1,
        }))
    }
}

/// An equality window with the producer's segment index.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PlacedEq {
    geometry: Arc<RecordWindows>,
    segment: u32,
    point_index: u32,
    fused: bool,
}

impl PlacedEq {
    /// The record coordinates, low variable first.
    pub fn point(&self) -> &[F128] {
        self.geometry
            .points
            .get(self.point_index as usize)
            .unwrap_or_default()
    }

    #[inline(always)]
    pub(crate) fn segment_index(&self) -> usize {
        self.segment as usize
    }

    pub(crate) fn is_fused(&self) -> bool {
        self.fused
    }

    pub(crate) fn span_count(&self) -> usize {
        if self.fused {
            self.geometry.span_count
        } else {
            1
        }
    }

    pub(crate) fn span_rect_and_point(&self, span: usize) -> Option<(Rect, &[F128])> {
        let &(rect, point_index) = self
            .geometry
            .segments
            .get((self.segment as usize).checked_add(span)?)?;
        Some((rect, self.geometry.points.get(point_index)?))
    }

    pub(crate) fn span_scale(&self, span: usize) -> F128 {
        if self.fused {
            self.geometry
                .scales
                .get(span)
                .copied()
                .unwrap_or_else(F128::one)
        } else {
            F128::one()
        }
    }

    pub(crate) fn span_at(&self, span: usize, point: &[F128]) -> F128 {
        let Some((_, coords)) = self.span_rect_and_point(span) else {
            return F128::zero();
        };
        self.span_scale(span)
            * coords
                .iter()
                .zip(point)
                .map(|(&p, &x)| F128::one() + p + x)
                .product::<F128>()
    }

    pub(crate) fn span_at_vertex(&self, span: usize, index: usize) -> F128 {
        let Some((_, coords)) = self.span_rect_and_point(span) else {
            return F128::zero();
        };
        self.span_scale(span)
            * coords
                .iter()
                .enumerate()
                .map(|(bit, &p)| eq_bit(index >> bit & 1 == 1, p))
                .product::<F128>()
    }
}

/// A Boolean equality point stored as its vertex and dimension.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BooleanVertex {
    offset: usize,
    width: usize,
}

impl BooleanVertex {
    pub fn coordinates(self) -> impl ExactSizeIterator<Item = F128> + DoubleEndedIterator {
        (0..self.width).map(move |bit| boolean(self.offset >> bit & 1 == 1))
    }
}

/// One factor of a tensor weight on consecutive local variables, low first.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Window {
    /// `eq(p, x_V)`. A Boolean `p` is an offset selector.
    Eq(Vec<F128>),
    Vertex(BooleanVertex),
    /// The multilinear extension of a public vector of `2^v` entries, `v ≤ 12`.
    Table(Vec<F128>),
    /// `eq(point, x) + constant`, retaining the affine digit-zero substitution.
    AffineEq {
        point: Vec<F128>,
        constant: F128,
    },
    /// A record point shared by construction; its row restriction is cached by identity.
    SharedEq(Arc<Vec<F128>>),
    PlacedEq(PlacedEq),
    /// A table window retaining a slice of another weight's storage.
    SharedTable(SharedTable),
}

impl Window {
    pub(crate) fn vertex(offset: usize, width: usize) -> Option<Self> {
        (width < usize::BITS as usize && offset < 1 << width)
            .then_some(Self::Vertex(BooleanVertex { offset, width }))
    }

    pub(crate) fn shared_table(table: &Arc<Vec<F128>>, range: Range<usize>) -> Option<Self> {
        SharedTable::new(table, range).map(Self::SharedTable)
    }

    /// The entries of an owned or dense shared table window.
    pub fn table_entries(&self) -> Option<&[F128]> {
        match self {
            Self::Table(entries) => Some(entries),
            Self::SharedTable(table) if table.is_dense() => Some(table.entries()),
            Self::SharedTable(_)
            | Self::Eq(_)
            | Self::Vertex(_)
            | Self::SharedEq(_)
            | Self::PlacedEq(_)
            | Self::AffineEq { .. } => None,
        }
    }

    /// `(offset, nonzero_slice, logical_len)` of an owned or shared table window.
    #[inline(always)]
    pub(crate) fn table_slice(&self) -> Option<(usize, &[F128], usize)> {
        match self {
            Self::Table(entries) => Some((0, entries, entries.len())),
            Self::SharedTable(table) => Some((table.offset(), table.slice(), table.len())),
            Self::Eq(_)
            | Self::Vertex(_)
            | Self::SharedEq(_)
            | Self::PlacedEq(_)
            | Self::AffineEq { .. } => None,
        }
    }

    /// Its variable count. [`TensorClaim::check`] validates table lengths.
    pub fn variables(&self) -> usize {
        match self {
            Self::Eq(point) | Self::AffineEq { point, .. } => point.len(),
            Self::Vertex(vertex) => vertex.width,
            Self::SharedEq(point) => point.len(),
            Self::PlacedEq(eq) => eq.point().len(),
            Self::Table(entries) => entries.len().max(1).ilog2() as usize,
            Self::SharedTable(table) => table.len().max(1).ilog2() as usize,
        }
    }

    /// The window at a point of its own variables, low first.
    pub fn at(&self, point: &[F128]) -> F128 {
        match self {
            Self::Eq(p) => p
                .iter()
                .zip(point)
                .map(|(&p, &x)| F128::one() + p + x)
                .product(),
            Self::Vertex(vertex) => point
                .iter()
                .take(vertex.width)
                .enumerate()
                .map(|(bit, &x)| eq_bit(vertex.offset >> bit & 1 == 1, x))
                .product(),
            Self::PlacedEq(eq) => eq.span_at(0, point),
            Self::SharedEq(p) => p
                .iter()
                .zip(point)
                .map(|(&p, &x)| F128::one() + p + x)
                .product(),
            Self::AffineEq { point: p, constant } => {
                p.iter()
                    .zip(point)
                    .map(|(&p, &x)| F128::one() + p + x)
                    .product::<F128>()
                    + *constant
            }
            Self::Table(entries) => {
                let mut weights = Vec::new();
                let mut fold = Vec::new();
                let values = fold_low(entries, point, &mut weights, &mut fold);
                values.first().copied().unwrap_or_default()
            }
            Self::SharedTable(table) => {
                let owned;
                let entries = if table.is_dense() {
                    table.entries()
                } else {
                    owned = table.to_dense_vec();
                    &owned
                };
                let mut weights = Vec::new();
                let mut fold = Vec::new();
                let values = fold_low(entries, point, &mut weights, &mut fold);
                values.first().copied().unwrap_or_default()
            }
        }
    }

    /// The window at the vertex whose bit `l` is variable `l`.
    pub fn at_vertex(&self, index: usize) -> F128 {
        match self {
            Self::Eq(p) => p
                .iter()
                .enumerate()
                .map(|(l, &p)| eq_bit(index >> l & 1 == 1, p))
                .product(),
            Self::Vertex(vertex) => boolean(index & ((1 << vertex.width) - 1) == vertex.offset),
            Self::Table(entries) => entries.get(index).copied().unwrap_or_default(),
            Self::SharedTable(table) => index
                .checked_sub(table.offset())
                .and_then(|local| table.slice().get(local))
                .copied()
                .unwrap_or_default(),
            Self::PlacedEq(eq) => eq.span_at_vertex(0, index),
            Self::SharedEq(point) => point
                .iter()
                .enumerate()
                .map(|(bit, &p)| eq_bit(index >> bit & 1 == 1, p))
                .product(),
            Self::AffineEq { point, constant } => {
                point
                    .iter()
                    .enumerate()
                    .map(|(bit, &p)| eq_bit(index >> bit & 1 == 1, p))
                    .product::<F128>()
                    + *constant
            }
        }
    }

    fn check(&self) -> Result<(), BinaryJoltVerifierError> {
        if let Some((_, _, len)) = self.table_slice() {
            if !len.is_power_of_two() || len > 1 << MAX_TABLE_VARIABLES {
                return Err(failure(format!(
                    "a table window has {len} entries, not a power of two up to 2^{MAX_TABLE_VARIABLES}",
                )));
            }
        }
        Ok(())
    }
}

fn fold_low<'a>(
    entries: &'a [F128],
    point: &[F128],
    weights: &'a mut Vec<F128>,
    scratch: &mut Vec<F128>,
) -> &'a [F128] {
    let Some((&first, rest)) = point.split_first() else {
        return entries;
    };
    // Every `extend` below takes a `TrustedLen` iterator, so the guest writes each
    // folded entry without a per-element capacity check.
    let fold = |input: &[F128], x: F128, output: &mut Vec<F128>| {
        output.clear();
        output.reserve_exact(input.len() / 2);
        let (pairs, _) = input.as_chunks::<2>();
        output.extend(pairs.iter().map(|&[a, b]| a + x * (a + b)));
    };
    fold(entries, first, weights);
    for &x in rest {
        fold(weights, x, scratch);
        std::mem::swap(weights, scratch);
    }
    weights
}

/// A tensor weight on one rectangle of the committed table.
/// Local bit `l < rect.log_columns` is column bit `l`, the rest row bits; the
/// windows cover the local variables in order.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TensorRead {
    pub rect: Rect,
    pub windows: Vec<Window>,
    /// Local columns, below `2^rect.log_columns`, outside the claim's exact mask.
    pub omitted: Vec<usize>,
}

impl TensorRead {
    fn fused_eq(&self) -> Option<(&PlacedEq, &[Window])> {
        let (last, prefix) = self.windows.split_last()?;
        match last {
            Window::PlacedEq(eq) if eq.is_fused() => Some((eq, prefix)),
            Window::Eq(_)
            | Window::Vertex(_)
            | Window::Table(_)
            | Window::AffineEq { .. }
            | Window::SharedEq(_)
            | Window::PlacedEq(_)
            | Window::SharedTable(_) => None,
        }
    }

    /// Local variables `s`.
    pub fn variables(&self) -> usize {
        (self.rect.log_columns + self.rect.log_rows) as usize
    }

    /// Checks the windows cover the local variables and the rectangle is an
    /// aligned subcube of a table of `2^log_rows` rows.
    pub fn check(&self, log_rows: usize) -> Result<(), BinaryJoltVerifierError> {
        let check_rect = |rect: Rect, covered: usize| -> Result<(), BinaryJoltVerifierError> {
            let local_vars = (rect.log_columns + rect.log_rows) as usize;
            if covered != local_vars {
                return Err(failure(format!(
                    "windows cover {covered} of {local_vars} local variables"
                )));
            }
            let Rect {
                column,
                row,
                log_columns,
                log_rows: height,
            } = rect;
            let aligned = log_columns <= 8
                && log_rows < u64::BITS as usize
                && column & ((1usize << log_columns) - 1) == 0
                && column + (1usize << log_columns) <= SHEET_COLUMNS
                && (height as usize) <= log_rows
                && row & ((1u64 << height) - 1) == 0
                && row + (1u64 << height) <= 1u64 << log_rows;
            if !aligned {
                return Err(failure(format!(
                    "rectangle {rect:?} is not an aligned subcube of 2^{log_rows} rows"
                )));
            }
            if let Some(&local) = self.omitted.iter().find(|&&c| c >> log_columns != 0) {
                return Err(failure(format!(
                    "omitted column {local} is outside the rectangle"
                )));
            }
            Ok(())
        };
        if let Some((eq, prefix)) = self.fused_eq() {
            let mut prefix_vars = 0usize;
            for window in prefix {
                window.check()?;
                prefix_vars += window.variables();
            }
            let first = eq
                .span_rect_and_point(0)
                .ok_or_else(|| failure("fused span outside its geometry"))?
                .0;
            if first != self.rect {
                return Err(failure("fused read rectangle disagrees with its first span"));
            }
            if let Some(max_end) = eq.geometry.max_row_end {
                let span_count = eq.geometry.span_count;
                if self.omitted.is_empty()
                    && log_rows < u64::BITS as usize
                    && max_end <= (1u64 << log_rows)
                    && span_count != 0
                    && (eq.segment as usize).is_multiple_of(span_count)
                    && eq
                        .geometry
                        .segment_widths
                        .get(eq.segment as usize / span_count)
                        .is_some_and(|&w| usize::from(w) == prefix_vars)
                {
                    return Ok(());
                }
            }
            for span in 0..eq.span_count() {
                let (rect, point) = eq
                    .span_rect_and_point(span)
                    .ok_or_else(|| failure("fused span outside its geometry"))?;
                check_rect(rect, prefix_vars + point.len())?;
            }
            return Ok(());
        }
        let mut covered = 0usize;
        for window in &self.windows {
            window.check()?;
            covered += window.variables();
        }
        check_rect(self.rect, covered)
    }

    /// `ω` at a local point, low first.
    pub fn weight(&self, local: &[F128]) -> F128 {
        Self::windows_weight(&self.windows, local)
    }

    fn windows_weight(windows: &[Window], mut rest: &[F128]) -> F128 {
        let mut product = F128::one();
        for window in windows {
            let (own, tail) = rest.split_at(window.variables().min(rest.len()));
            product *= window.at(own);
            rest = tail;
        }
        product
    }

    /// `ω` at local index `x`.
    pub fn weight_at(&self, x: u64) -> F128 {
        Self::windows_weight_at(&self.windows, x).0
    }

    fn windows_weight_at(windows: &[Window], x: u64) -> (F128, usize) {
        let mut shift = 0;
        let mut product = F128::one();
        for window in windows {
            let v = window.variables();
            let index = (x >> shift) & ((1u64 << v) - 1);
            product *= window.at_vertex(index as usize);
            shift += v;
        }
        (product, shift)
    }

    fn span_lifted_at_cell(
        &self,
        rect: Rect,
        windows: &[Window],
        tail: Option<(&PlacedEq, usize)>,
        column: usize,
        row: u64,
    ) -> F128 {
        if !rect.contains(column, row) {
            return F128::zero();
        }
        let local_column = column - rect.column;
        if self.omitted.contains(&local_column) {
            return F128::zero();
        }
        let x = local_column as u64 | (row - rect.row) << rect.log_columns;
        let (product, shift) = Self::windows_weight_at(windows, x);
        match tail {
            Some((eq, span)) => product * eq.span_at_vertex(span, (x >> shift) as usize),
            None => product,
        }
    }

    /// `ω̂` at the table cell `(column, row)`: zero off the rectangle and on omitted columns.
    pub fn lifted_at_cell(&self, column: usize, row: u64) -> F128 {
        if let Some((eq, prefix)) = self.fused_eq() {
            return (0..eq.span_count())
                .map(|span| {
                    let Some((rect, _)) = eq.span_rect_and_point(span) else {
                        return F128::zero();
                    };
                    self.span_lifted_at_cell(rect, prefix, Some((eq, span)), column, row)
                })
                .sum();
        }
        self.span_lifted_at_cell(self.rect, &self.windows, None, column, row)
    }

    fn span_lifted(
        &self,
        rect: Rect,
        windows: &[Window],
        tail: Option<(&PlacedEq, usize)>,
        cycle: &[F128],
        column: usize,
        sheet: u64,
    ) -> F128 {
        let Rect {
            column: start,
            row,
            log_columns,
            log_rows: height,
        } = rect;
        let (log_t, height) = (cycle.len(), height as usize);
        if !(start..start + (1 << log_columns)).contains(&column) {
            return F128::zero();
        }
        let local_column = column - start;
        if self.omitted.contains(&local_column) {
            return F128::zero();
        }
        // Row bits from `max(h, log T)` are Boolean in both the offset and the sheet.
        let high = height.max(log_t);
        if (sheet << log_t) >> high != row >> high {
            return F128::zero();
        }
        // Offset selectors on the fixed cycle bits `h..log T`.
        let selector: F128 = (height..log_t)
            .map(|l| eq_bit(row >> l & 1 == 1, cycle.get(l).copied().unwrap_or_default()))
            .product();
        let local: Vec<F128> = (0..log_columns as usize)
            .map(|l| boolean(local_column >> l & 1 == 1))
            .chain((0..height).map(|l| match cycle.get(l) {
                Some(&x) => x,
                None => boolean((sheet >> (l - log_t)) & 1 == 1),
            }))
            .collect();
        let weight = match tail {
            Some((eq, span)) => {
                let prefix_vars: usize = windows.iter().map(Window::variables).sum();
                let (head, rest) = local.split_at(prefix_vars.min(local.len()));
                Self::windows_weight(windows, head) * eq.span_at(span, rest)
            }
            None => Self::windows_weight(windows, &local),
        };
        selector * weight
    }

    /// `ω̂(x, z)` at the cycle point `cycle` and the Boolean column `column` of committed sheet
    /// `sheet`. Table row bits below `log T` are cycle coordinates, the rest sheet bits.
    pub fn lifted(&self, cycle: &[F128], column: usize, sheet: u64) -> F128 {
        if let Some((eq, prefix)) = self.fused_eq() {
            return (0..eq.span_count())
                .map(|span| {
                    let Some((rect, _)) = eq.span_rect_and_point(span) else {
                        return F128::zero();
                    };
                    self.span_lifted(rect, prefix, Some((eq, span)), cycle, column, sheet)
                })
                .sum();
        }
        self.span_lifted(self.rect, &self.windows, None, cycle, column, sheet)
    }
}

/// One linear target on one or more owner views. A combined read keeps one
/// coefficient even when its views occupy different placement rectangles.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TensorClaim {
    pub reads: Vec<TensorRead>,
    pub value: F128,
}

impl TensorClaim {
    pub fn check(&self, log_rows: usize) -> Result<(), BinaryJoltVerifierError> {
        if self.reads.is_empty() {
            return Err(failure("a tensor claim has no linear reads"));
        }
        for read in &self.reads {
            read.check(log_rows)?;
        }
        Ok(())
    }

    pub fn lifted_at_cell(&self, column: usize, row: u64) -> F128 {
        self.reads
            .iter()
            .map(|read| read.lifted_at_cell(column, row))
            .sum()
    }

    pub fn lifted(&self, cycle: &[F128], column: usize, sheet: u64) -> F128 {
        self.reads
            .iter()
            .map(|read| read.lifted(cycle, column, sheet))
            .sum()
    }
}

#[cfg(test)]
#[expect(
    clippy::unwrap_used,
    clippy::indexing_slicing,
    reason = "tests evaluate small dense tables"
)]
pub(crate) mod tests;
