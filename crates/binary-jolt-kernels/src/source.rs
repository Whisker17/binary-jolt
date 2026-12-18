//! Shared packed inputs for sum-check kernels. Digits are absent or smaller than
//! `2^bits(column)`; a row-based column is a function of the bytecode row alone.

use self::layout::TraceLayout;
use self::trace::{DigitWord, TraceGeometry};
use jolt_field::JoltField;
use jolt_kernel_algorithms::lazy_ra::{ChunkIndexSource, GatherRow};
use jolt_utils::unsafe_allocate_zero_vec;
use rayon::prelude::*;
use std::mem::size_of;
use std::num::NonZeroUsize;
use std::ops::Range;
use std::sync::Arc;
use thiserror::Error;

mod decoder;
pub mod layout;
pub(crate) use decoder::TraceDecoder;
pub use decoder::{ColumnDecode, EncodedField, TraceDecodePlan};
pub mod trace;
mod validation;
mod walk;
use validation::{CycleValidation, GroupChunk};

/// Identifies the complete memory walk selected by the production preparation descriptor.
#[cfg(feature = "test-utils")]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PreparationShape {
    Other,
    WitnessMemory,
}

/// A malformed block of lane words or flags.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Error)]
#[error("lane block of {len} cycles at {start} exceeds {cycles} cycles")]
pub struct LaneBlockError {
    pub start: usize,
    pub len: usize,
    pub cycles: usize,
}

/// Trace words, bytecode words and optional one-hot digits.
/// A `by_row(column)` column satisfies
/// `digit(column, cycle) == row_digit(column, bytecode_index(cycle))`.
/// Invalid word, column, cycle and row indices return zero or absence.
/// All dimensions and values must remain immutable while the source is shared;
/// checked adapters validate this data once and subsequently read it directly.
pub trait CycleSource: Send + Sync + 'static {
    fn cycles(&self) -> usize;
    fn trace_words(&self) -> usize;
    fn trace_word(&self, word: usize, cycle: usize) -> u64;
    /// Writes `trace_word(word, j)` for the cycles `j` of `start..start + out.len()`,
    /// in order. A source holding word columns checks the range once here and
    /// not once per cycle. Transitional: an invalid word, a cycle past
    /// `cycles()`, or a cycle index that overflows `usize` reads zero, which no
    /// new caller may rely on; this method is deleted with `CycleSource`.
    fn trace_word_block(&self, word: usize, start: usize, out: &mut [u64]) {
        for (offset, slot) in out.iter_mut().enumerate() {
            *slot = start
                .checked_add(offset)
                .map_or(0, |cycle| self.trace_word(word, cycle));
        }
    }
    fn bytecode_rows(&self) -> usize;
    fn bytecode_words(&self) -> usize;
    fn bytecode_word(&self, word: usize, row: usize) -> u64;
    fn bytecode_index(&self, cycle: usize) -> usize;
    fn digit_columns(&self) -> usize;
    fn bits(&self, column: usize) -> usize;
    fn by_row(&self, column: usize) -> bool;
    fn digit(&self, column: usize, cycle: usize) -> Option<usize>;
    /// Writes encoded digits in cycle-major, column-list order: slot
    /// `(j - cycles.start) * digit_columns() + c` is zero for absence and
    /// `min(d.saturating_add(1), u16::MAX)` for `digit(c, j) == Some(d)`.
    /// Saturation preserves range rejection even for an over-wide malformed digit.
    /// Every output slot is written. If the output length differs from
    /// `cycles.len() * digit_columns()` (including overflow), all slots are zeroed
    /// and no digit is read. Empty/reversed ranges therefore require empty output.
    /// An override decodes the same storage with the same field description as
    /// `digit`: these are two views of one immutable digit function.
    /// Preparation rechecks agreement in rejected tiles, and in every tile when
    /// row-based validation uses the uncached sparse path. Agreement in any
    /// other accepted tile is the source's obligation. No unsafe operation in this
    /// crate may rely on that obligation; later source reads use safe indexing
    /// or masking.
    fn digits(&self, cycles: Range<usize>, out: &mut [u16]) {
        self.digits_prefix(cycles, self.digit_columns(), out);
    }
    /// Writes the first `columns` digits using the encoding and cycle-major order
    /// of `digits`, with `columns` slots per cycle. A column count above
    /// `digit_columns()` or a mismatched checked
    /// output length zeroes all slots without reading any digit.
    fn digits_prefix(&self, cycles: Range<usize>, columns: usize, out: &mut [u16]) {
        if columns > self.digit_columns()
            || cycles.len().checked_mul(columns) != Some(out.len())
            || columns == 0
        {
            out.fill(0);
            return;
        }
        for (cycle, row) in cycles.zip(out.chunks_exact_mut(columns)) {
            for (column, slot) in row.iter_mut().enumerate() {
                *slot = encode_digit(self.digit(column, cycle));
            }
        }
    }
    fn row_digit(&self, column: usize, row: usize) -> Option<usize>;
}

/// Numerical dimensions used to compile device recipes without reading rows.
pub struct SourceDimensions {
    cycles: usize,
    rows: usize,
    trace_words: usize,
    bytecode_words: usize,
    widths: Vec<usize>,
}
impl SourceDimensions {
    pub fn from_geometry<D: DigitWord>(source: &impl TraceGeometry<D>) -> Self {
        let layout = source.layout();
        Self {
            cycles: source.cycles(),
            rows: source.bytecode_rows(),
            trace_words: layout.trace_words(),
            bytecode_words: TraceLayout::BYTECODE_WORDS,
            widths: (0..layout.digit_columns())
                .map(|c| layout.bits(c).unwrap_or(0))
                .collect(),
        }
    }
    pub(crate) fn from_source(source: &impl CycleSource) -> Self {
        Self {
            cycles: source.cycles(),
            rows: source.bytecode_rows(),
            trace_words: source.trace_words(),
            bytecode_words: source.bytecode_words(),
            widths: (0..source.digit_columns())
                .map(|c| source.bits(c))
                .collect(),
        }
    }
    pub(crate) fn cycles(&self) -> usize {
        self.cycles
    }
    pub(crate) fn bytecode_rows(&self) -> usize {
        self.rows
    }
    /// The trace words the sources serve, with zicclsm's delayed words.
    pub fn trace_words(&self) -> usize {
        self.trace_words
    }
    pub(crate) fn bytecode_words(&self) -> usize {
        self.bytecode_words
    }
    pub(crate) fn digit_columns(&self) -> usize {
        self.widths.len()
    }
    pub(crate) fn bits(&self, column: usize) -> usize {
        self.widths.get(column).copied().unwrap_or(0)
    }
}

/// Invalid source dimensions, column selection or source digits.
#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum SourceError {
    #[error("cycle count {cycles} is not a power of two")]
    CycleCount { cycles: usize },
    #[error("bytecode row count {rows} is not a power of two")]
    BytecodeRows { rows: usize },
    #[error("column {column} is outside {columns} digit columns")]
    Column { column: usize, columns: usize },
    #[error("column {column} width {bits} exceeds the 15-bit source limit")]
    Width { column: usize, bits: usize },
    #[error("{columns} digit columns exceed the stack tile limit {max_columns}")]
    ColumnCapacity { columns: usize, max_columns: usize },
    #[error("bulk digit {encoded} disagrees with {digit:?} at column {column}, cycle {cycle}")]
    DigitView {
        column: usize,
        cycle: usize,
        encoded: u16,
        digit: Option<usize>,
    },
    #[error("column {column} width {bits} exceeds group limit {max_bits}")]
    GroupWidth {
        column: usize,
        bits: usize,
        max_bits: usize,
    },
    #[error("column {column} has no digit at cycle {cycle}")]
    MissingDigit { column: usize, cycle: usize },
    #[error("cycle {cycle} selects bytecode row {row} outside {rows} rows")]
    BytecodeIndex {
        cycle: usize,
        row: usize,
        rows: usize,
    },
    #[error("column {column} at cycle {cycle} has digit {digit} outside bound {bound}")]
    Digit {
        column: usize,
        cycle: usize,
        digit: usize,
        bound: usize,
    },
    #[error("column {column} at bytecode row {row} has digit {digit} outside bound {bound}")]
    RowDigitRange {
        column: usize,
        row: usize,
        digit: usize,
        bound: usize,
    },
    #[error("row-based column {column} disagrees with row {row} at cycle {cycle}")]
    RowDigit {
        column: usize,
        cycle: usize,
        row: usize,
    },
    #[error("validation scratch {name} with {len} elements of {element_size} bytes cannot be represented")]
    ValidationScratchSize {
        name: &'static str,
        len: usize,
        element_size: usize,
    },
}

/// A row-based digit at or above its column's `2^bits` bound, found by a
/// checked row read. Preparation rejects such sources first, so a consumer
/// reports this only for a source whose digits changed after preparation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Error)]
#[error("row-based column {column} at bytecode row {row} has digit {digit} outside bound {bound}")]
pub struct RowDigitError {
    pub column: usize,
    pub row: usize,
    pub digit: usize,
    pub bound: usize,
}

/// Checked reads of one row-based digit column of a prepared source. A present
/// digit is below `2^bits(column)` or the read fails, so consumers index tables
/// of that size from the read itself rather than from preparation's row check.
#[derive(Debug, Clone, Copy)]
pub(crate) struct RowDigits {
    column: usize,
    bound: usize,
}

impl RowDigits {
    /// `column` must be below `source.digit_columns()`; preparation bounds its
    /// width to 15 bits.
    pub(crate) fn new<S: CycleSource + ?Sized>(source: &S, column: usize) -> Self {
        Self {
            column,
            bound: 1 << source.bits(column),
        }
    }

    #[inline]
    pub(crate) fn read<S: CycleSource + ?Sized>(
        self,
        source: &S,
        row: usize,
    ) -> Result<Option<usize>, RowDigitError> {
        match source.row_digit(self.column, row) {
            Some(digit) if digit >= self.bound => Err(RowDigitError {
                column: self.column,
                row,
                digit,
                bound: self.bound,
            }),
            digit => Ok(digit),
        }
    }
}

fn check_validation_size<T>(len: usize, name: &'static str) -> Result<(), SourceError> {
    let element_size = size_of::<T>();
    if len
        .checked_mul(element_size)
        .is_none_or(|bytes| bytes > isize::MAX as usize)
    {
        return Err(SourceError::ValidationScratchSize {
            name,
            len,
            element_size,
        });
    }
    Ok(())
}

/// Column lists in output order; a column may occur in several groups or twice
/// in one list. Empty groups are valid. Requests are checked before digit reads.
#[derive(Debug, Default)]
pub struct PrepareRequest {
    pub present: Vec<Vec<usize>>,
    pub optional: Vec<Vec<usize>>,
}

/// Owned groups, in the order of each request list.
#[derive(Debug)]
pub struct PreparedGroups {
    pub present: Vec<PresentGroup>,
    pub optional: Vec<OptionalGroup>,
}

impl PreparedGroups {
    /// Projects the groups' checked plans without copying any bytes.
    pub fn plan(&self) -> PreparedGroupPlan {
        PreparedGroupPlan {
            present: self.present.iter().map(|group| group.0.plan()).collect(),
            optional: self.optional.iter().map(|group| group.0.plan()).collect(),
        }
    }
}

/// One requested group, checked against the source's widths, with no storage.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GroupPlan {
    columns: Vec<usize>,
    widths: Vec<usize>,
    cycles: usize,
}

/// A checked [`PrepareRequest`]: the plan of each group, in request order.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PreparedGroupPlan {
    pub present: Vec<GroupPlan>,
    pub optional: Vec<GroupPlan>,
}

/// Bytes decoded outside this crate that a group's plan does not admit.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Error)]
pub enum GroupBytesError {
    #[error("group has {found} bytes, expected {expected}")]
    Length { expected: usize, found: usize },
    #[error("column {column} at cycle {cycle} has byte {byte} outside its encoding")]
    Value {
        column: usize,
        cycle: usize,
        byte: u8,
    },
}

/// Bytes per tile of [`GroupPlan::admits`]'s repeated row of limits, rounded down to
/// whole rows.
const ADOPT_TILE: usize = 4096;
/// Bytes per parallel task of [`GroupPlan::admits`], rounded down to whole tiles.
const ADOPT_BLOCK: usize = 1 << 20;

#[derive(Debug, Clone)]
struct GroupData {
    columns: Vec<usize>,
    widths: Vec<usize>,
    cycles: usize,
    bytes: Vec<u8>,
}

/// Validated, present digits of at most eight bits, owned independently of the
/// source. Only [`ValidatedTrace::prepare`] builds this type, or
/// [`PresentGroup::from_bytes`] from bytes it bounds. Bytes of a cycle
/// are adjacent in column-list order, with no presence encoding.
#[derive(Debug, Clone)]
pub struct PresentGroup(GroupData);

/// Validated optional digits of at most seven bits. Only
/// [`ValidatedTrace::prepare`] builds this type, or [`OptionalGroup::from_bytes`]
/// from bytes it bounds. Each byte is the digit plus
/// one, or zero for absence, in cycle-major, column-list order.
#[derive(Debug, Clone)]
pub struct OptionalGroup(GroupData);

macro_rules! group_accessors {
    ($group:ident) => {
        impl $group {
            pub fn columns(&self) -> &[usize] {
                &self.0.columns
            }
            pub fn widths(&self) -> &[usize] {
                &self.0.widths
            }
            pub fn cycles(&self) -> usize {
                self.0.cycles
            }
            pub fn bytes(&self) -> &[u8] {
                &self.0.bytes
            }
            /// The plan and the bytes, to time re-adopting them through `from_bytes`.
            #[cfg(feature = "test-utils")]
            pub fn into_parts(self) -> (GroupPlan, Vec<u8>) {
                let GroupData {
                    columns,
                    widths,
                    cycles,
                    bytes,
                } = self.0;
                (
                    GroupPlan {
                        columns,
                        widths,
                        cycles,
                    },
                    bytes,
                )
            }
        }
    };
}
group_accessors!(PresentGroup);
group_accessors!(OptionalGroup);

impl ChunkIndexSource for PresentGroup {
    fn num_columns(&self) -> usize {
        self.0.columns.len()
    }
    fn cycles(&self) -> usize {
        self.0.cycles
    }
    #[inline]
    fn index(&self, column: usize, cycle: usize) -> Option<usize> {
        Some(usize::from(
            self.0.bytes[cycle * self.num_columns() + column],
        ))
    }
    fn index_bound(&self, column: usize) -> Option<usize> {
        Some(1 << self.0.widths[column])
    }
}
impl ChunkIndexSource for OptionalGroup {
    fn num_columns(&self) -> usize {
        self.0.columns.len()
    }
    fn cycles(&self) -> usize {
        self.0.cycles
    }
    #[inline]
    fn index(&self, column: usize, cycle: usize) -> Option<usize> {
        let byte = self.0.bytes[cycle * self.num_columns() + column];
        (byte != 0).then(|| usize::from(byte - 1))
    }
    fn index_bound(&self, column: usize) -> Option<usize> {
        Some(1 << self.0.widths[column])
    }

    #[inline]
    fn gather_packed_values<F: JoltField>(
        &self,
        gather: GatherRow<'_, F, (&mut [&mut [F]], usize)>,
    ) -> bool {
        let (tables, width, row, (out, output_row)) = gather.into_parts();
        let columns = self.num_columns();
        let bytes = self.branch_bytes(width, row, 1);
        for (column, (out, table)) in out.iter_mut().zip(tables).enumerate() {
            out[output_row] = Self::branch_sum(table, width, &bytes[column..], columns);
        }
        true
    }

    #[inline]
    fn gather_packed_pairs<F: JoltField>(&self, gather: GatherRow<'_, F, &mut [(F, F)]>) -> bool {
        let (tables, width, row, out) = gather.into_parts();
        let columns = self.num_columns();
        let (lo, hi) = self
            .branch_bytes(width, 2 * row, 2)
            .split_at(width * columns);
        for (column, (out, table)) in out.iter_mut().zip(tables).enumerate() {
            *out = (
                Self::branch_sum(table, width, &lo[column..], columns),
                Self::branch_sum(table, width, &hi[column..], columns),
            );
        }
        true
    }
}

impl OptionalGroup {
    /// The bytes of the `rows` rows from `row` at branch width `width`: the
    /// cycles `row · width` onward, each cycle's bytes in column-list order.
    #[inline]
    fn branch_bytes(&self, width: usize, row: usize, rows: usize) -> &[u8] {
        let cycle_bytes = width * self.num_columns();
        &self.0.bytes[row * cycle_bytes..(row + rows) * cycle_bytes]
    }

    /// A column's branch-table sum over one row: branch `b`'s byte is
    /// `bytes[b · columns]`. Every branch loads an entry and an absent digit
    /// selects zero, so data-dependent absence costs no branch.
    #[inline]
    fn branch_sum<F: JoltField>(table: &[F], width: usize, bytes: &[u8], columns: usize) -> F {
        if table.is_empty() {
            return F::zero();
        }
        let stride = table.len() / width;
        let mut sum = F::zero();
        for (branch, &byte) in bytes.iter().step_by(columns).take(width).enumerate() {
            let entry = table[branch * stride + usize::from(byte.saturating_sub(1))];
            sum += if byte == 0 { F::zero() } else { entry };
        }
        sum
    }
}

impl GroupPlan {
    /// Checks `columns` against `widths` and `max_bits` and the group's byte length.
    pub(crate) fn new(
        columns: Vec<usize>,
        widths: &[usize],
        cycles: usize,
        max_bits: usize,
    ) -> Result<Self, SourceError> {
        let mut selected_widths = Vec::with_capacity(columns.len());
        for &column in &columns {
            let &bits = widths.get(column).ok_or(SourceError::Column {
                column,
                columns: widths.len(),
            })?;
            if bits > max_bits {
                return Err(SourceError::GroupWidth {
                    column,
                    bits,
                    max_bits,
                });
            }
            selected_widths.push(bits);
        }
        let len = cycles
            .checked_mul(columns.len())
            .ok_or(SourceError::ValidationScratchSize {
                name: "group bytes",
                len: cycles,
                element_size: columns.len(),
            })?;
        check_validation_size::<u8>(len, "group bytes")?;
        Ok(Self {
            columns,
            widths: selected_widths,
            cycles,
        })
    }

    pub fn columns(&self) -> &[usize] {
        &self.columns
    }

    pub fn widths(&self) -> &[usize] {
        &self.widths
    }

    pub fn cycles(&self) -> usize {
        self.cycles
    }

    /// `cycles * columns`, checked when the plan was made.
    pub fn len(&self) -> usize {
        self.cycles * self.columns.len()
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Adopts bytes produced elsewhere for this group, checking the length and that
    /// every byte is a value the group's encoding admits: below `2^width` for a
    /// present group, at most `2^width` for an optional one (zero is absence).
    /// Rejected bytes are rescanned in cycle-major order to report the first fault.
    fn adopt(self, bytes: Vec<u8>, optional: bool) -> Result<GroupData, GroupBytesError> {
        if bytes.len() != self.len() {
            return Err(GroupBytesError::Length {
                expected: self.len(),
                found: bytes.len(),
            });
        }
        if !self.admits(&bytes, optional) {
            if let Some(fault) = self.first_fault(&bytes, optional) {
                return Err(fault);
            }
        }
        Ok(GroupData {
            columns: self.columns,
            widths: self.widths,
            cycles: self.cycles,
            bytes,
        })
    }
}

impl GroupPlan {
    /// Whether every byte of `bytes`, of this plan's length, is at most its column's
    /// largest admitted value: `2^width - 1` for a present group, `2^width` for an
    /// optional one, saturated at `u8::MAX` (which admits every byte). Compares
    /// tiles of whole rows against a repeated row of limits without branches, so
    /// the compare vectorizes, over blocks of whole tiles in parallel.
    fn admits(&self, bytes: &[u8], optional: bool) -> bool {
        let stride = self.columns.len();
        if stride == 0 {
            return true;
        }
        let limits = self.widths.iter().map(|&width| {
            let bound = 1_usize << width;
            u8::try_from(if optional { bound } else { bound - 1 }).unwrap_or(u8::MAX)
        });
        let tile = stride * (ADOPT_TILE / stride).max(1);
        let pattern: Vec<u8> = limits.cycle().take(tile).collect();
        let block = tile * (ADOPT_BLOCK / tile).max(1);
        bytes.par_chunks(block).all(|block| {
            block.chunks(tile).all(|tile| {
                tile.iter()
                    .zip(&pattern)
                    .fold(0_u8, |over, (&byte, &limit)| over | u8::from(byte > limit))
                    == 0
            })
        })
    }

    /// The first byte, in cycle-major order, that its column does not admit.
    fn first_fault(&self, bytes: &[u8], optional: bool) -> Option<GroupBytesError> {
        let stride = NonZeroUsize::new(self.columns.len())?;
        bytes
            .chunks_exact(stride.get())
            .enumerate()
            .find_map(|(cycle, row)| {
                row.iter().zip(&self.widths).zip(&self.columns).find_map(
                    |((&byte, &width), &column)| {
                        let bound = 1_usize << width;
                        let valid = if optional {
                            usize::from(byte) <= bound
                        } else {
                            usize::from(byte) < bound
                        };
                        (!valid).then_some(GroupBytesError::Value {
                            column,
                            cycle,
                            byte,
                        })
                    },
                )
            })
    }
}

impl PresentGroup {
    pub(crate) fn plan(&self) -> GroupPlan {
        self.0.plan()
    }

    /// A present group from bytes decoded elsewhere for `plan`, after
    /// [`ValidatedTrace::validate`] checked the source; see [`GroupBytesError`].
    pub fn from_bytes(plan: GroupPlan, bytes: Vec<u8>) -> Result<Self, GroupBytesError> {
        plan.adopt(bytes, false).map(Self)
    }
}

impl OptionalGroup {
    /// An optional group from bytes decoded elsewhere for `plan`, after
    /// [`ValidatedTrace::validate`] checked the source; see [`GroupBytesError`].
    pub fn from_bytes(plan: GroupPlan, bytes: Vec<u8>) -> Result<Self, GroupBytesError> {
        plan.adopt(bytes, true).map(Self)
    }
}

impl GroupData {
    /// The planned group with zeroed bytes when `materialize`, else with none.
    fn allocate(plan: GroupPlan, materialize: bool) -> Self {
        let bytes = if materialize {
            unsafe_allocate_zero_vec(plan.len())
        } else {
            Vec::new()
        };
        Self {
            columns: plan.columns,
            widths: plan.widths,
            cycles: plan.cycles,
            bytes,
        }
    }

    fn plan(&self) -> GroupPlan {
        GroupPlan {
            columns: self.columns.clone(),
            widths: self.widths.clone(),
            cycles: self.cycles,
        }
    }

    fn into_plan(self) -> GroupPlan {
        GroupPlan {
            columns: self.columns,
            widths: self.widths,
            cycles: self.cycles,
        }
    }
}

/// Encodes absence as zero and present digits as a saturating one-based value.
#[inline]
pub fn encode_digit(digit: Option<usize>) -> u16 {
    digit.map_or(0, |digit| {
        digit.saturating_add(1).min(u16::MAX as usize) as u16
    })
}

/// Shared source whose dimensions, indices and every digit column are checked.
/// General preparation reads each row-based digit once and each tile once.
/// Rejected tiles are reread through the scalar accessors to locate their fault.
/// Temporary row caches are dropped before returning; the source owns its data.
/// After dimension and request checks, fault order is: all rows before all cycles; rows ascending, then columns
/// ascending; cycles ascending, then `BytecodeIndex`, then columns ascending,
/// and within a column `DigitView`, `Digit`, `RowDigit`, `MissingDigit`.
/// Tiles are visited in ascending cycle order; rejected tiles use the scalar
/// ladder in that order. Preparation returns the fault of the first offending chunk. A row-based
/// column reads no cache entry at an invalid bytecode index. Parallel
/// completion cannot change this order.
/// The guarantee relies on immutable, agreeing digit views as required by
/// [`CycleSource`].
#[derive(Debug, Clone)]
pub struct ValidatedTrace<S: CycleSource> {
    source: Arc<S>,
    #[cfg(feature = "test-utils")]
    witness_memory: bool,
}

impl<S: CycleSource> ValidatedTrace<S> {
    pub fn new(source: Arc<S>) -> Result<Self, SourceError> {
        Self::prepare(source, PrepareRequest::default()).map(|(trace, _)| trace)
    }

    /// Validates once and writes requested byte groups in that same parallel
    /// walk. Request columns and widths are rejected before any digit read.
    /// Group buffers have exactly `cycles * columns` bytes; row caches and
    /// chunk descriptors are temporary, with no allocation per chunk. Group
    /// column plans are built before the cycle walk. Complete common request
    /// and row layouts select a fixed loop per tile; other layouts use the
    /// general loop, which selects each group encoding per cycle.
    /// At most 128 digit columns of at most 15 bits are accepted. Each active
    /// worker uses an 8 KiB stack tile and two 256-byte column accumulators;
    /// this array payload excludes plans and saved registers.
    pub fn prepare(
        source: Arc<S>,
        request: PrepareRequest,
    ) -> Result<(Self, PreparedGroups), SourceError> {
        Self::prepare_with(source, request, true)
    }

    /// Runs `prepare`'s checks and walk, with its fault order, but writes no group:
    /// returns the checked request plan for a decoder elsewhere, whose bytes enter
    /// through [`PresentGroup::from_bytes`] and [`OptionalGroup::from_bytes`].
    pub fn validate(
        source: Arc<S>,
        request: PrepareRequest,
    ) -> Result<(Self, PreparedGroupPlan), SourceError> {
        let (trace, groups) = Self::prepare_with(source, request, false)?;
        Ok((
            trace,
            PreparedGroupPlan {
                present: groups
                    .present
                    .into_iter()
                    .map(|group| group.0.into_plan())
                    .collect(),
                optional: groups
                    .optional
                    .into_iter()
                    .map(|group| group.0.into_plan())
                    .collect(),
            },
        ))
    }

    pub fn source(&self) -> &Arc<S> {
        &self.source
    }

    /// The descriptor that selects the witness memory walk.
    #[cfg(feature = "test-utils")]
    pub fn preparation_shape(&self) -> PreparationShape {
        if self.witness_memory {
            PreparationShape::WitnessMemory
        } else {
            PreparationShape::Other
        }
    }
}

#[cfg(test)]
mod gather_tests;

#[cfg(test)]
mod adoption_tests {
    use super::{GroupBytesError, GroupPlan, ADOPT_BLOCK};

    fn plan(widths: &[usize], cycles: usize) -> GroupPlan {
        GroupPlan {
            columns: (0..widths.len()).map(|column| 3 * column + 1).collect(),
            widths: widths.to_vec(),
            cycles,
        }
    }

    /// The constructors' rule byte by byte: the first byte in cycle-major order
    /// at or above `2^width` (present) or above it (optional).
    fn expected(plan: &GroupPlan, bytes: &[u8], optional: bool) -> Result<(), GroupBytesError> {
        let stride = plan.columns.len();
        let fault = bytes.iter().enumerate().find(|&(index, &byte)| {
            let bound = 1_usize << plan.widths[index % stride];
            if optional {
                usize::from(byte) > bound
            } else {
                usize::from(byte) >= bound
            }
        });
        fault.map_or(Ok(()), |(index, &byte)| {
            Err(GroupBytesError::Value {
                column: plan.columns[index % stride],
                cycle: index / stride,
                byte,
            })
        })
    }

    #[test]
    fn adoption_matches_the_byte_rule_and_reports_the_first_fault() {
        let mut state = 0x9e37_79b9_7f4a_7c15_u64;
        let mut next = move || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state
        };
        let shapes: [&[usize]; 4] = [
            &[0],
            &[8],
            &[7, 1, 3],
            &[2, 8, 5, 0, 7, 4, 6, 1, 3, 8, 2, 5, 7],
        ];
        let mut faults = 0;
        for widths in shapes {
            for optional in [false, true] {
                let plan = plan(widths, 2 * ADOPT_BLOCK / widths.len() + 17);
                let mut bytes: Vec<u8> = (0..plan.len())
                    .map(|index| {
                        let bound = 1_u64 << widths[index % widths.len()];
                        let values = (bound + u64::from(optional)).min(256);
                        u8::try_from(next() % values).unwrap_or(u8::MAX)
                    })
                    .collect();
                assert!(plan.admits(&bytes, optional));
                assert_eq!(
                    plan.clone().adopt(bytes.clone(), optional).map(|_| ()),
                    Ok(())
                );
                for index in [plan.len() - 1, ADOPT_BLOCK + 4099, ADOPT_BLOCK - 1, 5] {
                    // The smallest byte the column rejects, or `u8::MAX` when it admits all.
                    let rejected =
                        (1_usize << widths[index % widths.len()]) + usize::from(optional);
                    bytes[index] = u8::try_from(rejected).unwrap_or(u8::MAX);
                    let found = plan.clone().adopt(bytes.clone(), optional).map(|_| ());
                    assert_eq!(found, expected(&plan, &bytes, optional));
                    // The tiled check alone is exact, not only safe behind the rescan.
                    assert_eq!(plan.admits(&bytes, optional), found.is_ok());
                    faults += usize::from(found.is_err());
                }
                assert_eq!(
                    plan.clone()
                        .adopt(bytes[1..].to_vec(), optional)
                        .map(|_| ()),
                    Err(GroupBytesError::Length {
                        expected: plan.len(),
                        found: plan.len() - 1,
                    })
                );
            }
        }
        assert!(faults > 0, "some shapes reject the injected bytes");
    }
}
