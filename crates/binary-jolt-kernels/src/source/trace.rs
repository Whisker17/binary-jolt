//! The column-major replay trace and the static bytecode columns it fetches from.

use super::decoder::{TraceDecodePlan, TraceDecoder};
use super::layout::{TraceLayout, REGISTERS};
#[cfg(test)]
use super::CycleSource;
use crate::residency::{CpuResidency, Residency};
use binary_jolt_arith::bytecode::variant_code;
use binary_jolt_arith::{Bytecode, BytecodeRow, Configuration, Variant};
use jolt_field::MaybeAllocative;
use jolt_utils::alloc::{try_zeroed_vec, ZeroBytesValid};
use rayon::prelude::*;
use std::convert::Infallible;
use std::fmt::{Debug, Formatter, Result as FmtResult};
use std::marker::PhantomData;
use std::mem::size_of;
use std::ops::{BitAnd, BitOr, Shl, Shr};
use std::sync::Arc;
use thiserror::Error;

mod view;
pub use view::{TraceBuffers, TraceSlice, TraceView};

mod sealed {
    pub trait Sealed {}
    impl Sealed for u64 {}
    impl Sealed for u128 {}
}
use sealed::Sealed;

/// Backing word for the packed replay digits: `u64` or `u128`.
pub trait DigitWord:
    Sealed
    + Copy
    + MaybeAllocative
    + Default
    + Debug
    + Eq
    + Send
    + Sync
    + 'static
    + BitAnd<Output = Self>
    + BitOr<Output = Self>
    + Shl<usize, Output = Self>
    + Shr<usize, Output = Self>
{
    const BITS: usize;
    fn from_u64(value: u64) -> Self;
    fn low_u64(self) -> u64;
    fn as_u64_slice(_slice: &[Self]) -> Option<&[u64]> {
        None
    }
}
impl DigitWord for u64 {
    const BITS: usize = 64;
    #[inline]
    fn from_u64(value: u64) -> Self {
        value
    }
    #[inline]
    fn low_u64(self) -> u64 {
        self
    }
    #[inline]
    fn as_u64_slice(slice: &[Self]) -> Option<&[u64]> {
        Some(slice)
    }
}
impl DigitWord for u128 {
    const BITS: usize = 128;
    #[inline]
    fn from_u64(value: u64) -> Self {
        Self::from(value)
    }
    #[inline]
    fn low_u64(self) -> u64 {
        self as u64
    }
}

/// A trace column named by a construction error.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TraceColumn {
    /// Word column `TraceLayout` numbers `0..TraceLayout::TRACE_WORDS`.
    Word(usize),
    Digits,
}

/// A structural fault of trace columns or their layout.
#[derive(Clone, Debug, PartialEq, Eq, Error)]
pub enum TraceBuildError<E> {
    #[error("{column:?} has {found} rows, expected {expected}")]
    BufferLength {
        column: TraceColumn,
        expected: usize,
        found: usize,
    },
    #[error("cycle count {cycles} is not a nonempty power of two")]
    CycleCount { cycles: usize },
    #[error("{cycles} rows of {element_size} bytes cannot be allocated")]
    AllocationSize { cycles: usize, element_size: usize },
    #[error("packed digits need {required} bits but the digit word has {available}")]
    PackedWidth { required: usize, available: usize },
    #[error("no decoder is declared for {fields} digit fields")]
    DecoderArity { fields: usize },
    #[error("bytecode view has {found} rows but the packed index has {index_bits} bits")]
    BytecodeRows { index_bits: usize, found: usize },
    #[error(
        "bytecode view of configuration {bytecode} does not match layout configuration {layout}"
    )]
    BytecodeConfiguration {
        layout: Configuration,
        bytecode: Configuration,
    },
    #[error("shared trace relayout changes packed index geometry or configuration")]
    RelayoutGeometry,
    #[error(transparent)]
    Residency(E),
}

impl TraceBuildError<Infallible> {
    /// Carries a host-side structural error to a residency's error type.
    fn into_residency<E>(self) -> TraceBuildError<E> {
        match self {
            Self::BufferLength {
                column,
                expected,
                found,
            } => TraceBuildError::BufferLength {
                column,
                expected,
                found,
            },
            Self::CycleCount { cycles } => TraceBuildError::CycleCount { cycles },
            Self::AllocationSize {
                cycles,
                element_size,
            } => TraceBuildError::AllocationSize {
                cycles,
                element_size,
            },
            Self::PackedWidth {
                required,
                available,
            } => TraceBuildError::PackedWidth {
                required,
                available,
            },
            Self::DecoderArity { fields } => TraceBuildError::DecoderArity { fields },
            Self::BytecodeRows { index_bits, found } => {
                TraceBuildError::BytecodeRows { index_bits, found }
            }
            Self::BytecodeConfiguration { layout, bytecode } => {
                TraceBuildError::BytecodeConfiguration { layout, bytecode }
            }
            Self::RelayoutGeometry => TraceBuildError::RelayoutGeometry,
            Self::Residency(never) => match never {},
        }
    }
}

/// A failure to build the static bytecode columns.
#[derive(Debug, PartialEq, Eq, Error)]
pub enum BytecodeViewError<E> {
    #[error("bytecode view does not support configuration {configuration}")]
    Configuration { configuration: Configuration },
    #[error("bytecode buffers have inconsistent or non-power-of-two row counts")]
    BufferShape,
    #[error("bytecode view allocation failed")]
    Allocation,
    #[error(transparent)]
    Residency(E),
}

const BYTECODE_WORDS: usize = TraceLayout::BYTECODE_WORDS;
const _: () = assert!(REGISTERS * Configuration::RV64I.log_register_count() <= u16::BITS as usize);
const _: () = assert!(REGISTERS * Configuration::ALL_ON.log_register_count() < u32::BITS as usize);

/// Column-major bytecode rows: the four `TraceLayout` bytecode words, the packed
/// `rs1 | rs2 << 5 | rd << 10` registers, and the variant index plus one, with
/// zero for a row without a variant. A view built from a [`Bytecode`] has its
/// rows, whose constructor bounds registers and row count. A view adopted from
/// buffers, by [`BytecodeView::try_from_buffers`] or
/// [`BytecodeView::try_from_wide_buffers`], is checked only for its
/// configuration and the shape of its columns: that they hold a bytecode's rows
/// in this layout, canonical Exit included, is the producer's obligation. A
/// view of a configuration other than `rv64i` is built by
/// [`BytecodeView::host`], or adopted in the same layout by
/// [`BytecodeView::try_from_wide_buffers`]: its `u16` register column
/// is empty, since 64-register operands do not fit it, and its rows' registers
/// are [`wide_register_word`]s in a `u32` column: `rs1 | rs2 << w | rd << 2w`
/// at the configuration's register-index width `w`, with the canonical Exit
/// flag (a variant and Exit) for the device bytecode check at [`exit_shift`],
/// above the three fields every register reader masks out. A mirror of it
/// carries the word, variant and `u32` register columns, so a device reader of
/// the registers reads [`BytecodeView::wide_register_buffer`] when it is present.
/// Such a view and its mirror also carry the per-row Exit column, [`exit_code`]
/// of each row, equal to the bit at [`exit_shift`]; an `rv64i` view has none.
pub struct BytecodeView<R: Residency = CpuResidency> {
    rows: usize,
    words: [R::Buffer<u64>; BYTECODE_WORDS],
    registers: R::Buffer<u16>,
    wide_registers: Option<R::Buffer<u32>>,
    variants: R::Buffer<u8>,
    exits: Option<R::Buffer<u8>>,
    configuration: Configuration,
}

impl<R: Residency> BytecodeView<R> {
    /// Reserves every column with `try_reserve_exact`, so allocation failure is `Allocation`.
    pub fn from_bytecode(
        context: &R::Context,
        bytecode: &Bytecode,
    ) -> Result<Self, BytecodeViewError<R::Error>> {
        if bytecode.configuration() != Configuration::RV64I {
            return Err(BytecodeViewError::Configuration {
                configuration: bytecode.configuration(),
            });
        }
        let rows = bytecode.rows();
        fn column<T>(
            rows: &[BytecodeRow],
            value: impl Fn(&BytecodeRow) -> T,
        ) -> Result<Vec<T>, BytecodeViewError<Infallible>> {
            let mut column = Vec::new();
            column
                .try_reserve_exact(rows.len())
                .map_err(|_| BytecodeViewError::Allocation)?;
            column.extend(rows.iter().map(value));
            Ok(column)
        }
        let host = |error: BytecodeViewError<Infallible>| match error {
            BytecodeViewError::Configuration { configuration } => {
                BytecodeViewError::Configuration { configuration }
            }
            BytecodeViewError::Allocation => BytecodeViewError::Allocation,
            BytecodeViewError::BufferShape => BytecodeViewError::BufferShape,
            BytecodeViewError::Residency(never) => match never {},
        };
        let words = [
            column(rows, |row| row.imm),
            column(rows, |row| row.fall_through_pc),
            column(rows, |row| row.pc_plus_imm),
            column(rows, |row| row.pc),
        ];
        let registers = column(rows, |row| {
            u16::from(row.rs1)
                | (u16::from(row.rs2) << Configuration::RV64I.log_register_count())
                | (u16::from(row.rd) << (2 * Configuration::RV64I.log_register_count()))
        })
        .map_err(host)?;
        let variants = column(rows, |row| variant_code(row.variant)).map_err(host)?;
        let upload = |column: Result<Vec<u64>, BytecodeViewError<Infallible>>| {
            R::from_host(context, column.map_err(host)?).map_err(BytecodeViewError::Residency)
        };
        let [imm, fall_through_pc, pc_plus_imm, pc] = words;
        Ok(Self {
            rows: rows.len(),
            words: [
                upload(imm)?,
                upload(fall_through_pc)?,
                upload(pc_plus_imm)?,
                upload(pc)?,
            ],
            registers: R::from_host(context, registers).map_err(BytecodeViewError::Residency)?,
            wide_registers: None,
            variants: R::from_host(context, variants).map_err(BytecodeViewError::Residency)?,
            exits: None,
            configuration: Configuration::RV64I,
        })
    }

    /// Adopts immutable backend buffers after checking their common row count.
    /// Canonical encoding remains the producer's obligation.
    pub fn try_from_buffers(
        words: [R::Buffer<u64>; BYTECODE_WORDS],
        registers: R::Buffer<u16>,
        variants: R::Buffer<u8>,
    ) -> Result<Self, BytecodeViewError<Infallible>> {
        let rows = Self::adopted_rows(&words, &[R::len(&registers)], &variants)
            .ok_or(BytecodeViewError::BufferShape)?;
        Ok(Self {
            rows,
            words,
            registers,
            wide_registers: None,
            variants,
            exits: None,
            configuration: Configuration::RV64I,
        })
    }

    /// Adopts immutable backend buffers as a view of `configuration`, which must
    /// not be `rv64i`: the four word columns, the rows' [`wide_register_word`]s
    /// (`rs1 | rs2 << w | rd << 2w` at the configuration's register-index width
    /// `w`, with canonical Exit at [`exit_shift`]), the variants and the
    /// per-row Exit table ([`exit_code`] of each row), as [`Self::host`] lays
    /// them out. The configuration and the common row count are checked first,
    /// so a refusal neither allocates nor uploads. The view's `u16` register
    /// column is then the residency's empty buffer, as in [`BytecodeView::mirror`].
    /// Canonical encoding, of both Exit encodings, remains the producer's obligation.
    pub fn try_from_wide_buffers(
        context: &R::Context,
        configuration: Configuration,
        words: [R::Buffer<u64>; BYTECODE_WORDS],
        registers: R::Buffer<u32>,
        variants: R::Buffer<u8>,
        exits: R::Buffer<u8>,
    ) -> Result<Self, BytecodeViewError<R::Error>> {
        if configuration == Configuration::RV64I {
            return Err(BytecodeViewError::Configuration { configuration });
        }
        let rows = Self::adopted_rows(&words, &[R::len(&registers), R::len(&exits)], &variants)
            .ok_or(BytecodeViewError::BufferShape)?;
        Ok(Self {
            rows,
            words,
            registers: R::from_host(context, Vec::new()).map_err(BytecodeViewError::Residency)?,
            wide_registers: Some(registers),
            variants,
            exits: Some(exits),
            configuration,
        })
    }

    /// The common row count of adopted columns, or `None` unless the words and
    /// every column of `lengths` have the variants' length, a power of two of
    /// at least two.
    fn adopted_rows(
        words: &[R::Buffer<u64>; BYTECODE_WORDS],
        lengths: &[usize],
        variants: &R::Buffer<u8>,
    ) -> Option<usize> {
        let rows = R::len(variants);
        (rows.is_power_of_two()
            && rows >= 2
            && lengths.iter().all(|&length| length == rows)
            && words.iter().all(|column| R::len(column) == rows))
        .then_some(rows)
    }

    pub fn rows(&self) -> usize {
        self.rows
    }

    /// The configuration of the bytecode this view was built from.
    pub fn configuration(&self) -> Configuration {
        self.configuration
    }

    /// The packed `rs1 | rs2 << 5 | rd << 10` register word of each row; empty
    /// on a view whose configuration is not `rv64i`.
    pub fn register_buffer(&self) -> &R::Buffer<u16> {
        &self.registers
    }

    /// The [`wide_register_word`] of each row, `rs1 | rs2 << w | rd << 2w` with the
    /// canonical Exit flag at [`exit_shift`]; present exactly on a view whose
    /// configuration is not `rv64i`.
    pub fn wide_register_buffer(&self) -> Option<&R::Buffer<u32>> {
        self.wide_registers.as_ref()
    }

    /// The variant byte of each row: zero without a variant, its index plus one otherwise.
    pub fn variant_buffer(&self) -> &R::Buffer<u8> {
        &self.variants
    }

    /// The Exit byte of each row, [`exit_code`]; present exactly on a view whose
    /// configuration is not `rv64i`, with one entry per row.
    pub fn exit_buffer(&self) -> Option<&R::Buffer<u8>> {
        self.exits.as_ref()
    }

    /// Bytecode word column `word` (in `TraceLayout` numbering), or `None` out of range.
    pub fn word_buffer(&self, word: usize) -> Option<&R::Buffer<u64>> {
        self.words.get(word)
    }
}

/// The bit of a packed `u32` register word that holds the row's Exit flag
/// under `configuration`, just above the three register fields of
/// `configuration.log_register_count()` bits: 18 with hidden registers, 15
/// otherwise. Every producer and reader of that bit takes its position from here.
pub const fn exit_shift(configuration: Configuration) -> u32 {
    3 * configuration.log_register_count() as u32
}

/// `row`'s packed `rs1 | rs2 << w | rd << 2w` register word at
/// `configuration`'s register-index width `w`, with the canonical Exit flag at
/// [`exit_shift`]: set exactly on a row that has a variant and Exit, so a row
/// without a variant keeps the bit clear whatever its `exit` field holds.
pub fn wide_register_word(row: &BytecodeRow, configuration: Configuration) -> u32 {
    let width = configuration.log_register_count();
    u32::from(row.rs1)
        | (u32::from(row.rs2) << width)
        | (u32::from(row.rd) << (2 * width))
        | (u32::from(row.variant.is_some() && row.exit) << exit_shift(configuration))
}

/// A bytecode row's Exit byte: one for a row with a variant whose `exit` is set,
/// zero otherwise, so a row no cycle may fetch never reads as an exit.
pub const fn exit_code(row: &BytecodeRow) -> u8 {
    (row.variant.is_some() && row.exit) as u8
}

/// The static oracle of a view's variant and Exit columns, from the fields of its
/// bytecode `rows`: `variants[k]` is zero for a row without a variant and its
/// index plus one otherwise, `exits[k]` is one exactly for a row with a variant
/// whose `exit` is set, and no exit row lacks a variant. `Err` names the first
/// row that breaks one, or `rows.len()` when a column has another length.
#[cfg(any(test, feature = "test-utils"))]
pub fn check_static_rows(rows: &[BytecodeRow], variants: &[u8], exits: &[u8]) -> Result<(), usize> {
    if variants.len() != rows.len() || exits.len() != rows.len() {
        return Err(rows.len());
    }
    for (index, ((row, &variant), &exit)) in rows.iter().zip(variants).zip(exits).enumerate() {
        let expected = row.variant.map_or(0, |variant| variant.index() + 1);
        let fetchable_exit = row.variant.is_some() && row.exit;
        if usize::from(variant) != expected
            || exit != u8::from(fetchable_exit)
            || (exit != 0 && variant == 0)
        {
            return Err(index);
        }
    }
    Ok(())
}

impl BytecodeView<CpuResidency> {
    /// The host view of any configuration: [`Self::from_bytecode`] under `rv64i`,
    /// and otherwise the word, variant and Exit columns with `u32` packed registers.
    pub fn host(bytecode: &Bytecode) -> Result<Self, BytecodeViewError<Infallible>> {
        let configuration = bytecode.configuration();
        if configuration == Configuration::RV64I {
            return Self::from_bytecode(&(), bytecode);
        }
        let rows = bytecode.rows();
        let column = |value: fn(&BytecodeRow) -> u64| {
            let mut column = Vec::new();
            column
                .try_reserve_exact(rows.len())
                .map_err(|_| BytecodeViewError::Allocation)?;
            column.extend(rows.iter().map(value));
            Ok(column)
        };
        let (mut variants, mut exits) = (Vec::new(), Vec::new());
        for column in [&mut variants, &mut exits] {
            column
                .try_reserve_exact(rows.len())
                .map_err(|_| BytecodeViewError::Allocation)?;
        }
        for row in rows {
            variants.push(variant_code(row.variant));
            exits.push(exit_code(row));
        }
        let mut wide_registers = Vec::new();
        wide_registers
            .try_reserve_exact(rows.len())
            .map_err(|_| BytecodeViewError::Allocation)?;
        wide_registers.extend(
            rows.iter()
                .map(|row| wide_register_word(row, configuration)),
        );
        Ok(Self {
            rows: rows.len(),
            words: [
                column(|row| row.imm)?,
                column(|row| row.fall_through_pc)?,
                column(|row| row.pc_plus_imm)?,
                column(|row| row.pc)?,
            ],
            registers: Vec::new(),
            wide_registers: Some(wide_registers),
            variants,
            exits: Some(exits),
            configuration,
        })
    }

    /// The same rows in residency `R`, copied column by column, so the mirror is
    /// of this view's program by construction. Under a configuration other than
    /// `rv64i` the residency's `u16` register column is empty, as it is here,
    /// and the `u32` registers and the Exit column are copied beside it.
    pub fn mirror<R: Residency>(
        &self,
        context: &R::Context,
    ) -> Result<BytecodeView<R>, BytecodeViewError<R::Error>> {
        fn upload<R: Residency, T: Copy + ZeroBytesValid + Send + Sync + 'static>(
            context: &R::Context,
            column: &[T],
        ) -> Result<R::Buffer<T>, BytecodeViewError<R::Error>> {
            // Every caller uses an unsigned integer column, whose zero is all-zero bytes.
            let mut copy =
                try_zeroed_vec::<T>(column.len()).map_err(|_| BytecodeViewError::Allocation)?;
            for (target, source) in copy.chunks_mut(4096).zip(column.chunks(4096)) {
                if source.iter().any(|value| !value.is_zero()) {
                    target.copy_from_slice(source);
                }
            }
            R::from_host(context, copy).map_err(BytecodeViewError::Residency)
        }
        let [imm, fall_through_pc, pc_plus_imm, pc] = &self.words;
        Ok(BytecodeView {
            rows: self.rows,
            words: [
                upload::<R, _>(context, imm)?,
                upload::<R, _>(context, fall_through_pc)?,
                upload::<R, _>(context, pc_plus_imm)?,
                upload::<R, _>(context, pc)?,
            ],
            registers: upload::<R, _>(context, &self.registers)?,
            wide_registers: self
                .wide_registers
                .as_deref()
                .map(|column| upload::<R, _>(context, column))
                .transpose()?,
            variants: upload::<R, _>(context, &self.variants)?,
            exits: self
                .exits
                .as_deref()
                .map(|column| upload::<R, _>(context, column))
                .transpose()?,
            configuration: self.configuration,
        })
    }

    /// Bytecode word `word` (in `TraceLayout` numbering) of `row`, or `None` out of range.
    #[inline]
    pub(crate) fn word(&self, word: usize, row: usize) -> Option<u64> {
        self.words.get(word)?.get(row).copied()
    }

    /// The packed register word of `row` at this view's register-index width,
    /// or `None` out of range.
    #[inline]
    pub(crate) fn register_word(&self, row: usize) -> Option<u32> {
        if self.configuration == Configuration::RV64I {
            self.registers.get(row).copied().map(u32::from)
        } else {
            self.wide_registers.as_ref()?.get(row).copied()
        }
    }

    /// The variant of `row`, absent out of range and for a row without one.
    #[inline]
    pub(crate) fn variant(&self, row: usize) -> Option<Variant> {
        let index = self.variants.get(row)?.checked_sub(1)?;
        Variant::from_index(usize::from(index))
    }
}

impl Debug for BytecodeView<CpuResidency> {
    fn fmt(&self, f: &mut Formatter<'_>) -> FmtResult {
        f.debug_struct("BytecodeView")
            .field("rows", &self.rows)
            .finish_non_exhaustive()
    }
}

/// Host trace columns before structural validation: `words` in `TraceLayout`'s
/// trace-word order, then one packed digit word per cycle. Building them
/// establishes no agreement with any bytecode or layout; that is the
/// producer's obligation, and [`TraceView::try_from_host`] checks only structure.
pub struct HostTraceColumns<D: DigitWord> {
    pub words: [Vec<u64>; TraceLayout::TRACE_WORDS],
    pub digits: Vec<D>,
}

impl<D: DigitWord> HostTraceColumns<D> {
    /// Zeroed columns of `cycles` rows, each first touched by its own Rayon task.
    pub fn allocate(cycles: usize) -> Result<Self, TraceBuildError<Infallible>> {
        for element_size in [size_of::<u64>(), size_of::<D>()] {
            if cycles
                .checked_mul(element_size)
                .is_none_or(|bytes| bytes > isize::MAX as usize)
            {
                return Err(TraceBuildError::AllocationSize {
                    cycles,
                    element_size,
                });
            }
        }
        let mut words: [Vec<u64>; TraceLayout::TRACE_WORDS] = Default::default();
        let ((), digits) = rayon::join(
            || {
                words
                    .par_iter_mut()
                    .for_each(|column| *column = (0..cycles).map(|_| 0).collect());
            },
            || (0..cycles).map(|_| D::default()).collect(),
        );
        Ok(Self { words, digits })
    }

    /// Mutable access to columns of equal length; `BufferLength` names the first
    /// word column, or the digit column, whose length differs from word column zero.
    pub fn columns_mut(&mut self) -> Result<TraceColumnsMut<'_, D>, TraceBuildError<Infallible>> {
        let expected = self.words[0].len();
        check_lengths(expected, self.words.iter().map(Vec::len), self.digits.len())?;
        Ok(TraceColumnsMut {
            words: self.words.each_mut().map(Vec::as_mut_slice),
            digits: &mut self.digits,
        })
    }
}

fn check_lengths(
    expected: usize,
    words: impl Iterator<Item = usize>,
    digits: usize,
) -> Result<(), TraceBuildError<Infallible>> {
    for (word, found) in words.enumerate() {
        if found != expected {
            return Err(TraceBuildError::BufferLength {
                column: TraceColumn::Word(word),
                expected,
                found,
            });
        }
    }
    if digits != expected {
        return Err(TraceBuildError::BufferLength {
            column: TraceColumn::Digits,
            expected,
            found: digits,
        });
    }
    Ok(())
}

/// The structural checks shared by both trace constructors, in their documented order.
fn check_structure<D: DigitWord>(
    layout: &TraceLayout,
    words: [usize; TraceLayout::TRACE_WORDS],
    cycles: usize,
    bytecode: (usize, Configuration),
) -> Result<TraceDecoder, TraceBuildError<Infallible>> {
    let (bytecode_rows, configuration) = bytecode;
    check_lengths(words[0], words.into_iter(), cycles)?;
    if !cycles.is_power_of_two() {
        return Err(TraceBuildError::CycleCount { cycles });
    }
    let _ = layout.fields().packed::<D>()?;
    let decoder = TraceDecoder::new(layout)?;
    let index_bits = layout.fields().bytecode_index().bits();
    if 1_usize.checked_shl(index_bits as u32) != Some(bytecode_rows) {
        return Err(TraceBuildError::BytecodeRows {
            index_bits,
            found: bytecode_rows,
        });
    }
    if configuration != layout.layout().configuration() {
        return Err(TraceBuildError::BytecodeConfiguration {
            layout: layout.layout().configuration(),
            bytecode: configuration,
        });
    }
    Ok(decoder)
}

/// One range of cycles in every host trace column; all columns have one length.
pub struct TraceColumnsMut<'a, D: DigitWord> {
    words: [&'a mut [u64]; TraceLayout::TRACE_WORDS],
    digits: &'a mut [D],
}

impl<D: DigitWord> TraceColumnsMut<'_, D> {
    pub fn cycles(&self) -> usize {
        self.digits.len()
    }

    /// Disjoint consecutive ranges of `chunk_len` cycles, the last possibly shorter.
    /// Panics if `chunk_len` is zero.
    pub fn into_chunks(self, chunk_len: usize) -> Vec<Self> {
        let mut chunks = Vec::with_capacity(self.cycles().div_ceil(chunk_len));
        let mut rest = self;
        while rest.cycles() > chunk_len {
            let (chunk, tail) = rest.split_at(chunk_len);
            chunks.push(chunk);
            rest = tail;
        }
        if rest.cycles() > 0 {
            chunks.push(rest);
        }
        chunks
    }

    /// Splits every column at `mid`. `columns_mut` checks that all columns have
    /// one length, and splitting keeps it, so the word splits cannot go out of
    /// bounds when the digit split does not; `mid <= self.cycles()` is required.
    fn split_at(self, mid: usize) -> (Self, Self) {
        let [a, b, c, d, e, f] = self.words.map(|column| column.split_at_mut(mid));
        let (digits, rest) = self.digits.split_at_mut(mid);
        (
            Self {
                words: [a.0, b.0, c.0, d.0, e.0, f.0],
                digits,
            },
            Self {
                words: [a.1, b.1, c.1, d.1, e.1, f.1],
                digits: rest,
            },
        )
    }

    /// Writes cycle `offset`'s trace words, in `TraceLayout` order, and packed digits.
    /// Panics if `offset >= self.cycles()`.
    #[inline]
    pub fn write(&mut self, offset: usize, words: [u64; TraceLayout::TRACE_WORDS], digits: D) {
        for (column, value) in self.words.iter_mut().zip(words) {
            column[offset] = value;
        }
        self.digits[offset] = digits;
    }

    /// Overwrites one trace word of an already written cycle.
    /// Panics if `word` or `offset` is out of range.
    #[inline]
    pub fn set_word(&mut self, word: usize, offset: usize, value: u64) {
        self.words[word][offset] = value;
    }
}

/// Structurally checked metadata for planning before replay buffers exist.
#[derive(Clone)]
pub struct TraceShape<D: DigitWord> {
    layout: Arc<TraceLayout>,
    decoder: Arc<TraceDecoder>,
    cycles: usize,
    bytecode_rows: usize,
    digit: PhantomData<D>,
}

/// The geometry shared by rowless preflight and an actual replay trace.
pub trait TraceGeometry<D: DigitWord> {
    fn layout(&self) -> &Arc<TraceLayout>;
    fn cycles(&self) -> usize;
    fn bytecode_rows(&self) -> usize;
    fn decode_plan(&self) -> TraceDecodePlan;
}

impl<D: DigitWord, T: TraceGeometry<D>> TraceGeometry<D> for Arc<T> {
    fn layout(&self) -> &Arc<TraceLayout> {
        self.as_ref().layout()
    }
    fn cycles(&self) -> usize {
        self.as_ref().cycles()
    }
    fn bytecode_rows(&self) -> usize {
        self.as_ref().bytecode_rows()
    }
    fn decode_plan(&self) -> TraceDecodePlan {
        self.as_ref().decode_plan()
    }
}

impl<D: DigitWord> TraceShape<D> {
    /// Uses the replay constructor's structural checks without allocating any
    /// replay columns. Semantic validation still requires the emitted rows.
    pub fn new(
        layout: Arc<TraceLayout>,
        cycles: usize,
        bytecode_rows: usize,
    ) -> Result<Self, TraceBuildError<Infallible>> {
        let decoder = check_structure::<D>(
            &layout,
            [cycles; TraceLayout::TRACE_WORDS],
            cycles,
            (bytecode_rows, layout.layout().configuration()),
        )?;
        Ok(Self {
            layout,
            decoder: Arc::new(decoder),
            cycles,
            bytecode_rows,
            digit: PhantomData,
        })
    }

    pub fn layout(&self) -> &Arc<TraceLayout> {
        &self.layout
    }
    pub fn cycles(&self) -> usize {
        self.cycles
    }
    pub fn bytecode_rows(&self) -> usize {
        self.bytecode_rows
    }
    pub fn decode_plan(&self) -> TraceDecodePlan {
        self.decoder.plan()
    }
}

impl<D: DigitWord> TraceGeometry<D> for TraceShape<D> {
    fn layout(&self) -> &Arc<TraceLayout> {
        self.layout()
    }
    fn cycles(&self) -> usize {
        self.cycles()
    }
    fn bytecode_rows(&self) -> usize {
        self.bytecode_rows()
    }
    fn decode_plan(&self) -> TraceDecodePlan {
        self.decode_plan()
    }
}

#[cfg(test)]
#[expect(
    clippy::unwrap_used,
    clippy::indexing_slicing,
    reason = "fixture failures fail the test"
)]
mod tests;
