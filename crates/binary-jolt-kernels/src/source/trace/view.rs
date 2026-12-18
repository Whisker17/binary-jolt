use super::{
    check_structure, BytecodeView, DigitWord, HostTraceColumns, TraceBuildError, TraceGeometry,
    BYTECODE_WORDS,
};
use crate::residency::{CpuResidency, Residency};
use crate::source::decoder::{TraceDecodePlan, TraceDecoder};
use crate::source::layout::{PackedFields, TraceLayout};
use crate::source::{encode_digit, CycleSource};
use binary_jolt_arith::Configuration;
use std::convert::Infallible;
use std::fmt::{Debug, Formatter, Result as FmtResult};
use std::ops::Range;
use std::sync::{Arc, Weak};

/// The checked, immutable replay trace: six `TraceLayout` word columns, one
/// packed digit word per cycle, and the shared static bytecode view.
pub struct TraceView<D: DigitWord, R: Residency = CpuResidency> {
    layout: Arc<TraceLayout>,
    decoder: Arc<TraceDecoder>,
    cycles: usize,
    constant_tail: Option<usize>,
    columns: Arc<TraceBuffers<D, R>>,
    bytecode: Arc<BytecodeView<R>>,
}

/// Trace columns already stored in `R`, in [`HostTraceColumns`] order. Like host
/// columns, they carry no checked agreement with any bytecode or layout until
/// [`TraceView::try_from_buffers`] checks their structure.
pub struct TraceBuffers<D: DigitWord, R: Residency> {
    pub words: [R::Buffer<u64>; TraceLayout::TRACE_WORDS],
    pub digits: R::Buffer<D>,
}

impl<D: DigitWord, R: Residency> TraceView<D, R> {
    /// Checks, in order: equal column lengths (word columns ascending, then
    /// digits), a nonempty power-of-two cycle count, the packed width against
    /// `D`, decoder support for the layout, and that the bytecode view has one
    /// row per value of the packed bytecode-index field. Semantic agreement of
    /// the columns with the bytecode is the producer's obligation.
    pub fn try_from_host(
        context: &R::Context,
        layout: Arc<TraceLayout>,
        columns: HostTraceColumns<D>,
        bytecode: Arc<BytecodeView<R>>,
    ) -> Result<Self, TraceBuildError<R::Error>> {
        let cycles = columns.digits.len();
        let decoder = check_structure::<D>(
            &layout,
            columns.words.each_ref().map(Vec::len),
            cycles,
            (bytecode.rows(), bytecode.configuration()),
        )
        .map_err(TraceBuildError::into_residency)?;
        let upload = |column| R::from_host(context, column).map_err(TraceBuildError::Residency);
        let [a, b, c, d, e, f] = columns.words;
        Ok(Self {
            layout,
            decoder: Arc::new(decoder),
            cycles,
            constant_tail: None,
            columns: Arc::new(TraceBuffers {
                words: [
                    upload(a)?,
                    upload(b)?,
                    upload(c)?,
                    upload(d)?,
                    upload(e)?,
                    upload(f)?,
                ],
                digits: R::from_host(context, columns.digits)
                    .map_err(TraceBuildError::Residency)?,
            }),
            bytecode,
        })
    }

    /// Adopts backend buffers after the checks of [`Self::try_from_host`], in its
    /// order, reading lengths through [`Residency::len`].
    pub fn try_from_buffers(
        layout: Arc<TraceLayout>,
        buffers: TraceBuffers<D, R>,
        bytecode: Arc<BytecodeView<R>>,
    ) -> Result<Self, TraceBuildError<Infallible>> {
        let cycles = R::len(&buffers.digits);
        let decoder = check_structure::<D>(
            &layout,
            buffers.words.each_ref().map(|column| R::len(column)),
            cycles,
            (bytecode.rows(), bytecode.configuration()),
        )?;
        Ok(Self {
            layout,
            decoder: Arc::new(decoder),
            cycles,
            constant_tail: None,
            columns: Arc::new(buffers),
            bytecode,
        })
    }

    /// Shares immutable replay columns under different physical indicator partitions.
    /// Packed indices, configuration and address origin must retain their meaning.
    pub fn with_shared_layout(
        &self,
        layout: Arc<TraceLayout>,
    ) -> Result<Self, TraceBuildError<Infallible>> {
        let old = self.layout.layout();
        let new = layout.layout();
        if old.configuration() != new.configuration()
            || old.log_K_bytecode() != new.log_K_bytecode()
            || old.log_K_ram() != new.log_K_ram()
            || old.lowest_address() != new.lowest_address()
        {
            return Err(TraceBuildError::RelayoutGeometry);
        }
        let decoder = check_structure::<D>(
            &layout,
            self.columns.words.each_ref().map(|column| R::len(column)),
            self.cycles,
            (self.bytecode.rows(), self.bytecode.configuration()),
        )?;
        Ok(Self {
            layout,
            decoder: Arc::new(decoder),
            cycles: self.cycles,
            constant_tail: self.constant_tail,
            columns: Arc::clone(&self.columns),
            bytecode: Arc::clone(&self.bytecode),
        })
    }

    pub fn layout(&self) -> &Arc<TraceLayout> {
        &self.layout
    }

    pub fn bytecode(&self) -> &Arc<BytecodeView<R>> {
        &self.bytecode
    }

    /// Identifies the replay columns across layout changes without retaining them.
    pub fn column_identity(&self) -> Weak<TraceBuffers<D, R>> {
        Arc::downgrade(&self.columns)
    }

    #[cfg(test)]
    pub(super) fn shares_columns_with(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.columns, &other.columns)
    }

    /// The packed digit column, one word per cycle.
    pub fn digit_buffer(&self) -> &R::Buffer<D> {
        &self.columns.digits
    }

    /// Trace word column `word` (in `TraceLayout` numbering), or `None` out of range.
    pub fn word_buffer(&self, word: usize) -> Option<&R::Buffer<u64>> {
        self.columns.words.get(word)
    }

    /// The numeric decoding descriptors of this trace's digit columns.
    pub fn decode_plan(&self) -> TraceDecodePlan {
        self.decoder.plan()
    }

    pub fn cycles(&self) -> usize {
        self.cycles
    }

    /// The first row of the producer's constant suffix, before reads that
    /// use earlier rows.
    pub fn constant_tail(&self) -> Option<usize> {
        self.constant_tail
    }

    /// Records a producer guarantee that all stored words and packed digits
    /// repeat from `start` to the end. Buffer structure checks cannot establish
    /// this property. Consumers of shifted columns account for their history.
    pub fn set_constant_tail(&mut self, start: Option<usize>) {
        self.constant_tail = start.filter(|&start| start < self.cycles);
    }
}

impl<D: DigitWord, R: Residency> TraceGeometry<D> for TraceView<D, R> {
    fn layout(&self) -> &Arc<TraceLayout> {
        self.layout()
    }
    fn cycles(&self) -> usize {
        self.cycles()
    }
    fn bytecode_rows(&self) -> usize {
        self.bytecode.rows()
    }
    fn decode_plan(&self) -> TraceDecodePlan {
        self.decode_plan()
    }
}

impl<D: DigitWord> TraceView<D, CpuResidency> {
    pub fn as_slice(&self) -> TraceSlice<'_, D> {
        TraceSlice {
            layout: &self.layout,
            words: self.columns.words.each_ref().map(Vec::as_slice),
            digits: &self.columns.digits,
        }
    }
}

impl<D: DigitWord> Debug for TraceView<D, CpuResidency> {
    fn fmt(&self, f: &mut Formatter<'_>) -> FmtResult {
        f.debug_struct("TraceView")
            .field("cycles", &self.cycles)
            .field("bytecode", &self.bytecode)
            .finish_non_exhaustive()
    }
}

/// Borrowed host trace columns of one checked [`TraceView`].
#[derive(Clone, Copy)]
pub struct TraceSlice<'a, D: DigitWord> {
    layout: &'a TraceLayout,
    words: [&'a [u64]; TraceLayout::TRACE_WORDS],
    digits: &'a [D],
}

impl<'a, D: DigitWord> TraceSlice<'a, D> {
    pub fn cycles(&self) -> usize {
        self.digits.len()
    }

    /// Trace word `word` (in `TraceLayout` numbering) at `cycle`, or `None` out of range.
    #[inline]
    pub fn word(&self, word: usize, cycle: usize) -> Option<u64> {
        self.words.get(word)?.get(cycle).copied()
    }

    /// Trace word column `word` (in `TraceLayout` numbering), one entry per
    /// cycle. Panics if `word >= TraceLayout::TRACE_WORDS`.
    #[inline]
    pub fn word_column(&self, word: usize) -> &'a [u64] {
        self.words[word]
    }

    /// The packed geometry, checked against `D` by `try_from_host`.
    pub fn fields(&self) -> PackedFields<'a, D> {
        self.layout.fields().checked()
    }

    /// One packed digit word per cycle.
    pub fn digits(&self) -> &'a [D] {
        self.digits
    }
}

/// Transitional: serves the view through the per-cycle source interface until
/// `CycleSource` is removed. It is public only because both the trait and the
/// view are. It serves no gate words: the packed outer core owns those.
/// Out-of-range indices read zero or absence, as the trait requires.
#[deny(clippy::missing_trait_methods)]
impl<D: DigitWord> CycleSource for TraceView<D, CpuResidency> {
    fn cycles(&self) -> usize {
        self.cycles
    }
    fn trace_words(&self) -> usize {
        self.layout.trace_words()
    }
    // The per-cycle reads below index the owned columns. A `TraceSlice` built
    // per call materializes its column array whenever the index is not constant.
    #[inline]
    fn trace_word(&self, word: usize, cycle: usize) -> u64 {
        match self.columns.words.get(word) {
            Some(column) => column.get(cycle).copied().unwrap_or(0),
            None => self.delayed_word(word, cycle),
        }
    }
    fn trace_word_block(&self, word: usize, start: usize, out: &mut [u64]) {
        let block = start.checked_add(out.len()).and_then(|end| {
            self.columns
                .words
                .get(word)
                .and_then(|column| column.get(start..end))
        });
        match block {
            Some(column) => out.copy_from_slice(column),
            None if word >= TraceLayout::TRACE_WORDS
                && word < self.layout.trace_words()
                && start >= 2
                && start.saturating_add(out.len()) <= self.cycles =>
            {
                let delay = if word == TraceLayout::prev_address() {
                    1
                } else {
                    2
                };
                let digits = &self.columns.digits[start - delay..start - delay + out.len()];
                if word == TraceLayout::prev_address() {
                    let packed = self.layout.fields().checked::<D>();
                    for (slot, &d) in out.iter_mut().zip(digits) {
                        *slot = packed.ram_address(d);
                    }
                } else {
                    for (slot, &d) in out.iter_mut().zip(digits) {
                        *slot = self
                            .bytecode
                            .word(
                                TraceLayout::fall_through_pc(),
                                self.decoder.bytecode_index(d),
                            )
                            .unwrap_or(0);
                    }
                }
            }
            None => {
                for (offset, slot) in out.iter_mut().enumerate() {
                    *slot = start
                        .checked_add(offset)
                        .map_or(0, |cycle| self.trace_word(word, cycle));
                }
            }
        }
    }
    fn bytecode_rows(&self) -> usize {
        self.bytecode.rows()
    }
    fn bytecode_words(&self) -> usize {
        BYTECODE_WORDS
    }
    #[inline]
    fn bytecode_word(&self, word: usize, row: usize) -> u64 {
        self.bytecode.word(word, row).unwrap_or(0)
    }
    #[inline]
    fn bytecode_index(&self, cycle: usize) -> usize {
        self.columns
            .digits
            .get(cycle)
            .map_or(0, |&digits| self.decoder.bytecode_index(digits))
    }
    fn digit_columns(&self) -> usize {
        self.layout.digit_columns()
    }
    #[inline]
    fn bits(&self, column: usize) -> usize {
        self.layout.bits(column).unwrap_or(0)
    }
    #[inline]
    fn by_row(&self, column: usize) -> bool {
        self.layout.by_row(column)
    }
    #[inline]
    fn digit(&self, column: usize, cycle: usize) -> Option<usize> {
        let digits = *self.columns.digits.get(cycle)?;
        self.decoder
            .digit(column, digits, |row| self.bytecode.register_word(row))
    }
    fn digits(&self, cycles: Range<usize>, out: &mut [u16]) {
        let Some((rows, out)) = self.tile(cycles, self.digit_columns(), out) else {
            return;
        };
        if self.bytecode.configuration == Configuration::RV64I {
            self.decoder.decode(rows, out, &self.bytecode.registers);
        } else {
            self.decoder.decode(
                rows,
                out,
                self.bytecode.wide_registers.as_deref().unwrap_or_default(),
            );
        }
    }
    fn digits_prefix(&self, cycles: Range<usize>, columns: usize, out: &mut [u16]) {
        if columns > self.digit_columns()
            || cycles.len().checked_mul(columns) != Some(out.len())
            || columns == 0
        {
            out.fill(0);
            return;
        }
        if columns == self.digit_columns() {
            self.digits(cycles, out);
        } else if columns == self.decoder.prefix_columns() {
            if let Some((rows, out)) = self.tile(cycles, columns, out) {
                self.decoder.decode_prefix(rows, out);
            }
        } else if columns < self.decoder.prefix_columns() && columns >= 4 {
            // Decode whole packed rows in the arity-specialized loop, then
            // copy the requested prefix without dispatching once per digit.
            let Some((rows, out)) = self.tile(cycles, columns, out) else {
                return;
            };
            let width = self.decoder.prefix_columns();
            let mut scratch = [0u16; 32 * TraceDecodePlan::MAX_COLUMNS];
            for (src, dst) in rows.chunks(32).zip(out.chunks_mut(32 * columns)) {
                let full = &mut scratch[..width * src.len()];
                self.decoder.decode_prefix(src, full);
                for (row, target) in full.chunks_exact(width).zip(dst.chunks_exact_mut(columns)) {
                    target.copy_from_slice(&row[..columns]);
                }
            }
        } else {
            for (cycle, row) in cycles.zip(out.chunks_exact_mut(columns)) {
                for (column, slot) in row.iter_mut().enumerate() {
                    *slot = encode_digit(self.digit(column, cycle));
                }
            }
        }
    }
    #[inline]
    fn row_digit(&self, column: usize, row: usize) -> Option<usize> {
        if column == self.layout.variant() {
            return self
                .bytecode
                .variant(row)
                .and_then(|variant| self.layout.layout().configuration().selector(variant));
        }
        let register = self.layout.register(column)?;
        let width = self.bytecode.configuration.log_register_count();
        Some(
            ((self.bytecode.register_word(row)? >> (width * register)) & ((1 << width) - 1))
                as usize,
        )
    }
}

impl<D: DigitWord> TraceView<D, CpuResidency> {
    /// A delayed word of a zicclsm trace, read from the digits of an earlier
    /// cycle: `prev_address` is `ram_index << 3 ^ pos & 7` of cycle `j - 1`,
    /// `prev_ft2` the fetched row's fall-through PC at cycle `j - 2`. Zero for
    /// any other word, any other configuration, and a cycle with no such
    /// predecessor.
    fn delayed_word(&self, word: usize, cycle: usize) -> u64 {
        if word >= self.layout.trace_words() || cycle >= self.cycles {
            return 0;
        }
        let packed = self.layout.fields().checked::<D>();
        if word == TraceLayout::prev_address() {
            cycle
                .checked_sub(1)
                .and_then(|previous| self.columns.digits.get(previous))
                .map_or(0, |&digits| packed.ram_address(digits))
        } else if word == TraceLayout::prev_ft2() {
            cycle
                .checked_sub(2)
                .and_then(|previous| self.columns.digits.get(previous))
                .and_then(|&digits| {
                    self.bytecode.word(
                        TraceLayout::fall_through_pc(),
                        self.decoder.bytecode_index(digits),
                    )
                })
                .unwrap_or(0)
        } else {
            0
        }
    }

    /// Splits a bulk request into its in-range rows and their output slots,
    /// zeroing the slots of out-of-range cycles; `None` when nothing is decoded.
    fn tile<'s, 'o>(
        &'s self,
        cycles: Range<usize>,
        columns: usize,
        out: &'o mut [u16],
    ) -> Option<(&'s [D], &'o mut [u16])> {
        if cycles.len().checked_mul(columns) != Some(out.len()) {
            out.fill(0);
            return None;
        }
        let valid_end = cycles.end.min(self.columns.digits.len());
        if cycles.start >= valid_end {
            out.fill(0);
            return None;
        }
        let rows = &self.columns.digits[cycles.start..valid_end];
        let (out, absent) = out.split_at_mut(rows.len() * columns);
        absent.fill(0);
        Some((rows, out))
    }
}
