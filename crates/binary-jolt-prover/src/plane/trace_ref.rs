//! The typed handle from which proof state and standalone adapter runs are built.

use super::{
    BinaryJoltWitness, BinaryWitnessView, CommittedBits, CycleReader, DigitWord, NativePrefix,
    ReplayInput, Witness, WitnessBits, WitnessTrace,
};
use crate::error::BinaryJoltProverError;
use binary_jolt_arith::{BitsRow, Chunk, Layout, LayoutError, FIXED_COLUMNS, MAX_CHUNKS};
use binary_jolt_kernels::source::layout::{DigitField, PackedFields, TraceLayout};
use binary_jolt_kernels::source::trace::TraceView;
use binary_jolt_kernels::BinaryJoltKernelError;
use binary_jolt_pcs::advise_large_buffer;
use binary_jolt_tracer::segment::copy_zeroed_bits;
use jolt_field::F128;
use jolt_kernels::KernelError;
use rayon::prelude::*;
use std::ptr;
use std::sync::Arc;

/// Compact canonical native trace inputs (`inc`, packed 64-bit `digits`, and
/// field shifts) from which a backend can expand native `BitsRow`s on device
/// during ingress instead of uploading the expanded 32-byte native rows.
#[derive(Clone, Copy, Debug)]
pub struct CompactIngressInputs<'a> {
    pub layout: &'a Layout,
    pub inc: &'a [u64],
    pub digits: &'a [u64],
    pub bytecode_shift: u8,
    pub ram_shift: u8,
    pub pos_shift: u8,
    pub keys_differ_shift: u8,
    pub should_branch_shift: u8,
    pub jalr_low_bit_shift: u8,
    pub constant_tail: Option<usize>,
}

/// Common proof inputs paired with host replay or device geometry at its digit width.
#[derive(Clone, Copy)]
pub struct TraceRef<'a, D: DigitWord> {
    common: BinaryWitnessView<'a>,
    input: TraceInputRef<'a, D>,
}

#[derive(Clone, Copy)]
enum TraceInputRef<'a, D: DigitWord> {
    Host(&'a Witness<D>),
}

/// The host trace recoded at a family descriptor's read-address layout.
pub(crate) struct RelayoutTrace<D: DigitWord> {
    layout: Layout,
    bits: RelaidBits,
    witness: Witness<D>,
}

enum RelaidBits {
    Host(Arc<[BitsRow]>),
}

impl RelaidBits {
    fn check_rows(&self, cycles: usize) -> Result<(), BinaryJoltProverError> {
        match self {
            Self::Host(bits) if bits.len() < cycles => Err(BinaryJoltProverError::RowCount {
                expected: cycles,
                bits: bits.len(),
                words: cycles,
            }),
            Self::Host(_) => Ok(()),
        }
    }

    #[expect(
        unused_variables,
        reason = "only device-deferred rows read the native witness"
    )]
    fn into_rows(
        self,
        native: &BinaryJoltWitness,
        layout: &Layout,
    ) -> Result<Arc<[BitsRow]>, BinaryJoltProverError> {
        match self {
            Self::Host(bits) => Ok(bits),
        }
    }
}

/// Word-1 indicator mask for each 6-bit `Pos` value (`Layout::POS_RA`).
const POS_FIXED_LUT: [u64; 64] = {
    const {
        assert!(FIXED_COLUMNS == 81);
        assert!(Layout::POS_RA[0].start() == 66 && Layout::POS_RA[0].bits() == 3);
        assert!(Layout::POS_RA[1].start() == 73 && Layout::POS_RA[1].bits() == 3);
    }
    let mut table = [0_u64; 64];
    let mut pos = 0;
    while pos < 64 {
        let lo = pos & 7;
        let hi = pos >> 3;
        let mut bits = 0_u64;
        if lo != 0 {
            bits |= 1_u64 << (lo + 1);
        }
        if hi != 0 {
            bits |= 1_u64 << (hi + 8);
        }
        table[pos] = bits;
        pos += 1;
    }
    table
};

fn native_sheet_mask(layout: &Layout, sheet: usize) -> BitsRow {
    let mut mask = [0_u64; 4];
    let start = sheet * 256;
    let end = start + 256;
    for col in (0..66).chain(layout.direct_columns().iter()) {
        if (start..end).contains(&col) {
            let local = col - start;
            mask[local / 64] |= 1_u64 << (local % 64);
        }
    }
    mask
}

/// Clears every non-native spare column (and any growth rows past the native
/// sheets) so a buffer that previously carried family records can be reused
/// under a different descriptor without leaking stale bits.
pub(crate) fn clear_spare_columns(rows: &mut [BitsRow], layout: &Layout, cycles: usize) {
    let sheet_count = 1_usize << layout.log_sheets();
    let native_rows = (cycles << layout.log_sheets()).min(rows.len());
    let (native, growth) = rows.split_at_mut(native_rows);
    for (sheet, slice) in native.chunks_mut(cycles).take(sheet_count).enumerate() {
        let mask = native_sheet_mask(layout, sheet);
        if mask != [u64::MAX; 4] {
            slice.par_iter_mut().for_each(|row| {
                for (word, keep) in row.iter_mut().zip(mask) {
                    *word &= keep;
                }
            });
        }
    }
    if !growth.is_empty() {
        growth.par_iter_mut().for_each(|row| *row = [0; 4]);
    }
}

enum RelayoutFixed<'a> {
    Canonical {
        inc: &'a [u64],
        position: DigitField,
        should_branch: DigitField,
        jalr_low_bit: DigitField,
        keys_differ: DigitField,
    },
    Supplied,
}

struct RelayoutRows<'a, D: DigitWord> {
    packed: PackedFields<'a, D>,
    bytecode: RelayoutIndex,
    ram: RelayoutIndex,
    digits: &'a [D],
    fixed: RelayoutFixed<'a>,
}

type PreparedRelayout<'a, D> = (RelayoutRows<'a, D>, Option<usize>);

struct RelayoutIndex {
    field: DigitField,
    fragments: [RelayoutFragment; MAX_CHUNKS],
    fragment_count: usize,
    table: Vec<[u64; 3]>,
}

#[derive(Clone, Copy, Default)]
struct RelayoutFragment {
    shift: u8,
    mask: usize,
    offset: usize,
}

impl RelayoutIndex {
    fn new(
        field: DigitField,
        chunks: &[Chunk],
        write: impl Fn(&mut BitsRow, u64) -> Result<(), LayoutError>,
    ) -> Result<Self, LayoutError> {
        const MAX_FRAGMENT_BITS: usize = 8;
        let mut fragments = [RelayoutFragment::default(); MAX_CHUNKS];
        let mut fragment_count = 0;
        let mut table = Vec::new();
        let mut push_fragment = |shift: usize, width: usize| -> Result<(), LayoutError> {
            let offset = table.len();
            let count = 1_usize << width;
            table.reserve(count);
            for value in 0..count as u64 {
                let mut row = [0; 4];
                write(&mut row, value << shift)?;
                let [_, second, third, fourth] = row;
                table.push([second, third, fourth]);
            }
            fragments[fragment_count] = RelayoutFragment {
                shift: shift as u8,
                mask: count - 1,
                offset,
            };
            fragment_count += 1;
            Ok(())
        };
        // Each fragment spans whole chunks. Their stored indicators occupy disjoint columns.
        let (mut shift, mut width) = (0, 0);
        for chunk in chunks {
            let bits = usize::from(chunk.bits());
            if width + bits > MAX_FRAGMENT_BITS {
                push_fragment(shift, width)?;
                shift += width;
                width = 0;
            }
            width += bits;
        }
        push_fragment(shift, width)?;
        Ok(Self {
            field,
            fragments,
            fragment_count,
            table,
        })
    }

    #[inline]
    fn write<D: DigitWord>(&self, row: &mut [u64; 3], packed: PackedFields<'_, D>, digits: D) {
        let index = packed.read(self.field, digits);
        if index != 0 {
            for fragment in &self.fragments[..self.fragment_count] {
                let encoded = self.table
                    [fragment.offset + ((index >> fragment.shift) as usize & fragment.mask)];
                row[0] |= encoded[0];
                row[1] |= encoded[1];
                row[2] |= encoded[2];
            }
        }
    }
}

impl<D: DigitWord> RelayoutRows<'_, D> {
    #[inline]
    fn row(&self, cycle: usize, existing: BitsRow) -> BitsRow {
        const FIXED_MASK: u64 = (1 << (FIXED_COLUMNS - u64::BITS as usize)) - 1;
        let digits = self.digits[cycle];
        let (inc, fixed) = match self.fixed {
            RelayoutFixed::Canonical {
                inc,
                position,
                should_branch,
                jalr_low_bit,
                keys_differ,
            } => {
                let pos = self.packed.read(position, digits) as usize & 63;
                let sb = self.packed.read(should_branch, digits);
                let jlb = self.packed.read(jalr_low_bit, digits);
                let kd = self.packed.read(keys_differ, digits);
                (
                    inc[cycle],
                    sb | (jlb << 1) | POS_FIXED_LUT[pos] | (kd << 16),
                )
            }
            RelayoutFixed::Supplied => {
                let [inc, fixed, ..] = existing;
                (inc, fixed & FIXED_MASK)
            }
        };
        let mut rest = [fixed, 0, 0];
        self.bytecode.write(&mut rest, self.packed, digits);
        self.ram.write(&mut rest, self.packed, digits);
        let [second, third, fourth] = rest;
        [inc, second, third, fourth]
    }
}

impl<D: DigitWord> RelayoutTrace<D> {
    pub(crate) fn trace_ref<'a>(&'a self, original: TraceRef<'a, D>) -> TraceRef<'a, D> {
        let rows = self.witness.trace.cycles();
        TraceRef {
            common: BinaryWitnessView {
                layout: &self.layout,
                replay_constant_tail: self.witness.replay_constant_tail,
                bits: match &self.bits {
                    // `with_relayout_rows` checks this immutable native prefix.
                    RelaidBits::Host(bits) => WitnessBits::NativePrefix(NativePrefix {
                        backing: bits,
                        rows: &bits[..rows],
                    }),
                },
                ..original.common
            },
            input: TraceInputRef::Host(&self.witness),
        }
    }
}

impl RelayoutTrace<u64> {
    /// Replaces `native`'s rows and trace at the recoded layout, initializing
    /// the rows here when the admission left them to the device.
    pub(crate) fn into_witness(
        self,
        native: BinaryJoltWitness,
    ) -> Result<BinaryJoltWitness, BinaryJoltProverError> {
        let bits = self.bits.into_rows(&native, &self.layout)?;
        Ok(BinaryJoltWitness {
            layout: self.layout,
            bits: match native.bits {
                CommittedBits::Canonical(_) if bits.len() == self.witness.trace.cycles() => {
                    CommittedBits::Canonical(bits)
                }
                CommittedBits::Canonical(_) | CommittedBits::FamilyFromCanonical(_) => {
                    CommittedBits::FamilyFromCanonical(bits)
                }
                CommittedBits::Supplied(_) => CommittedBits::Supplied(bits),
            },
            trace: WitnessTrace::Narrow(self.witness),
            id: native.id.renewed(),
            ..native
        })
    }
}

impl<'a, D: DigitWord> TraceRef<'a, D> {
    pub(crate) fn new(common: BinaryWitnessView<'a>, witness: &'a Witness<D>) -> Self {
        Self {
            common: BinaryWitnessView {
                replay_constant_tail: witness.replay_constant_tail,
                ..common
            },
            input: TraceInputRef::Host(witness),
        }
    }

    /// The same trace over host rows `bits`: the trace sheets of a committed
    /// table whose spare columns hold family segments.
    pub(crate) fn with_host_bits(self, bits: &'a Arc<[BitsRow]>) -> Self {
        Self {
            common: BinaryWitnessView {
                bits: WitnessBits::Host(bits),
                canonical_rows: false,
                has_family_columns: false,
                ..self.common
            },
            input: self.input,
        }
    }

    /// Borrows the native prefix of rows built by family placement on this trace.
    pub(crate) fn with_native_prefix(
        self,
        backing: &'a Arc<[BitsRow]>,
    ) -> Result<Self, BinaryJoltProverError> {
        let rows =
            backing
                .get(..self.common.bits.len())
                .ok_or(BinaryJoltProverError::RowCount {
                    expected: self.common.bits.len(),
                    bits: backing.len(),
                    words: self.common.cycle_count,
                })?;
        Ok(Self {
            common: BinaryWitnessView {
                bits: WitnessBits::NativePrefix(NativePrefix { backing, rows }),
                has_family_columns: true,
                ..self.common
            },
            input: self.input,
        })
    }

    /// Reattaches borrowed backing rows after `CommittedBits::take_backing`
    /// when owned admission must fall back to copying or sheet growth.
    pub(crate) fn with_borrowed_bits(
        self,
        backing: &'a Arc<[BitsRow]>,
        native_rows: usize,
        canonical_rows: bool,
        has_family_columns: bool,
    ) -> Result<Self, BinaryJoltProverError> {
        let rows = backing
            .get(..native_rows)
            .ok_or(BinaryJoltProverError::RowCount {
                expected: native_rows,
                bits: backing.len(),
                words: self.common.cycle_count,
            })?;
        Ok(Self {
            common: BinaryWitnessView {
                bits: if backing.len() > native_rows {
                    WitnessBits::NativePrefix(NativePrefix { backing, rows })
                } else {
                    WitnessBits::Host(backing)
                },
                canonical_rows,
                has_family_columns,
                ..self.common
            },
            input: self.input,
        })
    }

    /// Recodes committed address indicators without replaying execution. Packed
    /// digit words hold complete indices, so changing their chunk boundaries
    /// changes the decoder geometry and committed indicators only.
    pub(crate) fn relayout(
        self,
        layout: &Layout,
    ) -> Result<Option<RelayoutTrace<D>>, BinaryJoltProverError> {
        if self.common.layout == layout {
            let _span = tracing::info_span!("rv64i.relayout").entered();
            return Ok(None);
        }
        let bits = self.native_rows(layout, self.common.cycle_count)?;
        self.with_relayout_rows(layout, bits)
    }

    fn check_relayout(self, layout: &Layout) -> Result<(), BinaryJoltProverError> {
        if self.common.layout.configuration() != layout.configuration()
            || self.common.layout.log_K_bytecode() != layout.log_K_bytecode()
            || self.common.layout.log_K_ram() != layout.log_K_ram()
            || self.common.layout.lowest_address() != layout.lowest_address()
            || layout.log_sheets() != 0
        {
            return Err(BinaryJoltProverError::OutputLayoutMismatch);
        }
        Ok(())
    }

    fn prepare_relayout(
        self,
        layout: &Layout,
        available_rows: usize,
        canonical_rows: bool,
    ) -> Result<Option<PreparedRelayout<'a, D>>, BinaryJoltProverError> {
        let _span = tracing::info_span!("rv64i.relayout").entered();
        if self.common.layout == layout {
            return Ok(None);
        }
        self.check_relayout(layout)?;
        let trace = self
            .host_trace()
            .map_err(|error| BinaryJoltProverError::Prover(error.into()))?;
        let source = trace.as_slice();
        let digits = source.digits();
        if available_rows < digits.len() {
            return Err(BinaryJoltProverError::CycleIndex {
                cycle: available_rows,
                rows: available_rows,
            });
        }
        let packed = source.fields();
        let fields = packed.fields();
        let bytecode = fields.bytecode_index();
        let ram = fields.ram_index();
        if bytecode.bits() != layout.log_K_bytecode() || ram.bits() != layout.log_K_ram() {
            return Err(BinaryJoltProverError::OutputLayoutMismatch);
        }
        let fixed = if canonical_rows {
            RelayoutFixed::Canonical {
                inc: source.word_column(TraceLayout::inc_word()),
                position: fields.position(),
                should_branch: fields.should_branch(),
                jalr_low_bit: fields.jalr_low_bit(),
                keys_differ: fields.keys_differ(),
            }
        } else {
            RelayoutFixed::Supplied
        };
        let constant_tail = canonical_rows.then(|| {
            self.common
                .replay_constant_tail
                .into_iter()
                .chain(trace.constant_tail())
                .min()
                .filter(|&start| start < digits.len())
        });
        Ok(Some((
            RelayoutRows {
                packed,
                bytecode: RelayoutIndex::new(bytecode, layout.bytecode_ra(), |row, index| {
                    layout.write_bytecode_index(row, index)
                })?,
                ram: RelayoutIndex::new(ram, layout.ram_ra(), |row, index| {
                    layout.write_ram_index(row, index)
                })?,
                digits,
                fixed,
            },
            constant_tail.flatten(),
        )))
    }

    /// Recodes a uniquely owned table in place when its row count already
    /// matches `rows.len()`, avoiding any second `BitsRow` slab allocation.
    pub(crate) fn recode_in_place(
        self,
        layout: &Layout,
        rows: &mut [BitsRow],
        canonical_rows: bool,
    ) -> Result<(), BinaryJoltProverError> {
        let Some((recode, constant_tail)) =
            self.prepare_relayout(layout, rows.len(), canonical_rows)?
        else {
            return Ok(());
        };
        let native_rows = recode.digits.len();
        if native_rows > rows.len() {
            return Err(BinaryJoltProverError::RowCount {
                expected: rows.len(),
                bits: native_rows,
                words: self.common.cycle_count,
            });
        }
        let _recode_rows = tracing::info_span!("rv64i.relayout.recode_rows").entered();
        let (native, growth) = rows.split_at_mut(native_rows);
        if let Some(tail_start) = constant_tail {
            let tail_row = recode.row(tail_start, native[tail_start]);
            let (head, tail) = native.split_at_mut(tail_start);
            head.par_iter_mut().enumerate().for_each(|(cycle, slot)| {
                *slot = recode.row(cycle, *slot);
            });
            tail.par_iter_mut().for_each(|slot| *slot = tail_row);
        } else {
            native.par_iter_mut().enumerate().for_each(|(cycle, slot)| {
                *slot = recode.row(cycle, *slot);
            });
        }
        if !growth.is_empty() {
            growth.par_iter_mut().for_each(|slot| *slot = [0; 4]);
        }
        Ok(())
    }

    /// Initializes the final table, recoding native indicators in the same pass.
    /// The relayout span prepares a borrowed transform; the caller owns the
    /// resulting committed or canonical native table.
    pub(crate) fn native_rows(
        self,
        layout: &Layout,
        rows_needed: usize,
    ) -> Result<Arc<[BitsRow]>, BinaryJoltProverError> {
        let bits = self.common.host_bits()?;
        let recode = self.prepare_relayout(layout, bits.len(), self.common.canonical_rows)?;
        let native_rows = recode
            .as_ref()
            .map_or(bits.len(), |(rows, _)| rows.digits.len());
        if native_rows > rows_needed {
            return Err(BinaryJoltProverError::RowCount {
                expected: rows_needed,
                bits: native_rows,
                words: self.common.cycle_count,
            });
        }
        const ROW_CHUNK: usize = 65_536;
        let Some((recode, constant_tail)) = recode else {
            let _copy_rows = tracing::info_span!("rv64i.relayout.copy_rows").entered();
            let mut copied = copy_zeroed_bits(&[], rows_needed);
            let dst = Arc::make_mut(&mut copied);
            advise_large_buffer(dst);
            let copy_len = bits.len().min(rows_needed);
            if copy_len < ROW_CHUNK * 2 {
                dst[..copy_len].copy_from_slice(&bits[..copy_len]);
            } else {
                dst[..copy_len]
                    .par_chunks_mut(ROW_CHUNK)
                    .zip(bits[..copy_len].par_chunks(ROW_CHUNK))
                    .for_each(|(out, src)| out.copy_from_slice(src));
            }
            if self.common.has_family_columns {
                clear_spare_columns(dst, self.common.layout, self.common.cycle_count);
            }
            return Ok(copied);
        };
        let _recode_rows = tracing::info_span!("rv64i.relayout.recode_rows").entered();
        let mut rows = copy_zeroed_bits(&[], rows_needed);
        let dst = Arc::make_mut(&mut rows);
        advise_large_buffer(dst);
        let native = &mut dst[..native_rows];
        if let Some(tail_start) = constant_tail {
            let tail_row = recode.row(tail_start, bits[tail_start]);
            let (head, tail) = native.split_at_mut(tail_start);
            head.par_chunks_mut(ROW_CHUNK)
                .enumerate()
                .for_each(|(chunk_idx, out)| {
                    let base = chunk_idx * ROW_CHUNK;
                    for (offset, slot) in out.iter_mut().enumerate() {
                        let cycle = base + offset;
                        *slot = recode.row(cycle, bits[cycle]);
                    }
                });
            tail.par_chunks_mut(ROW_CHUNK)
                .for_each(|out| out.fill(tail_row));
        } else {
            native
                .par_chunks_mut(ROW_CHUNK)
                .enumerate()
                .for_each(|(chunk_idx, out)| {
                    let base = chunk_idx * ROW_CHUNK;
                    for (offset, slot) in out.iter_mut().enumerate() {
                        let cycle = base + offset;
                        *slot = recode.row(cycle, bits[cycle]);
                    }
                });
        }
        Ok(rows)
    }

    /// Pairs selected decoder metadata with already initialized matching rows.
    /// The native view borrows the cycle prefix when the rows include more sheets.
    /// Adopts the native rows produced by `native_rows`, with optional family columns.
    pub(crate) fn with_relayout_rows(
        self,
        layout: &Layout,
        bits: Arc<[BitsRow]>,
    ) -> Result<Option<RelayoutTrace<D>>, BinaryJoltProverError> {
        self.relaid(layout, RelaidBits::Host(bits))
    }

    fn relaid(
        self,
        layout: &Layout,
        bits: RelaidBits,
    ) -> Result<Option<RelayoutTrace<D>>, BinaryJoltProverError> {
        if self.common.layout == layout {
            return Ok(None);
        }
        self.check_relayout(layout)?;
        let _span = tracing::info_span!("rv64i.trace_layout").entered();
        let trace = self
            .host_trace()
            .map_err(|error| BinaryJoltProverError::Prover(error.into()))?;
        bits.check_rows(trace.cycles())?;
        let trace = trace
            .with_shared_layout(Arc::new(TraceLayout::new(layout)))
            .map_err(BinaryJoltKernelError::from)?;
        Ok(Some(RelayoutTrace {
            layout: layout.clone(),
            bits,
            witness: Witness {
                trace: Arc::new(trace),
                replay_constant_tail: self.common.replay_constant_tail,
                integer_records: match self.input {
                    TraceInputRef::Host(witness) => witness.integer_records.clone(),
                },
                precompile_cycles: match self.input {
                    TraceInputRef::Host(witness) => witness.precompile_cycles.clone(),
                },
            },
        }))
    }

    pub(crate) fn replay(self) -> ReplayInput<D> {
        match self.input {
            TraceInputRef::Host(witness) => ReplayInput::Host(Arc::clone(&witness.trace)),
        }
    }
    pub(crate) fn host_trace(self) -> Result<&'a Arc<TraceView<D>>, KernelError<F128>> {
        match self.input {
            TraceInputRef::Host(witness) => Ok(&witness.trace),
        }
    }

    pub(crate) fn try_reader(self) -> Option<CycleReader<'a, D>> {
        self.host_trace()
            .ok()
            .map(|trace| CycleReader::new(self.common, trace))
    }

    /// The width-independent view kernel preparers borrow.
    pub fn plane_view(self) -> BinaryWitnessView<'a> {
        self.common
    }

    /// Returns compact canonical native inputs when `rows` begins with this
    /// trace's unmodified canonical native sheets and digits fit in `u64`.
    pub fn compact_ingress_inputs(self, rows: &[BitsRow]) -> Option<CompactIngressInputs<'a>> {
        if !self.common.canonical_rows {
            return None;
        }
        let native = self.common.bits.host_rows().ok()?;
        let cycles = self.common.cycle_count;
        let native_sheets = 1_usize.checked_shl(self.common.layout.log_sheets() as u32)?;
        let expected_native = cycles.checked_mul(native_sheets)?;
        if !ptr::eq(native.as_ptr(), rows.as_ptr())
            || native.len() != expected_native
            || rows.len() < expected_native
            || !rows.len().is_multiple_of(cycles)
        {
            return None;
        }
        let TraceInputRef::Host(witness) = self.input;
        let source = witness.trace.as_slice();
        let digits = D::as_u64_slice(source.digits())?;
        let inc = source.word_column(TraceLayout::inc_word());
        if inc.len() != cycles || digits.len() != cycles {
            return None;
        }
        let fields = source.fields().fields();
        let _ = fields.packed::<u64>().ok()?;
        let bytecode = fields.bytecode_index();
        let ram = fields.ram_index();
        if bytecode.bits() != self.common.layout.log_K_bytecode()
            || ram.bits() != self.common.layout.log_K_ram()
        {
            return None;
        }
        let constant_tail = self
            .common
            .replay_constant_tail
            .into_iter()
            .chain(witness.trace.constant_tail())
            .min()
            .filter(|&start| start < cycles);
        Some(CompactIngressInputs {
            layout: self.common.layout,
            inc,
            digits,
            bytecode_shift: u8::try_from(bytecode.shift()).ok()?,
            ram_shift: u8::try_from(ram.shift()).ok()?,
            pos_shift: u8::try_from(fields.position().shift()).ok()?,
            keys_differ_shift: u8::try_from(fields.keys_differ().shift()).ok()?,
            should_branch_shift: u8::try_from(fields.should_branch().shift()).ok()?,
            jalr_low_bit_shift: u8::try_from(fields.jalr_low_bit().shift()).ok()?,
            constant_tail,
        })
    }
}

#[cfg(feature = "test-utils")]
#[expect(
    clippy::expect_used,
    reason = "fixture accessors require the host witness constructed by the fixture"
)]
impl<'a, D: DigitWord> TraceRef<'a, D> {
    /// The checked replay columns; callers share them by cloning the `Arc`.
    pub fn view(self) -> &'a Arc<TraceView<D>> {
        self.host_trace().expect("host fixture replay")
    }

    /// A borrowed walk of the cycles over the view's checked geometry.
    pub fn reader(self) -> CycleReader<'a, D> {
        CycleReader::new(self.common, self.host_trace().expect("host fixture replay"))
    }
}

#[cfg(test)]
#[expect(clippy::unwrap_used, reason = "literal fixtures fail their tests")]
mod tests {
    use super::*;
    use crate::key::StaticBytecode;
    use binary_jolt_arith::{Bytecode, CycleFacts};
    use binary_jolt_isa::{decode_instruction, Profile};

    // keep: (c) canonical constant-tail relayout and supplied relayout match reference row encoding bit-for-bit
    #[test]
    fn canonical_and_supplied_relayout_match_reference_rows() {
        let layout = Layout::new(3, 6, 0).unwrap();
        let selected = layout.with_read_address_counts(2, 3).unwrap();
        assert_ne!(layout, selected);
        let instructions: Vec<_> = [0x0070_0093, 0x0010_3023, 0x0000_006f]
            .into_iter()
            .enumerate()
            .map(|(i, word)| {
                decode_instruction(word, 4 * i as u64, false, &Profile::RV64I).unwrap()
            })
            .collect();
        let bytecode =
            StaticBytecode::new(Bytecode::preprocess(&instructions, &layout).unwrap()).unwrap();
        let mut facts = vec![
            CycleFacts {
                bytecode_index: 2,
                next_pc: 8,
                ..CycleFacts::default()
            };
            16
        ];
        facts[0] = CycleFacts {
            bytecode_index: 0,
            rd_post_value: 7,
            next_pc: 4,
            ..CycleFacts::default()
        };
        facts[1] = CycleFacts {
            bytecode_index: 1,
            rd_pre_value: 7,
            rd_post_value: 7,
            ram_pre_value: 9,
            ram_post_value: 7,
            next_pc: 8,
            ..CycleFacts::default()
        };
        let canonical =
            BinaryJoltWitness::from_facts(layout.clone(), bytecode.clone(), &facts, vec![(0, 9)])
                .unwrap();
        let supplied = BinaryJoltWitness::from_bits(
            layout.clone(),
            bytecode,
            Arc::clone(canonical.bits()),
            vec![(0, 9)],
            8,
        )
        .unwrap();
        let check = |witness: &BinaryJoltWitness| {
            let WitnessTrace::Narrow(packed) = &witness.trace else {
                unreachable!("narrow layout");
            };
            let trace = TraceRef::new(witness.view(), packed);
            let rows = trace.native_rows(&selected, 32).unwrap();
            let mut in_place = witness.bits().to_vec();
            trace
                .recode_in_place(&selected, &mut in_place, witness.bits.has_replayed_words())
                .unwrap();
            assert_eq!(in_place.as_slice(), &rows[..16]);
            assert!(rows[16..].iter().all(|row| *row == [0; 4]));
            for (recoded, original) in rows[..16].iter().zip(witness.bits().iter()) {
                let [inc, fixed, ..] = *original;
                let mut expected = [inc, fixed & ((1 << (FIXED_COLUMNS - 64)) - 1), 0, 0];
                selected
                    .write_bytecode_index(&mut expected, layout.bytecode_index(original))
                    .unwrap();
                selected
                    .write_ram_index(&mut expected, layout.ram_index(original))
                    .unwrap();
                assert_eq!(*recoded, expected);
            }
        };
        check(&canonical);
        check(&supplied);
    }
}
