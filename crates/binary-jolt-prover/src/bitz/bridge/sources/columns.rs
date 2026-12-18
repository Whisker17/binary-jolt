use crate::bitz::bridge::native::ReflectedPairs;
use crate::plane::{BinaryJoltWitness, CycleReader, DigitWord, WitnessTrace};
use crate::public_tables::{advice_imm, fetched_advice, fetched_branch, fetched_imm};
use binary_jolt_arith::{BitsRow, Chunk, ROW_WORDS, SHEET_COLUMNS};
use binary_jolt_kernels::source::layout::TraceLayout;
use binary_jolt_kernels::source::trace::TraceView;
use binary_jolt_verifier::bitz::bridge::claims::{AffineSource, SourceId};
use binary_jolt_verifier::bitz::bridge::reads::Read;
use jolt_field::F128;
use rayon::prelude::*;
use std::ops::{Deref, DerefMut};
use std::sync::{Arc, OnceLock};

/// A bridge column backed by its original trace, or by caller-supplied values.
/// Slice access materializes derived columns; record gathers use `word` instead.
#[derive(Clone, Debug)]
pub struct ColumnValues(Storage);

#[derive(Clone, Debug)]
enum Storage {
    Dense(Arc<Vec<u64>>),
    Native(Arc<NativeColumn>),
    Sparse(Arc<SparseColumn>),
    Reflected(Arc<ReflectedColumn>),
}

#[derive(Clone, Debug)]
struct ReflectedColumn {
    pairs: Arc<ReflectedPairs>,
    entries: OnceLock<Vec<(usize, u64)>>,
    field: usize,
    dense: OnceLock<Vec<u64>>,
}

impl ReflectedColumn {
    fn as_slice(&self) -> &[u64] {
        self.dense.get_or_init(|| {
            (0..self.pairs.cycles)
                .map(|cycle| self.pairs.row(cycle)[self.field])
                .collect()
        })
    }
}

#[derive(Clone, Debug)]
struct SparseColumn {
    cycles: usize,
    entries: Vec<(usize, u64)>,
    dense: OnceLock<Vec<u64>>,
}

impl SparseColumn {
    fn word(&self, cycle: usize) -> u64 {
        if let Some(values) = self.dense.get() {
            return values[cycle];
        }
        self.entries
            .binary_search_by_key(&cycle, |entry| entry.0)
            .ok()
            .map_or(0, |index| self.entries[index].1)
    }

    fn as_slice(&self) -> &[u64] {
        self.dense.get_or_init(|| {
            let mut values = vec![0; self.cycles];
            for &(cycle, value) in &self.entries {
                values[cycle] = value;
            }
            values
        })
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum NativeKind {
    Word(usize),
    Read(NativeRead),
    Affine(NativeAffine),
    /// A field of the row each cycle fetched. The witness replay checks every
    /// fetch; `NativeColumns` and the bigint prefix return its typed error.
    Fetched(Fetched),
    Position {
        chunk: Chunk,
        one_hot: bool,
    },
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Fetched {
    Branch,
    Advice,
    Imm,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum NativeRead {
    Inc,
    Bit(usize),
}

impl NativeRead {
    pub(crate) fn new(read: Read) -> Self {
        match read {
            Read::Inc => Self::Inc,
            Read::Column(column) => Self::Bit(column),
        }
    }

    fn retained_word(self) -> Option<usize> {
        match self {
            Self::Inc => Some(TraceLayout::inc_word()),
            Self::Bit(_) => None,
        }
    }

    #[inline]
    fn packed_word(self, value: u64) -> u64 {
        match self {
            Self::Inc => value,
            Self::Bit(_) => 0u64.wrapping_sub(value),
        }
    }
}

/// The catalogue's affine operands resolved to this prover's native projections.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct NativeAffine {
    relation: AffineSource,
    native_word: usize,
    read: NativeRead,
}

impl NativeAffine {
    pub fn relation(self) -> AffineSource {
        self.relation
    }

    pub fn native_word(self) -> usize {
        self.native_word
    }

    pub(crate) fn read(self) -> Read {
        self.relation.reads()[0]
    }

    pub(crate) fn read_kind(self) -> NativeKind {
        NativeKind::Read(self.read)
    }

    pub(crate) fn read_word(self) -> Option<usize> {
        self.read.retained_word()
    }

    #[inline]
    pub(crate) fn evaluate(self, native: F128, read: F128) -> F128 {
        self.relation.evaluate(native, read)
    }

    pub(crate) fn solve_read(self, source: F128, native: F128) -> F128 {
        self.relation.solve_read(source, native)
    }

    #[inline]
    pub(crate) fn packed_word(self, native: u64, read: u64) -> u64 {
        // A scalar read is constant at all word-bit vertices. Unit coefficients
        // preserve the zero upper half of this packed coefficient embedding.
        self.evaluate(
            F128::from_raw(u128::from(native)),
            F128::from_raw(u128::from(self.read.packed_word(read))),
        )
        .to_raw() as u64
    }
}

impl NativeKind {
    pub(crate) fn source_word(source: SourceId) -> Option<usize> {
        match source {
            SourceId::Rs1Value => Some(TraceLayout::rs1_value()),
            SourceId::Rs2Value => Some(TraceLayout::rs2_value()),
            SourceId::RdPreValue => Some(TraceLayout::rd_pre_value()),
            SourceId::RamPre => Some(TraceLayout::ram_read_value()),
            _ => None,
        }
    }

    pub(crate) fn read(read: Read) -> Self {
        Self::Read(NativeRead::new(read))
    }

    pub(crate) fn affine(source: SourceId) -> Option<Self> {
        let relation = source.affine()?;
        let native_word = Self::source_word(relation.native())?;
        Some(Self::Affine(NativeAffine {
            relation,
            native_word,
            read: NativeRead::new(relation.reads()[0]),
        }))
    }
}

#[derive(Clone, Debug)]
struct NativeColumn {
    witness: Arc<BinaryJoltWitness>,
    cycles: usize,
    kind: NativeKind,
    dense: OnceLock<Vec<u64>>,
}

/// Physical identity of an uncached bit, including the trace stride of each sheet.
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
pub(crate) struct NativeBit {
    rows: *const [BitsRow],
    trace_cycles: usize,
    cycles: usize,
    pub(crate) column: usize,
}

/// An uncached bit projection over immutable, sheet-local committed rows.
#[derive(Clone, Copy)]
pub(crate) struct PackedBit<'a> {
    rows: &'a [BitsRow],
    word: usize,
    bit: usize,
}

struct BitAddress {
    row_start: usize,
    word: usize,
    bit: usize,
}

impl BitAddress {
    #[inline]
    fn new(column: usize, cycles: usize) -> Option<Self> {
        let within = column % SHEET_COLUMNS;
        let word_bits = u64::BITS as usize;
        Some(Self {
            row_start: (column / SHEET_COLUMNS).checked_mul(cycles)?,
            word: within / word_bits,
            bit: within % word_bits,
        })
    }

    #[inline]
    fn read(&self, rows: &[BitsRow], cycle: usize) -> Option<u64> {
        let row = rows.get(self.row_start.checked_add(cycle)?)?;
        Some((row.get(self.word)? >> self.bit) & 1)
    }

    fn project<'a>(&self, rows: &'a [BitsRow], cycles: usize) -> Option<PackedBit<'a>> {
        let rows = rows.get(self.row_start..self.row_start.checked_add(cycles)?)?;
        let _ = rows.first()?.get(self.word)?;
        Some(PackedBit {
            rows,
            word: self.word,
            bit: self.bit,
        })
    }
}

impl PackedBit<'_> {
    pub(crate) fn same_word(&self, other: &Self) -> bool {
        self.word == other.word && std::ptr::eq(self.rows, other.rows)
    }

    pub(crate) fn bit(&self) -> usize {
        self.bit
    }

    pub(crate) fn word(&self, cycle: usize) -> u64 {
        self.rows[cycle][self.word]
    }
}

impl NativeColumn {
    fn replay_word(&self, word: usize) -> &[u64] {
        match &self.witness.trace {
            WitnessTrace::Narrow(witness) => witness.trace.as_slice().word_column(word),
            WitnessTrace::Wide(witness) => witness.trace.as_slice().word_column(word),
        }
    }

    /// The sheet row holding `column` at `cycle`; `None` reads as all zeros.
    fn sheet_row(&self, column: usize, cycle: usize) -> Option<&BitsRow> {
        let row = (column / SHEET_COLUMNS)
            .checked_mul(self.witness.cycle_count())?
            .checked_add(cycle)?;
        self.witness.bits().get(row)
    }

    fn bit(&self, column: usize, cycle: usize) -> u64 {
        BitAddress::new(column, self.witness.cycle_count())
            .and_then(|address| address.read(self.witness.bits(), cycle))
            .unwrap_or(0)
    }

    fn read(&self, projection: NativeRead, cycle: usize) -> u64 {
        match projection {
            NativeRead::Inc => self.witness.layout().inc(&self.witness.bits()[cycle]),
            NativeRead::Bit(column) => self.bit(column, cycle),
        }
    }

    #[expect(
        clippy::expect_used,
        reason = "the witness replay rejects an invalid fetch at every cycle"
    )]
    fn word(&self, cycle: usize) -> u64 {
        if let Some(values) = self.dense.get() {
            return values[cycle];
        }
        match self.kind {
            NativeKind::Word(word) => self.replay_word(word)[cycle],
            NativeKind::Read(read) => self.read(read, cycle),
            NativeKind::Affine(affine) => affine.packed_word(
                self.replay_word(affine.native_word())[cycle],
                self.read(affine.read, cycle),
            ),
            NativeKind::Fetched(field) => {
                let fetch = match field {
                    Fetched::Branch => fetched_branch,
                    Fetched::Advice => fetched_advice,
                    Fetched::Imm => fetched_imm,
                };
                fetch(self.witness.view(), cycle).expect("validated bytecode fetch")
            }
            NativeKind::Position { chunk, one_hot } => {
                let row = self.sheet_row(usize::from(chunk.start()), cycle);
                let row = row.unwrap_or(&[0; ROW_WORDS]);
                if one_hot {
                    return chunk.full(row);
                }
                let mut stored = chunk.stored(row);
                let mut digit = 0;
                while stored != 0 {
                    digit ^= u64::from(stored.trailing_zeros() + 1);
                    stored &= stored - 1;
                }
                digit
            }
        }
    }

    fn gather_fetched<D: DigitWord>(
        &self,
        trace: &TraceView<D>,
        field: Fetched,
        cycles: &[usize],
        outputs: &mut [u64],
    ) {
        // Replay checked the indicator bits when packing the index. A supplied
        // row can disagree with the replay and must still use the bit decoder.
        let reader = CycleReader::new(self.witness.view(), trace);
        let rows = self.witness.bytecode().rows();
        for (out, &cycle) in outputs.iter_mut().zip(cycles) {
            let row = reader
                .bytecode_index(cycle)
                .and_then(|index| usize::try_from(index).ok())
                .and_then(|index| rows.get(index))
                .filter(|row| row.variant.is_some());
            *out = match row {
                Some(row) => match field {
                    Fetched::Branch => u64::from(row.variant.is_some_and(|v| v.branch().is_some())),
                    Fetched::Advice => advice_imm(row)[0],
                    Fetched::Imm => advice_imm(row)[1],
                },
                None => self.word(cycle),
            };
        }
    }

    fn as_slice(&self) -> &[u64] {
        if let Some(values) = self.dense.get() {
            return values;
        }
        if let NativeKind::Word(word) = self.kind {
            return &self.replay_word(word)[..self.cycles];
        }
        self.dense.get_or_init(|| {
            (0..self.cycles)
                .into_par_iter()
                .with_min_len(1 << 12)
                .map(|cycle| self.word(cycle))
                .collect()
        })
    }
}

/// A bridge column without expanding sparse entries or native projections.
pub enum CycleColumnSpec<'a> {
    Dense(&'a [u64]),
    Sparse {
        cycles: usize,
        entries: &'a [(usize, u64)],
    },
    Native {
        cycles: usize,
        kind: NativeKind,
    },
}

impl ColumnValues {
    pub fn device_view(&self) -> CycleColumnSpec<'_> {
        match &self.0 {
            Storage::Dense(values) => CycleColumnSpec::Dense(values),
            Storage::Reflected(column) => CycleColumnSpec::Sparse {
                cycles: column.pairs.cycles,
                entries: column
                    .entries
                    .get_or_init(|| column.pairs.device_entries(column.field)),
            },
            Storage::Sparse(column) => CycleColumnSpec::Sparse {
                cycles: column.cycles,
                entries: &column.entries,
            },
            Storage::Native(column) => CycleColumnSpec::Native {
                cycles: column.cycles,
                kind: column.kind,
            },
        }
    }

    pub(crate) fn retained_bytes(&self) -> usize {
        match &self.0 {
            Storage::Dense(values) => values.capacity() * size_of::<u64>(),
            Storage::Reflected(column) => column
                .dense
                .get()
                .map_or(0, |values| values.capacity() * size_of::<u64>()),
            Storage::Sparse(column) => {
                column.entries.capacity() * size_of::<(usize, u64)>()
                    + column
                        .dense
                        .get()
                        .map_or(0, |values| values.capacity() * size_of::<u64>())
            }
            Storage::Native(column) => column
                .dense
                .get()
                .map_or(0, |values| values.capacity() * size_of::<u64>()),
        }
    }

    /// Reuses only the same native column, with generated bits for derived words.
    pub(crate) fn native_for<D: DigitWord>(&self, kind: NativeKind, trace: &TraceView<D>) -> bool {
        let Storage::Native(column) = &self.0 else {
            return false;
        };
        if column.kind != kind || column.cycles != trace.cycles() || column.dense.get().is_some() {
            return false;
        }
        let same_word = |word| {
            trace
                .word_buffer(word)
                .is_some_and(|values| std::ptr::eq(column.replay_word(word), values.as_slice()))
        };
        match kind {
            NativeKind::Word(word) => same_word(word),
            NativeKind::Read(read) => {
                column.witness.bits.has_replayed_words()
                    && read.retained_word().is_some_and(same_word)
            }
            NativeKind::Affine(affine) => {
                column.witness.bits.has_replayed_words()
                    && same_word(affine.native_word())
                    && affine.read_word().is_some_and(same_word)
            }
            NativeKind::Fetched(_) | NativeKind::Position { .. } => false,
        }
    }

    pub(crate) fn native_affine<D: DigitWord>(
        &self,
        source: SourceId,
        trace: &TraceView<D>,
    ) -> Option<NativeAffine> {
        let Storage::Native(column) = &self.0 else {
            return None;
        };
        let NativeKind::Affine(affine) = column.kind else {
            return None;
        };
        (source.affine() == Some(affine.relation) && self.native_for(column.kind, trace))
            .then_some(affine)
    }

    pub(crate) fn native_bit(&self) -> Option<NativeBit> {
        let Storage::Native(native) = &self.0 else {
            return None;
        };
        let NativeKind::Read(NativeRead::Bit(column)) = native.kind else {
            return None;
        };
        native.dense.get().is_none().then(|| NativeBit {
            rows: Arc::as_ptr(native.witness.bits()),
            trace_cycles: native.witness.cycle_count(),
            cycles: native.cycles,
            column,
        })
    }

    #[cfg(all(test, feature = "test-utils"))]
    fn same_native_bit(&self, other: &Self, column: usize) -> bool {
        self.native_bit()
            .is_some_and(|bit| bit.column == column && Some(bit) == other.native_bit())
    }

    /// Returns the exact committed projection only while no dense cache exists.
    /// Sheet-local row identity prevents coalescing equal columns from other backings.
    pub(crate) fn packed_bit(&self, column: usize) -> Option<PackedBit<'_>> {
        let Storage::Native(native) = &self.0 else {
            return None;
        };
        if native.kind != NativeKind::read(Read::Column(column))
            || native.dense.get().is_some()
            || native.cycles > native.witness.cycle_count()
        {
            return None;
        }
        BitAddress::new(column, native.witness.cycle_count())?
            .project(native.witness.bits(), native.cycles)
    }

    pub(crate) fn from_pairs(pairs: &Arc<ReflectedPairs>, field: usize) -> Self {
        Self(Storage::Reflected(Arc::new(ReflectedColumn {
            pairs: Arc::clone(pairs),
            entries: OnceLock::new(),
            field,
            dense: OnceLock::new(),
        })))
    }

    pub(crate) fn reflected(&self) -> Option<(&Arc<ReflectedPairs>, usize)> {
        let Storage::Reflected(column) = &self.0 else {
            return None;
        };
        column
            .dense
            .get()
            .is_none()
            .then_some((&column.pairs, column.field))
    }

    pub(crate) fn sparse(cycles: usize, mut entries: Vec<(usize, u64)>) -> Self {
        entries.retain(|&(_, value)| value != 0);
        entries.sort_unstable_by_key(|entry| entry.0);
        Self(Storage::Sparse(Arc::new(SparseColumn {
            cycles,
            entries,
            dense: OnceLock::new(),
        })))
    }

    /// The field and witness of a lazy fetched-row column; `None` once it is
    /// materialized, and for every other storage.
    pub(crate) fn fetched(&self) -> Option<(Fetched, &Arc<BinaryJoltWitness>)> {
        let Storage::Native(column) = &self.0 else {
            return None;
        };
        match column.kind {
            NativeKind::Fetched(field) if column.dense.get().is_none() => {
                Some((field, &column.witness))
            }
            _ => None,
        }
    }

    pub(crate) fn sparse_entries(&self) -> Option<&[(usize, u64)]> {
        match &self.0 {
            Storage::Sparse(column) if column.dense.get().is_none() => Some(&column.entries),
            _ => None,
        }
    }

    pub(crate) fn native(
        witness: &Arc<BinaryJoltWitness>,
        cycles: usize,
        kind: NativeKind,
    ) -> Self {
        Self(Storage::Native(Arc::new(NativeColumn {
            witness: Arc::clone(witness),
            cycles,
            kind,
            dense: OnceLock::new(),
        })))
    }

    pub fn len(&self) -> usize {
        match &self.0 {
            Storage::Dense(values) => values.len(),
            Storage::Reflected(column) => column.pairs.cycles,
            Storage::Native(column) => column.cycles,
            Storage::Sparse(column) => column.cycles,
        }
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    pub(super) fn gather(&self, cycles: &[usize], outputs: &mut [u64]) {
        let pairs = outputs.iter_mut().zip(cycles);
        if let Storage::Native(column) = &self.0 {
            if column.dense.get().is_some() || matches!(column.kind, NativeKind::Word(_)) {
                let words = column.as_slice();
                for (out, &cycle) in pairs {
                    *out = words[cycle];
                }
                return;
            }
            if let NativeKind::Read(NativeRead::Bit(bit)) = column.kind {
                if let Some(projection) = self.packed_bit(bit) {
                    for (out, &cycle) in pairs {
                        *out = (projection.word(cycle) >> projection.bit()) & 1;
                    }
                    return;
                }
            }
            if let NativeKind::Fetched(field) = column.kind {
                if column.witness.bits.has_replayed_words() {
                    match &column.witness.trace {
                        WitnessTrace::Narrow(w) => {
                            column.gather_fetched(&w.trace, field, cycles, outputs);
                        }
                        WitnessTrace::Wide(w) => {
                            column.gather_fetched(&w.trace, field, cycles, outputs);
                        }
                    }
                    return;
                }
            }
            // Only canonical rows retain the replayed increment after family placement.
            if let NativeKind::Affine(affine) = column.kind {
                if let Some(read) = affine
                    .read_word()
                    .filter(|_| column.witness.bits.has_replayed_words())
                {
                    let native = column.replay_word(affine.native_word());
                    let increments = column.replay_word(read);
                    for (out, &cycle) in pairs {
                        *out = affine.packed_word(native[cycle], increments[cycle]);
                    }
                    return;
                }
            }
        }
        for (out, &cycle) in pairs {
            *out = self.word(cycle);
        }
    }

    /// Reads one cycle without expanding a trace-backed derived column.
    pub(crate) fn word(&self, cycle: usize) -> u64 {
        match &self.0 {
            Storage::Dense(values) => values[cycle],
            Storage::Reflected(column) => column.dense.get().map_or_else(
                || column.pairs.row(cycle)[column.field],
                |values| values[cycle],
            ),
            Storage::Native(column) => column.word(cycle),
            Storage::Sparse(column) => column.word(cycle),
        }
    }
}

impl From<Vec<u64>> for ColumnValues {
    fn from(values: Vec<u64>) -> Self {
        Self(Storage::Dense(Arc::new(values)))
    }
}

impl FromIterator<u64> for ColumnValues {
    fn from_iter<T: IntoIterator<Item = u64>>(iter: T) -> Self {
        Self::from(iter.into_iter().collect::<Vec<_>>())
    }
}

impl Deref for ColumnValues {
    type Target = [u64];

    fn deref(&self) -> &Self::Target {
        match &self.0 {
            Storage::Dense(values) => values,
            Storage::Reflected(column) => column.as_slice(),
            Storage::Native(column) => column.as_slice(),
            Storage::Sparse(column) => column.as_slice(),
        }
    }
}

impl DerefMut for ColumnValues {
    #[expect(
        clippy::expect_used,
        reason = "exclusive cache access follows initialization in this function"
    )]
    fn deref_mut(&mut self) -> &mut Self::Target {
        match &mut self.0 {
            Storage::Dense(values) => Arc::make_mut(values).as_mut_slice(),
            Storage::Reflected(column) => {
                let column = Arc::make_mut(column);
                let _ = column.as_slice();
                column.dense.get_mut().expect("initialized reflected cache")
            }
            Storage::Native(column) => {
                let column = Arc::make_mut(column);
                if column.dense.get().is_none() {
                    let values: Vec<_> =
                        (0..column.cycles).map(|cycle| column.word(cycle)).collect();
                    column.dense = OnceLock::from(values);
                }
                column.dense.get_mut().expect("initialized column cache")
            }
            Storage::Sparse(column) => {
                let column = Arc::make_mut(column);
                if column.dense.get().is_none() {
                    let values = column.as_slice().to_vec();
                    column.dense = OnceLock::from(values);
                }
                column.dense.get_mut().expect("initialized sparse cache")
            }
        }
    }
}

impl PartialEq for ColumnValues {
    fn eq(&self, other: &Self) -> bool {
        self[..] == other[..]
    }
}

impl Eq for ColumnValues {}

#[cfg(all(test, feature = "test-utils"))]
mod tests;
