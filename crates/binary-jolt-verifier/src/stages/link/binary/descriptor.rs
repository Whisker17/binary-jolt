//! Binary family record geometry, including Keccak; version five compiles affine
//! indicators and independent pointer choices through the admitted planner tiles.

use super::error;
use crate::error::BinaryJoltVerifierError;
use crate::key::FamilyEntry;
use crate::points::PointsError;
use crate::stages::link::keccak_port::KeccakPortShape;
use crate::stages::link::pointer::PointerError;
use crate::statement::{BinaryFamily, KeccakPortFamily};
use binary_jolt_arith::family::capacity::{spans, RecordEntries};
use binary_jolt_arith::family::planner::{Choice, Mode, PointerKind};
use binary_jolt_arith::family::pointer::MAX_CHUNK_BITS;
use binary_jolt_arith::family::segments::{segment_area, Placement, Site, MAX_LOG_ROWS};
use binary_jolt_arith::keccak::KeccakPartition;
use binary_jolt_arith::{
    balanced_widths, DigitZero, FamilyKind, FamilySpec, Layout, FAMILIES, MAX_CHUNKS,
};
use jolt_field::{One, Zero, F128};
use jolt_verifier::VerifierError;
use std::{cmp::Reverse, collections::BinaryHeap, ops::Range};

mod keccak;
mod retained;
pub use keccak::{
    KeccakDescriptorError, KeccakPointerLayout, KeccakPort, KeccakRecordShape, KeccakView,
};
use retained::{build_keccak, build_straddles, PrecomputedKeccak, RetainedInput};

const FLAG_COLUMNS: Range<usize> = 0..3;

/// An indicator array with integer digit bits and stored columns both low first.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PointerChunk {
    pub bits: Range<usize>,
    pub columns: Range<usize>,
}

/// Shared indicator layout. Binary records drop the reserved flag prefix.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PointerLayout {
    bits: usize,
    flags: Range<usize>,
    chunks: Vec<PointerChunk>,
    aux_exponent: usize,
    digit_zero: DigitZero,
}

impl PointerLayout {
    pub fn new(bits: usize) -> Result<Self, PointerError> {
        Self::balanced(bits, bits.div_ceil(5))
    }

    pub(crate) fn balanced_for_trace(bits: usize) -> impl Iterator<Item = (usize, Self)> {
        (bits.div_ceil(5)..=bits.min(12))
            .filter_map(move |digits| Some((digits, Self::balanced(bits, digits).ok()?)))
    }

    /// Full balanced chunks, with the widest chunks on the lowest cycle bits.
    pub fn balanced(bits: usize, count: usize) -> Result<Self, PointerError> {
        let maximum = usize::BITS as usize;
        if bits == 0 || bits >= maximum || count == 0 || count > bits || bits > 5 * count {
            return Err(PointerError::Width { bits, maximum });
        }
        let widths = balanced_widths(bits, count).ok_or(PointerError::Width { bits, maximum })?;
        let widest = 1_usize << widths.first().copied().unwrap_or_default();
        let start = FLAG_COLUMNS.end.next_multiple_of(widest);
        let mut prefix = FLAG_COLUMNS.end;
        let mut end = start;
        let mut chunks = Vec::with_capacity(count);
        let mut first_bit = 0;
        // Balanced chunks use at most two widths, widest first. Only the
        // smaller width can fit in the alignment gap after the flags.
        for width in widths.into_iter().map(usize::from) {
            let size = 1_usize << width;
            let gap = prefix.next_multiple_of(size);
            let first_column = if gap + size <= start {
                prefix = gap + size;
                gap
            } else {
                let first_column = end;
                end += size;
                first_column
            };
            chunks.push(PointerChunk {
                bits: first_bit..first_bit + width,
                columns: first_column..first_column + size,
            });
            first_bit += width;
        }
        Ok(Self {
            bits,
            flags: FLAG_COLUMNS,
            chunks,
            aux_exponent: end.next_power_of_two().trailing_zeros() as usize,
            digit_zero: DigitZero::Stored,
        })
    }

    /// Version-five indicators omit digit zero and keep the low-bit-first order.
    pub fn affine(bits: usize, count: usize) -> Result<Self, PointerError> {
        let maximum = usize::BITS as usize;
        if bits >= maximum {
            return Err(PointerError::Width { bits, maximum });
        }
        let widths = balanced_widths(bits, count).ok_or(PointerError::Width { bits, maximum })?;
        Self::affine_digits(widths.into_iter().map(usize::from))
    }

    /// Affine segments follow the descriptor's digit widths, lowest digit first.
    pub(crate) fn affine_digits(
        widths: impl ExactSizeIterator<Item = usize>,
    ) -> Result<Self, PointerError> {
        let mut chunks = Vec::with_capacity(widths.len());
        let mut bit = 0;
        let mut column = FLAG_COLUMNS.end;
        for width in widths {
            if !(1..=MAX_CHUNK_BITS as usize).contains(&width) {
                return Err(PointerError::Width {
                    bits: width,
                    maximum: MAX_CHUNK_BITS as usize + 1,
                });
            }
            let size = (1_usize << width) - 1;
            chunks.push(PointerChunk {
                bits: bit..bit + width,
                columns: column..column + size,
            });
            bit += width;
            column += size;
        }
        let maximum = usize::BITS as usize;
        if bit == 0 || bit >= maximum {
            return Err(PointerError::Width { bits: bit, maximum });
        }
        Ok(Self {
            bits: bit,
            flags: FLAG_COLUMNS,
            chunks,
            aux_exponent: column.next_power_of_two().ilog2() as usize,
            digit_zero: DigitZero::Affine,
        })
    }

    pub fn is_affine(&self) -> bool {
        self.digit_zero == DigitZero::Affine
    }

    pub fn needs_mirror(&self, chunk: &PointerChunk) -> bool {
        self.digit_zero.needs_mirror(chunk.bits.len() as u8)
    }

    pub fn certified(&self) -> impl Iterator<Item = (usize, &PointerChunk)> {
        self.chunks
            .iter()
            .enumerate()
            .filter(|(_, chunk)| self.needs_mirror(chunk))
    }

    /// Number of represented digits, including the virtual zero digit.
    pub fn radix(&self, chunk: &PointerChunk) -> usize {
        1_usize << chunk.bits.len()
    }

    pub fn first_digit(&self) -> usize {
        usize::from(self.is_affine())
    }

    fn without_flags(mut self) -> Self {
        self.flags = 0..0;
        let mut next = 0;
        for chunk in &mut self.chunks {
            let end = next + chunk.columns.len();
            chunk.columns = next..end;
            next = end;
        }
        self.aux_exponent = next.next_power_of_two().ilog2() as usize;
        self
    }

    pub fn flag_columns(&self) -> Range<usize> {
        self.flags.clone()
    }

    pub fn bits(&self) -> usize {
        self.bits
    }

    pub fn chunks(&self) -> &[PointerChunk] {
        &self.chunks
    }

    pub fn aux_exponent(&self) -> usize {
        self.aux_exponent
    }

    pub fn aux_columns(&self) -> usize {
        1_usize << self.aux_exponent
    }

    /// Honest encoding only; `OneHot` establishes exactness for committed columns.
    pub fn encode(&self, pointer: usize) -> Result<Vec<F128>, PointerError> {
        let mut aux = vec![F128::zero(); self.aux_columns()];
        for column in self.encoded_columns(pointer)? {
            let actual = aux.len();
            *aux.get_mut(column).ok_or(PointerError::Dimension {
                expected: column + 1,
                actual,
            })? = F128::one();
        }
        Ok(aux)
    }

    /// The layout columns set by the canonical pointer encoding.
    pub fn encoded_columns(
        &self,
        pointer: usize,
    ) -> Result<impl Iterator<Item = usize> + '_, PointerError> {
        if pointer >= 1_usize << self.bits {
            return Err(PointsError::Index {
                index: pointer,
                variables: self.bits,
            }
            .into());
        }
        Ok(self.chunks.iter().filter_map(move |chunk| {
            let digit = (pointer >> chunk.bits.start) & (self.radix(chunk) - 1);
            if self.is_affine() && digit == 0 {
                None
            } else {
                Some(chunk.columns.start + digit - self.first_digit())
            }
        }))
    }
}

const WORD_BITS: usize = u64::BITS as usize;
/// One semantic word's physical span and its source limbs in an honest record.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BinaryWordLayout {
    pub group: usize,
    pub columns: Range<usize>,
    source_words: Range<usize>,
}

pub(super) type PhysicalTile = Vec<Option<(usize, usize)>>;

/// A separately placed GF or carry-less multiplication family.
/// `records` is its call exponent.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BinaryRecordShape {
    pub(super) kind: FamilyKind,
    pub(super) records: usize,
    pub(super) pointer: PointerLayout,
    physical: Option<Vec<PhysicalTile>>,
}

impl BinaryRecordShape {
    pub fn new(kind: u16, records: usize, pointer: PointerLayout) -> Result<Self, VerifierError> {
        let spec = FamilySpec::from_code(kind)
            .filter(|spec| spec.retained_binary && records < usize::BITS as usize)
            .ok_or_else(|| error("invalid binary record geometry"))?;
        Ok(Self {
            kind: spec.kind,
            records,
            pointer: pointer.without_flags(),
            physical: None,
        })
    }

    /// Compile selected natural spans or compact kept columns. Logical groups
    /// stay stable; this map owns both committed witness placement and reads.
    pub fn from_choice(
        kind: u16,
        records: usize,
        trace_bits: usize,
        choice: &Choice,
    ) -> Result<Self, VerifierError> {
        let expected = if kind == FamilyKind::GfMultiply.code() {
            PointerKind::F128
        } else {
            PointerKind::Carryless
        };
        if choice.kind != expected || usize::from(choice.n) != records {
            return Err(error("binary selector family mismatch"));
        }
        let pointer =
            PointerLayout::affine(trace_bits, usize::from(choice.digits)).map_err(error)?;
        let mut shape = Self::new(kind, records, pointer)?;
        let mut natural = shape
            .group_widths()
            .iter()
            .enumerate()
            .take(BinaryRecordShape::AUX_GROUP)
            .map(|(group, &width)| {
                (0..width)
                    .map(|column| Some((group, column)))
                    .collect::<Vec<_>>()
            })
            .collect::<Vec<_>>();
        for chunk in shape.pointer.chunks() {
            let mut tile = vec![None];
            tile.extend(
                chunk
                    .columns
                    .clone()
                    .map(|column| Some((BinaryRecordShape::AUX_GROUP, column))),
            );
            natural.push(tile);
        }
        let physical = if choice.mode == Mode::Natural {
            natural
        } else {
            let mut kept = natural.into_iter().flatten().flatten();
            let mut tiles = Vec::with_capacity(choice.segments.len());
            for &segment in &choice.segments {
                let bits = usize::from(segment)
                    .checked_sub(records)
                    .ok_or_else(|| error("binary tile exponent"))?;
                let width = 1_usize
                    .checked_shl(bits as u32)
                    .ok_or_else(|| error("binary tile width"))?;
                let tile = kept.by_ref().take(width).map(Some).collect::<Vec<_>>();
                if tile.len() != width {
                    return Err(error("binary compact tile exceeds stored columns"));
                }
                tiles.push(tile);
            }
            if kept.next().is_some() {
                return Err(error("binary compact tiles omit stored columns"));
            }
            tiles
        };
        if physical.len() != choice.segments.len()
            || physical
                .iter()
                .zip(&choice.segments)
                .any(|(tile, &s)| tile.len().ilog2() as usize + records != usize::from(s))
        {
            return Err(error("binary physical tiles disagree with planner"));
        }
        shape.physical = Some(physical);
        Ok(shape)
    }

    pub fn has_physical_tiles(&self) -> bool {
        self.physical.is_some()
    }

    pub fn physical_group_widths(&self) -> Vec<usize> {
        self.physical.as_ref().map_or_else(
            || self.group_widths(),
            |tiles| tiles.iter().map(Vec::len).collect(),
        )
    }

    /// Source of one committed tile column; natural pointer holes have no source.
    pub fn physical_source(&self, tile: usize, column: usize) -> Option<(usize, usize)> {
        self.physical.as_ref().map_or_else(
            || {
                let width = match tile {
                    0 => Some(WORD_BITS),
                    Self::AUX_GROUP => Some(self.pointer.aux_columns()),
                    _ => None,
                };
                width
                    .filter(|&width| column < width)
                    .map(|_| (tile, column))
            },
            |tiles| {
                tiles
                    .get(tile)
                    .and_then(|tile| tile.get(column))
                    .copied()
                    .flatten()
            },
        )
    }

    #[cfg(test)]
    fn physical_groups(&self, groups: &[Vec<F128>]) -> Result<Vec<Vec<F128>>, VerifierError> {
        self.physical_group_widths()
            .into_iter()
            .enumerate()
            .map(|(tile, width)| {
                (0..width)
                    .map(|column| match self.physical_source(tile, column) {
                        None => Ok(F128::zero()),
                        Some((group, column)) => groups
                            .get(group)
                            .and_then(|values| values.get(column))
                            .copied()
                            .ok_or_else(|| error("binary physical source outside logical groups")),
                    })
                    .collect()
            })
            .collect()
    }

    pub(super) fn physical_tiles(&self) -> Option<&[PhysicalTile]> {
        self.physical.as_deref()
    }

    pub fn kind(&self) -> u16 {
        self.kind.code()
    }
    pub fn records(&self) -> usize {
        self.records
    }
    pub fn is_gf(&self) -> bool {
        self.kind == FamilyKind::GfMultiply
    }
    pub fn rounds(&self) -> usize {
        self.records
    }

    /// The witness table has no slot coordinate.
    pub fn slots(&self) -> usize {
        0
    }
    pub fn pointer(&self) -> &PointerLayout {
        &self.pointer
    }
    pub fn group_widths(&self) -> Vec<usize> {
        vec![WORD_BITS, self.pointer.aux_columns()]
    }
    pub(super) const AUX_GROUP: usize = 1;
    /// Full padded pointer templates and retained plus scratch read weights.
    pub(crate) fn pointer_expansion_entries(&self) -> (u128, u128) {
        let columns = self.pointer.aux_columns() as u128;
        // `reads` retains the factor, the certificate's factor clone and mirrors,
        // and the copied BinaryRead weights. The extra vector covers construction scratch.
        let reads = 3 * self.pointer_reads() + 2 * self.mirror_reads() + 1;
        (columns, columns * reads as u128)
    }

    pub(super) fn pointer_reads(&self) -> usize {
        self.pointer.chunks().len() * (1 + usize::from(self.is_gf()))
    }
    pub(super) fn mirror_reads(&self) -> usize {
        self.pointer.certified().count() + 1
    }
    pub fn flag_columns(&self) -> Range<usize> {
        self.pointer.flag_columns()
    }

    /// Xgf128 commits the high increment and Zbc commits the complementary word.
    pub fn word_layouts(&self) -> Vec<BinaryWordLayout> {
        vec![BinaryWordLayout {
            group: 0,
            columns: 0..WORD_BITS,
            source_words: 0..1,
        }]
    }

    fn segment_exponents(&self, capacity: u64) -> impl Iterator<Item = u32> {
        self.group_widths()
            .into_iter()
            .flat_map(move |width| spans(capacity).map(move |log| width.ilog2() + log))
    }

    #[cfg(test)]
    fn segments(&self) -> Vec<u32> {
        self.segment_exponents(1u64 << self.records).collect()
    }

    /// Honest record encoding through the same spans consumed by verifier reads;
    /// the pointer descriptor chooses full or affine indicator storage. Emits
    /// set cells in the canonical groups; the sink must start with zero cells.
    pub fn encode_record_into(
        &self,
        cycle: u64,
        words: &[u64],
        mut set: impl FnMut(usize, usize) -> Result<(), VerifierError>,
    ) -> Result<(), VerifierError> {
        let spans = self.word_layouts();
        let expected = spans.last().map_or(0, |word| word.source_words.end);
        if words.len() != expected {
            return Err(error("binary record word count"));
        }
        let pointer = self
            .pointer
            .encoded_columns(usize::try_from(cycle).map_err(error)?)
            .map_err(error)?;
        for word in spans {
            let source = words
                .get(word.source_words)
                .ok_or_else(|| error("missing binary source word"))?;
            for (limb, &value) in source.iter().enumerate() {
                let mut remaining = value;
                while remaining != 0 {
                    let bit = remaining.trailing_zeros() as usize;
                    set(word.group, word.columns.start + limb * WORD_BITS + bit)?;
                    remaining &= remaining - 1;
                }
            }
        }
        for column in pointer {
            set(Self::AUX_GROUP, column)?;
        }
        Ok(())
    }

    /// Only Xgf128 opens an increment at the record endpoint.
    pub fn record_outputs(&self) -> usize {
        self.pointer_reads() + self.mirror_reads() + usize::from(self.is_gf())
    }

    pub fn output_count(&self) -> usize {
        self.record_outputs() + 1
    }
}

/// M owner rectangles follow pair and Keccak segments and precede CL.
/// The admitted coupled binary placement.
pub(crate) struct BinaryPlacement {
    pub layout: Layout,
    pub pointer: PointerLayout,
    pub placement: Placement,
    pub binary: Vec<BinaryFamily>,
    pub keccak: Vec<KeccakPortFamily>,
}

pub(crate) struct RetainedShape {
    segments: Vec<u32>,
    ranges: Vec<(RetainedFamily, Range<usize>)>,
    binary: Vec<BinaryFamily>,
    keccak: Vec<KeccakPortFamily>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum RetainedFamily {
    Native(u16),
    Keccak(KeccakPartition),
}

impl RetainedShape {
    /// The unplaced families over `layout`.
    pub(crate) fn new(
        log_T: usize,
        present: &impl RetainedInput,
        pointer: &PointerLayout,
        layout: &Layout,
    ) -> Result<Self, BinaryJoltVerifierError> {
        let keccak = build_keccak(log_T, present, layout, None)?;
        let straddles = build_straddles(log_T, present, layout)?;
        Self::with_precomputed(present, pointer, &keccak, &straddles)
    }

    fn with_precomputed(
        present: &impl RetainedInput,
        pointer: &PointerLayout,
        pre_keccak: &[PrecomputedKeccak],
        straddles: &[u32],
    ) -> Result<Self, BinaryJoltVerifierError> {
        let mut segments = Vec::new();
        let mut binary = Vec::new();
        let mut keccak = Vec::with_capacity(pre_keccak.len());
        let mut ranges = Vec::new();
        #[expect(
            clippy::indexing_slicing,
            reason = "at most one kind is selected for each catalogue row during const evaluation"
        )]
        const SELECTED: ([FamilyKind; FAMILIES.len()], usize) = {
            let mut rows = FAMILIES;
            let mut kinds = [FamilyKind::Keccak; FAMILIES.len()];
            let mut count = 0;
            while let [spec, rest @ ..] = rows {
                if spec.retained_binary || spec.kind.code() == FamilyKind::Keccak.code() {
                    kinds[count] = spec.kind;
                    count += 1;
                }
                rows = rest;
            }
            (kinds, count)
        };
        const KINDS: &[FamilyKind] = SELECTED.0.split_at(SELECTED.1).0;
        for &family_kind in KINDS {
            let kind = family_kind.code();
            if family_kind == FamilyKind::Keccak {
                for (entry, family, exps) in pre_keccak {
                    let first = segments.len();
                    segments.extend_from_slice(exps);
                    keccak.push(family.clone());
                    ranges.push((*entry, first..segments.len()));
                }
            } else {
                let entry = RetainedFamily::Native(kind);
                let Some(capacity) = present.capacity(entry)? else {
                    continue;
                };
                let first = segments.len();
                let n = (capacity - 1).bit_width();
                let shape = BinaryRecordShape::new(kind, n as usize, pointer.clone())?;
                segments.extend(shape.segment_exponents(capacity));
                binary.push(BinaryFamily {
                    kind,
                    n,
                    rects: Vec::new(),
                });
                ranges.push((entry, first..segments.len()));
            }
        }
        segments.extend_from_slice(straddles);
        Ok(Self {
            segments,
            ranges,
            binary,
            keccak,
        })
    }

    pub(crate) fn segments(&self) -> &[u32] {
        &self.segments
    }

    pub(crate) fn place(
        &self,
        placement: &Placement,
    ) -> Result<(Vec<BinaryFamily>, Vec<KeccakPortFamily>), BinaryJoltVerifierError> {
        let rects = |kind| {
            let range = self
                .ranges
                .iter()
                .find(|(entry, _)| *entry == kind)
                .map(|(_, range)| range.clone())
                .ok_or_else(|| error("missing retained segment range"))?;
            placement
                .rects()
                .get(range)
                .map(<[_]>::to_vec)
                .ok_or_else(|| error("missing retained rectangles"))
        };
        let binary = self
            .binary
            .iter()
            .map(|family| {
                Ok(BinaryFamily {
                    kind: family.kind,
                    n: family.n,
                    rects: rects(RetainedFamily::Native(family.kind))?,
                })
            })
            .collect::<Result<_, BinaryJoltVerifierError>>()?;
        let keccak = self
            .keccak
            .iter()
            .map(|family| {
                Ok(KeccakPortFamily {
                    shape: family.shape.clone(),
                    rects: rects(RetainedFamily::Keccak(family.shape.partition()))?,
                })
            })
            .collect::<Result<_, BinaryJoltVerifierError>>()?;
        Ok((binary, keccak))
    }
}

/// Committed sheets, then the read-address and pointer tail of the frozen key.
type RetainedKey = (u64, [u64; 5]);

/// Selects the existing balanced read-address and shared pointer layout with
/// the frozen lexicographic key. No-binary descriptors use the native path.
///
/// The pointer and segments depend on `d` only, except that port Keccak segments follow
/// each layout's RAM chunks, and the free space on the layout only. A
/// candidate whose sheet lower bound already gives a key no less than the best key cannot
/// win, so it is not placed; family rectangles are placed for the winner only.
pub(crate) fn choose(
    base: &Layout,
    log_T: usize,
    families: &[FamilyEntry],
    exponents: &[u8],
    entries: Option<&RecordEntries>,
) -> Result<BinaryPlacement, BinaryJoltVerifierError> {
    #[cfg(feature = "test-utils")]
    binary_jolt_arith::family::work::record_retained_layout_search();
    let mut choices = RetainedChoices {
        trace: log_T,
        has_binary: false,
        has_keccak: false,
    };
    for (entry, &e) in FamilyEntry::exponent_entries(families).zip(exponents) {
        if e != 0 {
            choices.has_binary |= entry.spec().is_some_and(|spec| spec.retained_binary);
            choices.has_keccak |= entry.kind == FamilyKind::Keccak.code();
        }
    }
    match entries {
        Some(entries) => choices.choose(base, entries),
        None => choices.choose(base, &RetainedShape::present(families, exponents)),
    }
}

struct RamShape {
    keccak: Vec<PrecomputedKeccak>,
    area: u64,
}

struct RetainedChoices {
    trace: usize,
    has_binary: bool,
    has_keccak: bool,
}

impl RetainedChoices {
    fn choose(
        &self,
        base: &Layout,
        present: &impl RetainedInput,
    ) -> Result<BinaryPlacement, BinaryJoltVerifierError> {
        let too_large = || BinaryJoltVerifierError::RowExponentTooLarge {
            log_rows: MAX_LOG_ROWS + 1,
        };
        let cached_cycle = if self.has_keccak {
            Some(KeccakPortShape::cycle_for_trace(self.trace).map_err(error)?)
        } else {
            None
        };
        let straddles = build_straddles(self.trace, present, base)?;
        // The pointer changes only binary segments. Price them once across
        // RAM layouts, and materialize the complete shape only for contenders.
        let mut pointers = Vec::new();
        for (d, pointer) in PointerLayout::balanced_for_trace(self.trace) {
            let binary = RetainedShape::with_precomputed(present, &pointer, &[], &straddles)?;
            pointers.push((d, pointer, segment_area(binary.segments())));
            if !self.has_binary {
                break;
            }
        }
        let mut shapes: [Option<Result<RamShape, BinaryJoltVerifierError>>; MAX_CHUNKS + 1] =
            std::array::from_fn(|_| None);
        let mut bounds = BinaryHeap::new();
        let bc_min = base.log_K_bytecode().div_ceil(5);
        let ram_min = base.log_K_ram().div_ceil(5);
        let bc_max = base.log_K_bytecode().min(12);
        let ram_max = base.log_K_ram().min(12);
        let mut best: Option<(RetainedKey, Layout, usize, RetainedShape, Placement)> = None;
        for total in bc_min + ram_min..=bc_max + ram_max {
            for ram in ram_min.max(total.saturating_sub(bc_max))..=ram_max.min(total - bc_min) {
                let bc = total - ram;
                let Ok(layout) = base.with_read_address_counts(bc, ram) else {
                    continue;
                };
                if layout.log_sheets() != 0 {
                    continue;
                }
                let shape_key = if self.has_keccak { ram } else { 0 };
                let cached = shapes.get_mut(shape_key).ok_or_else(too_large)?;
                let Ok(shape) = cached.get_or_insert_with(|| {
                    let keccak = if self.has_keccak {
                        build_keccak(self.trace, present, &layout, cached_cycle.as_ref())?
                    } else {
                        Vec::new()
                    };
                    let area = keccak.iter().fold(0u64, |sum, (_, _, exps)| {
                        sum.saturating_add(segment_area(exps))
                    });
                    Ok(RamShape { keccak, area })
                }) else {
                    continue;
                };
                let Ok(site) = Site::new(&layout, self.trace) else {
                    continue;
                };
                let indicators: usize = layout
                    .bytecode_ra()
                    .iter()
                    .chain(layout.ram_ra())
                    .map(|chunk| chunk.indicators())
                    .sum();
                for (index, (d, _, area)) in pointers.iter().enumerate() {
                    let Some(least) = site.least_sheets(area.saturating_add(shape.area)) else {
                        continue;
                    };
                    let tail = [
                        total as u64,
                        bc.max(ram) as u64,
                        indicators as u64,
                        ram as u64,
                        *d as u64,
                    ];
                    bounds.push(Reverse(((least, tail), index)));
                }
            }
            // Future totals can beat a multi-sheet layout, but never a one-sheet
            // winner. Try larger bounds only after all totals have been priced.
            while let Some(&Reverse((bound, index))) = bounds.peek() {
                if bound.0 > 1 && total < bc_max + ram_max {
                    break;
                }
                if best.as_ref().is_some_and(|(key, ..)| *key <= bound) {
                    break;
                }
                let _ = bounds.pop();
                let [total, _, _, ram, _] = bound.1;
                let layout = base
                    .with_read_address_counts((total - ram) as usize, ram as usize)
                    .map_err(|_| too_large())?;
                let shape_key = if self.has_keccak { ram as usize } else { 0 };
                let shape = shapes
                    .get(shape_key)
                    .and_then(Option::as_ref)
                    .and_then(|s| s.as_ref().ok())
                    .ok_or_else(too_large)?;
                let pointer = &pointers.get(index).ok_or_else(too_large)?.1;
                let full =
                    RetainedShape::with_precomputed(present, pointer, &shape.keccak, &straddles)?;
                let Ok(placement) = Placement::new(&layout, self.trace, full.segments()) else {
                    continue;
                };
                let key = (placement.committed_sheets(), bound.1);
                if best.as_ref().is_none_or(|(prior, ..)| key < *prior) {
                    best = Some((key, layout, index, full, placement));
                }
            }
            if best.as_ref().is_some_and(|(key, ..)| key.0 == 1) {
                break;
            }
        }
        let (_, layout, index, shape, placement) = best.ok_or_else(too_large)?;
        let (_, pointer, _) = pointers.get(index).ok_or_else(too_large)?;
        let (binary, keccak) = shape.place(&placement)?;
        Ok(BinaryPlacement {
            layout,
            pointer: pointer.clone(),
            placement,
            binary,
            keccak,
        })
    }
}

#[cfg(test)]
#[expect(
    clippy::unwrap_used,
    clippy::indexing_slicing,
    reason = "independent literal record spans and full one-hot bits"
)]
mod tests;
