//! P1 packs each class's rank spans once. Bit pieces reference their
//! span, while sparse checks use one rounded domain per class.

use binary_jolt_arith::family::capacity::{check_capacity, RecordEntries, RecordType, SlotSpans};
use binary_jolt_arith::family::dyadic_tiles::DyadicTile;
use binary_jolt_arith::integer::{bigint::BigintClass, Equation, MOpcode};
use binary_jolt_arith::TraceExponent;
use serde::{Deserialize, Deserializer, Serialize, Serializer};
use std::borrow::Cow;
use thiserror::Error;

use crate::bitz::plan::{
    present_classes, FqSites, IntegerClass as CatalogClass, Layout, Part,
    Rectangle as PlanRectangle, BIGINT_CLASSES,
};

/// M capacities at planning time and live counts at rebind, in [`MOpcode::ALL`] order.
pub type RecordCounts = [u64; MOpcode::ALL.len()];

/// Bigint capacities or live counts in prime-slot and operation order.
pub type BigintCounts = [u64; BIGINT_CLASSES];

/// The largest logical vector, `2^48` bits, keeps every size and offset exact in `u64`.
pub const MAX_LOG_BITS: usize = 48;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Error)]
pub enum LayoutError {
    #[error("the instance has no reserved record")]
    Empty,
    #[error("the logical vector exceeds 2^{MAX_LOG_BITS} bits")]
    TooLarge,
    #[error("{0:?} has an equation that is not rank one")]
    NotRankOne(MOpcode),
    /// The planner's catalog and the M catalog give a class different
    /// logical widths, so a P1 rectangle does not fit its class.
    #[error("the planner's P1 rectangle for {0:?} does not match its class")]
    Catalog(CatalogClass),
    #[error("P1 rectangles overlap")]
    Overlap,
    #[error("P1 rectangles do not cover every reserved record and column")]
    Uncovered,
    /// A rectangle is not full height, or not packed at an offset aligned to its size.
    #[error("the P1 rectangle for {0:?} has invalid geometry")]
    Geometry(CatalogClass),
}

/// Arithmetic family of one record block.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ClassKind {
    M(MOpcode),
    Bigint(&'static BigintClass),
}

impl ClassKind {
    pub fn catalog(self) -> Option<CatalogClass> {
        match self {
            Self::M(opcode) => Some(CatalogClass::of_opcode(opcode)),
            Self::Bigint(class) => CatalogClass::BIGINT.get(class.ordinal()).copied(),
        }
    }

    pub fn from_catalog(class: CatalogClass) -> Option<Self> {
        if let Some(opcode) = class.opcode() {
            Some(Self::M(opcode))
        } else {
            class.bigint().map(Self::Bigint)
        }
    }

    pub const fn opcode(self) -> Option<MOpcode> {
        match self {
            Self::M(opcode) => Some(opcode),
            Self::Bigint(_) => None,
        }
    }

    pub const fn bigint(self) -> Option<&'static BigintClass> {
        match self {
            Self::M(_) => None,
            Self::Bigint(class) => Some(class),
        }
    }

    pub const fn is_bigint(self) -> bool {
        matches!(self, Self::Bigint(_))
    }

    pub fn equations(self) -> &'static [Equation] {
        match self {
            Self::M(opcode) => opcode.class().equations(),
            Self::Bigint(class) => class.equations(),
        }
    }

    pub fn logical_bits(self) -> u32 {
        match self {
            Self::M(opcode) => opcode.class().logical_bits(),
            Self::Bigint(class) => class.logical_bits(),
        }
    }
}

impl Serialize for ClassKind {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        use serde::ser::Error as _;
        let catalog = self
            .catalog()
            .ok_or_else(|| S::Error::custom("class is absent from the canonical catalog"))?;
        catalog.serialize(serializer)
    }
}

impl<'de> Deserialize<'de> for ClassKind {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        use serde::de::Error as _;
        let catalog = CatalogClass::deserialize(deserializer)?;
        Self::from_catalog(catalog)
            .ok_or_else(|| D::Error::custom("class is absent from the canonical catalog"))
    }
}

/// One present class's slots.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Block {
    pub kind: ClassKind,
    /// Live records. In per-class layouts, the rest of the block holds class dummies.
    pub records: u64,
    pub log_capacity: usize,
    /// The first slot. Per-class layouts align it to `2^log_capacity`.
    pub offset: u64,
}

impl Block {
    pub const fn opcode(self) -> Option<MOpcode> {
        self.kind.opcode()
    }

    pub const fn bigint(self) -> Option<&'static BigintClass> {
        self.kind.bigint()
    }

    /// Partitions the live interval into globally aligned power-of-two tiles.
    /// Subtract the block's offset from a tile's offset to index packed class rows.
    pub fn live_tiles(self, log_slots: usize) -> Result<impl Iterator<Item = Self>, LayoutError> {
        if log_slots > MAX_LOG_BITS {
            return Err(LayoutError::TooLarge);
        }
        let mut start = self.offset;
        let end = start
            .checked_add(self.records)
            .ok_or(LayoutError::TooLarge)?;
        if end > 1 << log_slots {
            return Err(LayoutError::Uncovered);
        }
        Ok(std::iter::from_fn(move || {
            if start == end {
                return None;
            }
            let height = start.trailing_zeros().min((end - start).ilog2());
            let records = 1u64 << height;
            let tile = Self {
                records,
                log_capacity: height as usize,
                offset: start,
                ..self
            };
            start += records;
            Some(tile)
        }))
    }
}

/// One P1 rectangle: logical bits `first_bit..first_bit + 2^log_width` of
/// every record slot of a class, with zero bits past the class's logical width.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Rectangle {
    /// Index into [`IntegerLayout::blocks`].
    pub block: usize,
    pub first_bit: u32,
    pub log_width: usize,
    /// `log_width` plus the class's log capacity.
    pub log_size: usize,
    /// The first position in the logical vector, a multiple of `2^log_size`.
    pub offset: u64,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct IntegerLayout {
    blocks: Vec<Block>,
    rank_starts: Vec<u32>,
    classes: Vec<Block>,
    capacities: [u32; CatalogClass::COUNT],
    rectangles: Vec<Rectangle>,
    log_slots: usize,
    log_bits: usize,
    equation_slots: usize,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    shared: Option<Vec<(usize, Block)>>,
}

/// Extends opcode-ordered counts to the catalogue, whose M prefix is `MOpcode::ALL`.
pub(crate) fn catalog_counts(counts: &RecordCounts) -> [u64; CatalogClass::COUNT] {
    std::array::from_fn(|id| counts.get(id).copied().unwrap_or(0))
}

impl IntegerLayout {
    /// Whether the M blocks cover exactly these opcode-ordered live counts.
    pub fn matches_m_counts(&self, counts: &RecordCounts) -> bool {
        let mut expected = RecordCounts::default();
        for (opcode, block) in self.m_blocks() {
            let Some(count) = expected.get_mut(opcode as usize) else {
                return false;
            };
            *count = block.records;
        }
        counts == &expected
    }

    /// Local rank corresponding to row zero of a P1 span.
    pub fn rank_start(&self, block: usize) -> u64 {
        self.rank_starts.get(block).copied().map_or(0, u64::from)
    }

    /// Declared capacity of the class containing a P1 block.
    pub fn capacity(&self, block: usize) -> u64 {
        self.blocks
            .get(block)
            .and_then(|b| b.kind.catalog())
            .map_or(0, |c| u64::from(self.class_capacity(c)))
    }

    pub(in crate::bitz) fn class_capacity(&self, class: CatalogClass) -> u32 {
        self.capacities
            .get(class as usize)
            .copied()
            .unwrap_or_default()
    }

    /// Materializes P1 coordinates emitted by trusted image admission.
    pub fn from_schedule(
        log_slots: usize,
        log_bits: usize,
        equation_slots: usize,
        blocks: &[Block],
        rectangles: &[Rectangle],
    ) -> Self {
        Self::packed(
            log_slots,
            log_bits,
            equation_slots,
            blocks.to_vec(),
            rectangles.to_vec(),
        )
    }

    fn packed(
        log_slots: usize,
        log_bits: usize,
        equation_slots: usize,
        blocks: Vec<Block>,
        rectangles: Vec<Rectangle>,
    ) -> Self {
        let mut capacities = [0u32; CatalogClass::COUNT];
        let mut live = [0u64; CatalogClass::COUNT];
        let rank_starts = blocks
            .iter()
            .map(|block| {
                let index = block.kind.catalog().map(|c| c as usize);
                let Some((cap, count)) =
                    index.and_then(|i| capacities.get_mut(i).zip(live.get_mut(i)))
                else {
                    return 0;
                };
                let first = *cap;
                *cap += 1 << block.log_capacity;
                *count += block.records;
                first
            })
            .collect();
        let classes = CatalogClass::ALL
            .into_iter()
            .zip(capacities)
            .zip(live)
            .filter_map(|((catalog, capacity), records)| {
                let log_capacity = capacity.checked_sub(1)?.bit_width() as usize;
                Some(Block {
                    kind: ClassKind::from_catalog(catalog)?,
                    records,
                    log_capacity,
                    offset: 0,
                })
            })
            .collect();
        Self {
            blocks,
            rank_starts,
            classes,
            capacities,
            rectangles,
            log_slots,
            log_bits,
            equation_slots,
            shared: None,
        }
    }

    pub fn new(counts: &RecordCounts) -> Result<Self, LayoutError> {
        let layout = Layout::of_counts(&catalog_counts(counts))
            .map_err(|_| LayoutError::TooLarge)?
            .ok_or(LayoutError::Empty)?;
        Self::from_plan(counts, &layout)
    }

    pub(in crate::bitz) fn live_blocks(counts: &RecordCounts) -> Result<Vec<Block>, LayoutError> {
        let mut blocks = Vec::new();
        for (opcode, records) in present_classes(MOpcode::ALL, counts) {
            if opcode
                .class()
                .equations()
                .iter()
                .any(|equation| equation.products.len() != 1)
            {
                return Err(LayoutError::NotRankOne(opcode));
            }
            let capacity = records
                .checked_next_power_of_two()
                .ok_or(LayoutError::TooLarge)?;
            blocks.push(Block {
                kind: ClassKind::M(opcode),
                records,
                log_capacity: capacity.trailing_zeros() as usize,
                offset: 0,
            });
        }
        Ok(blocks)
    }

    /// The shared axis packs aligned live tiles before one zero tail.
    pub fn from_shared(
        counts: &RecordCounts,
        log_rows: u8,
        log_width: u8,
    ) -> Result<Self, LayoutError> {
        let end = counts.iter().try_fold(0u64, |sum, &count| {
            sum.checked_add(count).ok_or(LayoutError::TooLarge)
        })?;
        let log_slots = usize::from(log_rows);
        let log_width = usize::from(log_width);
        let log_bits = log_slots + log_width;
        if log_bits > MAX_LOG_BITS {
            return Err(LayoutError::TooLarge);
        }
        let blocks = Self::live_blocks(counts)?;
        let width = blocks
            .iter()
            .map(|block| block.kind.logical_bits())
            .max()
            .ok_or(LayoutError::Empty)?;
        if end.checked_next_power_of_two() != Some(1 << log_slots)
            || u64::from(width).checked_next_power_of_two() != Some(1 << log_width)
        {
            return Err(LayoutError::Uncovered);
        }
        let rows =
            TraceExponent::try_from(u64::from(log_rows)).map_err(|_| LayoutError::TooLarge)?;
        let tiles = Self::tiles(rows, counts)?;
        let mut capacities = [0; CatalogClass::COUNT];
        for (capacity, &count) in capacities.iter_mut().zip(counts) {
            *capacity = u32::try_from(count).map_err(|_| LayoutError::TooLarge)?;
        }
        let equation_slots = blocks
            .iter()
            .map(|block| block.kind.equations().len())
            .max()
            .ok_or(LayoutError::Empty)?;
        Ok(Self {
            classes: Vec::new(),
            rank_starts: Vec::new(),
            capacities,
            blocks,
            rectangles: Vec::new(),
            log_slots,
            log_bits,
            equation_slots,
            shared: Some(tiles),
        })
    }

    fn tiles(
        rows: TraceExponent,
        counts: &RecordCounts,
    ) -> Result<Vec<(usize, Block)>, LayoutError> {
        Ok(DyadicTile::rv64m(rows, counts)
            .ok_or(LayoutError::Uncovered)?
            .into_iter()
            .map(|tile| {
                (
                    tile.local_start as usize,
                    Block {
                        kind: ClassKind::M(tile.class_id),
                        records: 1 << tile.log_size,
                        log_capacity: tile.log_size as usize,
                        offset: tile.global_start,
                    },
                )
            })
            .collect())
    }

    /// Resolves a planner-selected P1 layout against the original record blocks.
    /// `counts` must be the opcode-ordered counts used to select `layout`.
    pub fn from_plan(counts: &RecordCounts, layout: &Layout) -> Result<Self, LayoutError> {
        Self::from_bigint_plan(counts, &BigintCounts::default(), layout)
    }

    /// Compact M records follow the catalogue order of `m_blocks`, independent
    /// of the placement of each class's rank spans.
    pub fn ordered_m_blocks(counts: &RecordCounts) -> Result<Vec<(MOpcode, u64)>, LayoutError> {
        Self::live_blocks(counts)?
            .into_iter()
            .map(|block| Ok((block.opcode().ok_or(LayoutError::Uncovered)?, block.records)))
            .collect()
    }

    /// Build from declared capacities, then bind live prefixes with `bind_bigint_counts`.
    pub fn from_bigint_plan(
        counts: &RecordCounts,
        bigint_counts: &BigintCounts,
        layout: &Layout,
    ) -> Result<Self, LayoutError> {
        let m = catalog_counts(counts);
        let classes = present_classes(CatalogClass::ALL, &m)
            .chain(present_classes(CatalogClass::BIGINT, bigint_counts));
        let entries = Layout::record_entries(classes).map_err(|_| LayoutError::TooLarge)?;
        let spans = SlotSpans::new(&entries);
        let log_slots = spans.log_slots().ok_or(LayoutError::Empty)? as usize;
        let log_bits = spans.log_bits().ok_or(LayoutError::Empty)? as usize;
        if log_bits > MAX_LOG_BITS {
            return Err(LayoutError::TooLarge);
        }
        let mut blocks = Vec::with_capacity(spans.slots().len());
        let mut equation_slots = 0;
        for span in spans.slots() {
            let kind = match span.class {
                RecordType::M(op) => ClassKind::M(op),
                RecordType::Bigint(f) => ClassKind::Bigint(
                    CatalogClass::bigint_arithmetic(usize::from(f.index()))
                        .ok_or(LayoutError::Uncovered)?,
                ),
                RecordType::CarrylessMultiply(_)
                | RecordType::GfMultiply(_)
                | RecordType::Keccak(_)
                | RecordType::StraddleLoad(_)
                | RecordType::StraddleStore(_) => return Err(LayoutError::Uncovered),
            };
            equation_slots = equation_slots.max(kind.equations().len());
            blocks.push(Block {
                kind,
                records: 1 << span.log_height(),
                log_capacity: span.log_height() as usize,
                offset: span.slot_base,
            });
        }
        let checked = Self::spans_for_layout(&entries, &spans, layout)?;
        let rectangles = Self::check_rectangles(&checked, layout, &blocks, log_bits)?;
        Ok(Self::packed(
            log_slots,
            log_bits,
            equation_slots,
            blocks,
            rectangles,
        ))
    }

    fn spans_for_layout<'a>(
        entries: &RecordEntries,
        default: &'a SlotSpans,
        layout: &Layout,
    ) -> Result<Cow<'a, SlotSpans>, LayoutError> {
        let mut whole_mask = 0u32;
        let mut split_mask = 0u32;
        for rectangle in &layout.rectangles {
            let ty = Layout::record_type(rectangle.class)
                .map_err(|_| LayoutError::Geometry(rectangle.class))?;
            if rectangle.class.descriptor().logical_bits.is_power_of_two() {
                continue;
            }
            let bit = 1u32 << ty.id();
            match rectangle.part {
                Part::Whole => whole_mask |= bit,
                Part::Bit(_) => split_mask |= bit,
            }
            if whole_mask & split_mask != 0 {
                return Err(LayoutError::Geometry(rectangle.class));
            }
        }
        if whole_mask == default.widen_mask() {
            return Ok(Cow::Borrowed(default));
        }
        let spans = SlotSpans::with_widen_mask(entries, whole_mask);
        if spans.log_bits() != default.log_bits() {
            let culprit = layout
                .rectangles
                .iter()
                .find(|r| {
                    matches!(r.part, Part::Whole)
                        && !r.class.descriptor().logical_bits.is_power_of_two()
                })
                .map_or(CatalogClass::Mul, |r| r.class);
            return Err(LayoutError::Geometry(culprit));
        }
        Ok(Cow::Owned(spans))
    }

    fn check_rectangles(
        spans: &SlotSpans,
        layout: &Layout,
        blocks: &[Block],
        log_bits: usize,
    ) -> Result<Vec<Rectangle>, LayoutError> {
        let mut rectangles = Vec::with_capacity(spans.pieces().len());
        for (piece, rectangle) in spans.pieces().iter().zip(&layout.rectangles) {
            let expected = PlanRectangle::from_piece(piece).map_err(|_| LayoutError::Uncovered)?;
            if rectangle.offset < expected.offset {
                return Err(LayoutError::Overlap);
            }
            if *rectangle != expected {
                return Err(LayoutError::Geometry(expected.class));
            }
            let block = blocks
                .binary_search_by_key(&piece.span.slot_base, |b| b.offset)
                .map_err(|_| LayoutError::Uncovered)?;
            rectangles.push(Rectangle {
                block,
                first_bit: piece.first_bit,
                log_width: piece.log_width() as usize,
                log_size: piece.area().ilog2() as usize,
                offset: piece.offset,
            });
        }
        if layout.rectangles.len() != spans.pieces().len() || usize::from(layout.log_N) != log_bits
        {
            return Err(LayoutError::Uncovered);
        }
        Ok(rectangles)
    }

    pub fn bind_bigint_counts(
        &mut self,
        counts: &RecordCounts,
        bigint: &BigintCounts,
    ) -> Result<(), LayoutError> {
        let mut live = catalog_counts(counts);
        live.get_mut(counts.len()..)
            .ok_or(LayoutError::Uncovered)?
            .copy_from_slice(bigint);
        for (&count, &capacity) in live.iter().zip(&self.capacities) {
            if capacity != 0 || count != 0 {
                check_capacity(
                    capacity,
                    u32::try_from(count).map_err(|_| LayoutError::TooLarge)?,
                )
                .map_err(|_| LayoutError::Uncovered)?;
            }
        }
        if let Some(tiles) = &mut self.shared {
            let rows = TraceExponent::try_from(self.log_slots as u64)
                .map_err(|_| LayoutError::TooLarge)?;
            *tiles = Self::tiles(rows, counts)?;
        }
        let records = |block: &Block| {
            block
                .kind
                .catalog()
                .and_then(|class| live.get(class as usize))
                .copied()
                .ok_or(LayoutError::Uncovered)
        };
        for block in &mut self.classes {
            block.records = records(block)?;
        }
        for (i, block) in self.blocks.iter_mut().enumerate() {
            let first = self.rank_starts.get(i).copied().map_or(0, u64::from);
            block.records = records(block)?
                .saturating_sub(first)
                .min(1 << block.log_capacity);
        }
        Ok(())
    }

    pub fn new_bigint(records: u64) -> Result<Self, LayoutError> {
        if records == 0 {
            return Err(LayoutError::Empty);
        }
        let logical = Layout::of_bigint(records).map_err(|_| LayoutError::TooLarge)?;
        let mut bigint = BigintCounts::default();
        let first = bigint.first_mut().ok_or(LayoutError::Empty)?;
        *first = records;
        Self::from_bigint_plan(&RecordCounts::default(), &bigint, &logical)
    }

    fn class_blocks(&self) -> &[Block] {
        if self.shared.is_some() {
            &self.blocks
        } else {
            &self.classes
        }
    }

    /// Present M blocks alongside their opcodes.
    pub fn m_blocks(&self) -> impl Iterator<Item = (MOpcode, &Block)> + '_ {
        self.class_blocks()
            .iter()
            .filter_map(|block| Some((block.opcode()?, block)))
    }

    /// Present bigint blocks alongside their arithmetic classes.
    pub fn bigint_blocks(&self) -> impl Iterator<Item = (&'static BigintClass, &Block)> + '_ {
        self.class_blocks()
            .iter()
            .filter_map(|block| Some((block.bigint()?, block)))
    }

    /// Live bigint records in catalogue order: the `bigint_counts` argument of
    /// [`Self::from_bigint_plan`].
    #[cfg(any(feature = "test-utils", not(target_os = "zkvm")))]
    pub(crate) fn bigint_counts(&self) -> Option<BigintCounts> {
        let mut counts = BigintCounts::default();
        for (class, block) in self.bigint_blocks() {
            *counts.get_mut(class.ordinal())? = block.records;
        }
        Some(counts)
    }

    pub fn bigint(&self) -> Option<(&'static BigintClass, &Block)> {
        self.bigint_blocks().next()
    }

    pub fn has_m_blocks(&self) -> bool {
        self.blocks.iter().any(|block| block.opcode().is_some())
    }

    pub fn is_bigint(&self) -> bool {
        self.blocks.iter().any(|block| block.kind.is_bigint())
    }

    /// The common logical row-width exponent of the shared layout.
    pub fn shared_width(&self) -> Option<usize> {
        self.shared
            .as_ref()
            .and(self.log_bits.checked_sub(self.log_slots))
    }

    /// Packed spans in slot order, or class domains for shared rows.
    pub fn blocks(&self) -> &[Block] {
        &self.blocks
    }

    /// Yields each aligned live tile in global order alongside its class-local start.
    pub fn shared_record_ranges(&self) -> impl Iterator<Item = (usize, Block)> + '_ {
        self.shared.iter().flatten().copied()
    }

    /// Per-class rectangles in placement order. Shared rows use their common stride.
    pub fn rectangles(&self) -> &[Rectangle] {
        &self.rectangles
    }

    /// `m`: the zerocheck's record variables.
    pub fn log_slots(&self) -> usize {
        self.log_slots
    }

    /// The zerocheck's round count, or no sumcheck for a scalar record identity.
    pub fn zerocheck_rounds(&self) -> Option<usize> {
        (self.log_slots != 0).then_some(self.log_slots)
    }

    /// `n`: the bit query's variables.
    pub fn log_bits(&self) -> usize {
        self.log_bits
    }

    /// `E`: the most equations any present class has. Slot 0 is every
    /// class's main row; slots `1..E` are guard rows, zero where a class has
    /// fewer.
    pub fn equation_slots(&self) -> usize {
        self.equation_slots
    }

    /// The soundness loss of the joint `tau || eta` draw (P4's first site): `m + 1` with guard
    /// rows, `m` without.
    pub fn outer_draw_loss(&self) -> usize {
        FqSites::new(
            self.log_slots as u8,
            self.log_bits as u8,
            self.equation_slots > 1,
        )
        .joint as usize
    }
}

pub(in crate::bitz) fn columns_for_width(bits: u32, part: Part) -> Option<(u32, usize)> {
    match part {
        Part::Whole => Some((
            0,
            bits.checked_next_power_of_two()?.trailing_zeros() as usize,
        )),
        Part::Bit(j) => {
            let j = u32::from(j);
            if bits.checked_shr(j)? & 1 == 0 {
                return None;
            }
            let higher = bits.checked_shr(j + 1).unwrap_or(0);
            Some((higher.checked_shl(j + 1).unwrap_or(0), j as usize))
        }
    }
}

#[cfg(test)]
#[expect(
    clippy::unwrap_used,
    clippy::indexing_slicing,
    reason = "test fixtures and assertions fail by panicking"
)]
#[path = "layout_tests.rs"]
pub(crate) mod tests;
