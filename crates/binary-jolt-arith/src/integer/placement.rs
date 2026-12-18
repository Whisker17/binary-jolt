//! Original-root coordinates for the unified RV64M records.
//!
//! Every live M record has one shared rank in `[0, L)`: each class's live ranks
//! split into aligned power-of-two tiles (`DyadicTiledTable`). The joint
//! family selector places the advice segments and the packed pointer's span
//! segments after any non-M segments.

use super::{AdviceLayout, MOpcode, UpperCells};
use crate::family::capacity::{check_capacity, piece_exponents, ranges, CapacityError};
use crate::family::dyadic_tiles::{DyadicTile, DyadicTiledTable};
use crate::family::pointer::packed::{RecordRects, RecordSpan};
use crate::family::pointer::{Pointer, PointerError};
use crate::family::segments::{Placement, Rect, SegmentError};
pub use crate::family::unified_layout::Segment as PrefixSegment;
pub use crate::family::unified_layout::{indicator_blocks, prefix_segments, PrefixEntry};
use crate::family::unified_layout::{Families, SelectError, UnifiedPlan};
use crate::{Layout, LayoutError, TraceExponent, LOG_T_MAX};
use std::ops::Range;
use thiserror::Error;

#[derive(Clone, Debug, PartialEq, Eq, Error)]
pub enum PlacementError {
    #[error("integer placement needs log T in 1..={LOG_T_MAX}, got {0}")]
    Trace(u32),
    #[error("trace exponent {log_t} exceeds {LOG_T_MAX}")]
    TraceExponentTooLarge { log_t: u32 },
    #[error("integer class counts exceed the trace capacity")]
    Counts,
    #[error(transparent)]
    Layout(#[from] LayoutError),
    #[error(transparent)]
    Pointer(#[from] PointerError),
    #[error(transparent)]
    Segment(#[from] SegmentError),
    #[error("integer rectangle allocation is incomplete")]
    Rectangles,
    #[error("no unified record placement fits the committed row limit")]
    NoFit,
}

impl From<SelectError> for PlacementError {
    fn from(error: SelectError) -> Self {
        match error {
            SelectError::Trace(error) => Self::Pointer(error),
            SelectError::Layout(error) => Self::Layout(error),
            SelectError::RecordExponent => Self::Counts,
            SelectError::NoFit => Self::NoFit,
        }
    }
}

/// A dyadic block relative to the start of a record's column region.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ColumnShape {
    first: u32,
    log_width: u32,
}

impl ColumnShape {
    pub fn first(self) -> u32 {
        self.first
    }

    pub fn width(self) -> u32 {
        1 << self.log_width
    }

    /// Subdivide an advice block for source reads of at most one word.
    pub(super) fn word_chunks(self) -> impl Iterator<Item = Self> {
        let log_width = self.log_width.min(u64::BITS.ilog2());
        (0..self.width())
            .step_by(1 << log_width)
            .map(move |offset| Self {
                first: self.first + offset,
                log_width,
            })
    }
}

pub(super) fn dyadic_columns(bits: u32) -> impl Iterator<Item = ColumnShape> {
    ranges(u64::from(bits)).map(|(first, log_width)| ColumnShape {
        first: first as u32,
        log_width,
    })
}

/// Physical storage depends only on the capacities in MOpcode::ALL order.
/// Counts, shared tiles and upper indices describe the current binding.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RecordPlacement {
    log_t: u32,
    capacities: [u64; MOpcode::ALL.len()],
    counts: [u64; MOpcode::ALL.len()],
    pointer: Option<Pointer>,
    tiles: DyadicTiledTable<MOpcode>,
    advice: Option<AdviceLayout>,
    geometry: Placement,
}

/// Precomputed rectangles and packing choices for a bounded record population.
pub struct RecordPlacementImage<'a> {
    pub log_committed_sheets: usize,
    pub rects: &'a [Rect],
    pub pointer_chunks: Option<u32>,
    pub in_word: bool,
    pub padded: bool,
}

impl RecordPlacement {
    fn tile(
        log_t: u32,
        counts: &[u64; MOpcode::ALL.len()],
    ) -> Result<(TraceExponent, DyadicTiledTable<MOpcode>), PlacementError> {
        let trace = TraceExponent::try_from(u64::from(log_t))
            .map_err(|_| PlacementError::TraceExponentTooLarge { log_t })?;
        if log_t == 0 {
            return Err(PlacementError::Trace(log_t));
        }
        let tiles = DyadicTiledTable::rv64m(trace, counts).map_err(|_| PlacementError::Counts)?;
        Ok((trace, tiles))
    }

    /// Places the prefix alone, or selects the pointer and native widths with the M segments.
    /// A packed advice word needs one row of aligned columns. When the selected
    /// placement narrows it, the wide records keep a separate upper segment
    /// instead, unless that needs more committed sheets. Selection splits the
    /// reserved ranks into exact spans; padding them to one span replaces the split
    /// when it needs no more committed sheets, mixed native/packed words or
    /// narrowed words, since every span multiplies the certificate's rectangle reads.
    fn place(
        base: &Layout,
        log_t: u32,
        counts: &[u64; MOpcode::ALL.len()],
        prefix: &[PrefixEntry],
        select: fn(&Layout, TraceExponent, Families) -> Result<UnifiedPlan, SelectError>,
    ) -> Result<(Layout, Self), PlacementError> {
        let (trace, tiles) = Self::tile(log_t, counts)?;
        let Some(mut advice) = AdviceLayout::new(counts, true) else {
            let ram: Vec<_> = base.ram_ra().iter().map(|chunk| chunk.bits()).collect();
            let exponents: Vec<_> = (prefix_segments(prefix, &ram)
                .ok_or(PlacementError::Rectangles)?)
            .iter()
            .map(|segment| segment.exponent)
            .collect();
            let geometry = Placement::new(base, log_t as usize, &exponents)?;
            return Ok((
                base.clone(),
                Self {
                    log_t,
                    capacities: *counts,
                    counts: *counts,
                    pointer: None,
                    tiles,
                    advice: None,
                    geometry,
                },
            ));
        };
        let plan = |advice: &AdviceLayout| advice.families(prefix, |f| select(base, trace, f));
        let mut selected = plan(&advice)?;
        if selected.misaligned {
            if let Some(split) = AdviceLayout::new(counts, false) {
                let fallback = plan(&split)?;
                if fallback.placement.committed_sheets() <= selected.placement.committed_sheets() {
                    (advice, selected) = (split, fallback);
                }
            }
        }
        if !advice.ranks().is_power_of_two() {
            let padded = advice.clone().padded();
            if let Some(plan) = padded.families(prefix, |f| selected.replace(trace, f)) {
                (advice, selected) = (padded, plan);
            }
        }
        advice.bind_live_tiles(tiles.tiles());
        let Some(&Some(chunks)) = selected.pointer_chunks.last() else {
            return Err(PlacementError::Rectangles);
        };
        let pointer = Pointer::balanced(log_t, u32::from(chunks))?;
        Ok((
            selected.layout,
            Self {
                log_t,
                capacities: *counts,
                counts: *counts,
                pointer: Some(pointer),
                tiles,
                advice: Some(advice),
                geometry: selected.placement,
            },
        ))
    }

    /// Materializes an M-free image's trusted rectangles. Live records are
    /// admitted from the original native layout by [`Self::with_native_layout`].
    pub fn from_admitted_rects(
        log_t: u32,
        counts: &[u64; MOpcode::ALL.len()],
        prefix: &[u32],
        log_committed_sheets: usize,
        rects: &[Rect],
    ) -> Result<Self, PlacementError> {
        let (_, tiles) = Self::tile(log_t, counts)?;
        if tiles.active_log_capacity().is_some()
            || prefix.len() != rects.len()
            || rects.iter().zip(prefix).any(|(rect, &exponent)| {
                rect.log_columns.checked_add(rect.log_rows) != Some(exponent)
            })
        {
            return Err(PlacementError::Rectangles);
        }
        let geometry = Placement::from_admitted_rects(log_t as usize, log_committed_sheets, rects)?;
        if !Rect::valid_set(rects, geometry.log_rows()) {
            return Err(PlacementError::Rectangles);
        }
        Ok(Self {
            log_t,
            capacities: *counts,
            counts: *counts,
            pointer: None,
            tiles,
            advice: None,
            geometry,
        })
    }

    /// Uses the trusted image's packing and binds the bounded class populations.
    pub fn from_image(
        log_t: u32,
        capacities: &[u64; MOpcode::ALL.len()],
        image: &RecordPlacementImage<'_>,
    ) -> Result<Self, PlacementError> {
        let (_, tiles) = Self::tile(log_t, capacities)?;
        let advice = AdviceLayout::new(capacities, image.in_word).map(|mut layout| {
            layout.bind_live_tiles(tiles.tiles());
            if image.padded {
                layout.padded()
            } else {
                layout
            }
        });
        let pointer = image
            .pointer_chunks
            .map(|n| Pointer::balanced(log_t, n))
            .transpose()?;
        if advice.is_some() != pointer.is_some()
            || image.in_word
                && advice.as_ref().and_then(AdviceLayout::upper_cells) != Some(UpperCells::InWord)
        {
            return Err(PlacementError::Rectangles);
        }
        let geometry = Placement::from_admitted_rects(
            log_t as usize,
            image.log_committed_sheets,
            image.rects,
        )?;
        if !Rect::valid_set(image.rects, geometry.log_rows()) {
            return Err(PlacementError::Rectangles);
        }
        let placement = Self {
            log_t,
            capacities: *capacities,
            counts: *capacities,
            pointer,
            tiles,
            advice,
            geometry,
        };
        if let (Some(pointer), Some(advice)) = (placement.pointer(), placement.advice()) {
            let (words, digits) = placement.m_rects().ok_or(PlacementError::Rectangles)?;
            let exponent = |rect: &Rect| rect.log_columns + rect.log_rows;
            let packed = piece_exponents(pointer.committed_bits() as u64, advice.ranks());
            if !words
                .iter()
                .map(exponent)
                .eq(advice.segments().map(|s| s.exponent))
                || !digits.iter().map(exponent).eq(packed)
            {
                return Err(PlacementError::Rectangles);
            }
        }
        Ok(placement)
    }

    /// `prefix` lists the non-M segments in their existing order.
    /// The returned geometry keeps `layout`'s native widths.
    pub fn new(
        layout: &Layout,
        log_t: u32,
        counts: &[u64; MOpcode::ALL.len()],
        prefix: &[PrefixSegment],
    ) -> Result<Self, PlacementError> {
        let prefix: Vec<_> = prefix.iter().copied().map(PrefixEntry::Segment).collect();
        Self::place(layout, log_t, counts, &prefix, UnifiedPlan::on_layout).map(|(_, p)| p)
    }

    /// Selects native widths and the pointer jointly with the M and non-M rectangles
    /// (`UnifiedPlan::select_with`). With no live M records, preserves the supplied
    /// native layout and places the prefix alone.
    pub fn with_native_layout(
        base: &Layout,
        log_t: u32,
        counts: &[u64; MOpcode::ALL.len()],
        prefix: &[PrefixSegment],
    ) -> Result<(Layout, Self), PlacementError> {
        let prefix: Vec<_> = prefix.iter().copied().map(PrefixEntry::Segment).collect();
        Self::with_native_entries(base, log_t, counts, &prefix)
    }

    /// [`Self::with_native_layout`] with RAM base blocks in the prefix, each
    /// sized by the selected layout's RAM widths; [`prefix_segments`] on the
    /// returned layout gives the prefix's placed segments.
    pub fn with_native_entries(
        base: &Layout,
        log_t: u32,
        counts: &[u64; MOpcode::ALL.len()],
        prefix: &[PrefixEntry],
    ) -> Result<(Layout, Self), PlacementError> {
        Self::place(base, log_t, counts, prefix, UnifiedPlan::select_with)
    }

    pub fn log_t(&self) -> u32 {
        self.log_t
    }
    pub fn counts(&self) -> &[u64; MOpcode::ALL.len()] {
        &self.counts
    }
    pub fn capacities(&self) -> &[u64; MOpcode::ALL.len()] {
        &self.capacities
    }

    /// Keeps the admitted cells and binds the exact rank tiles within them.
    pub fn with_live_counts(
        mut self,
        counts: &[u64; MOpcode::ALL.len()],
    ) -> Result<Self, PlacementError> {
        let mut narrow = [0; MOpcode::ALL.len()];
        for ((slot, &count), &capacity) in narrow.iter_mut().zip(counts).zip(&self.capacities) {
            if count == 0 && capacity == 0 {
                continue;
            }
            *slot = u32::try_from(count).map_err(|_| PlacementError::Counts)?;
            check_capacity(capacity as u32, *slot).map_err(|_| PlacementError::Counts)?;
        }
        if counts == &self.counts {
            return Ok(self);
        }
        self.tiles.rebind(&narrow);
        if let Some(advice) = &mut self.advice {
            advice.bind_live_tiles(self.tiles.tiles());
        }
        self.counts = *counts;
        Ok(self)
    }
    /// Physical size R, including allocated padding but excluding virtual ranks.
    pub fn ranks(&self) -> u64 {
        self.advice.as_ref().map_or(0, AdviceLayout::ranks)
    }

    pub fn padding(&self) -> Range<u64> {
        self.live()..self.ranks()
    }

    pub fn virtual_suffix(&self) -> Range<u64> {
        self.ranks()..self.log_records().map_or(0, |log| 1 << log)
    }

    /// The packed record pointer, present exactly when M has reserved ranks.
    pub fn pointer(&self) -> Option<&Pointer> {
        self.pointer.as_ref()
    }
    /// The unified record exponent of the admitted advice and pointer ranks.
    pub fn log_records(&self) -> Option<u32> {
        self.advice
            .as_ref()
            .and_then(|advice| advice.ranks().checked_next_power_of_two().map(u64::ilog2))
    }
    pub fn live(&self) -> u64 {
        self.tiles.live()
    }

    pub fn geometry(&self) -> &Placement {
        &self.geometry
    }

    /// Every class's live ranks as aligned tiles of `[0, L)`, in size then opcode order.
    pub fn tiles(&self) -> &[DyadicTile<MOpcode>] {
        self.tiles.tiles()
    }

    pub fn tiles_for(&self, op: MOpcode) -> impl Iterator<Item = &DyadicTile<MOpcode>> + Clone {
        self.tiles.tiles_for(op)
    }

    pub fn window(
        &self,
        op: MOpcode,
        start: u64,
        log_size: u32,
    ) -> Result<impl Iterator<Item = DyadicTile<MOpcode>> + '_, CapacityError> {
        self.tiles.window(op, start, log_size)
    }

    /// The cells of each record's advice, absent without reserved ranks.
    pub fn advice(&self) -> Option<&AdviceLayout> {
        self.advice.as_ref()
    }

    /// The shared advice and packed pointer rectangles on the ranks with
    /// cells, absent without reserved ranks.
    pub fn record_rects(&self) -> Option<(RecordRects, RecordRects)> {
        let (advice, pointer) = self.m_rects()?;
        Some((
            self.advice.as_ref()?.shared_rects(advice).ok()?,
            self.pointer
                .as_ref()?
                .pointer_rects(pointer, self.advice.as_ref()?.ranks())
                .ok()?,
        ))
    }

    /// Separate upper storage in compact upper rank order.
    pub fn upper_rects(&self) -> Option<RecordRects> {
        let (advice, _) = self.m_rects()?;
        self.advice.as_ref()?.upper_rects(advice)
    }

    /// Physical word span and span-local rank of a live wide record.
    /// InWord uses the shared span and interleaved cells. Segment uses
    /// the compact slot relative to its own upper span.
    pub fn upper_span(&self, record: u64) -> Option<(RecordSpan, u64)> {
        let layout = self.advice()?;
        let rank = layout.upper_rank(record)?;
        let (words, _) = self.m_rects()?;
        let span = match layout.upper_cells()? {
            UpperCells::InWord => {
                RecordSpan::word(words, layout.ranks(), layout.word_log_stride(), rank)?
            }
            UpperCells::Segment => RecordSpan::word(
                words.get(layout.ranks().count_ones() as usize..)?,
                layout.upper_ranks(),
                layout.upper_log_stride()?,
                rank,
            )?,
        };
        Some((span, rank - span.first))
    }

    /// Committed cell of bit `bit` within the upper half, if this record has one.
    pub fn upper_cell(&self, record: u64, bit: u32) -> Option<(usize, u64)> {
        let layout = self.advice()?;
        let (span, local) = self.upper_span(record)?;
        if bit >= 1 << layout.upper_log_stride()? {
            return None;
        }
        let column = match layout.upper_cells()? {
            UpperCells::Segment => bit,
            UpperCells::InWord => layout.word_cell((1 << layout.shared_log_stride()) + bit),
        };
        Some(
            span.rect
                .cell((local << span.log_width) + u64::from(column)),
        )
    }

    /// For callers that require a single separate upper rectangle.
    pub fn upper_rect(&self) -> Option<Rect> {
        let (rects, _) = self.m_rects()?;
        let advice = self.advice()?;
        advice
            .upper_ranks()
            .is_power_of_two()
            .then(|| rects.last().copied())
            .flatten()
    }

    /// The advice rectangles, then the pointer's span rectangles.
    fn m_rects(&self) -> Option<(&[Rect], &[Rect])> {
        let advice = self.advice.as_ref()?;
        let ranks = advice.ranks().count_ones() as usize;
        let advice = ranks + advice.upper_ranks().count_ones() as usize;
        let cells = self.pointer.as_ref()?.committed_bits();
        let spans = cells.count_ones() as usize * ranks;
        let rects = self.geometry.rects();
        rects
            .get(rects.len().checked_sub(advice + spans)?..)
            .map(|m| m.split_at(advice))
    }

    /// Live logical bits: each live record's advice width plus its committed indicators.
    pub fn committed_bits(&self) -> u128 {
        let indicators = self.pointer.as_ref().map_or(0, Pointer::committed_bits) as u128;
        MOpcode::ALL
            .iter()
            .zip(self.counts)
            .map(|(op, live)| u128::from(live) * (u128::from(op.class().hint_bits()) + indicators))
            .sum()
    }

    /// Reserved M cells, including dead slots and stride padding.
    pub fn allocated_bits(&self) -> u128 {
        let cells = |r: Rect| 1u128 << (r.log_columns + r.log_rows);
        self.m_rects().map_or(0, |(advice, spans)| {
            advice.iter().chain(spans).map(|&r| cells(r)).sum()
        })
    }
}

#[cfg(test)]
#[expect(clippy::unwrap_used, reason = "tests use admitted public layouts")]
mod tests {
    use super::*;
    use crate::{
        balanced_widths, width_columns, Addon, Configuration, FIXED_COLUMNS, SHEET_COLUMNS,
    };
    use std::collections::HashSet;

    fn m_layout(log_bytecode: usize, log_ram: usize) -> Layout {
        let configuration = Configuration::RV64I.with(Addon::M);
        Layout::new_with_configuration(log_bytecode, log_ram, 0, configuration).unwrap()
    }

    fn log_area(rect: &Rect) -> u32 {
        rect.log_columns + rect.log_rows
    }

    fn packed(exponent: u32) -> PrefixSegment {
        PrefixSegment {
            exponent,
            packed_read: true,
        }
    }

    // keep: (e) padding through R has committed indicators even above the declared sum
    #[test]
    fn padded_pointer_covers_the_entire_physical_tail() {
        let layout = m_layout(4, 5);
        let counts = |mul| {
            MOpcode::ALL
                .map(|op| u64::from(op == MOpcode::MUL) * mul + u64::from(op == MOpcode::MULH))
        };
        let placement = RecordPlacement::new(&layout, 12, &counts(4), &[])
            .unwrap()
            .with_live_counts(&counts(3))
            .unwrap();
        assert_eq!(placement.log_records(), Some(3));
        assert_eq!(placement.padding(), 4..8);
        assert_eq!(placement.virtual_suffix(), 8..8);
        let (words, digits) = placement.record_rects().unwrap();
        let pointer = placement.pointer().unwrap();
        let mut set = HashSet::new();
        for (chunk, digit) in pointer.digit_iter(5).unwrap().enumerate() {
            if let Some(cell) = pointer.packed_cell(&digits, 3, chunk, digit).unwrap() {
                assert!(set.insert(cell));
            }
        }
        let padding_is_zero = |set: &HashSet<_>| {
            placement.padding().all(|rank| {
                (0..pointer.committed_bits() as u64)
                    .all(|bit| !set.contains(&digits.cell(rank, bit).unwrap()))
            })
        };
        assert!(!set.is_empty() && padding_is_zero(&set));
        assert!(!set.contains(&words.cell(4, 0).unwrap()));
        assert!(set.insert(digits.cell(7, 0).unwrap()));
        assert!(!padding_is_zero(&set));
        assert!(digits.cell(8, 0).is_err());
        let rect = words.spans().first().unwrap().rect;
        let sizes = [log_area(&rect); 2];
        assert_eq!(
            RecordPlacement::from_admitted_rects(12, &[0; 13], &sizes, 0, &[rect; 2]),
            Err(PlacementError::Rectangles)
        );
    }

    // keep: (b) compact upper reads change spans at slot 16 and interleaved reads skip narrow words
    #[test]
    fn upper_cells_round_trip_across_image_rebinds() {
        let layout = m_layout(4, 5);
        let counts = |mul, mulw| {
            MOpcode::ALL.map(|op| {
                u64::from(op == MOpcode::MUL) * mul + u64::from(op == MOpcode::MULW) * mulw
            })
        };
        for in_word in [false, true] {
            let mut sizes = if in_word {
                vec![10, 8, 7]
            } else {
                vec![9, 7, 6, 9, 6]
            };
            sizes.extend([8, 6, 5, 7, 5, 4, 6, 4, 3, 5, 3, 2]);
            let geometry = Placement::new(&layout, 8, &sizes).unwrap();
            let image = RecordPlacementImage {
                log_committed_sheets: geometry.log_committed_sheets(),
                rects: geometry.rects(),
                pointer_chunks: Some(2),
                in_word,
                padded: false,
            };
            let mut placed = RecordPlacement::from_image(8, &counts(18, 4), &image).unwrap();
            placed = placed.with_live_counts(&counts(0, 0)).unwrap();
            assert_eq!(placed.padding(), 0..22);
            assert_eq!(placed.log_records(), Some(5));
            for mul in [17, 18, 0, 17] {
                placed = placed.with_live_counts(&counts(mul, 4)).unwrap();
                assert_eq!(placed.geometry(), &geometry);
                let advice_bits = if in_word { 22 * 64 } else { (22 + 18) * 32 };
                assert_eq!(placed.allocated_bits(), advice_bits + 22 * 30);
                assert_eq!(placed.virtual_suffix(), 22..32);
                let advice = placed.advice().unwrap();
                let (words, _) = placed.record_rects().unwrap();
                let upper = placed.upper_rects();
                let mut written = HashSet::new();
                for local in 0..mul {
                    let rank = if local < 16 { local } else { local + 4 };
                    let bit = local as u32;
                    let cell = if in_word {
                        words
                            .cell(
                                rank,
                                u64::from(advice.shared_word(1 << (32 + bit)).trailing_zeros()),
                            )
                            .unwrap()
                    } else {
                        upper.as_ref().unwrap().cell(local, u64::from(bit)).unwrap()
                    };
                    assert!(written.insert(cell));
                }
                for tile in placed.window(MOpcode::MUL, 0, 5).unwrap() {
                    for j in 0..1 << tile.log_size {
                        let cell = placed
                            .upper_cell(tile.global_start + j, (tile.local_start + j) as u32)
                            .unwrap();
                        assert!(written.remove(&cell));
                    }
                }
                assert!(written.is_empty());
                assert_eq!(placed.upper_cell(16, 0), None);
            }
            assert_eq!(
                placed.with_live_counts(&counts(19, 0)),
                Err(PlacementError::Counts)
            );
        }
    }

    // keep: (c) arbitrary prefix entries place or return a typed error, never panic
    #[test]
    fn arbitrary_prefix_entries_place_or_reject_without_panic() {
        use rand::{Rng, SeedableRng};
        use rand_chacha::ChaCha8Rng;
        let mut rng = ChaCha8Rng::seed_from_u64(0x7e57_ba5e);
        let configuration = Configuration::RV64I.with(Addon::M);
        for _ in 0..200 {
            let (bytecode, ram) = (rng.gen_range(1..=24), rng.gen_range(1..=32));
            let Ok(base) = Layout::new_with_configuration(bytecode, ram, 0, configuration) else {
                continue;
            };
            let log_t = rng.gen_range(0..=33);
            let counts = MOpcode::ALL.map(|_| rng.gen_range(0..=3u64) << rng.gen_range(0..=12));
            let prefix: Vec<_> = (0..rng.gen_range(0..=12))
                .map(|_| match rng.gen_range(0..3) {
                    0 => PrefixEntry::Segment(PrefixSegment {
                        exponent: rng.gen_range(0..=40),
                        packed_read: rng.gen(),
                    }),
                    1 => PrefixEntry::RamBlock {
                        capacity_log: rng.gen_range(0..=12),
                        block: rng.gen_range(0..=34),
                    },
                    _ => PrefixEntry::RamBlock {
                        capacity_log: rng.gen(),
                        block: rng.gen(),
                    },
                })
                .collect();
            let widths: Vec<u8> = (0..rng.gen_range(0..=12)).map(|_| rng.gen()).collect();
            if let Some(segments) = prefix_segments(&prefix, &widths) {
                assert_eq!(segments.len(), prefix.len());
            }
            let _ = indicator_blocks(widths.iter().map(|&w| u32::from(w))).count();
            if let Ok((layout, _)) =
                RecordPlacement::with_native_entries(&base, log_t, &counts, &prefix)
            {
                assert_eq!(layout.log_K_ram(), base.log_K_ram());
            }
        }
    }

    // keep: (a) placement prioritizes native word separation
    #[test]
    fn native_word_separation_precedes_one_fewer_address_chunk() {
        let base = m_layout(9, 14);
        for log_t in [22, 24] {
            let counts = MOpcode::ALL.map(|op| {
                if matches!(op, MOpcode::MUL | MOpcode::MULHU) {
                    1u64 << (log_t - 4)
                } else {
                    0
                }
            });
            let (layout, records) =
                RecordPlacement::with_native_layout(&base, log_t, &counts, &[]).unwrap();
            let native_end = layout.used_columns().next_multiple_of(64);
            assert!(layout.chunks().count() > 6);
            assert_eq!(records.geometry().committed_sheets(), 1);
            assert!(records
                .geometry()
                .rects()
                .iter()
                .all(|r| r.column >= native_end || r.row >= 1u64 << log_t));
        }
    }

    // keep: (c) chunk selection respects sheet capacity and minimality
    #[test]
    fn native_chunk_selection_fits_m_and_prefix_without_an_extra_sheet() {
        let base = m_layout(20, 20);
        for (log_t, expected_chunks) in [(8, 13), (31, 14)] {
            let counts = std::array::from_fn(|i| if i == 0 { 1u64 << (log_t - 1) } else { 0 });
            let prefix = [packed(log_t + 4)];
            let (layout, records) =
                RecordPlacement::with_native_layout(&base, log_t, &counts, &prefix).unwrap();
            let prefix_bits = 1u128 << prefix[0].exponent;
            let rows = 1u128 << log_t;
            let sheet_bits = SHEET_COLUMNS as u128 * rows;
            assert!(
                base.used_columns() as u128 * rows + records.allocated_bits() + prefix_bits
                    > sheet_bits
            );
            assert_eq!(layout.log_sheets(), 0);
            assert_eq!(records.geometry().committed_sheets(), 1);
            assert_eq!(
                layout.bytecode_ra().len() + layout.ram_ra().len(),
                expected_chunks
            );
            // Balancing all address bits bounds storage below, even before
            // respecting the two separate address domains.
            let fewer_columns = FIXED_COLUMNS
                + width_columns(
                    &balanced_widths(
                        base.log_K_bytecode() + base.log_K_ram(),
                        expected_chunks - 1,
                    )
                    .unwrap(),
                );
            assert!(
                fewer_columns as u128 * rows + records.allocated_bits() + prefix_bits > sheet_bits
            );
            assert!(
                layout.used_columns() as u128 * rows + records.allocated_bits() + prefix_bits
                    <= sheet_bits
            );
            assert!(layout.chunks().all(|chunk| chunk.bits() <= 5));
            assert_eq!(
                log_area(records.geometry().rects().first().unwrap()),
                prefix[0].exponent
            );
        }
    }

    // keep: (c) placement grows when the payload exceeds one sheet
    #[test]
    fn m_payload_that_exceeds_one_sheet_keeps_the_required_second_sheet() {
        let log_t = 24;
        let base = m_layout(1, 5);
        let quarter = 1u64 << (log_t - 2);
        let counts = std::array::from_fn(|i| match i {
            0 | 1 => quarter + 1,
            2 => 2 * quarter - 2,
            _ => 0,
        });
        let prefix = [packed(log_t + 7)];
        let (layout, records) =
            RecordPlacement::with_native_layout(&base, log_t, &counts, &prefix).unwrap();
        let rows = 1u128 << log_t;
        let sheet_bits = SHEET_COLUMNS as u128 * rows;
        let minimum_native_bits =
            (FIXED_COLUMNS + base.log_K_bytecode() + base.log_K_ram()) as u128 * rows;
        let advice_bits = rows << 6;
        assert!(minimum_native_bits + advice_bits + (1u128 << prefix[0].exponent) > sheet_bits);
        assert_eq!(records.geometry().committed_sheets(), 2);
        assert!(
            layout.used_columns() as u128 * rows
                + records.allocated_bits()
                + (1 << prefix[0].exponent)
                <= 2 * sheet_bits
        );
    }

    // keep: (c) the M adapter ranks mixed words by each prefix segment's read classification
    #[test]
    fn prefix_read_classification_reaches_the_d24_ranking() {
        let place = |(bytecode, ram), log_t, mul, prefix: &[PrefixSegment]| {
            let base = m_layout(bytecode, ram);
            let counts = MOpcode::ALL.map(|op| if op == MOpcode::MUL { mul } else { 0 });
            let (layout, records) =
                RecordPlacement::with_native_layout(&base, log_t, &counts, prefix).unwrap();
            let rects = records.geometry().rects().to_vec();
            ((layout.bytecode_ra().len(), layout.ram_ra().len()), rects)
        };
        let (chunks, rects) = place((1, 10), 8, 64, &[packed(12)]);
        assert_eq!(chunks, (1, 2));
        assert!(rects.iter().all(|r| r.column == 192));
        for (packed_read, expected) in [(true, (2, 3)), (false, (1, 3))] {
            let aux = PrefixSegment {
                exponent: 5,
                packed_read,
            };
            assert_eq!(
                place((5, 15), 6, 64, &[packed(13), aux, aux, aux]).0,
                expected
            );
        }
    }

    // keep: (a) absent integer records preserve the caller's layout
    #[test]
    fn absent_m_records_preserve_the_supplied_native_layout() {
        let base = m_layout(20, 20).with_read_address_counts(4, 4).unwrap();
        assert_eq!(base.log_sheets(), 1);
        let prefix = [packed(12), packed(10)];
        let (layout, records) =
            RecordPlacement::with_native_layout(&base, 16, &[0; 13], &prefix).unwrap();
        assert_eq!(layout, base);
        assert_eq!(records.allocated_bits(), 0);
        assert_eq!(records.geometry().rects().len(), prefix.len());
        for (rect, segment) in records.geometry().rects().iter().zip(prefix) {
            assert_eq!(log_area(rect), segment.exponent);
        }
    }

    // keep: (c) every rank's advice and indicator cells are distinct cells of the M rectangles
    #[test]
    fn unified_coordinates_cover_every_live_rank_and_absence() {
        let layout = m_layout(4, 5);
        for log_t in [4, 12, 24, 31] {
            for counts in std::iter::once([0; 13])
                .chain((0..13).map(|i| std::array::from_fn(|j| u64::from(i == j))))
                .chain(std::iter::once([1; 13]))
            {
                let placement = RecordPlacement::new(&layout, log_t, &counts, &[]).unwrap();
                let live: u64 = counts.iter().sum();
                let covered: u64 = placement.tiles().iter().map(|t| 1u64 << t.log_size).sum();
                assert_eq!(covered, live);
                let Some((advice, packed)) = placement.record_rects() else {
                    assert_eq!(live, 0);
                    continue;
                };
                let pointer = placement.pointer().unwrap();
                let stride = placement.advice().unwrap().word_log_stride();
                let ranks = placement.advice().unwrap().ranks();
                assert!(ranks == live || ranks == live.next_power_of_two());
                let mut cells = HashSet::new();
                for record in 0..ranks {
                    for bit in 0..1 << stride {
                        assert!(cells.insert(advice.cell(record, bit).unwrap()));
                    }
                    for (chunk, (_, width)) in pointer.packed_chunks().enumerate() {
                        assert_eq!(pointer.packed_cell(&packed, record, chunk, 0), Ok(None));
                        for digit in 1..1 << width {
                            let cell = pointer.packed_cell(&packed, record, chunk, digit);
                            assert!(cells.insert(cell.unwrap().unwrap()));
                        }
                    }
                }
                let reserved: u64 = (advice.spans().iter().chain(packed.spans()))
                    .map(|span| 1 << (log_area(&span.rect)))
                    .sum();
                assert_eq!(cells.len() as u64, reserved);
                assert!(advice.cell(ranks, 0).is_err());
            }
        }
    }

    // keep: (e) integer placement rejects an oversized trace even without live records
    #[test]
    fn integer_placement_rejects_trace_exponent_32() {
        let layout = m_layout(4, 5);
        let counts = [0; MOpcode::ALL.len()];
        let error = PlacementError::TraceExponentTooLarge { log_t: 32 };
        assert_eq!(
            RecordPlacement::new(&layout, 32, &counts, &[]),
            Err(error.clone())
        );
        assert_eq!(
            RecordPlacement::with_native_layout(&layout, 32, &counts, &[]),
            Err(error)
        );
    }

    // keep: (b) one MULHU beside 2^24 MULs takes its own small spans instead of doubling the committed rows
    #[test]
    fn a_singleton_record_keeps_one_committed_sheet() {
        let configuration = Configuration::RV64I
            .with(Addon::M)
            .with(Addon::Zicclsm)
            .with(Addon::Xkeccak);
        let base = Layout::new_with_configuration(20, 26, 0, configuration).unwrap();
        let counts = MOpcode::ALL
            .map(|op| u64::from(op == MOpcode::MUL) << 24 | u64::from(op == MOpcode::MULHU));
        let (layout, placement) =
            RecordPlacement::with_native_layout(&base, 25, &counts, &[]).unwrap();
        let (advice, pointer) = placement.record_rects().unwrap();
        let cells: u64 = advice
            .spans()
            .iter()
            .chain(pointer.spans())
            .map(|span| 1 << (log_area(&span.rect)))
            .sum();
        // 64 advice and 64 pointer cells per live rank: 185 + 64 columns fit one sheet.
        assert_eq!(cells, ((1 << 24) + 1) * 128);
        assert_eq!(layout.used_columns(), 185);
        assert_eq!(placement.geometry().log_rows(), 25);
    }
}
