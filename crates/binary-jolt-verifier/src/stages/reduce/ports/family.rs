//! A port family's public geometry and the identities of its endpoint reads.

use super::direction::{FamilyLowering, WordForm, WordSource};
use super::endpoint::SegmentWeights;
use super::straddle::{StraddlePoints, StraddleRead};
use crate::bitz::bridge::weights::weighted_tile_mass;
use crate::points::{eq_index, PointsError};
use crate::stages::link::pointer::{AuxRead, PointerError, PointerLayout};
use crate::stages::link::record::RecordCheckError;
use crate::stages::reduce::cycles::family::SharedTable;
use binary_jolt_arith::family::capacity::{check_capacity, RecordEntries, RecordType};
use binary_jolt_arith::family::dyadic_tiles::{DyadicTile, DyadicTiledTable};
use binary_jolt_arith::straddle::Family;
use binary_jolt_arith::{FamilyKind, Layout};
use jolt_field::{Field, F128};
use jolt_verifier::VerifierError;
use std::ops::Range;
use thiserror::Error;

#[derive(Clone, Debug, PartialEq, Eq, Error)]
pub enum PortError {
    #[error("port family geometry: {0}")]
    Geometry(&'static str),
    #[error(transparent)]
    Pointer(#[from] PointerError),
    #[error(transparent)]
    Points(#[from] PointsError),
    #[error(transparent)]
    Record(#[from] RecordCheckError),
}

impl From<PortError> for VerifierError {
    fn from(error: PortError) -> Self {
        Self::StageClaimSumcheckFailed {
            stage: "reduce.ports".to_owned(),
            reason: error.to_string(),
        }
    }
}

/// A class of a tiled port family.
pub type ClassId = u8;

/// The record selector `s_f`: committed flavour flags, or public class tiles.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Selector {
    Flags,
    Tiles(TileTable),
}

/// A tiled family's class tiles over its `2^{m_P}` records. A family has one
/// class until its flavours name their classes, so the tiles of an Xbigint
/// class are its live prefix `[g < live]`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TileTable {
    class: ClassId,
    tiles: DyadicTiledTable<ClassId>,
    domain: TileDomain,
    straddle: Option<(Family, DyadicTiledTable<RecordType>)>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
enum TileDomain {
    Full(usize),
    Declared(u32),
}

impl TileTable {
    /// All scalar classes share one port. Its selector is the union of their
    /// tiles, while the code and offset depend on each individual tile.
    pub fn straddle(entries: &RecordEntries, family: Family) -> Result<Self, PortError> {
        let kind = match family {
            Family::StraddleLoad => FamilyKind::StraddleLoad,
            Family::StraddleStore => FamilyKind::StraddleStore,
        };
        let shape = |_| PortError::Geometry("invalid scalar class table");
        let tiles = entries
            .class_tiles(kind)
            .map_err(|_| PortError::Geometry("invalid scalar class counts"))?;
        let live = u32::try_from(tiles.live()).map_err(shape)?;
        let capacity = u32::try_from(entries.family_capacity(kind)).map_err(shape)?;
        let mut table = Self::with_capacity(0, live, capacity)?;
        table.straddle = Some((family, tiles));
        Ok(table)
    }

    pub(super) fn scalar_tiles(
        &self,
        family: Family,
    ) -> Result<&[DyadicTile<RecordType>], PortError> {
        self.straddle
            .as_ref()
            .filter(|(kind, _)| *kind == family)
            .map(|(_, tiles)| tiles.tiles())
            .ok_or(PortError::Geometry(
                "a scalar family needs its public class tiles",
            ))
    }

    #[cfg(any(test, feature = "test-utils"))]
    #[expect(clippy::unwrap_used, reason = "fixed nonempty scalar class table")]
    pub fn scalar_fixture(family: Family, live: u32, capacity: u32) -> Self {
        use binary_jolt_arith::family::capacity::RecordEntry;
        let ty = RecordType::straddle(*family.pairs().first().unwrap()).unwrap();
        let entry = RecordEntry::new(ty, capacity, Some(live)).unwrap();
        Self::straddle(&RecordEntries::new([entry]).unwrap(), family).unwrap()
    }

    /// Class `class` with `live` records, tiled by the binary digits of
    /// `live` in descending size.
    pub fn one_class(class: ClassId, live: u32, records: usize) -> Result<Self, PortError> {
        Self::build(class, live, TileDomain::Full(records))
    }

    /// Only the live prefix selects a class. The domain also covers the public suffix.
    pub fn with_capacity(class: ClassId, live: u32, capacity: u32) -> Result<Self, PortError> {
        check_capacity(capacity, live).map_err(|_| PortError::Geometry("invalid port capacity"))?;
        Self::build(class, live, TileDomain::Declared(capacity))
    }

    fn build(class: ClassId, live: u32, domain: TileDomain) -> Result<Self, PortError> {
        let tiles = DyadicTiledTable::from_counts(&[class], &[live])
            .map_err(|_| PortError::Geometry("one count per tiled class"))?;
        Ok(Self {
            class,
            tiles,
            domain,
            straddle: None,
        })
    }

    /// The class every flavour selects.
    pub fn class(&self) -> ClassId {
        self.class
    }

    pub fn capacity(&self) -> Result<u64, PortError> {
        match self.domain {
            TileDomain::Declared(capacity) => Ok(u64::from(capacity)),
            TileDomain::Full(log) => u32::try_from(log)
                .ok()
                .and_then(|log| 1u64.checked_shl(log))
                .ok_or(PortError::Geometry("invalid port capacity")),
        }
    }

    pub fn records(&self) -> usize {
        match self.domain {
            TileDomain::Declared(capacity) => (capacity - 1).bit_width() as usize,
            TileDomain::Full(log) => log,
        }
    }

    pub(super) fn rebind(&self, live: u32) -> Result<Self, PortError> {
        match self.domain {
            TileDomain::Declared(capacity) => Self::with_capacity(self.class, live, capacity),
            TileDomain::Full(log) if u64::from(live) <= self.capacity()? => {
                Self::one_class(self.class, live, log)
            }
            TileDomain::Full(_) => Err(PortError::Geometry("more live records than records")),
        }
    }

    /// The tiled records `[0, live)`.
    pub fn live(&self) -> u64 {
        self.tiles.live()
    }

    fn tiles(&self, class: ClassId) -> impl Iterator<Item = &DyadicTile<ClassId>> {
        (self.tiles.tiles().iter()).filter(move |tile| tile.class_id == class)
    }

    /// `tile_c(g)`: whether record `g` lies in a tile of class `c`.
    pub fn selects(&self, class: ClassId, g: usize) -> bool {
        self.class == class && (g as u64) < self.live()
    }

    /// `Σ_{T ∈ tiles(c)} Σ_{g ∈ T} eq(point, g)`, the extension of `tile_c`
    /// at `point`. The free low coordinates of a tile sum to one.
    pub fn mass(&self, class: ClassId, point: &[F128]) -> Result<F128, PortError> {
        self.tiles(class)
            .map(|tile| -> Result<F128, PortError> {
                let high = (point.get(tile.log_size as usize..))
                    .ok_or(PortError::Geometry("a tile outside its cube"))?;
                Ok(eq_index(
                    high,
                    (tile.global_start >> tile.log_size) as usize,
                )?)
            })
            .sum()
    }

    /// `J_c(point; u) = Σ_{T ∈ tiles(c)} weighted_tile_mass(u, point, start_T, log_T)`,
    /// the extension of `eq(u, g)·tile_c(g)` at `point`.
    pub fn joint_mass(
        &self,
        class: ClassId,
        u: &[F128],
        point: &[F128],
    ) -> Result<F128, PortError> {
        self.tiles(class)
            .map(|tile| {
                let (start, log) = (tile.global_start as usize, tile.log_size as usize);
                weighted_tile_mass(u, point, start, log)
                    .map_err(|_| PortError::Geometry("a tile outside its cube"))
            })
            .sum()
    }
}

/// One segment's block of a pointer's committed indicators.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PointerSegment {
    pub segment: usize,
    /// Committed indicators; local column zero is `columns.start`.
    pub columns: Range<usize>,
}

/// A committed pointer in its descriptor's coordinates: each chunk's indicators
/// in digit-value order, lowest chunk first, and the segment blocks over them.
/// The layout's own column placement indexes reads only.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PointerSegments {
    pub chunks: Vec<Range<usize>>,
    pub blocks: Vec<PointerSegment>,
}

impl PointerSegments {
    /// The layout column of committed indicator `column`, translated by its
    /// offset in the chunk.
    pub fn layout_column(&self, layout: &PointerLayout, column: usize) -> Option<usize> {
        (self.chunks.iter().zip(layout.chunks()))
            .find(|(committed, _)| committed.contains(&column))
            .map(|(committed, chunk)| chunk.columns.start + (column - committed.start))
    }

    /// The committed indicator of layout column `column`, translated by its
    /// offset in the chunk.
    pub(crate) fn committed_column(&self, layout: &PointerLayout, column: usize) -> Option<usize> {
        (self.chunks.iter().zip(layout.chunks()))
            .find(|(_, chunk)| chunk.columns.contains(&column))
            .map(|(committed, chunk)| committed.start + (column - chunk.columns.start))
    }

    /// Overlaps in the block's local columns and the corresponding layout columns.
    pub(super) fn block_columns<'a>(
        &'a self,
        layout: &'a PointerLayout,
        block: &'a PointerSegment,
    ) -> impl Iterator<Item = Result<(Range<usize>, Range<usize>), PortError>> + 'a {
        self.chunks
            .iter()
            .zip(layout.chunks())
            .filter_map(move |(committed, chunk)| {
                let start = committed.start.max(block.columns.start);
                let end = committed.end.min(block.columns.end);
                (start < end).then(|| {
                    let outside = || PortError::Geometry("a pointer span outside its columns");
                    let source_start = chunk
                        .columns
                        .start
                        .checked_add(start - committed.start)
                        .ok_or_else(outside)?;
                    let source_end = source_start.checked_add(end - start).ok_or_else(outside)?;
                    let local = (start - block.columns.start)..(end - block.columns.start);
                    Ok((local, source_start..source_end))
                })
            })
    }

    /// Translates one admitted committed block back to its layout weights.
    /// The chunks are disjoint and only their intersections contribute.
    pub(crate) fn block_weights(
        &self,
        layout: &PointerLayout,
        block: &PointerSegment,
        read: &AuxRead,
    ) -> Result<SegmentWeights, PortError> {
        self.block_weights_with(layout, block, read, false)
    }

    pub(crate) fn block_weights_with(
        &self,
        layout: &PointerLayout,
        block: &PointerSegment,
        read: &AuxRead,
        allow_sparse: bool,
    ) -> Result<SegmentWeights, PortError> {
        let outside = || PortError::Geometry("a pointer span outside its columns");
        let width = block.columns.len();
        if let Some((chunk, weights)) = read.digit_weights(layout) {
            let committed = self.chunks.get(chunk).ok_or_else(outside)?;
            let start = committed.start.max(block.columns.start);
            let end = committed.end.min(block.columns.end);
            if width.is_power_of_two() && (allow_sparse || end.saturating_sub(start) == width) {
                let (source, local_offset) = if start < end {
                    (
                        start - committed.start..end - committed.start,
                        start - block.columns.start,
                    )
                } else {
                    (0..0, 0)
                };
                return SharedTable::padded(weights, source, local_offset, width)
                    .map(SegmentWeights::SharedColumns)
                    .ok_or_else(outside);
            }
            let mut padded = F128::zeroed_vec(width);
            if start < end {
                let source = weights
                    .get(start - committed.start..end - committed.start)
                    .ok_or_else(outside)?;
                padded
                    .get_mut(start - block.columns.start..end - block.columns.start)
                    .ok_or_else(outside)?
                    .copy_from_slice(source);
            }
            return Ok(SegmentWeights::Columns(padded));
        }
        let weights_in = read.weight_storage();
        let mut spans = self.block_columns(layout, block);
        let first = spans.next().transpose()?;
        if let Some((local, source)) = &first {
            if local.len() == width && width.is_power_of_two() {
                return SharedTable::new(weights_in, source.clone())
                    .map(SegmentWeights::SharedColumns)
                    .ok_or_else(outside);
            }
        }
        let mut weights = F128::zeroed_vec(width);
        for span in first.into_iter().map(Ok).chain(spans) {
            let (local, source) = span?;
            let source = weights_in.get(source).ok_or_else(outside)?;
            weights
                .get_mut(local)
                .ok_or_else(outside)?
                .copy_from_slice(source);
        }
        Ok(SegmentWeights::Columns(weights))
    }

    /// Packed affine chunks and blocks partition the same interval. The
    /// offset from its start to layout columns is constant across chunks.
    pub(super) fn packed_start(&self, layout: &PointerLayout) -> Option<usize> {
        if !layout.is_affine() || self.chunks.len() != layout.chunks().len() {
            return None;
        }
        let start = self.chunks.first()?.start;
        let mut end = start;
        for (range, chunk) in self.chunks.iter().zip(layout.chunks()) {
            if range.start != end || range.len() != chunk.columns.len() {
                return None;
            }
            end = range.end;
        }
        if end > layout.aux_columns() {
            return None;
        }
        let mut column = start;
        for block in &self.blocks {
            if block.columns.start != column || block.columns.is_empty() {
                return None;
            }
            column = block.columns.end;
        }
        (column == end).then_some(start)
    }

    /// One committed range per chunk, of its width, pairwise disjoint, with
    /// each indicator in exactly one block, and every chunk and block a
    /// nonempty range inside the layout's padded auxiliary columns. These
    /// bounds keep the offset translations and per-block weights in range.
    fn covers(&self, layout: &PointerLayout) -> bool {
        if self.packed_start(layout).is_some() {
            return true;
        }
        let inside =
            |range: &Range<usize>| range.start < range.end && range.end <= layout.aux_columns();
        let widths = (self.chunks.iter().map(ExactSizeIterator::len))
            .eq(layout.chunks().iter().map(|chunk| chunk.columns.len()));
        let bounded = self.chunks.iter().all(inside)
            && self.blocks.iter().all(|block| inside(&block.columns));
        if !widths || !bounded {
            return false;
        }
        let mut chunks: Vec<_> = self.chunks.iter().collect();
        chunks.sort_unstable_by_key(|range| range.start);
        if chunks
            .iter()
            .zip(chunks.iter().skip(1))
            .any(|(left, right)| left.end > right.start)
        {
            return false;
        }

        let mut blocks: Vec<_> = self.blocks.iter().map(|block| &block.columns).collect();
        blocks.sort_unstable_by_key(|range| range.start);
        let mut end = 0;
        for block in blocks {
            // A prior block reaches end and starts no later than this block.
            // Only gaps and overlaps intersecting a chunk are invalid.
            let invalid = if block.start < end {
                block.start..block.end.min(end)
            } else {
                end..block.start
            };
            if !invalid.is_empty()
                && chunks
                    .get(chunks.partition_point(|chunk| chunk.end <= invalid.start))
                    .is_some_and(|chunk| chunk.start < invalid.end)
            {
                return false;
            }
            end = end.max(block.end);
        }
        chunks.last().is_none_or(|chunk| chunk.end <= end)
    }
}

/// A record word segment with local coordinates `(z[6], ℓ[lane_bits], g)`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct WordSegment {
    pub segment: usize,
    pub first_lane: usize,
    pub lane_bits: usize,
}

/// The committed segments of a family in descriptor order, from its record layout.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PortSegments {
    pub words: Vec<(WordSource, WordSegment)>,
    /// The flag group `(f[·], g)`, for a family with committed flags.
    pub flags: Option<usize>,
    pub cycle: PointerSegments,
    /// Per port, its base.
    pub bases: Vec<PointerSegments>,
}

impl PortSegments {
    pub(super) fn word_pieces(
        &self,
        form: WordForm,
    ) -> Result<Vec<(WordSegment, Range<usize>)>, PortError> {
        let outside = PortError::Geometry("a word form outside its segments");
        let end = form.first.checked_add(form.words).ok_or(outside.clone())?;
        let mut next = form.first;
        let mut pieces = Vec::new();
        for &(_, segment) in self
            .words
            .iter()
            .filter(|(source, _)| *source == form.source)
        {
            let width = u32::try_from(segment.lane_bits).ok();
            let len = width
                .and_then(|width| 1_usize.checked_shl(width))
                .ok_or(outside.clone())?;
            let last = segment.first_lane.checked_add(len).ok_or(outside.clone())?;
            let start = form.first.max(segment.first_lane);
            let last = end.min(last);
            if start < last {
                if next != start {
                    return Err(outside);
                }
                pieces.push((segment, start..last));
                next = last;
            }
        }
        if next != end {
            return Err(outside);
        }
        Ok(pieces)
    }

    pub fn word(&self, source: WordSource) -> Result<WordSegment, PortError> {
        self.words
            .iter()
            .find(|(other, _)| *other == source)
            .map(|&(_, segment)| segment)
            .ok_or(PortError::Geometry("a word form has no segment"))
    }
}

/// A family's public port geometry: everything its members and endpoint depend on.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PortFamily {
    pub lowering: FamilyLowering,
    /// `m_P`.
    pub records: usize,
    pub selector: Selector,
    /// The cycle pointer `σ`.
    pub cycle: PointerLayout,
    /// Per port, its base `A_π` over the RAM word index.
    pub bases: Vec<PointerLayout>,
    /// The RAM layout: `log K` and `L`, whose byte addresses the address link reads.
    pub ram: Layout,
    pub segments: PortSegments,
}

impl PortFamily {
    pub fn new(
        lowering: FamilyLowering,
        records: usize,
        selector: Selector,
        cycle: PointerLayout,
        bases: Vec<PointerLayout>,
        ram: Layout,
        segments: PortSegments,
    ) -> Result<Self, PortError> {
        let family = Self {
            lowering,
            records,
            selector,
            cycle,
            bases,
            ram,
            segments,
        };
        family.check()?;
        Ok(family)
    }

    pub(super) fn check_ram_origin(&self) -> Result<(), PortError> {
        if self.lowering.straddle_family().is_some() && self.ram.lowest_address() != 0 {
            return Err(PortError::Geometry(
                "a straddle link reads relative addresses",
            ));
        }
        Ok(())
    }

    /// The checks of [`PortFamily::new`]. Statement admission repeats them,
    /// since the fields are public and may change after construction.
    pub(crate) fn check(&self) -> Result<(), PortError> {
        self.check_ram_origin()?;
        let ports = self.lowering.ports();
        if self.bases.len() != ports || self.segments.bases.len() != ports {
            return Err(PortError::Geometry("one base and segment list per port"));
        }
        if self.lowering.lane_bits() > 5 {
            return Err(PortError::Geometry("a lane cube wider than five bits"));
        }
        if let Some(family) = self.lowering.straddle_family() {
            let Selector::Tiles(tiles) = &self.selector else {
                return Err(PortError::Geometry("scalar records have public selectors"));
            };
            let _ = tiles.scalar_tiles(family)?;
            if self.segments.flags.is_some() {
                return Err(PortError::Geometry("scalar records have no flags"));
            }
        }
        if let Selector::Tiles(tiles) = &self.selector {
            if tiles.records() != self.records {
                return Err(PortError::Geometry("tiles over another record cube"));
            }
            if tiles.live() > tiles.capacity()? {
                return Err(PortError::Geometry("more live records than records"));
            }
        }
        if !self.segments.cycle.covers(&self.cycle)
            || !(self.bases.iter().zip(&self.segments.bases))
                .all(|(layout, base)| base.covers(layout))
        {
            return Err(PortError::Geometry(
                "each indicator column lies in exactly one segment",
            ));
        }
        for (port, layout) in self.bases.iter().enumerate() {
            if layout.bits() != self.ram.log_K_ram()
                || self.lowering.capacity(port) > 1 << layout.bits()
            {
                return Err(PortError::Geometry("a base must index the RAM domain"));
            }
        }
        Ok(())
    }

    /// `ν`.
    pub fn lane_bits(&self) -> usize {
        self.lowering.lane_bits()
    }

    /// `log₂ N_π`, the lane coordinates of port `π`'s shifted head.
    pub fn port_lane_bits(&self, port: usize) -> usize {
        self.lowering.capacity(port).trailing_zeros() as usize
    }

    /// The lane coordinates that chunk `chunk` of port `π`'s shifted head
    /// reads: its bits below `log₂ N_π`, as `PointerFactor` compiles the head.
    pub fn chunk_lanes(&self, port: usize, chunk: usize) -> Range<usize> {
        let lanes = self.port_lane_bits(port);
        let bits = (self.bases.get(port))
            .and_then(|base| base.chunks().get(chunk))
            .map_or(0..0, |chunk| chunk.bits.clone());
        bits.start.min(lanes)..bits.end.min(lanes)
    }

    /// The segments of port `π`'s base that `G_π` reads: every indicator of an
    /// affine digit, or each full digit's zero indicator. `G_π` reads all of
    /// them as one claim.
    pub fn padding_segments(&self, port: usize) -> Vec<usize> {
        self.base_padding_blocks(port)
            .map(|block| block.segment)
            .collect()
    }

    pub(super) fn base_padding_blocks(&self, port: usize) -> impl Iterator<Item = &PointerSegment> {
        self.bases
            .get(port)
            .zip(self.segments.bases.get(port))
            .into_iter()
            .flat_map(|(layout, base)| {
                base.blocks.iter().filter(move |block| {
                    base.chunks.iter().any(|chunk| {
                        if layout.is_affine() {
                            !block.columns.is_empty()
                                && chunk.start < block.columns.end
                                && block.columns.start < chunk.end
                                && !chunk.is_empty()
                        } else {
                            !chunk.is_empty() && block.columns.contains(&chunk.start)
                        }
                    })
                })
            })
    }

    /// The distinct word counts of the flavours using port `π`, ascending.
    pub fn port_words(&self, port: usize) -> Vec<usize> {
        self.lowering.port_words(port)
    }
}

/// The cycle points at which `Φ_r(g)` reads the cycle pointer.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum CyclePoint {
    /// `r_4`, the RAM read endpoint.
    Read,
    /// `r_5`, the value-check endpoint.
    Value,
    /// `r_3`, the router cycle endpoint of an Xbigint class link.
    Link,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum CarryKind {
    Generate,
    Propagate,
}

/// The identity of one linear functional at the record endpoint. It depends
/// only on public geometry; equal identities are one sent field.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum Functional {
    /// A primitive committed word form at `(ℓ*, g*, b)`.
    Word(WordForm),
    Flag(usize),
    /// Entry `entry` of port `π`'s shifted head `H_π` at `a_ram`, in compile order.
    Head {
        port: usize,
        entry: usize,
    },
    /// A carry read of a base chunk for public addend digit `addend`, shared
    /// by the last-word bound and the byte address.
    Carry {
        port: usize,
        chunk: usize,
        kind: CarryKind,
        addend: usize,
    },
    /// A byte-address bit read of a base chunk at `b`, without or with an incoming carry.
    Address {
        port: usize,
        chunk: usize,
        delta: bool,
    },
    /// `D` of a lane-bearing chunk; other chunks alias their unshifted `0→0` head entry.
    Direct {
        port: usize,
        chunk: usize,
    },
    /// `D̄`, the chunk's read at the mirrored `a_ram` slice.
    Mirror {
        port: usize,
        chunk: usize,
    },
    /// The unshifted cycle-pointer chunk read for `Φ`.
    Cycle {
        point: CyclePoint,
        chunk: usize,
    },
    /// `G_π`, port `π`'s padding claim over every segment `padding_segments(port)` lists.
    Padding {
        port: usize,
    },
    /// A straddle family's cycle-pointer read at `r_3` or `ζ`.
    Straddle(StraddleRead),
}

/// Which committed pointer a functional reads.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum Pointer {
    Cycle,
    Base(usize),
}

impl Functional {
    pub fn pointer(self) -> Option<Pointer> {
        match self {
            Self::Word(_) | Self::Flag(_) => None,
            Self::Straddle(StraddleRead::Base) => Some(Pointer::Base(0)),
            Self::Cycle { .. } | Self::Straddle(_) => Some(Pointer::Cycle),
            Self::Head { port, .. }
            | Self::Carry { port, .. }
            | Self::Address { port, .. }
            | Self::Direct { port, .. }
            | Self::Mirror { port, .. }
            | Self::Padding { port, .. } => Some(Pointer::Base(port)),
        }
    }
}

/// The batch points the late port members read.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PortPoints {
    pub a_ram: Vec<F128>,
    /// `b = r_bit`, six coordinates.
    pub r_bit: Vec<F128>,
    pub r_4: Vec<F128>,
    pub r_5: Vec<F128>,
    /// `r_3`, present exactly when the batch carries Xbigint class links.
    pub r_3: Option<Vec<F128>>,
    /// The router's Zicclsm draws and `r_3`, which a straddle family reads.
    pub straddle: Option<StraddlePoints>,
}

impl PortPoints {
    /// The coordinates of `point`; empty at `r_3` without class links.
    pub fn cycle(&self, point: CyclePoint) -> &[F128] {
        match point {
            CyclePoint::Read => &self.r_4,
            CyclePoint::Value => &self.r_5,
            CyclePoint::Link => self.r_3.as_deref().unwrap_or_default(),
        }
    }
}
