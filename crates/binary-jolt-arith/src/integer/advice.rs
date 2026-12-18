//! Advice cells of the unified RV64M records.

use super::MOpcode;
use crate::family::capacity::spans;
use crate::family::dyadic_tiles::DyadicTile;
use crate::family::pointer::packed::{RecordCellError, RecordRects};
use crate::family::segments::Rect;
use crate::family::unified_layout::{Families, FamilySegments, PointerTable, PrefixEntry, Segment};

/// Storage strides and mode depend only on the reserved M capacities.
/// The upper tiles translate live ranks and change on every count rebind.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AdviceLayout {
    /// Physical ranks R, including any padding selected by the planner.
    ranks: u64,
    shared_log_stride: u32,
    upper: Option<UpperAdvice>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct UpperAdvice {
    log_stride: u32,
    slots: u64,
    wide: u16,
    tiles: Vec<UpperTile>,
    cells: UpperCells,
}

/// Where the wide records keep their upper cells.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum UpperCells {
    /// The upper segment keeps upper slot `u` at cells `2^t u + b`.
    Segment,
    /// Each record's `2^(s+1)`-cell word interleaves both halves: advice bit
    /// `b < 2^s` at word cell `2b`, bit `2^s + b` at `2b + 1`. The placement
    /// keeps the word in one row of 64-bit-aligned columns.
    InWord,
}

/// Shared rank `global_start + j` keeps its upper cells at upper slot
/// `upper_start + j`, for `j < 2^log_size`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct UpperTile {
    pub global_start: u64,
    pub upper_start: u64,
    pub log_size: u32,
}

impl AdviceLayout {
    /// The planner compares storage candidates before binding live tiles.
    pub(crate) fn new(capacities: &[u64; MOpcode::ALL.len()], in_word: bool) -> Option<Self> {
        let mut ranks = 0;
        let mut narrow = 0;
        let mut narrow_mask = 0u16;
        let mut present = 0u16;
        let mut shared = u32::MAX;
        let mut full = 0;
        for (op, &capacity) in MOpcode::ALL.into_iter().zip(capacities) {
            if capacity == 0 {
                continue;
            }
            let width = advice_width(op);
            present |= 1 << op as u8;
            ranks += capacity;
            full = full.max(width);
            if width < shared {
                shared = width;
                narrow = 0;
                narrow_mask = 0;
            }
            if width == shared {
                narrow += capacity;
                narrow_mask |= 1 << op as u8;
            }
        }
        if ranks == 0 {
            return None;
        }
        let upper = (full > shared).then(|| {
            let slots = ranks - narrow;
            let log_stride = (full - shared).next_power_of_two().ilog2();
            let cells = if in_word
                && log_stride == shared.ilog2()
                && slots.next_power_of_two() == ranks.next_power_of_two()
            {
                UpperCells::InWord
            } else {
                UpperCells::Segment
            };
            UpperAdvice {
                log_stride,
                slots,
                wide: present & !narrow_mask,
                tiles: Vec::new(),
                cells,
            }
        });
        Some(Self {
            ranks,
            shared_log_stride: shared.ilog2(),
            upper,
        })
    }

    pub(crate) fn bind_live_tiles(&mut self, tiles: &[DyadicTile<MOpcode>]) {
        if let Some(upper) = &mut self.upper {
            UpperTile::bind(upper.cells, upper.wide, tiles, &mut upper.tiles);
        }
    }

    pub(crate) fn upper_tiles_into(
        &self,
        tiles: &[DyadicTile<MOpcode>],
        output: &mut Vec<UpperTile>,
    ) {
        if let Some(upper) = &self.upper {
            UpperTile::bind(upper.cells, upper.wide, tiles, output);
        } else {
            output.clear();
        }
    }

    pub(crate) fn padded(mut self) -> Self {
        self.ranks = self.ranks.next_power_of_two();
        self
    }

    /// Ranks with cells, from zero.
    pub fn ranks(&self) -> u64 {
        self.ranks
    }

    /// Runs `place` on the non-M `prefix` family, then the M family: these
    /// advice segments and the packed pointer on the same ranks.
    pub(crate) fn families<R>(
        &self,
        prefix: &[PrefixEntry],
        place: impl FnOnce(Families) -> R,
    ) -> R {
        let segments: Vec<_> = self.segments().collect();
        place(Families {
            prefix: Some(prefix),
            rest: &[FamilySegments {
                fixed: &segments,
                pointer: Some(PointerTable {
                    ranks: self.ranks,
                    packed_read: true,
                }),
                word_log: (self.upper_cells() == Some(UpperCells::InWord))
                    .then(|| self.word_log_stride()),
            }],
        })
    }

    /// One shared segment of `2^(l + w)` cells per aligned span of `2^l`
    /// ranks with cells, widest first, then any upper segment.
    pub(crate) fn segments(&self) -> impl Iterator<Item = Segment> + '_ {
        let packed = |exponent| Segment {
            exponent,
            packed_read: true,
        };
        let word = self.word_log_stride();
        spans(self.ranks).map(move |log| packed(log + word)).chain(
            self.upper
                .iter()
                .filter(|u| u.cells == UpperCells::Segment)
                .flat_map(move |u| spans(u.slots).map(move |log| packed(log + u.log_stride))),
        )
    }

    /// Separate upper storage has exactly one slot per reserved wide record.
    pub fn upper_ranks(&self) -> u64 {
        self.upper
            .as_ref()
            .filter(|u| u.cells == UpperCells::Segment)
            .map_or(0, |u| u.slots)
    }

    pub(crate) fn shared_rects(&self, rects: &[Rect]) -> Result<RecordRects, RecordCellError> {
        RecordRects::new(
            rects
                .get(..self.ranks.count_ones() as usize)
                .ok_or(RecordCellError::Rectangle)?,
            self.ranks,
            1 << self.word_log_stride(),
        )
    }

    pub(crate) fn upper_rects(&self, rects: &[Rect]) -> Option<RecordRects> {
        let upper = self
            .upper
            .as_ref()
            .filter(|u| u.cells == UpperCells::Segment)?;
        RecordRects::new(
            rects.get(self.ranks.count_ones() as usize..)?,
            upper.slots,
            1 << upper.log_stride,
        )
        .ok()
    }

    /// The `2^w` shared cells of a record's logical advice `word`, cell `c` at bit `c`.
    pub fn shared_word(&self, word: u64) -> u64 {
        let half = 1u32 << self.shared_log_stride;
        let low = word & (u64::MAX >> (u64::BITS - half));
        if self.upper_cells() != Some(UpperCells::InWord) {
            return low;
        }
        spread(low) | spread(word >> half) << 1
    }

    /// The word cell of logical advice bit `bit`.
    pub fn word_cell(&self, bit: u32) -> u32 {
        let half = 1 << self.shared_log_stride;
        match self.upper_cells() {
            Some(UpperCells::InWord) => 2 * (bit % half) + bit / half,
            Some(UpperCells::Segment) | None => bit,
        }
    }

    /// `s`: record `i` keeps advice bit `b < 2^s` at shared cell `2^w i + b`.
    pub fn shared_log_stride(&self) -> u32 {
        self.shared_log_stride
    }

    /// `w`: each record's cells in the shared segment, `s + 1` for
    /// `UpperCells::InWord` and `s` otherwise.
    pub fn word_log_stride(&self) -> u32 {
        self.shared_log_stride + u32::from(self.upper_cells() == Some(UpperCells::InWord))
    }

    /// `t`: upper slot `u` keeps advice bit `2^s + b` at upper cell `2^t u + b`.
    pub fn upper_log_stride(&self) -> Option<u32> {
        self.upper.as_ref().map(|upper| upper.log_stride)
    }

    /// Where the wide records keep their upper cells, absent without them.
    pub fn upper_cells(&self) -> Option<UpperCells> {
        self.upper.as_ref().map(|upper| upper.cells)
    }

    /// Rounded exponent of the reserved wide capacity.
    pub fn upper_log_records(&self) -> Option<u32> {
        self.upper
            .as_ref()
            .map(|upper| upper.slots.next_power_of_two().ilog2())
    }

    /// The wide-opcode tiles, in rank order.
    pub fn upper_tiles(&self) -> &[UpperTile] {
        self.upper.as_ref().map_or(&[], |upper| &upper.tiles)
    }

    /// The upper slot of shared rank `record`, absent unless a wide tile holds it.
    pub fn upper_rank(&self, record: u64) -> Option<u64> {
        UpperTile::rank(self.upper_tiles(), record)
    }
}

impl UpperTile {
    fn bind(cells: UpperCells, wide: u16, tiles: &[DyadicTile<MOpcode>], output: &mut Vec<Self>) {
        output.clear();
        let mut compact = 0;
        for tile in tiles {
            if wide & (1 << tile.class_id as u8) == 0 {
                continue;
            }
            let upper_start = match cells {
                UpperCells::Segment => compact,
                UpperCells::InWord => tile.global_start,
            };
            output.push(UpperTile {
                global_start: tile.global_start,
                upper_start,
                log_size: tile.log_size,
            });
            compact += 1 << tile.log_size;
        }
    }

    pub(crate) fn rank(tiles: &[Self], record: u64) -> Option<u64> {
        let end = tiles.partition_point(|tile| tile.global_start <= record);
        let tile = tiles.get(end.checked_sub(1)?)?;
        let offset = record - tile.global_start;
        (offset < 1 << tile.log_size).then(|| tile.upper_start + offset)
    }
}

fn advice_width(opcode: MOpcode) -> u32 {
    opcode.class().hint_bits().next_power_of_two()
}

/// The low 32 bits of `x` at the even bits of the result.
fn spread(x: u64) -> u64 {
    let mut x = x & 0xffff_ffff;
    x = (x | x << 16) & 0x0000_ffff_0000_ffff;
    x = (x | x << 8) & 0x00ff_00ff_00ff_00ff;
    x = (x | x << 4) & 0x0f0f_0f0f_0f0f_0f0f;
    x = (x | x << 2) & 0x3333_3333_3333_3333;
    (x | x << 1) & 0x5555_5555_5555_5555
}

#[cfg(test)]
#[expect(clippy::unwrap_used, reason = "tests place admitted censuses")]
mod tests {
    use super::super::placement::RecordPlacement;
    use super::super::MOpcode;
    use super::UpperCells;
    use crate::family::segments::Rect;
    use crate::{Addon, Configuration, Layout};

    // keep: (b) one wide record adds one upper tile instead of doubling every record's advice
    #[test]
    fn one_wide_record_keeps_the_word_only_pointer() {
        let layout = Layout::new_with_configuration(20, 20, 0, Configuration::RV64I.with(Addon::M))
            .unwrap()
            .with_read_address_counts(12, 12)
            .unwrap();
        assert_eq!(layout.used_columns(), 137);
        let exponent = |rect: Rect| rect.log_columns + rect.log_rows;
        for (mul, mulw, shared, upper, chunks) in [
            (1, 917_503, 5, Some(5), 5),
            (0, 917_504, 5, None, 5),
            (917_504, 0, 6, None, 6),
            (917_503, 1, 6, None, 6),
        ] {
            let counts = MOpcode::ALL.map(|op| {
                u64::from(op == MOpcode::MUL) * mul + u64::from(op == MOpcode::MULW) * mulw
            });
            let placement = RecordPlacement::new(&layout, 20, &counts, &[]).unwrap();
            let (advice, _) = placement.record_rects().unwrap();
            assert_eq!(placement.geometry().committed_sheets(), 1);
            assert_eq!(placement.pointer().unwrap().widths().len(), chunks);
            let cells: u64 = advice
                .spans()
                .iter()
                .map(|span| 1 << exponent(span.rect))
                .sum();
            assert_eq!(cells, placement.advice().unwrap().ranks() << shared);
            assert_eq!(placement.upper_rect().map(exponent), upper);
        }
    }

    // keep: (b) both advice halves of each 19/18/18 rank share one 64-bit word, at no cell growth
    #[test]
    fn equal_capacity_halves_share_an_aligned_word() {
        let layout = Layout::new_with_configuration(18, 18, 0, Configuration::RV64I.with(Addon::M))
            .unwrap()
            .with_read_address_counts(12, 12)
            .unwrap();
        let counts = MOpcode::ALL.map(|op| {
            u64::from(op == MOpcode::MUL) * 131_073 + u64::from(op == MOpcode::MULW) * 131_071
        });
        let placement = RecordPlacement::new(&layout, 19, &counts, &[]).unwrap();
        let advice = placement.advice().unwrap();
        assert_eq!(advice.upper_cells(), Some(UpperCells::InWord));
        assert_eq!(advice.word_log_stride(), 6);
        let (spans, _) = placement.record_rects().unwrap();
        for span in spans.spans() {
            assert!(span.rect.log_columns >= 6 && span.rect.column % 64 == 0);
        }
        let cells: u64 = spans
            .spans()
            .iter()
            .map(|span| 1 << (span.rect.log_columns + span.rect.log_rows))
            .sum();
        // The same cells as 32 shared cells per rank plus a 2^18-slot upper segment.
        assert_eq!(cells, (1 << 18) * 32 + (1 << 18) * 32);
    }
}
