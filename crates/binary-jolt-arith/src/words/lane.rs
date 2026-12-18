//! The 448-column witness of the one-lane relation.

use super::column::{CONTROL_RESIDUAL, CONTROL_RESIDUAL_BITS, LESS_THAN, RIGHT_KEY_BIT};
use super::{BaseWords, Words};
use crate::bytecode::BytecodeRow;
use crate::layout::{BitsRow, Layout};

/// The seven 64-column blocks of the one-lane witness; block `b` holds columns
/// `[64b, 64b + 64)`, and its bit `i` is the value at lane row `i`.
///
/// | Block | Columns | Content |
/// |---|---|---|
/// | `Small` | 0–63 | `LessThan` (0), `ControlResidual` (1–11), `RightKeyBit` (12) |
/// | `LaneA` | 64–127 | the rail's left word |
/// | `LaneB` | 128–191 | the rail's right word |
/// | `LaneC` | 192–255 | the rail's output word |
/// | `RdResidual` | 256–319 | `RdWriteValue + RdExpected` |
/// | `RamResidual` | 320–383 | `Store·Inc + StoreInc` |
/// | `NextPCResidual` | 384–447 | `NextPC + NextPCExpected` |
///
/// The other columns of `Small` are unused and zero. No column is a constant
/// and no committed bit is copied: the routing identity adds `[c = 1]` for
/// the control bit `1 + Valid`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[repr(u8)]
pub enum LaneBlock {
    Small,
    LaneA,
    LaneB,
    LaneC,
    RdResidual,
    RamResidual,
    NextPCResidual,
}

impl LaneBlock {
    /// Every block, in column order.
    pub const ALL: [Self; 7] = [
        Self::Small,
        Self::LaneA,
        Self::LaneB,
        Self::LaneC,
        Self::RdResidual,
        Self::RamResidual,
        Self::NextPCResidual,
    ];

    /// The block's index `b`, `0..7`.
    #[inline]
    pub const fn index(self) -> usize {
        self as usize
    }

    /// The block's first witness column, `64b`.
    #[inline]
    pub const fn start(self) -> usize {
        self.index() * u64::BITS as usize
    }

    /// The block holding `column`, or `None` from column 448 on.
    #[inline]
    pub const fn of_column(column: usize) -> Option<Self> {
        match column / u64::BITS as usize {
            0 => Some(Self::Small),
            1 => Some(Self::LaneA),
            2 => Some(Self::LaneB),
            3 => Some(Self::LaneC),
            4 => Some(Self::RdResidual),
            5 => Some(Self::RamResidual),
            6 => Some(Self::NextPCResidual),
            _ => None,
        }
    }
}

/// Column `c` is bit `c % 64` of word `c / 64`, in the blocks of
/// [`LaneBlock`]. The routed columns are `[0, 13) ∪ [64, 448)`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct LaneWitness(pub [u64; 7]);

impl LaneWitness {
    /// Number of witness columns, seven blocks of 64.
    pub const COLUMNS: usize = 448;

    /// The mask of the used columns of the `Small` block.
    pub const SMALL_MASK: u64 = (1 << (RIGHT_KEY_BIT + 1)) - 1;

    /// Evaluates the decode words and assembles the one-lane witness.
    #[inline]
    pub fn compute(layout: &Layout, row: &BytecodeRow, base: &BaseWords, bits: &BitsRow) -> Self {
        Self::assemble(&Words::compute(layout, row, base, bits))
    }

    /// Places `RightKeyBit`, `LessThan` and `ControlResidual[0..11]` in the
    /// `Small` block, the three lane words and the three residual words.
    #[inline]
    pub fn assemble(words: &Words) -> Self {
        Self([
            ((words.right_key_bit & 1) << RIGHT_KEY_BIT)
                | ((words.less_than & 1) << LESS_THAN)
                | ((words.control_residual & ((1 << CONTROL_RESIDUAL_BITS) - 1))
                    << CONTROL_RESIDUAL),
            words.lane_a,
            words.lane_b,
            words.lane_c,
            words.rd_residual,
            words.ram_residual,
            words.next_pc_residual,
        ])
    }

    /// Reads all 64 bits of a block.
    #[inline]
    pub fn block(&self, block: LaneBlock) -> u64 {
        self.0.get(block.index()).copied().unwrap_or(0)
    }

    /// Reads column `c`, or `None` when `c >= 448`.
    #[inline]
    pub fn bit(&self, column: usize) -> Option<bool> {
        self.0
            .get(column / 64)
            .map(|word| (word >> (column % 64)) & 1 != 0)
    }

    /// Column `RightKeyBit` (12).
    #[inline]
    pub fn right_key_bit(&self) -> bool {
        (self.block(LaneBlock::Small) >> RIGHT_KEY_BIT) & 1 != 0
    }

    /// Column `LessThan` (0).
    #[inline]
    pub fn less_than(&self) -> bool {
        (self.block(LaneBlock::Small) >> LESS_THAN) & 1 != 0
    }

    /// `ControlResidual[0..11]`, columns 1–11, as the low 11 bits.
    #[inline]
    pub fn control_residual(&self) -> u64 {
        (self.block(LaneBlock::Small) >> CONTROL_RESIDUAL) & ((1 << CONTROL_RESIDUAL_BITS) - 1)
    }
}
