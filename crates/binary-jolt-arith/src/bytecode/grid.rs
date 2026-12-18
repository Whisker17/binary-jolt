//! The PC grid of a bytecode table. Every computation
//! between a table index and a PC goes through [`Grid`] or, where no table is
//! in scope, through its [`Stride`].
//!
//! Text row `k` sits at `pc_base + s·k`. On a key whose configuration has
//! `ap()`, every row at `k ≥ extent` (the `PAD` slot and the invalid tail) sits at the odd
//! PC `pc_base + s·k + 1`. Until slice Z1 the stride `s` is always
//! [`Stride::FULL`].

pub use binary_jolt_isa::{Stride, INSTRUCTION_BYTES};

use crate::Configuration;

/// Mapping between bytecode table indices and PCs.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Grid {
    pc_base: u64,
    stride: Stride,
    extent: u64,
    pad_index: Option<u64>,
    /// Rows at `index ≥ extent` sit one byte past the text grid (`ap()` keys).
    odd_tail: bool,
}

impl Grid {
    /// A grid of `extent` text slots from `pc_base`. With `odd_tail`, rows at
    /// or past `extent` sit at odd PCs.
    #[inline]
    pub const fn new(pc_base: u64, stride: Stride, extent: u64, odd_tail: bool) -> Self {
        Self {
            pc_base,
            stride,
            extent,
            pad_index: None,
            odd_tail,
        }
    }

    /// The grid of a table under `configuration`: the stride is
    /// [`Stride::FULL`] and `ap()` places the rows past `extent` at odd PCs.
    #[inline]
    pub const fn for_configuration(
        pc_base: u64,
        extent: u64,
        configuration: Configuration,
    ) -> Self {
        Self::new(pc_base, Stride::FULL, extent, configuration.ap())
    }

    /// The same grid with the continuation `PAD` row at `pad_index`.
    #[inline]
    #[must_use]
    pub const fn with_pad_index(mut self, pad_index: Option<u64>) -> Self {
        self.pad_index = pad_index;
        self
    }

    /// Least text PC, a multiple of the stride on every admitted table.
    #[inline]
    pub const fn pc_base(&self) -> u64 {
        self.pc_base
    }

    /// Number of text slots, holes included.
    #[inline]
    pub const fn extent(&self) -> u64 {
        self.extent
    }

    /// Index of the continuation `PAD` row, if the key has one.
    #[inline]
    pub const fn pad_index(&self) -> Option<u64> {
        self.pad_index
    }

    /// The distance between adjacent text slots.
    #[inline]
    pub const fn text_stride(&self) -> Stride {
        self.stride
    }

    /// The stride in bytes.
    #[inline]
    pub const fn stride(&self) -> u64 {
        self.stride.bytes()
    }

    /// `log2` of the stride in bytes.
    #[inline]
    pub const fn log_stride(&self) -> u32 {
        self.stride.log()
    }

    /// Whether `pc` is on the text grid.
    #[inline]
    pub const fn is_text_pc(&self, pc: u64) -> bool {
        self.text_stride().is_text_pc(pc)
    }

    /// Whether row `index` lies past the text slots at an odd PC.
    #[inline]
    pub const fn in_odd_tail(&self, index: u64) -> bool {
        self.odd_tail && index >= self.extent
    }

    /// Text PC of slot `index`, `pc_base + s·index`, ignoring the odd tail.
    #[inline]
    pub fn text_pc(&self, index: u64) -> Option<u64> {
        self.pc_base.checked_add(self.text_stride().offset(index)?)
    }

    /// Odd PC of slot `index`, `pc_base + s·index + 1`: the PC of an
    /// expansion or `PAD` row.
    #[inline]
    pub fn odd_pc(&self, index: u64) -> Option<u64> {
        self.text_pc(index)?.checked_add(1)
    }

    /// PC of row `index`: its text PC, plus one in the odd tail.
    #[inline]
    pub fn pc_at(&self, index: u64) -> Option<u64> {
        self.text_pc(index)?
            .checked_add(u64::from(self.in_odd_tail(index)))
    }

    /// Slot holding `pc`, `(pc − pc_base) >> log_s`, without checking that a
    /// row there has this PC. `None` below `pc_base`.
    #[inline]
    pub fn index_of(&self, pc: u64) -> Option<u64> {
        Some(self.text_stride().slots(pc.checked_sub(self.pc_base)?))
    }

    /// PC of the continuation `PAD` row.
    #[inline]
    pub fn pad_pc(&self) -> Option<u64> {
        self.odd_pc(self.pad_index?)
    }

    /// Byte length of the text slots, `s·extent`.
    #[inline]
    pub const fn code_bytes(&self) -> u128 {
        self.text_stride().wide_offset(self.extent)
    }

    /// Exclusive end of the text slots, `pc_base + s·extent`.
    #[inline]
    pub const fn code_end(&self) -> u128 {
        self.pc_base as u128 + self.code_bytes()
    }

    /// Exclusive end of a table of `rows` rows, `pc_base + s·rows`.
    #[inline]
    pub const fn table_end(&self, rows: u64) -> u128 {
        self.pc_base as u128 + self.text_stride().wide_offset(rows)
    }
}

#[cfg(test)]
mod tests {
    use super::{Grid, Stride};

    // keep: (d) PC-to-index map of the four-byte text grid and its offset extension rows
    #[test]
    fn grid_matches_the_four_byte_layout() {
        let grid = Grid::new(0x1000, Stride::FULL, 3, true).with_pad_index(Some(5));
        assert_eq!(grid.stride(), 4);
        assert_eq!(grid.pc_at(2), Some(0x1008));
        assert_eq!(grid.pc_at(3), Some(0x100d));
        assert_eq!(grid.text_pc(3), Some(0x100c));
        assert_eq!(grid.index_of(0x100b), Some(2));
        assert_eq!(grid.index_of(0xffc), None);
        assert_eq!(grid.pad_pc(), Some(0x1015));
        assert_eq!(grid.code_end(), 0x100c);
        assert!(grid.is_text_pc(0x1004) && !grid.is_text_pc(0x1006));
        let flat = Grid::new(0x1000, Stride::FULL, 3, false);
        assert_eq!(flat.pc_at(3), Some(0x100c));
        assert_eq!(
            Grid::new(u64::MAX - 3, Stride::FULL, 1, false).text_pc(1),
            None
        );
    }
}
