//! Text-slot stride and instruction length shared by the decoder, tracer and
//! bytecode table. `binary_jolt_arith::bytecode::Grid` builds
//! the table geometry on top of [`Stride`]. Until the decoder accepts compressed
//! instructions, every program uses [`Stride::FULL`] and every instruction is
//! [`INSTRUCTION_BYTES`] long.

/// Byte length of an uncompressed RISC-V instruction. A row's fall-through PC
/// is its PC plus this length.
pub const INSTRUCTION_BYTES: u64 = 4;

/// Distance in bytes between adjacent text slots of a program, a power of two.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Stride {
    log_s: u32,
}

impl Stride {
    /// Four-byte slots: the stride of every program without compressed
    /// instructions, and the only stride before Zca.
    pub const FULL: Self = Self { log_s: 2 };

    /// `log2` of the stride in bytes.
    #[inline]
    pub const fn log(self) -> u32 {
        self.log_s
    }

    /// The stride in bytes.
    #[inline]
    pub const fn bytes(self) -> u64 {
        1 << self.log_s
    }

    /// Whether `pc` lies on the text grid, i.e. is a multiple of the stride.
    #[inline]
    pub const fn is_text_pc(self, pc: u64) -> bool {
        pc & (self.bytes() - 1) == 0
    }

    /// Whether `pc` is one byte past a text slot: the PC of an expansion or
    /// `PAD` row.
    #[inline]
    pub const fn is_odd_pc(self, pc: u64) -> bool {
        pc & (self.bytes() - 1) == 1
    }

    /// Number of whole slots in a byte offset, rounding down.
    #[inline]
    pub const fn slots(self, offset: u64) -> u64 {
        offset >> self.log_s
    }

    /// Byte offset of slot `slot`, or `None` when it overflows `u64`.
    #[inline]
    pub const fn offset(self, slot: u64) -> Option<u64> {
        slot.checked_mul(self.bytes())
    }

    /// Byte offset of slot `slot` in 128-bit arithmetic, which cannot overflow.
    #[inline]
    pub const fn wide_offset(self, slot: u64) -> u128 {
        (slot as u128) << self.log_s
    }

    /// The PC one slot after `pc`, wrapping at `2^64`.
    #[inline]
    pub const fn next(self, pc: u64) -> u64 {
        pc.wrapping_add(self.bytes())
    }
}

#[cfg(test)]
mod tests {
    use super::{Stride, INSTRUCTION_BYTES};

    #[test]
    fn full_stride_is_the_instruction_length() {
        let stride = Stride::FULL;
        assert_eq!(stride.bytes(), INSTRUCTION_BYTES);
        assert_eq!(stride.log(), 2);
        assert!(stride.is_text_pc(0x1000) && !stride.is_text_pc(0x1002));
        assert!(!stride.is_text_pc(0x1001) && stride.is_odd_pc(0x1001));
        assert!(!stride.is_odd_pc(0x1003) && !stride.is_odd_pc(0x1000));
        assert_eq!(stride.slots(0x13), 4);
        assert_eq!(stride.offset(5), Some(20));
        assert_eq!(stride.offset(u64::MAX), None);
        assert_eq!(stride.wide_offset(u64::MAX), u128::from(u64::MAX) * 4);
        assert_eq!(stride.next(u64::MAX - 1), 2);
    }
}
