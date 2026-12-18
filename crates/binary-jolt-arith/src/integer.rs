//! The integer arithmetic catalog of the BitZ integer PIOP
//! (`docs/book/src/protocol/bitz.md`).
//!
//! An [`IntegerClass`] is the one definition of a record class: its logical
//! bit views, the rank-one integer equations over them, and the sparse binary
//! checks that run beside them. Witness widths, hint widths, row counts and
//! degrees, the residual bound `D` and the exact source reads behind every
//! logical bit are computed from it, never restated. [`MOpcode`] maps the
//! thirteen RV64M instructions onto eight shapes of one product core and
//! encodes honest records.

mod advice;
pub mod bigint;
mod class;
mod encoding;
mod form;
pub mod placement;
mod record;
mod rv64m;
mod view;

pub use advice::{AdviceLayout, UpperCells, UpperTile};
pub use class::{ClassError, Comparison, IntegerClass, Key, LessThan, SignExtension};
pub use encoding::m_cuda_source;
pub use form::{
    BitCoefficients, CompiledEquation, CompiledForm, Equation, FormTerm, InRing, LinearForm,
    LoweredForm, Lowering, Operand, Product, Ring, SliceRead,
};
pub use record::{RecordLayout, M_RECORD_BITS};
pub use rv64m::{MOpcode, Record, Shape};
pub use view::{BitRead, RecordFlag, RecordWord, SourceBit, View, ViewKind};

/// A word width `w` in `1..=64`: the integer width of a class's equations.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct Width(u32);

impl Width {
    /// The word instructions' width (MULW, DIVW, DIVUW, REMW, REMUW).
    pub const WORD: Self = Self(32);
    /// The full-width instructions' width.
    pub const DOUBLEWORD: Self = Self(64);

    pub const fn new(bits: u32) -> Option<Self> {
        if bits >= 1 && bits <= u64::BITS {
            Some(Self(bits))
        } else {
            None
        }
    }

    pub const fn bits(self) -> u32 {
        self.0
    }

    /// `m - 1 = 2^w - 1`.
    pub const fn mask(self) -> u64 {
        u64::MAX >> (u64::BITS - self.0)
    }

    /// The index `w - 1` of the sign bit.
    pub const fn sign_bit(self) -> u32 {
        self.0 - 1
    }

    /// The low `w` bits of `word`.
    pub const fn truncate(self, word: u64) -> u64 {
        word & self.mask()
    }

    /// The low `w` bits of `word` read as a two's-complement integer.
    pub const fn signed(self, word: u64) -> i64 {
        let shift = u64::BITS - self.0;
        ((word << shift) as i64) >> shift
    }

    /// Bit `w - 1` of `word`.
    pub const fn sign(self, word: u64) -> bool {
        (word >> self.sign_bit()) & 1 == 1
    }
}

#[cfg(test)]
#[expect(
    clippy::unwrap_used,
    clippy::indexing_slicing,
    reason = "test assertions panic on failure"
)]
mod tests;
