#[cfg(test)]
use super::scalar::PointerScalar;
#[cfg(test)]
use super::PointerFactor;
use super::{AuxRead, MirrorCertificate};
use super::{PointerError, PointerLayout};
#[cfg(test)]
use jolt_field::F128;
#[cfg(test)]
use jolt_field::{One, Zero};
#[cfg(test)]
use thiserror::Error;

#[cfg(test)]
#[derive(Debug, Error)]
pub(crate) enum PortPointerError {
    #[error(
        "port length {words} does not fit a lane cube of {lane_bits} bits in a {address_bits}-bit RAM domain"
    )]
    Capacity {
        words: usize,
        lane_bits: usize,
        address_bits: usize,
    },
    #[error(transparent)]
    Pointer(#[from] PointerError),
}

#[cfg(test)]
pub(crate) struct ShiftedValue {
    pub(crate) equality: F128,
    /// The last active word's overflow value, independent of the queried lane.
    pub(crate) last_word_overflow: F128,
}

/// The RAM access head and its independent last-word bound.
/// A zero equality head alone cannot distinguish overflow from a missed address.
#[cfg(test)]
pub(crate) struct ShiftedPointer {
    pub(crate) head: PointerFactor,
    /// The bound on the last active word, independent of the queried lane.
    pub(crate) last_word_overflow: PointerScalar,
}

#[cfg(test)]
impl ShiftedPointer {
    /// `lane` contains the low coordinates of this port's local capacity.
    /// The member applies its active-lane mask separately on the whole family cube.
    pub(crate) fn new(
        layout: &PointerLayout,
        address: &[F128],
        lane: &[F128],
        words: usize,
    ) -> Result<Self, PortPointerError> {
        if lane.len() > layout.bits() || words == 0 || words > 1 << lane.len() {
            return Err(PortPointerError::Capacity {
                words,
                lane_bits: lane.len(),
                address_bits: layout.bits(),
            });
        }
        Ok(Self {
            head: PointerFactor::compile(layout, address, lane)?,
            last_word_overflow: PointerScalar::bounds(layout, words - 1)?,
        })
    }

    /// The port member checks the last-word overflow residual independently of equality.
    #[cfg(test)]
    pub(crate) fn evaluate(
        &self,
        head: &[F128],
        bound: &[F128],
    ) -> Result<ShiftedValue, PointerError> {
        Ok(ShiftedValue {
            equality: self.head.evaluate(head)?,
            last_word_overflow: super::scalar::tests::evaluate(
                &self.last_word_overflow,
                bound,
                F128::zero(),
                F128::one(),
            )?,
        })
    }
}
/// One kept entry `incoming → outgoing` of chunk `chunk`'s carry matrix in a
/// shifted head, read by the factor's read `read`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct HeadEntry {
    pub(crate) chunk: usize,
    pub(crate) incoming: usize,
    pub(crate) outgoing: usize,
    pub(crate) read: usize,
}
impl MirrorCertificate {
    /// The piece of `G` on the layout columns `holds` accepts: every chunk's
    /// part restricted to them, with each chunk's constant on the piece holding
    /// its first column.
    pub(crate) fn padding_piece(
        &self,
        layout: &PointerLayout,
        holds: impl Fn(usize) -> bool,
    ) -> Result<AuxRead, PointerError> {
        let mut piece = AuxRead::zero(layout);
        for (chunk, beta) in layout.chunks().iter().zip(&self.coefficients) {
            piece.add_padding(layout, chunk, beta.padding, &holds)?;
        }
        Ok(piece)
    }
}
