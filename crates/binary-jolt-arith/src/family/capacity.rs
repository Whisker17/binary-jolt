//! Epoch-1 record declarations, storage geometry and cycle charges.

mod entries;
mod maps;
mod slots;
mod table;
#[cfg(any(test, feature = "test-utils"))]
pub mod vectors;

pub use entries::{RecordEntries, RecordEntry, RecordType, StatementWords};
pub use maps::{Live, Reserved};
pub use slots::{BitPiece, SlotSpan, SlotSpans};
pub(crate) use table::{piece_exponents, pieces};
pub use table::{RecordPiece, RecordTable};

use crate::TraceExponent;
use thiserror::Error;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Error)]
pub enum CapacityError {
    #[error("a present record type needs a positive capacity")]
    Zero,
    #[error("record count {count} exceeds capacity {capacity}")]
    Count { capacity: u32, count: u32 },
    #[error("each public class and no Keccak partition must carry a live count")]
    CountKind,
    #[error("record IDs must be strictly increasing")]
    Order,
    #[error("record capacities differ from the reserved shape")]
    ShapeMismatch,
    #[error("invalid record geometry")]
    InvalidGeometry,
    #[error("record size overflows its representation")]
    Overflow,
    #[error("declared capacities require {charge} cycles, exceeding {cycles}")]
    Cycles { charge: u64, cycles: u64 },
}

pub fn check_capacity(capacity: u32, count: u32) -> Result<(), CapacityError> {
    if capacity == 0 {
        return Err(CapacityError::Zero);
    }
    if count > capacity {
        return Err(CapacityError::Count { capacity, count });
    }
    Ok(())
}

/// Prover rounding. Zero omits the type. Below the first step, round to a power of two.
pub fn ladder_k(k: u8, count: u32) -> Result<u32, CapacityError> {
    let Some(log) = count.checked_ilog2() else {
        return Ok(0);
    };
    let shift = log.saturating_sub(u32::from(k));
    if shift == 0 {
        count.checked_next_power_of_two()
    } else {
        count.checked_next_multiple_of(1 << shift)
    }
    .ok_or(CapacityError::Overflow)
}

/// Maximum popcount of any live count up to this capacity, including absence.
pub fn tile_charge(capacity: u32) -> u32 {
    capacity
        .count_ones()
        .max(capacity.checked_ilog2().unwrap_or(0))
}

/// Every record costs one cycle, including each Keccak call.
/// The 68 u32 capacities sum in u64. Joint admission still checks the layout.
pub fn capacity_charge(
    entries: &RecordEntries,
    trace: TraceExponent,
) -> Result<u64, CapacityError> {
    let charge = entries.iter().map(|e| u64::from(e.capacity())).sum();
    let cycles = 1u64 << trace.get();
    if charge > cycles {
        return Err(CapacityError::Cycles { charge, cycles });
    }
    Ok(charge)
}

/// Log sizes of the aligned spans that hold `count` items, widest first: one
/// span per set bit, so nothing pads to a power of two.
pub fn spans(count: u64) -> impl Iterator<Item = u32> {
    let mut rest = count;
    std::iter::from_fn(move || {
        let bit = u64::BITS
            .checked_sub(rest.leading_zeros())?
            .checked_sub(1)?;
        rest ^= 1 << bit;
        Some(bit)
    })
}

/// `(first, log size)` of each span of `spans(count)`, widest first.
pub fn ranges(count: u64) -> impl Iterator<Item = (u64, u32)> {
    spans(count).scan(0, |first, log| {
        let start = *first;
        *first += 1 << log;
        Some((start, log))
    })
}

#[cfg(test)]
#[expect(clippy::unwrap_used, reason = "fixed capacity examples are valid")]
mod tests;
