//! Keccak port records and their committed cells use the logical segments of
//! `KeccakSegment::ALL` and pack affine cycle and base pointers low chunk
//! first.

mod geometry;
pub mod link;
mod record;
mod shape;

pub use record::KeccakPortRecord;
pub(crate) use shape::PackedPointer;
pub use shape::{KeccakPortShape, KeccakSegment};

use super::pointer::PointerError as LayoutError;
use crate::stages::reduce::ports::PortError;
use binary_jolt_arith::family::pointer::PointerError;
use binary_jolt_arith::records::KeccakRecordError;
use thiserror::Error;

#[derive(Clone, Debug, PartialEq, Eq, Error)]
pub enum KeccakPortError {
    #[error("{calls} Keccak calls exceed 2^32 records")]
    Calls { calls: usize },
    #[error("record exponent {records} is outside the Keccak descriptor's range")]
    RecordExponent { records: usize },
    #[error("cannot allocate 2^{records} Keccak records")]
    RecordAllocation { records: usize },
    #[error("trace exponent {exponent} does not fit in 32 bits")]
    TraceExponent { exponent: usize },
    #[error("RAM chunk widths {layout:?} differ from the shape's base widths {shape:?}")]
    RamLayout { shape: Vec<u32>, layout: Vec<u32> },
    #[error(transparent)]
    Pointer(#[from] PointerError),
    #[error(transparent)]
    Layout(#[from] LayoutError),
    #[error(transparent)]
    Port(#[from] PortError),
    #[error("{actual} rectangles for {expected} allocator entries")]
    RectCount { expected: usize, actual: usize },
    #[error("segment {segment}'s rectangle differs from its allocator exponent")]
    RectSize { segment: usize },
    #[error(transparent)]
    Record(#[from] KeccakRecordError),
    #[error("cycle {cycle} is outside the cycle pointer")]
    Cycle { cycle: usize },
    #[error("port {port}'s words are not aligned RAM words in the base domain")]
    Base { port: usize },
    #[error("call {call}'s cycle does not follow the previous call's")]
    Unordered { call: usize },
    #[error("{calls} calls exceed {records} records")]
    Excess { calls: usize, records: usize },
    #[error("record {record} has a cell outside its segment")]
    Cell { record: u64 },
}

#[cfg(test)]
#[expect(
    clippy::unwrap_used,
    clippy::indexing_slicing,
    reason = "tests inspect literal valid fixtures and their malformed variants"
)]
pub(crate) mod tests;
