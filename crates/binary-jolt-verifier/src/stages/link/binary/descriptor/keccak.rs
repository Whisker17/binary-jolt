//! Keccak planner geometry and native opening coordinates.

use super::PointerChunk;
use binary_jolt_arith::layout::balanced_widths;
use binary_jolt_arith::FamilyKind;
use std::ops::Range;
use thiserror::Error;
const WORD_VARIABLES: usize = 6;
const SLOT_VARIABLES: usize = 5;
const GROUP_VARIABLES: usize = 7;
#[derive(Clone, Debug, PartialEq, Eq, Error)]
pub enum KeccakDescriptorError {
    #[error("Keccak call exponent {records} exceeds 32")]
    Records { records: usize },
    #[error("Keccak cycle exponent {bits} is outside 1..=32")]
    Pointer { bits: usize },
    #[error("Keccak vector has {actual} entries, expected {expected}")]
    Dimension { expected: usize, actual: usize },
}
pub use binary_jolt_arith::KeccakPort;
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum KeccakView {
    S0 = 0,
    S12 = 1,
    Output = 2,
    Message = 3,
}
impl KeccakView {
    pub const ALL: [Self; 4] = [Self::S0, Self::S12, Self::Output, Self::Message];
    pub fn index(self) -> usize {
        self as usize
    }
}
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct KeccakPointerLayout {
    bits: usize,
    chunks: Vec<PointerChunk>,
    blocks: Vec<Range<usize>>,
    indicators: usize,
}
impl KeccakPointerLayout {
    pub fn new(bits: usize) -> Result<Self, KeccakDescriptorError> {
        if !(1..=32).contains(&bits) {
            return Err(KeccakDescriptorError::Pointer { bits });
        }
        let count = bits.div_ceil(5);
        let mut bit = 0;
        let mut column = 0;
        let mut chunks = Vec::with_capacity(count);
        for width in balanced_widths(bits, count).ok_or(KeccakDescriptorError::Pointer { bits })? {
            let width = usize::from(width);
            let end = column + (1 << width);
            chunks.push(PointerChunk {
                bits: bit..bit + width,
                columns: column..end,
            });
            bit += width;
            column = end;
        }
        let indicators = column;
        let mut blocks = Vec::new();
        column = 0;
        while column < indicators {
            let width = 1 << (indicators - column).ilog2();
            blocks.push(column..column + width);
            column += width;
        }
        Ok(Self {
            bits,
            chunks,
            blocks,
            indicators,
        })
    }
    pub fn bits(&self) -> usize {
        self.bits
    }
    pub fn chunks(&self) -> &[PointerChunk] {
        &self.chunks
    }
    pub fn blocks(&self) -> &[Range<usize>] {
        &self.blocks
    }
    pub fn indicators(&self) -> usize {
        self.indicators
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct KeccakRecordShape {
    records: usize,
    pointer: KeccakPointerLayout,
}
impl KeccakRecordShape {
    /// Minimum native batch exponent, independent of the local domain.
    pub const MIN_RECORDS: usize = FamilyKind::Keccak.spec().records.n_min() as usize;
    pub const MAX_RECORDS: usize = 32;
    pub const GKR_DEPTH: usize = 12;
    /// A present partition has local exponent zero when its capacity is one.
    pub fn new(records: usize, log_T: usize) -> Result<Self, KeccakDescriptorError> {
        if records > Self::MAX_RECORDS {
            return Err(KeccakDescriptorError::Records { records });
        }
        Ok(Self {
            records,
            pointer: KeccakPointerLayout::new(log_T)?,
        })
    }
    pub fn records(&self) -> usize {
        self.records
    }
    pub fn pointer(&self) -> &KeccakPointerLayout {
        &self.pointer
    }
    /// Segment exponents used by planner admission.
    pub fn segments(&self) -> Vec<u32> {
        let mut segments =
            vec![(self.records + WORD_VARIABLES + SLOT_VARIABLES) as u32; KeccakView::ALL.len()];
        for _ in KeccakPort::ALL {
            segments.extend(self.pointer.blocks().iter().map(|columns| {
                (self.records + SLOT_VARIABLES + columns.len().ilog2() as usize) as u32
            }));
        }
        segments.push((self.records + GROUP_VARIABLES) as u32);
        segments
    }
}

mod shard;

#[cfg(test)]
#[expect(
    clippy::unwrap_used,
    reason = "literal independent physical-coordinate and frozen-vector assertions"
)]
mod tests;
