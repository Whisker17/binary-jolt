//! Public bytecode rows contain a validity bit, a 64-bit variant selector,
//! four 64-bit words, and three 32-bit register selectors: 417 bits.

#![expect(
    non_snake_case,
    reason = "layout sizing names follow protocol notation"
)]

mod call;
mod grid;
mod image;
mod lower;
mod mode;
mod row;
mod rv64m;
mod table;

pub use call::bigint_lane_tags;
pub use call::{MemoryCall, MemoryFamily};
pub use grid::{Grid, Stride, INSTRUCTION_BYTES};
pub use image::ImageBytecodeError;
pub use mode::{LoweringError, LoweringInstruction, Mode};
pub use row::{
    variant_code, BytecodeColumn, BytecodeRow, BytecodeRowError, LaneTag, BYTECODE_ROW_BITS,
};
pub use table::{ApertureError, BytecodeError};

use crate::Configuration;

#[path = "pad.rs"]
mod pad;

/// Public table padded with invalid rows to exactly `2^log_K_bytecode` rows.
#[derive(Debug, Clone)]
pub struct Bytecode {
    rows: Vec<BytecodeRow>,
    /// PC geometry: base, stride, extent and the `PAD` index.
    grid: Grid,
    log_K: usize,
    lowest_address: u64,
    configuration: Configuration,
    opcodes: Vec<(usize, u8)>,
}

#[cfg(test)]
#[expect(
    clippy::unwrap_used,
    clippy::indexing_slicing,
    reason = "tests require literal decoded fixtures to succeed"
)]
mod tests;

mod ports;
pub use ports::PortBytecode;
