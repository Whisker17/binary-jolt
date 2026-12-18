//! Family execution inputs, binary records and shared storage geometry.

pub mod binary;
pub mod capacity;
pub mod catalogue;
pub mod dyadic_tiles;
pub mod planner;
pub mod pointer;
pub mod segments;
pub(crate) mod unified_layout;
#[cfg(feature = "test-utils")]
pub mod work;

use crate::bytecode::{BytecodeRow, Mode};
use crate::cycle::CycleFacts;
use pointer::PointerError;
use thiserror::Error;

/// A trace, mode or capacity from which no family record can be built.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Error)]
pub enum FamilyError {
    #[error("cycle {cycle} names bytecode index {bytecode_index} outside the bytecode table")]
    BytecodeIndex { cycle: u64, bytecode_index: u32 },
    #[error("mode {mode:?} is not an RV64M flavour of this family")]
    Mode { mode: Mode },
    #[error(transparent)]
    Pointer(#[from] PointerError),
    #[error("{records} records exceed the capacity 2^{log_capacity}")]
    Capacity { records: usize, log_capacity: u32 },
}

/// An executed RV64M `ADVICE` row: its cycle, mode and source words.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Call {
    pub cycle: u64,
    pub mode: Mode,
    pub rs1_value: u64,
    pub rs2_value: u64,
}

/// The RV64M calls of a trace: every cycle whose bytecode row carries an
/// RV64M mode. Lowering gives a mode only to `ADVICE`
/// rows, so a call with `rd = x0` (a `NOOP` row) is not a call.
pub fn calls(rows: &[BytecodeRow], facts: &[CycleFacts]) -> Result<Vec<Call>, FamilyError> {
    let mut out = Vec::new();
    for (cycle, fact) in (0u64..).zip(facts) {
        let row = rows
            .get(fact.bytecode_index as usize)
            .ok_or(FamilyError::BytecodeIndex {
                cycle,
                bytecode_index: fact.bytecode_index,
            })?;
        if let Some(mode @ Mode::Mul(_)) = row.mode {
            out.push(Call {
                cycle,
                mode,
                rs1_value: fact.rs1_value,
                rs2_value: fact.rs2_value,
            });
        }
    }
    Ok(out)
}

/// Pads `records` with `padding` to exactly `2^log_capacity` records.
pub fn pad<R: Clone>(
    mut records: Vec<R>,
    padding: &R,
    log_capacity: u32,
) -> Result<Vec<R>, FamilyError> {
    let capacity = 1usize
        .checked_shl(log_capacity)
        .filter(|&capacity| records.len() <= capacity)
        .ok_or(FamilyError::Capacity {
            records: records.len(),
            log_capacity,
        })?;
    records.resize(capacity, padding.clone());
    Ok(records)
}
