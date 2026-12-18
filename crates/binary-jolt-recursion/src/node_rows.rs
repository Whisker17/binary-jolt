//! Trace sizing shared by the recursion node provers in `binary-jolt-recursion` and the census.
#![expect(non_snake_case, reason = "dimension names follow the cycle layout")]

use binary_jolt_arith::{padded_len, BitsRow, Bytecode, CycleFacts};
use binary_jolt_isa::SourceTraceRow;
use binary_jolt_kernels::source::layout::TraceLayout;
use binary_jolt_trace::Execution;
use binary_jolt_verifier::{
    advice::AdviceRegion, join::union::NODE_TRACE_MAX_LOG, key::ProgramMetadata,
};
use common::{constants::RAM_START_ADDRESS, jolt_device::MemoryLayout};
use std::{
    error::Error,
    fmt::{Display, Formatter, Result as FmtResult},
};

/// Host memory the CPU node prover may spend on trace collection through the witness.
pub const HOST_BYTES: u64 = 48_u64 << 30;

/// Rows a node trace may reach on any prover.
pub(crate) const TRACE_CAP: usize = 1 << NODE_TRACE_MAX_LOG;

/// Bytes one padded row costs from source collection through the CPU witness.
pub const fn bytes_per_row() -> u64 {
    (size_of::<SourceTraceRow>()
        + size_of::<CycleFacts>()
        + size_of::<BitsRow>()
        + TraceLayout::TRACE_WORDS * size_of::<u64>()
        + size_of::<u128>()) as u64
}

/// [`TRACE_CAP`], lowered so that the CPU collection model fits in [`HOST_BYTES`].
pub fn host_row_cap() -> usize {
    usize::try_from(HOST_BYTES / bytes_per_row()).map_or(TRACE_CAP, |rows| rows.min(TRACE_CAP))
}

#[derive(Debug, PartialEq, Eq)]
pub enum NodeRowsError {
    Overflow,
    AboveShape { log_T: u8, largest: u8 },
    AboveCap { rows: usize, cap: usize },
    NoStall { pc: u64 },
}

impl Display for NodeRowsError {
    fn fmt(&self, f: &mut Formatter<'_>) -> FmtResult {
        match self {
            Self::Overflow => write!(f, "node trace length overflows"),
            Self::AboveShape { log_T, largest } => write!(
                f,
                "node trace needs T{log_T}, above the largest accepted T{largest}"
            ),
            Self::AboveCap { rows, cap } => {
                write!(
                    f,
                    "node trace of {rows} padded rows exceeds the {cap}-row cap"
                )
            }
            Self::NoStall { pc } => write!(f, "node trace ends at {pc:#x}, not at a halt"),
        }
    }
}

impl Error for NodeRowsError {}

/// The smallest power of two that fits the execution and both row limits.
pub fn node_exponent(expanded_rows: usize, row_cap: usize) -> Result<u8, NodeRowsError> {
    let rows = padded_len(expanded_rows).ok_or(NodeRowsError::Overflow)?;
    let log_T = u8::try_from(rows.ilog2()).map_err(|_| NodeRowsError::Overflow)?;
    if log_T > NODE_TRACE_MAX_LOG {
        return Err(NodeRowsError::AboveShape {
            log_T,
            largest: NODE_TRACE_MAX_LOG,
        });
    }
    if rows > row_cap {
        return Err(NodeRowsError::AboveCap { rows, cap: row_cap });
    }
    Ok(log_T)
}

/// Cover the accessed words, committed image and full supplied advice.
pub fn ram_exponent(
    layout: &MemoryLayout,
    metadata: &ProgramMetadata,
    region: AdviceRegion,
    highest: Option<u64>,
) -> Result<u8, NodeRowsError> {
    let high = highest.unwrap_or(RAM_START_ADDRESS).max(RAM_START_ADDRESS);
    let words = layout
        .remapped_word_address(high)
        .map_err(|_| NodeRowsError::Overflow)?
        .checked_add(1)
        .ok_or(NodeRowsError::Overflow)?
        .max(metadata.image_start + (1_u64 << metadata.geometry.log_image_words()))
        .max(region.start_word() + region.byte_length().div_ceil(8))
        .max(1 << metadata.profile.configuration().min_log_ram());
    let size = words
        .checked_next_power_of_two()
        .ok_or(NodeRowsError::Overflow)?;
    u8::try_from(size.ilog2()).map_err(|_| NodeRowsError::Overflow)
}

/// Appends the adapter's stall row until `execution` has `2^log_T` rows. The stall names only
/// `x0` and touches no RAM, so RAM size and Keccak records do not change. A longer execution is
/// left for the caller's length check.
// The better home is a minimum exponent in `binary_jolt_trace::adapt_with_keccak_records`.
pub fn pad_execution(
    execution: &mut Execution,
    bytecode: &Bytecode,
    log_T: u8,
) -> Result<(), NodeRowsError> {
    let rows = padded_rows(log_T)?;
    if rows > TRACE_CAP {
        return Err(NodeRowsError::AboveCap {
            rows,
            cap: TRACE_CAP,
        });
    }
    if let Some(missing) = rows.checked_sub(execution.facts.len()).filter(|&n| n > 0) {
        let pc = execution.final_pc();
        let stall = CycleFacts::stall(bytecode, pc).ok_or(NodeRowsError::NoStall { pc })?;
        execution.facts.reserve_exact(missing);
        execution.facts.extend(std::iter::repeat_n(stall, missing));
    }
    Ok(())
}

fn padded_rows(log_T: u8) -> Result<usize, NodeRowsError> {
    1_usize
        .checked_shl(u32::from(log_T))
        .ok_or(NodeRowsError::Overflow)
}
