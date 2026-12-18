use binary_jolt_tracer::segment::SegmentError;
use binary_jolt_verifier::{error::BinaryJoltVerifierError, snapshot::SnapshotError};
use thiserror::Error;

use super::profile::EdgeRefusal;
use crate::error::{BinaryJoltProverError, CapacityError};

#[derive(Debug, Error)]
pub enum CutRefusal {
    #[error("chunk horizon {horizon} reached")]
    Horizon { horizon: u32 },
    #[error("no valid nonterminal boundary")]
    Boundary,
    #[error("RAM pin {pin} is below {floor}")]
    Pin { pin: u8, floor: u8 },
    #[error("the packed width exceeds the supported layout")]
    Width,
    #[error(transparent)]
    Check(EdgeRefusal),
}

#[derive(Debug, Error)]
pub enum ChunkingError {
    #[error("execution failed at row {row} in chunk {chunk} starting at {start}: {source}")]
    Execution {
        row: u64,
        chunk: usize,
        start: u64,
        source: Box<ChunkingError>,
    },
    #[error("no legal cut for chunk {chunk} over rows {start}..{end}: {cause}")]
    NoLegalCut {
        chunk: usize,
        start: usize,
        end: usize,
        cause: CutRefusal,
    },
    #[error("no run profile for trace exponent {log_T}")]
    NoRunProfile { log_T: u8 },
    #[error("run profile refused for Single ({single}) and continuation ({continuation:?})")]
    ProfileRefused {
        single: EdgeRefusal,
        continuation: Option<EdgeRefusal>,
    },
    #[error("fixed cut requires {expected} rows, got {actual}")]
    FixedLength { expected: usize, actual: usize },
    #[error("snapshot exponent {bits} exceeds cap {cap}")]
    SnapshotLimit { bits: u8, cap: u8 },
    #[error("fixed boundary refused at chunk {chunk}: {source}")]
    FixedBoundary {
        chunk: usize,
        source: Box<ChunkingError>,
    },
    #[error("chunking requires a supported execution and the continuation PAD option")]
    UnsupportedExecution,
    #[error("the trace or chunk dimensions are invalid")]
    Dimension,
    #[error("the final PC of a partial final chunk names no stall, or another stall was supplied")]
    Stall,
    #[error("RAM exponent {requested} for chunk {chunk} is smaller than {minimum}")]
    RamSize {
        chunk: usize,
        requested: u8,
        minimum: u8,
    },
    #[error("honest execution exceeds capacity: {0}")]
    Capacity(#[from] CapacityError),
    #[error(transparent)]
    Prover(BinaryJoltProverError),
    #[error(transparent)]
    Snapshot(#[from] SnapshotError),
    #[error("the host reports no available memory; set a chunk memory limit")]
    HostMemory,
    #[error("missing Zicclsm straddle event at cycle {cycle}")]
    MissingStraddle { cycle: usize },
    #[error("missing memory-call port event at cycle {cycle}")]
    MissingPort { cycle: usize },
    #[error("port event does not match the executed row at cycle {cycle}")]
    PortEvent { cycle: usize },
    #[error(transparent)]
    Source(#[from] SegmentError),
}

impl From<BinaryJoltProverError> for ChunkingError {
    fn from(error: BinaryJoltProverError) -> Self {
        match error {
            BinaryJoltProverError::Capacity(capacity) => Self::Capacity(capacity),
            error => Self::Prover(error),
        }
    }
}

impl From<BinaryJoltVerifierError> for ChunkingError {
    fn from(error: BinaryJoltVerifierError) -> Self {
        BinaryJoltProverError::from(error).into()
    }
}
