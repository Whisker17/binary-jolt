//! Typed failures of witness construction and proving.
use binary_jolt_arith::{BytecodeError, CycleError, LayoutError, WitnessError};
use binary_jolt_keccak::Error as KeccakReductionError;
use binary_jolt_kernels::memory::ports::{RamPortError, RamPortId};
use binary_jolt_kernels::source::trace::BytecodeViewError;
use binary_jolt_kernels::BinaryJoltKernelError;
use binary_jolt_verifier::admission::descriptor::DomainError;
use binary_jolt_verifier::advice::AdviceError;
use binary_jolt_verifier::bitz::prime::PrimeError;
use binary_jolt_verifier::error::BinaryJoltVerifierError;
use binary_jolt_verifier::grinding::GrindingError;
use binary_jolt_verifier::points::PointsError;
use binary_jolt_verifier::stages::link::keccak_port::KeccakPortError;
use common::jolt_device::MemoryLayoutError;
use jolt_field::F128;
use jolt_prover::ProverError;
use std::collections::TryReserveError;
use std::convert::Infallible;
use std::error::Error as StdError;
use thiserror::Error;

/// The pre-state fact that disagrees with the witness replay.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FactField {
    /// First source-register read.
    Rs1Value,
    /// Second source-register read.
    Rs2Value,
    /// Destination-register pre-value.
    RdPreValue,
    /// RAM pre-word on a cycle with an access.
    RamPreValue,
}

/// The replay stream named by a precompile admission error.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PrecompileStream {
    Gf,
    Carryless,
    KeccakCall,
    KeccakLane,
    BigintCall,
    BigintLane,
    Advice,
}

/// A retained precompile position stream disagrees with the replay.
#[derive(Debug, Error, PartialEq, Eq)]
pub enum PrecompileReplayError {
    #[error("host replay did not retain precompile positions")]
    Missing,
    #[error("{stream:?} replay cycle {cycle} does not follow {previous} in strict order")]
    Order {
        stream: PrecompileStream,
        previous: usize,
        cycle: usize,
    },
    #[error("replay counted {expected} {stream:?} rows but retained {found} positions")]
    Coverage {
        stream: PrecompileStream,
        expected: usize,
        found: usize,
    },
    #[error("{stream:?} replay position at cycle {cycle} does not match the fetched bytecode")]
    Row {
        stream: PrecompileStream,
        cycle: usize,
    },
}

/// An honest execution needs more than its registration admits. Unlike an invalid
/// proof, a smaller statement or more chunks can remove it.
#[derive(Clone, Copy, Debug, Error, PartialEq, Eq)]
pub enum CapacityError {
    #[error("the request exceeds the registration's {0} cap")]
    Resource(&'static str),
    #[error("the complete operation at fact {fact} of chunk {chunk} does not fit an empty chunk")]
    Operation { chunk: usize, fact: usize },
    #[error("the execution needs more than its {chunks}-chunk horizon")]
    Horizon { chunks: u32 },
    #[error("no integer plan admits the records of chunk {chunk}")]
    Plan { chunk: usize },
    #[error("the compiled geometry of chunk {chunk} exceeds the registration's native policy")]
    Geometry { chunk: usize },
    #[error("building chunk {chunk} needs {bytes} host bytes, above the {limit}-byte limit")]
    Memory {
        chunk: usize,
        bytes: u64,
        limit: u64,
    },
    #[error("the proof of chunk {chunk} exceeds a verifier wire bound")]
    Proof { chunk: usize },
    #[error("the proof of chunk {chunk} can need {bytes} bytes, above the {limit}-byte wire cap")]
    ProofBytes {
        chunk: usize,
        bytes: u64,
        limit: u64,
    },
}

#[derive(Debug, Error)]
pub enum BinaryJoltProverError {
    #[error("honest execution exceeds capacity: {0}")]
    Capacity(#[from] CapacityError),
    #[error(transparent)]
    Advice(#[from] AdviceError),
    #[error("integer proving failed: {0}")]
    Integer(#[source] Box<dyn StdError + Send + Sync>),
    /// A device backend's batch failed after it advanced the transcript.
    #[error("the device backend failed: {0}")]
    Device(#[source] Box<dyn StdError + Send + Sync>),
    #[error(transparent)]
    IntegerPrime(#[from] PrimeError),
    #[error(transparent)]
    PrecompileReplay(#[from] PrecompileReplayError),
    #[error(transparent)]
    KeccakReduction(#[from] KeccakReductionError),
    #[error(transparent)]
    KeccakPort(#[from] KeccakPortError),
    #[error(transparent)]
    Grinding(#[from] GrindingError),
    #[error(transparent)]
    Points(#[from] PointsError),
    #[error(transparent)]
    Prover(#[from] ProverError<F128>),
    #[error(transparent)]
    Verifier(BinaryJoltVerifierError),
    #[error(transparent)]
    Cycle(#[from] CycleError),
    #[error(transparent)]
    Witness(#[from] WitnessError),
    #[error(transparent)]
    Layout(#[from] LayoutError),
    #[error(transparent)]
    Bytecode(#[from] BytecodeError),
    #[error(transparent)]
    MemoryLayout(#[from] MemoryLayoutError),
    #[error(
        "witness has {bits} bit rows and {words} word rows, expected {expected} rows in each table"
    )]
    RowCount {
        expected: usize,
        bits: usize,
        words: usize,
    },
    #[error("cycle {cycle} selects an invalid bytecode index {index}")]
    InvalidBytecode { cycle: usize, index: u64 },
    #[error("cycle {cycle} has multiple stored indicators in chunk {start}")]
    MultipleIndicators { cycle: usize, start: u16 },
    #[error("initial RAM is not canonical at word index {index}")]
    InitialRam { index: u64 },
    #[error(transparent)]
    RamPort(#[from] RamPortError),
    #[error("port origin at cycle {cycle} has a nonzero native RAM increment {increment:#x}")]
    RamPortNativeStore { cycle: usize, increment: u64 },
    #[error("port word {id:?} at cycle {cycle} reads {expected:#x}, supplied {found:#x}")]
    RamPortPreValue {
        cycle: usize,
        id: RamPortId,
        expected: u64,
        found: u64,
    },
    #[error("register selector {register} is outside the register table")]
    Register { register: u8 },
    #[error("synthetic witness requires a bytecode row with a variant")]
    EmptyBytecode,
    #[error("synthetic witness has no admissible ordinary store address")]
    StoreAddress,
    #[error("synthetic trace exponent {log_T} cannot be represented")]
    TraceDimension { log_T: usize },
    #[error("commitment scheme failed: {0}")]
    Scheme(#[source] Box<dyn StdError + Send + Sync>),
    #[error("RAM allocation for exponent {log_K_ram} failed: {source}")]
    RamAllocation {
        log_K_ram: usize,
        source: TryReserveError,
    },
    #[error("cycle {cycle} fact {field:?} differs: expected {expected}, found {found}")]
    FactMismatch {
        cycle: usize,
        field: FactField,
        expected: u64,
        found: u64,
    },
    #[error("witness layout differs from the checked layout")]
    OutputLayoutMismatch,
    #[error("public I/O word {index} differs: expected {expected}, found {found}")]
    OutputMismatch {
        index: u64,
        expected: u64,
        found: u64,
    },
    #[error("final RAM has {found} words, expected {expected}")]
    FinalRamLength { expected: usize, found: usize },
    #[error("a constructor's new witness buffer is already shared")]
    SharedBuffer,
    #[error("RAM view with {words} words and {cycles} cycles cannot be represented on this host")]
    RamViewSize { words: usize, cycles: usize },
    #[error("RAM view allocation for {words} words and {cycles} cycles failed: {source}")]
    RamViewAllocation {
        words: usize,
        cycles: usize,
        source: TryReserveError,
    },
    #[error("store at cycle {cycle} selects RAM word {index} outside the RAM domain")]
    StoreRam { cycle: usize, index: u64 },
    #[error("RAM exponent {log_K_ram} cannot be represented on this host")]
    RamDimension { log_K_ram: usize },
    #[error("witness initial RAM differs from the checked initial RAM")]
    InitialRamMismatch,
    #[error("snapshot dimensions omit nonzero witness RAM or disagree with the address point")]
    SnapshotWitnessMismatch,
    #[error("batch {batch} failed: {source}")]
    Batch {
        batch: &'static str,
        #[source]
        source: Box<BinaryJoltProverError>,
    },
    #[error("cycle {cycle} is absent from a witness table of {rows} rows")]
    CycleIndex { cycle: usize, rows: usize },
    #[error("this prover entry point does not support a trace with {log_sheets} sheet variables")]
    UnsupportedTraceWidth { log_sheets: usize },
    #[error("binary kernel failure: {0}")]
    Kernel(#[from] BinaryJoltKernelError),
    #[error(transparent)]
    BytecodeView(#[from] BytecodeViewError<Infallible>),
    /// A proof's error whose finalization then failed to settle what the proof
    /// held on a device: `original` is the proof's error and its source,
    /// `cleanup` the first settlement failure `original` does not report.
    #[error("{original}; cleanup failed: {cleanup}")]
    Cleanup {
        #[source]
        original: Box<BinaryJoltProverError>,
        cleanup: Box<BinaryJoltProverError>,
    },
    #[error("initial register file has invalid width or nonzero x0")]
    InitialRegisters,
    #[error("prover worker panicked during {stage}")]
    WorkerPanic { stage: &'static str },
}

/// The prover checks only its own statement and honest header, so a registration
/// resource refusal there is a capacity limit, never an invalid proof.
impl From<BinaryJoltVerifierError> for BinaryJoltProverError {
    fn from(error: BinaryJoltVerifierError) -> Self {
        match error {
            BinaryJoltVerifierError::Descriptor(DomainError::Resource(name))
            | BinaryJoltVerifierError::InvalidHeader(DomainError::Resource(name)) => {
                Self::Capacity(CapacityError::Resource(name))
            }
            error => Self::Verifier(error),
        }
    }
}

impl BinaryJoltProverError {
    pub(crate) fn in_batch(self, batch: &'static str) -> Self {
        Self::Batch {
            batch,
            source: Box::new(self),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{BinaryJoltProverError, BinaryJoltVerifierError, CapacityError, DomainError};
    use binary_jolt_kernels::memory::MemoryError;
    use binary_jolt_kernels::BinaryJoltKernelError;
    use jolt_field::F128;
    use jolt_kernels::KernelError;
    use jolt_prover::ProverError;
    use jolt_sumcheck::SumcheckError;
    use std::error::Error as StdError;
    use std::iter::successors;

    fn umbrella() -> BinaryJoltKernelError {
        BinaryJoltKernelError::from(MemoryError::InUse { handles: 2 })
    }

    /// Whether the chain ends umbrella -> leaf, whatever transparent wrappers precede them.
    fn ends_in_umbrella_then_leaf(error: &BinaryJoltProverError) -> bool {
        let chain: Vec<_> = successors(Some(error as &(dyn StdError + 'static)), |&error| {
            error.source()
        })
        .collect();
        matches!(
            chain[chain.len().saturating_sub(2)..],
            [umbrella, leaf]
                if umbrella.is::<BinaryJoltKernelError>()
                    && leaf.downcast_ref::<MemoryError>() == Some(&MemoryError::InUse { handles: 2 })
        )
    }

    #[test]
    fn kernel_failures_reach_their_leaf_through_direct_and_nested_paths() {
        let direct = BinaryJoltProverError::from(umbrella());
        assert!(
            matches!(
                direct,
                BinaryJoltProverError::Kernel(BinaryJoltKernelError::Memory(MemoryError::InUse {
                    handles: 2
                }))
            ),
            "{direct:?}"
        );
        assert!(ends_in_umbrella_then_leaf(&direct), "{direct:?}");
        let kernel =
            BinaryJoltProverError::from(ProverError::from(KernelError::<F128>::from(umbrella())));
        assert!(
            matches!(
                kernel,
                BinaryJoltProverError::Prover(ProverError::Kernel(KernelError::Backend { .. }))
            ),
            "{kernel:?}"
        );
        assert!(ends_in_umbrella_then_leaf(&kernel), "{kernel:?}");
        let sumcheck =
            BinaryJoltProverError::from(ProverError::from(SumcheckError::<F128>::from(umbrella())))
                .in_batch("memory.read");
        assert!(
            matches!(
                &sumcheck,
                BinaryJoltProverError::Batch { batch: "memory.read", source }
                    if matches!(
                        **source,
                        BinaryJoltProverError::Prover(ProverError::Sumcheck(
                            SumcheckError::Backend { .. }
                        ))
                    )
            ),
            "{sumcheck:?}"
        );
        assert!(ends_in_umbrella_then_leaf(&sumcheck), "{sumcheck:?}");
        let cleaned = BinaryJoltProverError::Cleanup {
            original: Box::new(sumcheck),
            cleanup: Box::new(BinaryJoltProverError::InitialRamMismatch),
        };
        assert!(ends_in_umbrella_then_leaf(&cleaned), "{cleaned:?}");
        assert!(
            matches!(
                &cleaned,
                BinaryJoltProverError::Cleanup { cleanup, .. }
                    if matches!(**cleanup, BinaryJoltProverError::InitialRamMismatch)
            ),
            "{cleaned:?}"
        );
    }

    #[test]
    fn resource_refusals_are_capacity_and_malformed_headers_stay_verifier_errors() {
        for error in [
            BinaryJoltVerifierError::Descriptor(DomainError::Resource("public I/O words")),
            BinaryJoltVerifierError::InvalidHeader(DomainError::Resource("M records")),
        ] {
            assert!(matches!(
                BinaryJoltProverError::from(error),
                BinaryJoltProverError::Capacity(CapacityError::Resource(_))
            ));
        }
        assert!(matches!(
            BinaryJoltProverError::from(BinaryJoltVerifierError::InvalidHeader(
                DomainError::Declarations
            )),
            BinaryJoltProverError::Verifier(BinaryJoltVerifierError::InvalidHeader(
                DomainError::Declarations
            ))
        ));
    }
}
