//! Typed failures at the statement, proof, preprocessing and commitment boundaries.

use crate::admission::{bounds::ResourceError, descriptor::DomainError, AdmissionError};
use crate::advice::{AdviceError, AdvisedExecutionError};
use crate::bitz::bridge::weights::TermLimit;
use crate::bitz::front::FrontError;
use crate::format::FormatError;
use crate::{grinding::GrindingError, transcript::PayloadError};
use std::{convert::Infallible, error::Error as StdError};

use binary_jolt_arith::{
    BytecodeError, CodecError, Configuration, LayoutError, TraceExponentError,
};
use common::jolt_device::MemoryLayoutError;
use jolt_program::preprocess::RamDomainError;
use jolt_transcript::VerificationError;
use jolt_verifier::error::VerifierError;
use thiserror::Error;

#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum ProofDecodeError {
    #[error(transparent)]
    Format(#[from] FormatError),
    #[error(transparent)]
    Descriptor(#[from] DomainError),
    #[error("proof dimensions are outside the protocol domain")]
    Dimensions,
    #[error("proof encoding is truncated")]
    Truncated,
    #[error("proof length exceeds its remaining encoding")]
    Length,
    #[error("commitment scheme rejected its wire encoding")]
    Scheme,
    #[error("proof encoding has trailing bytes")]
    TrailingBytes,
    #[error("proof has an invalid round or value shape")]
    ProofShape,
    #[error("grinding difficulty {bits} exceeds the protocol cap")]
    GrindingDifficulty { bits: u32 },
    #[error("family plan admission failed: {0}")]
    Planner(#[from] AdmissionError),
    #[error(transparent)]
    Resource(#[from] ResourceError),
    #[error("record count bucket does not encode the live prefix ceiling")]
    RecordCountBucket,
    /// Not returned: a key missing from the leaf-shape table falls back to the computed shape.
    #[error(transparent)]
    TraceExponentTooLarge(#[from] TraceExponentError),
}

#[derive(Debug, Error)]
pub enum BinaryJoltVerifierError {
    #[error("invalid proof wire at byte {at}: {error}")]
    Wire {
        at: usize,
        #[source]
        error: ProofDecodeError,
    },
    #[error(transparent)]
    AdvisedExecution(#[from] AdvisedExecutionError),
    #[error(transparent)]
    Advice(#[from] AdviceError),
    #[error(transparent)]
    Descriptor(#[from] DomainError),
    /// The proof's record header fails the registration: an invalid proof, never a
    /// capacity limit of the verifier's own statement.
    #[error("invalid proof header: {0}")]
    InvalidHeader(#[source] DomainError),
    #[error(transparent)]
    Integer(#[from] FrontError),
    #[error(transparent)]
    PortTermLimit(#[from] TermLimit),
    #[error(transparent)]
    NativeTranscript(#[from] VerificationError),
    #[error(transparent)]
    Transcript(#[from] PayloadError),
    #[error(transparent)]
    Grinding(#[from] GrindingError),
    #[error("trace exponent must be positive")]
    TraceExponentZero,
    #[error(transparent)]
    TraceExponentTooLarge(#[from] TraceExponentError),
    #[error("RAM exponent {log_K_ram} is below the configuration minimum")]
    RamExponentTooSmall { log_K_ram: u8 },
    #[error("protocol layout is invalid: {0}")]
    Layout(#[source] LayoutError),
    #[error("RAM address range exceeds 2^64")]
    RamRangeOverflow,
    #[error("private advice must be empty")]
    AdviceNotEmpty,
    #[error("memory configuration is invalid: {0}")]
    MemoryLayout(#[source] MemoryLayoutError),
    #[error("memory layout is not its canonical construction")]
    NonCanonicalMemoryLayout,
    #[error("bytecode and memory layout have different lowest addresses")]
    LowestAddressMismatch,
    #[error("memory layout has no supported RAM bound: {0}")]
    RamBound(#[source] RamDomainError),
    #[error("RAM domain exceeds the memory layout bound")]
    RamTooLarge,
    #[error("public inputs exceed their memory region")]
    InputsTooLong,
    #[error("public outputs exceed their memory region")]
    OutputsTooLong,
    #[error("public I/O memory cannot be constructed: {0}")]
    PublicIo(#[source] MemoryLayoutError),
    #[error("public I/O word range exceeds the RAM domain")]
    IoRangeTooLarge,
    #[error("program image word {index} is inside the I/O range")]
    ImageInsideIo { index: u64 },
    #[error("program image aperture beginning at word {index} exceeds the RAM domain")]
    ImageOutsideRam { index: u64 },
    #[error(
        "program code [{pc_base:#x}, {pc_base:#x} + 4 * {extent}) is not inside the RAM domain"
    )]
    CodeOutsideRam { pc_base: u64, extent: u64 },
    #[error("final PC {final_pc} is not a multiple of four")]
    FinalPcMisaligned { final_pc: u64 },
    #[error("final successor PC {final_pc:#x} does not address a canonical state-preserving halt encoding")]
    FinalPcNotHalt { final_pc: u64 },
    #[error("final PC {final_pc} is below bytecode base {pc_base}")]
    FinalPcBelowBase { final_pc: u64, pc_base: u64 },
    #[error(
        "final PC {final_pc} is outside bytecode base {pc_base} with exponent {log_K_bytecode}"
    )]
    FinalPcPastRange {
        final_pc: u64,
        pc_base: u64,
        log_K_bytecode: usize,
    },
    #[error("final PC {final_pc} is outside text base {pc_base} with extent {extent}")]
    FinalPcPastExtent {
        final_pc: u64,
        pc_base: u64,
        extent: u64,
    },
    #[error("proof shape is invalid: {0}")]
    ProofShape(#[source] ProofDecodeError),
    #[error("proof decoding failed: {0}")]
    ProofDecode(#[from] ProofDecodeError),
    #[error("sumcheck verification failed: {0}")]
    Verifier(#[source] VerifierError),
    /// The batch's terminal equation rejects the proof: the reduced sumcheck claim
    /// disagrees with the native and hosted member outputs at the batch point.
    /// Malformed rounds, schedules or member lists fail as [`Self::Verifier`] instead.
    #[error("batch {batch} terminal check failed: the reduced claim disagrees with the outputs")]
    TerminalMismatch { batch: &'static str },
    #[error("commitment phase failed: {0}")]
    CommitPhase(#[source] Box<dyn StdError + Send + Sync>),
    #[error("Bits opening failed: {0}")]
    Opening(#[source] Box<dyn StdError + Send + Sync>),
    #[error("batch {batch} failed: {source}")]
    Batch {
        batch: &'static str,
        #[source]
        source: Box<BinaryJoltVerifierError>,
    },
    #[error("trace table row exponent {log_rows} exceeds the protocol limit")]
    RowExponentTooLarge { log_rows: usize },
    #[error("the proof declares {exponents} family size exponents for {families} key families")]
    FamilyExponentCount { families: usize, exponents: usize },
    #[error(
        "family {family} size exponent {exponent} is neither 0 nor 1 + n with n in the key's range"
    )]
    FamilyExponent { family: usize, exponent: u8 },
    #[error("family {family} is present, and its relations are not yet proved")]
    UnprovedFamily { family: usize },
    #[error("continuation block has an invalid shape")]
    ContinuationShape,
    #[error("continuation statement failed check C{check}")]
    ContinuationStatement { check: u8 },
    #[error("no certified continuation profile is available")]
    ContinuationUncertified,
    #[error("continuation chunks require execution join verification")]
    ContinuationRequiresJoin,
    #[error("snapshot exponent is outside the chunk RAM domain")]
    ContinuationSnapshotSize,
}

/// The protocol label of a generated batch type name, such as `spartan.outer`
/// for `SpartanLaneBatch`; `None` for any other stage name.
pub(crate) fn batch_label(stage: &str) -> Option<&'static str> {
    Some(match stage {
        "SpartanLaneBatch" => "spartan.outer",
        "RouterSlotsBatch" => "router.slots",
        "RouterCyclesBatch" => "router.cycles",
        "MemoryReadBatch" => "memory.read",
        "MemoryImageBatch" => "memory.image",
        "MemoryValueBatch" => "memory.value",
        "MemoryBytecodeBatch" => "memory.bytecode",
        "ReduceCyclesBatch" => "reduce.cycles",
        _ => return None,
    })
}

impl From<VerifierError> for BinaryJoltVerifierError {
    fn from(mut error: VerifierError) -> Self {
        if let VerifierError::StageClaimSumcheckFailed { stage, .. } = &mut error {
            if let Some(label) = batch_label(stage) {
                *stage = label.to_owned();
            }
        }
        Self::Verifier(error)
    }
}

impl BinaryJoltVerifierError {
    pub(crate) fn in_batch(self, batch: &'static str) -> Self {
        Self::Batch {
            batch,
            source: Box::new(self),
        }
    }
}

/// A key's dimensions, canonical encoding or scheme commit failed validation.
#[derive(Debug, PartialEq, Eq, Error)]
pub enum KeyError<E = Infallible> {
    #[error(transparent)]
    Format(#[from] FormatError),
    #[error(transparent)]
    Descriptor(#[from] DomainError),
    #[error("truncated program-key header")]
    HeaderLength,
    #[error("unsupported static profile")]
    Profile,
    #[error("unsupported bytecode exponent")]
    BytecodeDimension,
    #[error("image exponent is outside 2..=26")]
    ImageDimension,
    #[error("program PC base or entry is not four-byte aligned")]
    PcAlignment,
    #[error("program extent exceeds the bytecode aperture")]
    Extent,
    #[error("bytecode aperture exceeds the address space")]
    BaseOverflow,
    #[error("static key does not have the canonical geometry-fixed encoding")]
    StaticKeyLength,
    #[error("invalid continuation PAD placement or predecessor")]
    PadPredecessor,
    #[error("scheme rejected the static commit")]
    StaticCommit(#[source] E),
    #[error("family list differs from the configuration's families")]
    Families,
}

impl KeyError {
    /// Carries a scheme-independent validation error into a scheme's key result.
    pub fn with_scheme<E>(self) -> KeyError<E> {
        match self {
            Self::Descriptor(error) => KeyError::Descriptor(error),
            Self::Format(error) => KeyError::Format(error),
            Self::HeaderLength => KeyError::HeaderLength,
            Self::Profile => KeyError::Profile,
            Self::BytecodeDimension => KeyError::BytecodeDimension,
            Self::ImageDimension => KeyError::ImageDimension,
            Self::PcAlignment => KeyError::PcAlignment,
            Self::Extent => KeyError::Extent,
            Self::BaseOverflow => KeyError::BaseOverflow,
            Self::StaticKeyLength => KeyError::StaticKeyLength,
            Self::PadPredecessor => KeyError::PadPredecessor,
            Self::StaticCommit(never) => match never {},
            Self::Families => KeyError::Families,
        }
    }
}

impl From<FormatError> for BinaryJoltVerifierError {
    fn from(error: FormatError) -> Self {
        Self::ProofDecode(error.into())
    }
}

/// A program's bytecode or image is outside the protocol domain.
#[derive(Debug, PartialEq, Eq, Error)]
pub enum ProgramError {
    #[error("the bytecode view does not support {configuration}")]
    Configuration { configuration: Configuration },
    #[error("instruction family {family} is absent from the configuration")]
    AbsentFamily { family: u16 },
    #[error(transparent)]
    Bytecode(BytecodeError),
    #[error("static bytecode buffer has {actual} rows; expected at least {expected}")]
    StaticRows { expected: usize, actual: usize },
    #[error(transparent)]
    Codec(#[from] CodecError),
    #[error("image indices are not strictly increasing")]
    ImageOrder,
    #[error("image contains a zero word")]
    ImageZero,
    #[error("an absolute image byte address reaches or exceeds 2^64")]
    ImageAddressOverflow,
    #[error("empty image starts below the lowest address")]
    ImageStart,
    #[error("program allocation failed")]
    Allocation,
    #[error(transparent)]
    Key(#[from] KeyError),
}
