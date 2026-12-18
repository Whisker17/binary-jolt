use core::{
    error::Error,
    fmt::{Display, Formatter, Result as FmtResult},
};

#[cfg(feature = "image")]
use jolt_program::execution::TraceError;
use jolt_riscv::SourceInstructionKind;

/// Source execution setup errors and unsupported architectural transitions.
/// Fetch, instruction kind, alignment, device cells, text stores, and memory
/// bounds/permissions are checked in that order before the failing instruction
/// executes or touches memory; the text span is bounded before emulator setup.
/// After setup and before any row, both decode modes check initial RAM against
/// the decoded image everywhere, returning `ImageMismatch` at the lowest
/// differing address.
#[rustfmt::skip]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SourceTraceError {
    NonInvertibleBigint { pc: u64 },
    UnsupportedInstruction {
        pc: u64,
        kind: SourceInstructionKind,
    },
    PcOutsideProgram { pc: u64 },
    /// The run reached a fixed point other than a halt (`jolt.success` or `ebreak`), such as
    /// `jal x0, 0`.
    EndedWithoutHalt { pc: u64 },
    MisalignedAccess { pc: u64, address: u64, width: u8 },
    StoreToProgramText { pc: u64, address: u64 },
    ProgramTextTooLarge { span: u64 },
    /// The lowest address where the emulator's initial RAM differs from the
    /// decoded image. The last `memory_init` entry wins; absent image bytes and
    /// RAM outside its allocation count as zero. The source backend checks this
    /// on the emulator's memory at trace start, before any row, in either mode.
    /// This runtime check is not a constraint on a proof.
    ImageMismatch { address: u64 },
    /// A load or store the MMU's shared bounds and permissions rule rejects (including a store
    /// to input, advice or the stack canary), or whose doubleword the source backend cannot read.
    OutOfBounds { pc: u64, address: u64 },
}

impl Display for SourceTraceError {
    fn fmt(&self, f: &mut Formatter<'_>) -> FmtResult {
        match self {
            Self::NonInvertibleBigint { pc } => {
                write!(f, "Xbigint inverse at {pc:#x} has no result")
            }
            Self::UnsupportedInstruction { pc, kind } => {
                write!(f, "unsupported source instruction {kind:?} at {pc:#x}")
            }
            Self::PcOutsideProgram { pc } => write!(
                f,
                "source PC {pc:#x} is outside decoded program instructions"
            ),
            Self::EndedWithoutHalt { pc } => write!(
                f,
                "source run stopped at pc {pc:#x} without reaching a halt (jolt.success or ebreak)"
            ),
            Self::MisalignedAccess { pc, address, width } => write!(
                f,
                "misaligned source access at PC {pc:#x}: address {address:#x}, width {width}"
            ),
            Self::StoreToProgramText { pc, address } => write!(
                f,
                "source store at PC {pc:#x} overlaps program text at {address:#x}"
            ),
            Self::ProgramTextTooLarge { span } => write!(
                f,
                "source program text span {span} bytes exceeds the slot table limit"
            ),
            Self::ImageMismatch { address } => write!(
                f,
                "source initial RAM differs from the decoded image at {address:#x}"
            ),
            Self::OutOfBounds { pc, address } => write!(
                f,
                "out-of-bounds source access at PC {pc:#x}: address {address:#x}"
            ),
        }
    }
}

impl Error for SourceTraceError {}

#[cfg(feature = "image")]
#[derive(Debug)]
pub enum SourceExecutionError {
    Trace(TraceError),
    Source(SourceTraceError),
}

#[cfg(feature = "image")]
impl From<TraceError> for SourceExecutionError {
    fn from(error: TraceError) -> Self {
        Self::Trace(error)
    }
}

#[cfg(feature = "image")]
impl From<SourceTraceError> for SourceExecutionError {
    fn from(error: SourceTraceError) -> Self {
        Self::Source(error)
    }
}

#[cfg(feature = "image")]
impl Display for SourceExecutionError {
    fn fmt(&self, f: &mut Formatter<'_>) -> FmtResult {
        match self {
            Self::Trace(error) => Display::fmt(error, f),
            Self::Source(error) => Display::fmt(error, f),
        }
    }
}

#[cfg(feature = "image")]
impl Error for SourceExecutionError {
    fn source(&self) -> Option<&(dyn Error + 'static)> {
        match self {
            Self::Trace(error) => Some(error),
            Self::Source(error) => Some(error),
        }
    }
}
