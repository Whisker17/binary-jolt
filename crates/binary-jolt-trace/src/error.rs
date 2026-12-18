use binary_jolt_arith::layout::MultipleIndicators;
use binary_jolt_arith::{BytecodeError, Configuration, LaneFailure, LayoutError, WitnessError};
use binary_jolt_isa::SourceExecutionError;
use common::jolt_device::MemoryLayoutError;
use jolt_program::ProgramError;
use thiserror::Error;

/// The stage that failed when checking a repeated stall fact.
#[derive(Debug, Error)]
pub enum StallCause {
    #[error(transparent)]
    Bits(#[from] WitnessError),
    #[error(transparent)]
    Row(#[from] LaneFailure),
    #[error(transparent)]
    Indicators(#[from] MultipleIndicators),
}

/// Decode, layout, identity and padding failures. Cycle errors name the earliest
/// failing absolute cycle regardless of parallel scheduling.
#[derive(Debug, Error)]
pub enum AdapterError {
    #[error("RV64I tracing does not support configuration {configuration}")]
    Configuration { configuration: Configuration },
    #[error(transparent)]
    Program(#[from] ProgramError),
    #[error(transparent)]
    Trace(#[from] SourceExecutionError),
    #[error(transparent)]
    MemoryLayout(#[from] MemoryLayoutError),
    #[error(transparent)]
    Bytecode(#[from] BytecodeError),
    #[error(transparent)]
    Layout(#[from] LayoutError),
    #[error("bytecode row {index} at {pc:#x} is invalid")]
    InvalidBytecodeRow { index: usize, pc: u64 },
    #[error("trace length {rows} cannot be padded on this platform")]
    TraceTooLarge { rows: usize },
    #[error("trace exponent {log_t} exceeds the protocol limit")]
    TraceExponentTooLarge { log_t: u32 },
    #[error("allocating {facts} cycle facts failed")]
    Allocation { facts: usize },
    #[error("allocating source instruction ranks for {rows} valid rows failed")]
    InstructionIndexAllocation { rows: usize },
    #[error("source chunk starts at cycle {actual}, expected {expected}")]
    SourceChunkOrder { expected: usize, actual: usize },
    #[error("cycle {cycle} starts at {pc:#x}, not entry {entry_pc:#x}")]
    EntryPc {
        cycle: usize,
        pc: u64,
        entry_pc: u64,
    },
    #[error("cycle {cycle} at {pc:#x} has instruction index {index}")]
    InstructionIndex { cycle: usize, pc: u64, index: u32 },
    #[error("source cycle {cycle} at {pc:#x} includes the halt instruction")]
    HaltRow { cycle: usize, pc: u64 },
    #[error("cycle {cycle} omits normalized register x{register}")]
    MissingRegister { cycle: usize, register: u8 },
    #[error("cycle {cycle} accesses {address:#x} below RAM")]
    AddressBelowRam { cycle: usize, address: u64 },
    #[error("cycle {cycle} has unaligned word address {address:#x}")]
    UnalignedWordAddress { cycle: usize, address: u64 },
    #[error("second-word records must have strictly increasing source-row indices in range")]
    SecondWordOrder,
    #[error("cycle {cycle} has a missing or unexpected second RAM word")]
    SecondWord { cycle: usize },
    #[error("cycle {cycle} has an incomplete or inconsistent Keccak call block")]
    KeccakCall { cycle: usize },
    #[error("cycle {cycle} has an incomplete or inconsistent bigint call block")]
    BigintCall { cycle: usize },
    #[error("final pc {pc:#x} names no row that can stall from cycle {cycle}")]
    NoStall { cycle: usize, pc: u64 },
    #[error("cycle {cycle} at {pc:#x} cannot repeat: {cause}")]
    StallNotFixedPoint {
        cycle: usize,
        pc: u64,
        cause: StallCause,
    },
}
