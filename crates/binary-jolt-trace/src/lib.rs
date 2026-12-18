//! Adapts an RV64I program image with optional multiply extensions and execution rows
//! to cycle facts. Decoding, conversion and stall validation preserve instruction-list
//! identity; register and RAM replay belong to the consumer of the facts.
#![forbid(unsafe_code)]
#![expect(non_snake_case, reason = "dimension names follow the cycle layout")]

mod adapt;
mod error;
mod preprocess;

pub use adapt::StraddleCycle;
pub use adapt::{
    adapt, adapt_into, adapt_with_second_words, Execution, ExecutionSummary, FactEmissionError,
    IncrementalAdapter, IncrementalError,
};
#[cfg(feature = "emulator")]
pub use adapt::{adapt_with_keccak_records, IncrementalMemoryCallAdapter, MemoryCallBatch};
pub use error::{AdapterError, StallCause};
pub use preprocess::{preprocess, preprocess_with_configuration, Program};

#[cfg(feature = "emulator")]
use adapt::{admit_incremental, trace_fused, Adapter, TraceSizing};
#[cfg(feature = "emulator")]
use binary_jolt_arith::{Bytecode, Configuration, CycleFacts};
#[cfg(feature = "emulator")]
use binary_jolt_isa::{
    admit_advice_elf, DecodeMode, PortFixture, Profile, SecondWord, SourceTraceRow,
};
#[cfg(feature = "emulator")]
use binary_jolt_tracer::{SourceChunkSink, SourceSinkError, SourceTracerBackend};
#[cfg(feature = "emulator")]
use common::jolt_device::{MemoryConfig, MemoryLayout, MemoryLayoutError};
#[cfg(feature = "emulator")]
use jolt_program::execution::{JoltProgram, TraceError, TraceInputs, TraceOutput};

#[cfg(feature = "emulator")]
use std::{error::Error as StdError, num::NonZeroUsize};

/// Executes with the same decode mode used for preprocessing. The supplied
/// configuration must cover the loaded ELF; no advice is supplied. Reserves
/// `2^23` rows up front. With multiple Rayon threads, a sequential execution pass records
/// the first chunk and pipelines replay of subsequent `2^18`-instruction chunks.
/// Owned chunks and their second-word records are appended in source order.
/// A one-thread pool uses serial tracing. Final state and errors come from
/// the execution pass, with the same results as serial tracing.
#[cfg(feature = "emulator")]
pub fn trace(
    elf: &[u8],
    inputs: &[u8],
    memory_config: &MemoryConfig,
    decode: DecodeMode,
) -> Result<(TraceOutput<Vec<SourceTraceRow>>, Vec<SecondWord>), AdapterError> {
    let profile = Configuration::RV64I.source_profile();
    let (program, inputs) = source(elf, inputs, memory_config, profile);
    let backend = SourceTracerBackend::with_row_capacity(1 << 23)
        .with_decode_mode(decode)
        .with_profile(profile)
        .with_misaligned_accesses(true);
    Ok(backend.trace_with_second_words(&program, inputs)?)
}

/// Executes with the bytecode's configuration and adapts ordered
/// `2^18`-row source chunks. A memory call can extend the source chunk to
/// its next instruction boundary. Each source chunk is dropped after adaptation.
/// Returns the `Execution` that `adapt` returns for the whole trace with the
/// device layout of `memory_config`. An invalid memory configuration returns
/// `MemoryLayout` before tracing; adapter rank allocation can also fail. A
/// trace error takes precedence over every per-cycle adaptation error;
/// resource failures of adaptation end tracing when they occur.
#[cfg(feature = "emulator")]
pub fn trace_adapt(
    elf: &[u8],
    inputs: &[u8],
    memory_config: &MemoryConfig,
    decode: DecodeMode,
    bytecode: &Bytecode,
    image: &[(u64, u64)],
    entry_pc: u64,
) -> Result<TraceOutput<Execution>, AdapterError> {
    let configuration = bytecode.configuration();
    let backend = SourceTracerBackend::for_bytecode(bytecode, decode);
    // Keccak and Xbigint keys run each call as one port cycle.
    if let Some(fixture) = PortFixture::new(configuration.source_profile()) {
        let (program, inputs) = source(elf, inputs, memory_config, fixture.profile());
        let output = Execution::trace_ports_with_straddles(
            &backend, &program, inputs, fixture, bytecode, image, entry_pc,
        )?;
        let (mut execution, ports, straddles) = output.trace;
        execution.ports = ports;
        execution.straddles = straddles;
        return Ok(TraceOutput::with_dimensions(
            output.dimensions,
            execution,
            output.device,
            output.final_memory,
            output.advice_tape,
        ));
    }
    if configuration.zicclsm() {
        let (program, inputs) = source(elf, inputs, memory_config, configuration.source_profile());
        return trace_fused(
            &backend,
            &program,
            inputs,
            bytecode,
            image,
            MemoryLayout::try_new(memory_config)?,
            entry_pc,
        );
    }
    let adapter = Adapter::new(
        bytecode,
        image,
        MemoryLayout::try_new(memory_config)?,
        entry_pc,
    )?;
    let (program, inputs) = source(elf, inputs, memory_config, configuration.source_profile());
    backend
        .trace_into(&program, inputs, adapter)
        .map_err(|error| match error {
            SourceSinkError::Trace(error) => AdapterError::Trace(error),
            SourceSinkError::Sink(error) => error,
        })
}

#[cfg(feature = "emulator")]
fn source(
    elf: &[u8],
    inputs: &[u8],
    memory_config: &MemoryConfig,
    profile: Profile,
) -> (JoltProgram, TraceInputs) {
    (
        JoltProgram::from_elf_bytes_with_profile(elf.to_vec(), profile.base_isa()),
        TraceInputs::new(inputs.to_vec(), Vec::new(), Vec::new(), *memory_config),
    )
}

/// Executes owned input and advice streams with bounded source-row staging.
/// The bytecode selects the source profile, call blocks and alignment rules.
/// Advice bytes remain in their device regions, with zeroes through each region's
/// capacity. A nonempty FIFO advice tape is unsupported by this source profile.
#[cfg(feature = "emulator")]
pub fn trace_source_into<S: SourceChunkSink>(
    elf: Vec<u8>,
    inputs: TraceInputs,
    decode: DecodeMode,
    bytecode: &Bytecode,
    streaming_rows: NonZeroUsize,
    sink: S,
) -> Result<TraceOutput<S::Output>, SourceSinkError<S::Error>> {
    let fail = |error| SourceSinkError::Trace(TraceError::MemoryLayout(error).into());
    let memory = MemoryLayout::try_new(&inputs.memory_config).map_err(fail)?;
    for (region, length, capacity) in [
        ("Input", inputs.inputs.len(), memory.max_input_size),
        (
            "Trusted advice",
            inputs.trusted_advice.len(),
            memory.max_trusted_advice_size,
        ),
        (
            "Untrusted advice",
            inputs.untrusted_advice.len(),
            memory.max_untrusted_advice_size,
        ),
    ] {
        let length = u64::try_from(length).unwrap_or(u64::MAX);
        if length > capacity {
            return Err(fail(MemoryLayoutError::IoTooLong {
                region,
                len: length,
                max: capacity,
            }));
        }
    }
    if inputs
        .advice_tape
        .as_ref()
        .is_some_and(|tape| !tape.is_empty())
    {
        return Err(SourceSinkError::Trace(
            TraceError::Backend("the binary source profile does not support a FIFO advice tape")
                .into(),
        ));
    }
    let mut backend = SourceTracerBackend::for_bytecode(bytecode, decode);
    if !inputs.untrusted_advice.is_empty() {
        let protected = admit_advice_elf(&elf, &memory, bytecode.pc_base(), bytecode.extent())
            .map_err(|error| SourceSinkError::Trace(TraceError::Program(error).into()))?;
        backend = backend.with_protected_words(protected);
    }
    let program = JoltProgram::from_elf_bytes_with_profile(
        elf,
        bytecode.configuration().source_profile().base_isa(),
    );
    backend
        .with_program_end_limit(memory.stack_end)
        .with_streaming_rows(streaming_rows)
        .trace_into(&program, inputs, sink)
}

/// Executes the production emulator and delivers checked facts directly to the
/// consumer on the trace caller. Deferred semantic errors suppress subsequent
/// delivery; a later emulator failure still wins. This retains no full fact trace.
/// Admits integer, multiply and carry-less configurations, including Zicclsm expansions.
/// The expanded and padded execution must fit one proof (at most `2^31` cycles).
/// To split a longer run into continuation proofs, pass an [`IncrementalAdapter::new`]
/// sink to [`trace_source_into`].
#[cfg(feature = "emulator")]
#[expect(
    clippy::too_many_arguments,
    reason = "the existing trace_adapt inputs plus the incremental destination callback"
)]
pub fn trace_adapt_into<E: StdError + Send + Sync + 'static>(
    elf: &[u8],
    inputs: &[u8],
    memory_config: &MemoryConfig,
    decode: DecodeMode,
    bytecode: &Bytecode,
    image: &[(u64, u64)],
    entry_pc: u64,
    emit: impl FnMut(CycleFacts) -> Result<(), FactEmissionError<E>>,
) -> Result<TraceOutput<ExecutionSummary>, IncrementalError<E>> {
    let configuration = bytecode.configuration();
    admit_incremental(configuration)?;
    let adapter = IncrementalAdapter::with_sizing(
        bytecode,
        image,
        MemoryLayout::try_new(memory_config).map_err(AdapterError::from)?,
        entry_pc,
        emit,
        TraceSizing::Single,
    )?;
    let (program, inputs) = source(elf, inputs, memory_config, configuration.source_profile());
    SourceTracerBackend::for_bytecode(bytecode, decode)
        .trace_into(&program, inputs, adapter)
        .map_err(|error| match error {
            SourceSinkError::Trace(error) => IncrementalError::Adapter(AdapterError::Trace(error)),
            SourceSinkError::Sink(error) => error,
        })
}
