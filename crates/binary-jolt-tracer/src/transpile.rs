//! Host-native RV64IM execution and bounded value trace logging.
//!
//! Arithmetic and direct control flow are compiled to C. The trace log fast path
//! loans the checked CPU's RAM; device and cold accesses use the source tracer.
//! The direct CPU emitter writes source rows into caller-owned storage.
//! `compile_with` adds native misaligned accesses (zicclsm), whose trace log
//! counts expanded witness rows.

use binary_jolt_arith::straddle::LEGACY_STRADDLE_ROWS;
use binary_jolt_arith::Bytecode;
use binary_jolt_isa::{
    DecodeMode, Profile, SourceExecutionError, SourceTraceError, SourceTraceRow,
};
use blake3::Hash;
use jolt_program::execution::{
    ExecutionDimensions, JoltProgram, TraceError, TraceInputs, TraceOutput,
};
use jolt_riscv::{RamAccess, RamWrite};
use rayon::prelude::{IntoParallelIterator, ParallelIterator};
use std::{
    borrow::Cow,
    ffi::{c_int, c_void},
    fs,
    io::Error as IoError,
    mem::{size_of, MaybeUninit},
    path::PathBuf,
    sync::Arc,
    thread::{self, Builder},
    time::{Duration, Instant},
};
use thiserror::Error;

use common::{jolt_device::MemoryLayoutError, protected_words::ProtectedWords};

use crate::segment::TerminalEffect;
use crate::source_trace::{ram::RamWords, SourceCpu};
use crate::{
    source_trace::{
        latch_halt, InstructionTable, RowSink, SourceExecution, SourceProgram, SourceTracerBackend,
        CHUNK,
    },
    BinaryJoltProgram, ProgramProfileError,
};

mod base_packets;
mod compile;
mod generate;
mod gf128;
mod loaded;
use loaded::{checked_device, ImageCache};
mod native;
mod node;
mod release;
mod streaming;
use base_packets::{memory_base, NativeBaseLog};
pub use base_packets::{
    NativeBaseBinary, NativeBaseBoundary, NativeBaseCheckpoint, NativeBaseCutCursor,
    NativeBaseExecution, NativeBasePacket, NativeBasePlan, NativeBasePreload, NativeBaseProgram,
    NativeBaseSecondWord, NativeSegmentOptimization, NativeSegmentOptions, NativeSegmentProgram,
    PreparedSegmentKey,
};
use compile::{
    create_temp_dir, persist_library, CaptureAbi, CaptureBuild, Library, PrebuiltBinary,
};
pub use node::{
    compile_node_binary, execute_fresh_node, execute_node, preload_node_binary,
    preload_node_binary_with_memory, NativeNodeBinary, NativeNodeCalibration, NativeNodeCheckpoint,
    NativeNodeLane, NativeNodePreload, NativeNodeProgram, NativeNodeRequest, NativeNodeTrace,
    NATIVE_NODE_LANE_ROWS,
};
use node::{memory_node, NodeLog};
pub use streaming::{
    BoundTraceLog, RegisterBoundary, TraceLogConfig, TraceLogObserver, TraceLogSummary,
    TraceLogWindow, WindowHeader, MAX_OVERSHOOT,
};
#[cfg(test)]
#[expect(unused_results, clippy::assert_is_empty, clippy::unreadable_literal)]
mod tests;

/// Separate one-time translation costs; execution never includes the compiler.
#[derive(Clone, Copy, Debug, Default)]
pub struct CompileTimings {
    pub generate: Duration,
    pub compile: Duration,
    pub load: Duration,
}

/// Execution kernel selected under identical cached decode and initialization.
#[derive(Clone, Copy, Debug)]
pub enum Engine {
    Interpreter,
    Native,
}

#[derive(Clone, Copy, Debug)]
pub struct RunTimings {
    pub setup: Duration,
    pub execute: Duration,
    pub finalize: Duration,
}

fn combine_preloaded_prepare<D, L>(
    decoded: Result<D, TranspileError>,
    loaded: Result<L, TranspileError>,
) -> Result<(D, Option<L>), TranspileError> {
    if let Err(error @ TranspileError::WorkerPanicked(_)) = loaded {
        return Err(error);
    }
    Ok((decoded?, Some(loaded?)))
}

#[derive(Debug, Error)]
pub enum TranspileError {
    #[error(transparent)]
    Trace(#[from] SourceExecutionError),
    #[error(transparent)]
    Io(#[from] IoError),
    #[error("native compiler failed: {0}")]
    Compile(String),
    #[error("native library load failed: {0}")]
    Load(String),
    #[error("program ELF or instruction profile differs from the compiled translation")]
    Identity,
    #[error("source row buffer too small (capacity {capacity}, required at least {required})")]
    Buffer { capacity: usize, required: usize },
    #[error("invalid trace log geometry or transport: {0}")]
    TraceLog(&'static str),
    #[error("trace log allocation failed: {0}")]
    Allocation(String),
    #[error("trace log consumer stopped")]
    Consumer,
    #[error(transparent)]
    Layout(#[from] MemoryLayoutError),
    #[error("native callback panicked")]
    CallbackPanicked,
    #[error("trace log producer panicked")]
    Producer,
    #[error("trace log exceeded its checked row bound {0}")]
    RowLimit(usize),
    #[error("native execution ended at a fixed point without a halt at {0:#x}")]
    EndedWithoutHalt(u64),
    #[error(transparent)]
    ProgramProfile(#[from] ProgramProfileError),
    #[error("native scout worker panicked: {0}")]
    WorkerPanicked(&'static str),
}

impl From<SourceTraceError> for TranspileError {
    fn from(error: SourceTraceError) -> Self {
        Self::Trace(SourceExecutionError::Source(error))
    }
}

#[repr(C)]
struct NativeState {
    x: [u64; 32],
    pc: u64,
    count: u64,
}

#[repr(C)]
#[derive(Default)]
struct NativeMemory {
    address: u64,
    pre: u64,
    post: u64,
    loaded: u64,
}

/// The expanded translation's `Mem`: the RV64I fields, then the second word.
#[repr(C)]
struct NativeStraddle {
    memory: NativeMemory,
    second_pre: u64,
    second_post: u64,
}

/// Extra witness rows after a straddling access, by access width `2^i` at
/// index `i`. Byte accesses never straddle, so index 0 is zero. The legacy
/// capture counts equal the ROM body length including the return and bound
/// the overshoot of a chunk or window boundary. Fused straddles use
/// `Self::FUSED` and take one row per instruction.
///
/// Precondition: each count equals the layout's extra witness rows.
/// The tracer checks only the range above. An in-range wrong count yields a
/// log that decodes but places rows wrongly and can pass the row limit, so
/// the consumer must check the counts against its layout before trusting row
/// positions.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct StraddleRows {
    /// Loads into a register other than x0.
    pub load: [u8; 4],
    /// Loads into x0.
    pub load_x0: [u8; 4],
    pub store: [u8; 4],
}

impl StraddleRows {
    pub const FUSED: Self = Self {
        load: [0; 4],
        load_x0: [0; 4],
        store: [0; 4],
    };

    fn check(&self) -> Result<(), TranspileError> {
        if *self == Self::FUSED {
            return Ok(());
        }
        for rows in [self.load, self.load_x0, self.store] {
            if rows[0] != 0
                || rows[1..]
                    .iter()
                    .any(|&n| n == 0 || u64::from(n) > MAX_OVERSHOOT)
            {
                return Err(TranspileError::TraceLog("straddle row counts"));
            }
        }
        Ok(())
    }

    fn rows(&self, store: bool, x0: bool, width: u64) -> u8 {
        let rows = if store {
            self.store
        } else if x0 {
            self.load_x0
        } else {
            self.load
        };
        rows[width.trailing_zeros() as usize]
    }
}

type MemoryFn = unsafe extern "C" fn(*mut c_void, u32, u64, u64, *mut NativeMemory) -> c_int;
type RunFn = unsafe extern "C" fn(
    *mut NativeState,
    u64,
    *mut SourceTraceRow,
    *mut c_void,
    MemoryFn,
) -> c_int;

const NATIVE_CC: &str = "cc";
const NATIVE_CC_FLAGS: &[&str] = &[
    "-std=c11",
    "-fPIC",
    "-shared",
    "-fno-strict-aliasing",
    "-fwrapv",
    if cfg!(target_arch = "aarch64") {
        "-mcpu=native"
    } else {
        "-march=native"
    },
];

#[derive(Clone, Copy, PartialEq, Eq)]
enum Optimization {
    O0,
    O1,
    O2,
    O3,
}

impl Optimization {
    fn flags(self) -> impl Iterator<Item = &'static str> {
        let level = match self {
            Self::O0 => "-O0",
            Self::O1 => "-O1",
            Self::O2 => "-O2",
            Self::O3 => "-O3",
        };
        std::iter::once(level).chain(NATIVE_CC_FLAGS.iter().copied())
    }
}

/// An exact-ELF-bound translation loaded in the current process.
pub struct TranspiledProgram {
    mode: DecodeMode,
    profile: Profile,
    straddles: Option<StraddleRows>,
    elf: Vec<u8>,
    elf_hash: Hash,
    library: Library,
    timings: CompileTimings,
    program: Arc<SourceProgram>,
    memory_init: Vec<(u64, u8)>,
    entry: u64,
    program_end: u64,
    has_tohost: bool,
    protected_words: Option<ProtectedWords>,
    /// The image of the first execution's memory configuration.
    loaded: ImageCache,
}

struct Context<'a> {
    program: &'a SourceProgram,
    cpu: &'a mut SourceCpu,
    dimensions: &'a mut ExecutionDimensions,
    error: Option<TranspileError>,
}

unsafe extern "C" fn memory(
    context: *mut c_void,
    index: u32,
    base: u64,
    value: u64,
    output: *mut NativeMemory,
) -> c_int {
    // SAFETY: generated code receives this context only for the synchronous run;
    // index is embedded from the exact decoded program.
    let context = unsafe { &mut *context.cast::<Context<'_>>() };
    // SAFETY: the generated code passes a unique pointer to its local output.
    let output = unsafe { &mut *output };
    context.callback(|context| {
        let _ = context.access(index, base, value, output)?;
        Ok(())
    })
}

/// The expanded translation's callback: misaligned accesses are admitted by
/// the CPU flag `initialize` sets, and a straddle also returns its second word.
unsafe extern "C" fn memory_z(
    context: *mut c_void,
    index: u32,
    base: u64,
    value: u64,
    output: *mut NativeMemory,
) -> c_int {
    // SAFETY: the generated code passes its live context for this synchronous call.
    let context = unsafe { &mut *context.cast::<Context<'_>>() };
    // SAFETY: the expanded translation passes its local Mem, which has the
    // size and layout of NativeStraddle.
    let output = unsafe { &mut *output.cast::<NativeStraddle>() };
    context.callback(|context| {
        if let Some(second) = context.access(index, base, value, &mut output.memory)? {
            output.second_pre = second.pre_value;
            output.second_post = second.post_value;
            context.dimensions.ram_bounds.observe(second.address);
        }
        Ok(())
    })
}

impl Context<'_> {
    fn access(
        &mut self,
        index: u32,
        base: u64,
        value: u64,
        result: &mut NativeMemory,
    ) -> Result<Option<RamWrite>, SourceTraceError> {
        if self.program.instructions.get(index as usize).is_none() {
            return Err(SourceTraceError::PcOutsideProgram {
                pc: self.cpu.read_pc(),
            });
        }
        let (access, loaded, second) = self
            .program
            .memory_access_with_second_word(self.cpu, index, base, value)?;
        result.loaded = loaded.unwrap_or(0);
        match access {
            RamAccess::Read(read) => {
                result.address = read.address;
                result.pre = read.value;
                result.post = read.value;
            }
            RamAccess::Write(write) => {
                result.address = write.address;
                result.pre = write.pre_value;
                result.post = write.post_value;
            }
            RamAccess::NoOp => {}
        }
        self.dimensions.ram_bounds.observe(result.address);
        Ok(second)
    }
}

enum NativeStop {
    Finished,
    Budget,
    Call,
}

enum NativeOutput<'a> {
    Discard,
    Rows(&'a mut [MaybeUninit<SourceTraceRow>]),
    Node(&'a mut NodeLog),
    Base(&'a mut NativeBaseLog),
    Segment(
        &'a mut NativeBaseLog,
        &'a mut Option<(TerminalEffect, bool)>,
    ),
}

impl TranspiledProgram {
    pub fn compile(program: &BinaryJoltProgram, mode: DecodeMode) -> Result<Self, TranspileError> {
        Self::compile_with(program, mode, None)
    }

    /// With `straddles`, the translation admits misaligned data accesses
    /// (zicclsm) in every entry point, and its trace log requires an expanded
    /// `TraceLogConfig`: rows are witness rows, and each straddle logs its
    /// second old word. `None` is `compile`.
    ///
    /// The caller supplies the canonical capture-ROM chain lengths or
    /// `StraddleRows::FUSED` for the one-row layout.
    pub fn compile_with(
        program: &BinaryJoltProgram,
        mode: DecodeMode,
        straddles: Option<StraddleRows>,
    ) -> Result<Self, TranspileError> {
        Self::compile_inner(program, mode, straddles, None, None, None, None)
    }

    /// Compiles an execution pass for the same lowered bytecode the caller
    /// will prove. Its authenticated call and pair rows select the source
    /// operations that return to the checked CPU, including its carried state.
    /// Use `execute` or `timed_execute` for this translation.
    pub fn compile_execution(
        program: &BinaryJoltProgram,
        mode: DecodeMode,
        bytecode: &Bytecode,
        protected_words: Option<ProtectedWords>,
    ) -> Result<Self, TranspileError> {
        Self::prepare_execution(program, mode, bytecode, protected_words, None, None)
    }

    /// Loads a prebuilt execution binary from the caller's authenticated release.
    /// The loader copies the authenticated bytes to its private directory before
    /// loading them.
    ///
    /// # Safety
    ///
    /// The caller must authenticate these exact bytes as output of a trusted
    /// compiler for this ELF, bytecode, decode mode, generated code and host ABI.
    /// A native shared object can execute arbitrary host code at load time.
    pub unsafe fn load_execution_binary(
        program: &BinaryJoltProgram,
        mode: DecodeMode,
        bytecode: &Bytecode,
        protected_words: Option<ProtectedWords>,
        binary: &[u8],
    ) -> Result<Self, TranspileError> {
        Self::prepare_execution(
            program,
            mode,
            bytecode,
            protected_words,
            Some(PrebuiltBinary::Bytes(binary)),
            None,
        )
    }

    /// Returns the native binary to package in an authenticated release.
    pub fn execution_binary(&self) -> Result<Vec<u8>, TranspileError> {
        let directory = self
            .library
            .directory
            .as_ref()
            .filter(|_| self.library.emit.is_none())
            .ok_or(TranspileError::TraceLog(
                "expected an execution-only translation",
            ))?;
        Ok(fs::read(directory.0.join("guest.so"))?)
    }

    fn prepare_execution<'a>(
        program: &BinaryJoltProgram,
        mode: DecodeMode,
        plan: impl Into<NativeBasePlan<'a>>,
        protected_words: Option<ProtectedWords>,
        binary: Option<PrebuiltBinary<'_>>,
        capture: Option<CaptureBuild<'_>>,
    ) -> Result<Self, TranspileError> {
        let plan = plan.into();
        let configuration = plan.configuration();
        if program.profile() != configuration.source_profile() {
            return Err(TranspileError::Identity);
        }
        let [load, load_x0, store] = LEGACY_STRADDLE_ROWS;
        let straddles = configuration.zicclsm().then_some(StraddleRows {
            load,
            load_x0,
            store,
        });
        let backend = match plan {
            NativeBasePlan::Registered(bytecode) => {
                SourceTracerBackend::for_bytecode(bytecode, mode)
            }
            NativeBasePlan::Fixture(_) => SourceTracerBackend::default(),
        };
        Self::compile_inner(
            program,
            mode,
            straddles,
            Some(&backend),
            protected_words,
            binary,
            capture,
        )
    }

    fn compile_inner(
        program: &BinaryJoltProgram,
        mode: DecodeMode,
        straddles: Option<StraddleRows>,
        execution_plan: Option<&SourceTracerBackend>,
        protected_words: Option<ProtectedWords>,
        binary: Option<PrebuiltBinary<'_>>,
        capture: Option<CaptureBuild<'_>>,
    ) -> Result<Self, TranspileError> {
        let started = Instant::now();
        let abi = capture.as_ref().map(|build| build.abi);
        let is_segment = matches!(abi, Some(CaptureAbi::Segment(..)));
        if let Some(straddles) = &straddles {
            straddles.check()?;
        }
        if program.elf_bytes().is_empty() {
            return Err(SourceExecutionError::Trace(TraceError::MissingElfBytes).into());
        }
        let memory_fn = match abi {
            Some(CaptureAbi::Node(_)) => memory_node,
            Some(CaptureAbi::Base(_) | CaptureAbi::Segment(..)) => memory_base,
            None if straddles.is_some() => memory_z,
            None => memory,
        };
        let build_decoded = || -> Result<_, TranspileError> {
            let fixture = matches!(
                abi,
                Some(CaptureAbi::Segment(NativeBasePlan::Fixture(_), _))
            );
            if is_segment && binary.is_some() && !fixture {
                let prebuilt = program
                    .take_prebuilt_segment_source(mode)
                    .map_err(TranspileError::WorkerPanicked)?;
                if let (Some((_, end, entry)), Some(prebuilt)) =
                    (program.cached_instructions(mode), prebuilt)
                {
                    if let Some(plan) = abi.and_then(CaptureAbi::base) {
                        plan.bind_fixture_sites(prebuilt.port_call_sites())?;
                    }
                    let ports =
                        execution_plan.map_or(&[][..], SourceTracerBackend::port_calls_slice);
                    let (decoded, has_tohost) = prebuilt.into_program(ports)?;
                    return Ok((decoded, Vec::new(), end, entry, has_tohost, None));
                }
            }
            let (instructions, memory_init, program_end, entry) = if is_segment {
                if let Some((cached, end, entry)) = program.cached_instructions(mode) {
                    let instructions = crate::elf::convert_source_instructions_slice(cached)
                        .map_err(|error| SourceExecutionError::Trace(TraceError::Program(error)))?;
                    (instructions, Vec::new(), end, entry)
                } else {
                    let (instructions, end, entry) = crate::elf::decode_instructions_with_mode(
                        program.elf_bytes(),
                        &program.profile(),
                        mode,
                    )
                    .map_err(|error| SourceExecutionError::Trace(TraceError::Program(error)))?;
                    (instructions, Vec::new(), end, entry)
                }
            } else {
                crate::decode_with_mode(program.elf_bytes(), &program.profile(), mode)
                    .map_err(|error| SourceExecutionError::Trace(TraceError::Program(error)))?
            };
            let has_tohost = if is_segment {
                RamWords::scout_image_has_tohost(program.elf_bytes(), program_end)?
            } else {
                false
            };
            if let Some(plan) = abi.and_then(CaptureAbi::base) {
                plan.bind_fixture(&instructions)?;
            }
            let table = if let Some(plan) = execution_plan {
                plan.native_table(&instructions)?
            } else {
                InstructionTable::new(&instructions)?
            };
            let source = if binary.is_none() {
                Some(generate::generate(
                    &instructions,
                    entry,
                    straddles.as_ref(),
                    execution_plan.map(|_| &table),
                    abi,
                )?)
            } else {
                None
            };
            let decoded_instructions: Vec<_> =
                if instructions.len() >= 16_384 && rayon::current_num_threads() > 1 {
                    instructions
                        .into_par_iter()
                        .map(|instruction| table.decode(instruction, fixture))
                        .collect()
                } else {
                    instructions
                        .into_iter()
                        .map(|instruction| table.decode(instruction, fixture))
                        .collect()
                };
            let decoded = Arc::new(SourceProgram::from_decoded(decoded_instructions, table));
            Ok((decoded, memory_init, program_end, entry, has_tohost, source))
        };
        let ((decoded, memory_init, program_end, entry, has_tohost, source), preloaded) =
            if let Some(PrebuiltBinary::Path(path)) = binary {
                let execution_only = execution_plan.is_some();
                let (decoded, loaded) = thread::scope(|scope| {
                    let lib_handle = Builder::new()
                        .name("jolt-so-load".into())
                        .spawn_scoped(scope, move || {
                            let started = Instant::now();
                            Library::load(path, execution_only, None, memory_fn)
                                .map(|lib| (lib, started.elapsed()))
                        })
                        .ok();
                    let decoded = build_decoded();
                    let loaded = lib_handle.map_or_else(
                        || {
                            let started = Instant::now();
                            Library::load(path, execution_only, None, memory_fn)
                                .map(|lib| (lib, started.elapsed()))
                        },
                        |handle| {
                            handle.join().unwrap_or_else(|payload| {
                                const LOADER_PANIC: &str =
                                    "native scout library loader thread panicked";
                                crate::dispose_panic_payload(payload);
                                crate::record_worker_panic(LOADER_PANIC);
                                Err(TranspileError::WorkerPanicked(LOADER_PANIC))
                            })
                        },
                    );
                    (decoded, loaded)
                });
                combine_preloaded_prepare(decoded, loaded)?
            } else {
                (build_decoded()?, None)
            };
        let generate = started.elapsed();
        let (library, compile, load) = if let Some((library, load)) = preloaded {
            (library, Duration::ZERO, load)
        } else {
            let persist_to = capture.as_ref().and_then(|build| build.persist_to);
            let (directory, library_path, compile) = match binary {
                Some(PrebuiltBinary::Path(path)) => (None, path.to_path_buf(), Duration::ZERO),
                Some(PrebuiltBinary::Bytes(bytes)) => {
                    let dir = create_temp_dir(&std::env::temp_dir(), "jolt-transpile")?;
                    let path = dir.0.join("guest.so");
                    fs::write(&path, bytes)?;
                    (Some(dir), path, Duration::ZERO)
                }
                None => {
                    let parent = persist_to
                        .and_then(|dest| dest.parent())
                        .filter(|p| !p.as_os_str().is_empty())
                        .map_or_else(std::env::temp_dir, PathBuf::from);
                    let dir = create_temp_dir(&parent, ".jolt-transpile")?;
                    let built = dir.0.join("guest.so");
                    let started = Instant::now();
                    let optimization = capture
                        .as_ref()
                        .map_or(Optimization::O3, |build| build.optimization);
                    let hot_regions = capture.as_ref().map_or(&[][..], |build| build.hot_regions);
                    let native_tuning = capture.as_ref().is_none_or(|build| build.native_tuning);
                    if let Some(source) = source {
                        source.compile(
                            &built,
                            optimization,
                            hot_regions,
                            native_tuning,
                            is_segment,
                        )?;
                    }
                    let compile = started.elapsed();
                    if let Some(dest) = persist_to {
                        if let Ok(persisted) = persist_library(&built, dest) {
                            drop(dir);
                            (None, persisted, compile)
                        } else {
                            (Some(dir), built, compile)
                        }
                    } else {
                        (Some(dir), built, compile)
                    }
                }
            };
            let started = Instant::now();
            let retain_dir = capture.is_none_or(|build| build.retain_binary);
            let mut library = Library::load(
                &library_path,
                execution_plan.is_some(),
                directory,
                memory_fn,
            )?;
            if !retain_dir {
                library.directory = None;
            }
            (library, compile, started.elapsed())
        };
        Ok(Self {
            mode,
            profile: program.profile(),
            straddles,
            elf: if is_segment {
                Vec::new()
            } else {
                program.elf_bytes().to_vec()
            },
            elf_hash: program.elf_hash(),
            library,
            timings: CompileTimings {
                generate,
                compile,
                load,
            },
            program: decoded,
            entry,
            memory_init,
            program_end,
            has_tohost,
            protected_words,
            loaded: ImageCache::default(),
        })
    }

    pub(super) fn segment_memory_init(
        &self,
        elf_bytes: &[u8],
    ) -> Result<Cow<'_, [(u64, u8)]>, TranspileError> {
        if !self.memory_init.is_empty() || elf_bytes.is_empty() {
            return Ok(Cow::Borrowed(&self.memory_init));
        }
        let image = binary_jolt_isa::decode_elf_with_mode(elf_bytes, &self.profile, self.mode)
            .map_err(|error| SourceExecutionError::Trace(TraceError::Program(error)))?;
        Ok(Cow::Owned(image.memory_init))
    }

    pub fn timings(&self) -> CompileTimings {
        self.timings
    }

    pub fn straddles(&self) -> Option<StraddleRows> {
        self.straddles
    }

    pub const fn profile(&self) -> Profile {
        self.profile
    }

    fn check_program_identity(&self, program: &BinaryJoltProgram) -> Result<(), TranspileError> {
        if self.profile != program.profile() || self.elf_hash != program.elf_hash() {
            return Err(TranspileError::Identity);
        }
        Ok(())
    }

    fn check_elf_identity(&self, program: &JoltProgram) -> Result<(), TranspileError> {
        if !self.elf.is_empty() {
            if self.elf != program.elf_bytes() {
                return Err(TranspileError::Identity);
            }
        } else if self.elf_hash != blake3::hash(program.elf_bytes()) {
            return Err(TranspileError::Identity);
        }
        Ok(())
    }

    fn initialize(
        &self,
        program: &BinaryJoltProgram,
        inputs: TraceInputs,
    ) -> Result<SourceExecution, TranspileError> {
        self.check_program_identity(program)?;
        self.initialize_bound(program, inputs)
    }

    fn initialize_bound(
        &self,
        program: &JoltProgram,
        inputs: TraceInputs,
    ) -> Result<SourceExecution, TranspileError> {
        let device = checked_device(&inputs)?;
        let cpu = self
            .loaded
            .instantiate(program, inputs, device, &self.memory_init)?;
        Ok(self.source_execution(cpu))
    }

    fn initialize_preloaded(&self, inputs: TraceInputs) -> Result<SourceExecution, TranspileError> {
        Ok(self.source_execution(self.loaded.instantiate_preloaded(inputs)?))
    }

    // The loaded image has no protected words to reuse.
    #[expect(clippy::assigning_clones)]
    fn source_execution(&self, cpu: SourceCpu) -> SourceExecution {
        let mut execution = SourceExecution::from_cpu(Arc::clone(&self.program), cpu);
        let memory = &mut execution.cpu.ram;
        memory.source_misaligned_accesses = self.straddles.is_some();
        memory.source_protected_words = self.protected_words.clone();
        execution
    }

    fn run(
        &self,
        execution: &mut SourceExecution,
        window: Option<&mut [MaybeUninit<SourceTraceRow>]>,
        budget: usize,
    ) -> Result<bool, TranspileError> {
        let cpu = &mut execution.cpu;
        let program = &execution.program;
        let dimensions = &mut execution.dimensions;
        match self.run_cpu(program, cpu, dimensions, window, budget)? {
            NativeStop::Finished => Ok(false),
            NativeStop::Budget => Ok(true),
            NativeStop::Call => {
                // The C translation returns before the call. The source step
                // updates the live CPU and retains its synthetic registers.
                loop {
                    if !program.run_steps(cpu, dimensions, RowSink::Discard, Some(1))? {
                        return Ok(false);
                    }
                    match self.run_cpu(program, cpu, dimensions, None, budget)? {
                        NativeStop::Finished => return Ok(false),
                        NativeStop::Budget => return Ok(true),
                        NativeStop::Call => {}
                    }
                }
            }
        }
    }

    /// Interpreter baseline with the same cached decode and setup as native.
    pub fn interpreter_execute(
        &self,
        program: &BinaryJoltProgram,
        inputs: TraceInputs,
    ) -> Result<TraceOutput<()>, TranspileError> {
        self.timed_execute(program, inputs, Engine::Interpreter)
            .map(|(output, _)| output)
    }

    /// Uses the source backend's serial/parallel row collector with cached decode.
    pub fn interpreter_emit(
        &self,
        program: &BinaryJoltProgram,
        inputs: TraceInputs,
        capacity: usize,
    ) -> Result<TraceOutput<Vec<SourceTraceRow>>, TranspileError> {
        if self.library.emit.is_none() {
            return Err(TranspileError::TraceLog("execution-only translation"));
        }
        let mut execution = self.initialize(program, inputs)?;
        let rows = execution.rows(capacity, CHUNK)?;
        Ok(execution.into_output(rows))
    }

    pub fn interpreter_emit_into(
        &self,
        program: &BinaryJoltProgram,
        inputs: TraceInputs,
        window: &mut [MaybeUninit<SourceTraceRow>],
    ) -> Result<TraceOutput<usize>, TranspileError> {
        self.timed_emit_into(program, inputs, window, Engine::Interpreter)
            .map(|(output, _)| output)
    }

    pub fn execute(
        &self,
        program: &BinaryJoltProgram,
        inputs: TraceInputs,
    ) -> Result<TraceOutput<()>, TranspileError> {
        self.timed_execute(program, inputs, Engine::Native)
            .map(|(output, _)| output)
    }

    pub fn emit_into(
        &self,
        program: &BinaryJoltProgram,
        inputs: TraceInputs,
        window: &mut [MaybeUninit<SourceTraceRow>],
    ) -> Result<TraceOutput<usize>, TranspileError> {
        self.timed_emit_into(program, inputs, window, Engine::Native)
            .map(|(output, _)| output)
    }

    pub fn timed_execute(
        &self,
        program: &BinaryJoltProgram,
        inputs: TraceInputs,
        engine: Engine,
    ) -> Result<(TraceOutput<()>, RunTimings), TranspileError> {
        let started = Instant::now();
        let mut execution = self.initialize(program, inputs)?;
        let setup = started.elapsed();
        let started = Instant::now();
        match engine {
            Engine::Native => {
                let _ = self.run(&mut execution, None, usize::MAX)?;
            }
            Engine::Interpreter => {
                let _ = execution.program.run_steps(
                    &mut execution.cpu,
                    &mut execution.dimensions,
                    RowSink::Discard,
                    None,
                )?;
            }
        }
        let execute = started.elapsed();
        let started = Instant::now();
        let output = execution.into_output(());
        Ok((
            output,
            RunTimings {
                setup,
                execute,
                finalize: started.elapsed(),
            },
        ))
    }

    pub fn timed_emit_into(
        &self,
        program: &BinaryJoltProgram,
        inputs: TraceInputs,
        window: &mut [MaybeUninit<SourceTraceRow>],
        engine: Engine,
    ) -> Result<(TraceOutput<usize>, RunTimings), TranspileError> {
        if self.library.emit.is_none() {
            return Err(TranspileError::TraceLog("execution-only translation"));
        }
        let started = Instant::now();
        let mut execution = self.initialize(program, inputs)?;
        let setup = started.elapsed();
        let started = Instant::now();
        let capacity = window.len();
        let more = match engine {
            Engine::Native => self.run(&mut execution, Some(window), capacity)?,
            Engine::Interpreter => execution.program.run_steps(
                &mut execution.cpu,
                &mut execution.dimensions,
                RowSink::Window(window),
                Some(capacity),
            )?,
        };
        if more {
            return Err(TranspileError::Buffer {
                capacity,
                required: capacity.saturating_add(1),
            });
        }
        let execute = started.elapsed();
        let count = execution.dimensions.trace_length;
        let started = Instant::now();
        let output = execution.into_output(count);
        Ok((
            output,
            RunTimings {
                setup,
                execute,
                finalize: started.elapsed(),
            },
        ))
    }

    /// Direct native CPU comparison path; it does not retain trace log checkpoints.
    pub fn emit(
        &self,
        program: &BinaryJoltProgram,
        inputs: TraceInputs,
    ) -> Result<TraceOutput<Vec<SourceTraceRow>>, TranspileError> {
        let mut execution = self.initialize(program, inputs)?;
        let mut rows = Vec::new();
        loop {
            rows.reserve(CHUNK);
            let before = execution.dimensions.trace_length;
            let more = self.run(
                &mut execution,
                Some(&mut rows.spare_capacity_mut()[..CHUNK]),
                CHUNK,
            )?;
            let count = execution.dimensions.trace_length - before;
            // SAFETY: successful native execution initialized exactly count rows.
            unsafe {
                rows.set_len(rows.len() + count);
            }
            if !more {
                break;
            }
        }
        Ok(execution.into_output(rows))
    }
}

pub fn interpreter_execute(
    program: &JoltProgram,
    inputs: TraceInputs,
    mode: DecodeMode,
) -> Result<TraceOutput<()>, TranspileError> {
    let mut execution = SourceExecution::new(program, inputs, mode)?;
    let _ = execution.program.run_steps(
        &mut execution.cpu,
        &mut execution.dimensions,
        RowSink::Discard,
        None,
    )?;
    Ok(execution.into_output(()))
}

pub fn interpreter_emit_into(
    program: &JoltProgram,
    inputs: TraceInputs,
    mode: DecodeMode,
    window: &mut [MaybeUninit<SourceTraceRow>],
) -> Result<TraceOutput<usize>, TranspileError> {
    emit_interpreter(SourceExecution::new(program, inputs, mode)?, window)
}

fn emit_interpreter(
    mut execution: SourceExecution,
    window: &mut [MaybeUninit<SourceTraceRow>],
) -> Result<TraceOutput<usize>, TranspileError> {
    let capacity = window.len();
    if execution.program.run_steps(
        &mut execution.cpu,
        &mut execution.dimensions,
        RowSink::Window(window),
        Some(capacity),
    )? {
        return Err(TranspileError::Buffer {
            capacity,
            required: capacity.saturating_add(1),
        });
    }
    let count = execution.dimensions.trace_length;
    Ok(execution.into_output(count))
}

const _: () = assert!(size_of::<NativeState>() == 272);
const _: () = assert!(size_of::<NativeStraddle>() == 48);
const _: () = assert!(size_of::<SourceTraceRow>() == 80);

#[cfg(test)]
mod prepare_tests {
    use super::{combine_preloaded_prepare, TranspileError};

    // keep: (a) preloaded prepare surfaces loader worker panic even when decode also fails
    #[test]
    fn preloaded_prepare_prioritizes_loader_worker_panic_over_decode_error() {
        const PANIC: &str = "native scout library loader thread panicked";
        let error = combine_preloaded_prepare::<(), ()>(
            Err(TranspileError::Identity),
            Err(TranspileError::WorkerPanicked(PANIC)),
        )
        .unwrap_err();
        assert!(matches!(error, TranspileError::WorkerPanicked(PANIC)));
    }
}
