use std::{
    ffi::{c_int, c_void},
    ptr::{self, null},
    sync::Arc,
};

use binary_jolt_arith::Bytecode;
use binary_jolt_isa::{
    DecodeMode, PortCall, PortWords, Profile, SourceExecutionError, SourceTraceError,
};
use common::protected_words::ProtectedWords;
use jolt_program::execution::TraceInputs;

use super::NativeBaseLog;
use crate::{
    segment::{
        CallCounts, Census, DirtyPages, PortRecord, RecordDomains, Scout, SegmentData,
        SegmentError, SegmentUndo, TerminalEffect, SEGMENT_ROWS,
    },
    source_trace::{ram::RamWords, SourceCpu, SourceExecution},
    transpile::{
        base_packets::{
            has_segments,
            segment_cache::{
                is_safe_cached_library, segment_optimization, SegmentKey, GENERATOR_FINGERPRINT,
            },
            segment_key,
        },
        loaded::checked_device,
        CaptureAbi, CaptureBuild, CompileTimings, Context, NativeBasePlan, NativeOutput,
        NativeStop, Optimization, PrebuiltBinary, TranspileError, TranspiledProgram,
    },
    BinaryJoltProgram,
};

const MAX_PORT_WORDS: usize = 25;

#[derive(Clone, Copy)]
pub enum NativeSegmentOptimization {
    O1,
    O2,
    O3,
}

#[derive(Clone, Copy)]
pub struct NativeSegmentOptions<'a> {
    pub optimization: NativeSegmentOptimization,
    pub native_tuning: bool,
    /// Guest PCs from an earlier profile. Other regions share the RAM access helper.
    pub hot_pcs: &'a [u64],
}

impl Default for NativeSegmentOptions<'_> {
    fn default() -> Self {
        Self {
            optimization: NativeSegmentOptimization::O1,
            native_tuning: cfg!(target_arch = "aarch64"),
            hot_pcs: &[],
        }
    }
}

/// Precomputed exact translation identity for a native segment scout.
/// Computing this hashes the ELF, bytecode plan, and domains without loading or
/// executing any shared library.
#[derive(Clone)]
pub struct PreparedSegmentKey<'a> {
    key: SegmentKey,
    profile: Profile,
    mode: DecodeMode,
    plan: NativeBasePlan<'a>,
    protected_words: Option<&'a ProtectedWords>,
    domains: Arc<RecordDomains>,
    optimization: Optimization,
    native_tuning: bool,
    hot_regions: Vec<u64>,
}

impl PreparedSegmentKey<'_> {
    /// Returns the record-domain table bound to this prepared key.
    pub fn domains(&self) -> &RecordDomains {
        &self.domains
    }
}

/// A compiled scout bound to an ELF and its source and census classifications.
#[derive(Clone)]
pub struct NativeSegmentProgram {
    program: BinaryJoltProgram,
    native: Arc<TranspiledProgram>,
    timings: CompileTimings,
    lowest: u64,
    domains: usize,
    words_per_row: usize,
}

enum SegmentCache {
    Process,
    Disk,
    Lookup,
}

impl NativeSegmentProgram {
    pub fn compile<'a>(
        program: &BinaryJoltProgram,
        mode: DecodeMode,
        plan: impl Into<NativeBasePlan<'a>>,
        protected_words: Option<ProtectedWords>,
        domains: &RecordDomains,
        options: NativeSegmentOptions<'_>,
    ) -> Result<Self, TranspileError> {
        Self::prepare(
            program,
            mode,
            plan.into(),
            protected_words,
            domains,
            options,
            SegmentCache::Process,
        )
    }

    /// Loads the compiled native scout from the process or disk cache, compiling
    /// and persisting it atomically on a cold miss.
    pub fn warm_disk_cached<'a>(
        program: &BinaryJoltProgram,
        mode: DecodeMode,
        plan: impl Into<NativeBasePlan<'a>>,
        protected_words: Option<ProtectedWords>,
        domains: &RecordDomains,
        options: NativeSegmentOptions<'_>,
    ) -> Result<Self, TranspileError> {
        Self::prepare(
            program,
            mode,
            plan.into(),
            protected_words,
            domains,
            options,
            SegmentCache::Disk,
        )
    }

    /// Loads a compatible process or disk translation without generating guest code.
    /// Missing, unsafe and unloadable entries all leave the caller free to interpret.
    pub fn load_disk_cached<'a>(
        program: &BinaryJoltProgram,
        mode: DecodeMode,
        plan: impl Into<NativeBasePlan<'a>>,
        protected_words: Option<ProtectedWords>,
        domains: &RecordDomains,
        options: NativeSegmentOptions<'_>,
    ) -> Result<Self, TranspileError> {
        Self::prepare(
            program,
            mode,
            plan.into(),
            protected_words,
            domains,
            options,
            SegmentCache::Lookup,
        )
    }

    /// Computes the exact translation identity for `program`, `plan`, and `domains`
    /// without touching the disk cache, spawning a compiler, or loading a shared library.
    pub fn prepare_key<'a>(
        program: &BinaryJoltProgram,
        mode: DecodeMode,
        plan: impl Into<NativeBasePlan<'a>>,
        protected_words: Option<&'a ProtectedWords>,
        domains: impl Into<Arc<RecordDomains>>,
        options: NativeSegmentOptions<'_>,
    ) -> Result<PreparedSegmentKey<'a>, TranspileError> {
        let plan = plan.into();
        let optimization = Self::validate_inputs(program, plan, options)?;
        let _ = *GENERATOR_FINGERPRINT;
        let domains = domains.into();
        let key = segment_key(program, mode, plan, protected_words, &domains, options);
        Ok(PreparedSegmentKey {
            key,
            profile: program.profile(),
            mode,
            plan,
            protected_words,
            domains,
            optimization,
            native_tuning: options.native_tuning,
            hot_regions: options.hot_regions(),
        })
    }

    /// Loads the compiled native scout using a precomputed [`PreparedSegmentKey`],
    /// compiling and persisting it atomically on a cold miss.
    pub fn warm_disk_cached_with_key<'a>(
        prepared: &PreparedSegmentKey<'_>,
        program: &BinaryJoltProgram,
        mode: DecodeMode,
        plan: impl Into<NativeBasePlan<'a>>,
        protected_words: Option<ProtectedWords>,
        domains: &RecordDomains,
        options: NativeSegmentOptions<'_>,
    ) -> Result<Self, TranspileError> {
        Self::prepare_with_key(
            prepared,
            program,
            mode,
            plan.into(),
            protected_words,
            domains,
            (options, SegmentCache::Disk),
        )
    }

    /// Loads a compatible process or disk translation using a precomputed
    /// [`PreparedSegmentKey`] without generating guest code.
    pub fn load_disk_cached_with_key<'a>(
        prepared: &PreparedSegmentKey<'_>,
        program: &BinaryJoltProgram,
        mode: DecodeMode,
        plan: impl Into<NativeBasePlan<'a>>,
        protected_words: Option<ProtectedWords>,
        domains: &RecordDomains,
        options: NativeSegmentOptions<'_>,
    ) -> Result<Self, TranspileError> {
        Self::prepare_with_key(
            prepared,
            program,
            mode,
            plan.into(),
            protected_words,
            domains,
            (options, SegmentCache::Lookup),
        )
    }

    fn validate_inputs(
        program: &BinaryJoltProgram,
        plan: NativeBasePlan<'_>,
        options: NativeSegmentOptions<'_>,
    ) -> Result<Optimization, TranspileError> {
        if !program.elf_bytes().starts_with(b"\x7fELF\x02\x01")
            || program.profile().supports_compressed()
        {
            return Err(TranspileError::TraceLog(
                "native scout requires little-endian ELF64 and four-byte text slots",
            ));
        }
        if program.profile() != plan.configuration().source_profile() {
            return Err(TranspileError::Identity);
        }
        Ok(segment_optimization(options.optimization))
    }

    fn prepare(
        program: &BinaryJoltProgram,
        mode: DecodeMode,
        plan: NativeBasePlan<'_>,
        protected_words: Option<ProtectedWords>,
        domains: &RecordDomains,
        options: NativeSegmentOptions<'_>,
        cache: SegmentCache,
    ) -> Result<Self, TranspileError> {
        let _ = Self::validate_inputs(program, plan, options)?;
        let key = segment_key(
            program,
            mode,
            plan,
            protected_words.as_ref(),
            domains,
            options,
        );
        Self::load_with_validated_key(
            key,
            program,
            mode,
            plan,
            protected_words,
            domains,
            (options, cache),
        )
    }

    fn prepare_with_key(
        prepared: &PreparedSegmentKey<'_>,
        program: &BinaryJoltProgram,
        mode: DecodeMode,
        plan: NativeBasePlan<'_>,
        protected_words: Option<ProtectedWords>,
        domains: &RecordDomains,
        (options, cache): (NativeSegmentOptions<'_>, SegmentCache),
    ) -> Result<Self, TranspileError> {
        let optimization = segment_optimization(options.optimization);
        if prepared.optimization != optimization
            || prepared.native_tuning != options.native_tuning
            || prepared.profile != program.profile()
            || prepared.mode != mode
            || prepared.key.image_hash() != program.elf_hash()
            || !same_protected_words(prepared.protected_words, protected_words.as_ref())
            || !same_hot_regions(&prepared.hot_regions, options)
            || !same_domains(&prepared.domains, domains)
        {
            return Err(TranspileError::Identity);
        }
        if !same_plan(prepared.plan, plan) {
            if program.profile() != plan.configuration().source_profile() {
                return Err(TranspileError::Identity);
            }
            let key = segment_key(
                program,
                mode,
                plan,
                protected_words.as_ref(),
                domains,
                options,
            );
            if prepared.key != key {
                return Err(TranspileError::Identity);
            }
        }
        Self::load_with_validated_key(
            prepared.key,
            program,
            mode,
            plan,
            protected_words,
            domains,
            (options, cache),
        )
    }

    fn load_with_validated_key(
        key: SegmentKey,
        program: &BinaryJoltProgram,
        mode: DecodeMode,
        plan: NativeBasePlan<'_>,
        protected_words: Option<ProtectedWords>,
        domains: &RecordDomains,
        (options, cache): (NativeSegmentOptions<'_>, SegmentCache),
    ) -> Result<Self, TranspileError> {
        let optimization = segment_optimization(options.optimization);
        let (native, timings) = key.get_or_load(|| {
            let hot_regions = options.hot_regions();
            let cache_path = match cache {
                SegmentCache::Process => None,
                SegmentCache::Disk | SegmentCache::Lookup => key
                    .disk_cache_path(
                        optimization,
                        options.native_tuning,
                        matches!(cache, SegmentCache::Disk),
                    )
                    .ok()
                    .flatten(),
            };
            let prepare = |binary, persist_to| {
                TranspiledProgram::prepare_execution(
                    program,
                    mode,
                    plan,
                    protected_words.clone(),
                    binary,
                    Some(CaptureBuild {
                        abi: CaptureAbi::Segment(plan, domains),
                        optimization,
                        retain_binary: false,
                        hot_regions: &hot_regions,
                        native_tuning: options.native_tuning,
                        persist_to,
                    }),
                )
            };
            if let Some(path) = cache_path.as_deref().filter(|p| is_safe_cached_library(p)) {
                let loaded = prepare(Some(PrebuiltBinary::Path(path)), None);
                if loaded.is_ok()
                    || matches!(
                        (&cache, &loaded),
                        (SegmentCache::Lookup, _) | (_, Err(TranspileError::WorkerPanicked(_)))
                    )
                {
                    return loaded;
                }
            }
            if matches!(cache, SegmentCache::Lookup) {
                return Err(TranspileError::Load("no cached native scout".into()));
            }
            prepare(None, cache_path.as_deref())
        })?;
        Ok(Self::bind(program, plan, domains, native, timings))
    }

    pub(crate) fn cached(
        program: &BinaryJoltProgram,
        mode: DecodeMode,
        bytecode: &Bytecode,
        protected: Option<&ProtectedWords>,
        domains: &RecordDomains,
    ) -> Option<Self> {
        if !has_segments() || program.profile() != bytecode.configuration().source_profile() {
            return None;
        }
        let plan = bytecode.into();
        let native = segment_key(
            program,
            mode,
            plan,
            protected,
            domains,
            NativeSegmentOptions::default(),
        )
        .lookup()?;
        Some(Self::bind(
            program,
            plan,
            domains,
            native,
            CompileTimings::default(),
        ))
    }

    fn bind(
        program: &BinaryJoltProgram,
        plan: NativeBasePlan<'_>,
        domains: &RecordDomains,
        native: Arc<TranspiledProgram>,
        timings: CompileTimings,
    ) -> Self {
        let port_width = |index: usize| {
            PortCall::from_key(
                native.program.instructions[index]
                    .instruction
                    .source_instruction()
                    .row()
                    .inline?,
            )
            .map(|call| call.ports().map(|port| port.words).sum())
        };
        let words_per_row = match plan {
            NativeBasePlan::Registered(_) => native
                .program
                .table
                .port_calls()
                .iter()
                .filter_map(|&pc| native.program.table.lookup(pc))
                .filter_map(|index| port_width(index as usize))
                .fold(2, usize::max),
            NativeBasePlan::Fixture(_) => native
                .program
                .instructions
                .iter()
                .enumerate()
                .filter(|(_, instruction)| instruction.port_call().is_some())
                .filter_map(|(index, _)| port_width(index))
                .fold(2, usize::max),
        };
        Self {
            timings,
            program: program.clone(),
            native,
            lowest: plan.lowest_address(),
            domains: domains.count(),
            words_per_row,
        }
    }

    pub const fn timings(&self) -> CompileTimings {
        self.timings
    }

    pub fn start(&self, inputs: TraceInputs) -> Result<Scout, TranspileError> {
        self.start_with_ram(inputs, None)
    }

    /// Uses the admitted RAM when present. Only device I/O comes from the inputs.
    pub fn start_with_ram(
        &self,
        inputs: TraceInputs,
        image: Option<&[(u64, u64)]>,
    ) -> Result<Scout, TranspileError> {
        let device = checked_device(&inputs)?;
        let layout = &device.memory_layout;
        if layout.get_lowest_address() != self.lowest
            || self.native.program_end > layout.stack_end
            || layout.ram_size()? > isize::MAX as u64
            || layout.max_output_size > isize::MAX as u64
        {
            return Err(TranspileError::TraceLog(
                "invalid native scout memory layout",
            ));
        }
        self.native.check_program_identity(&self.program)?;
        let cpu = if let Some(image) = image {
            let words = RamWords::from_admitted_image(layout, image, self.native.has_tohost)
                .ok_or(TranspileError::TraceLog("invalid scout RAM image"))?;
            SourceCpu::from_device(self.native.entry, words, device, inputs.advice_tape)
        } else {
            let memory_init = self.native.segment_memory_init(self.program.elf_bytes())?;
            self.native
                .loaded
                .instantiate(&self.program, inputs, device, &memory_init)?
        };
        Scout::native(
            self.native.source_execution(cpu),
            self.clone(),
            self.domains,
        )
        .map_err(|_| TranspileError::TraceLog("invalid native scout geometry"))
    }
}

#[repr(C)]
struct SegmentLog {
    tape: *mut u64,
    undo: *mut SegmentUndo,
    ports: *mut PortRecord,
    post: *mut u64,
    dirty_pages: *mut u64,
    dirty_bits: *mut u64,
    counts: *mut u64,
    census: *mut Census,
    calls: *mut CallCounts,
    post_origin: u64,
    tape_start: *const u64,
    post_start: *const u64,
    port: SegmentPortFn,
    scratch: *mut [PortWords; 3],
}

type SegmentPortFn = unsafe extern "C" fn(
    *mut c_void,
    *mut [PortWords; 3],
    u64,
    usize,
    *const [u64; 3],
    *mut SegmentPort,
    *mut *mut u64,
) -> c_int;

#[repr(C)]
#[derive(Clone, Copy)]
struct PortInput {
    address: u64,
    words: *const u64,
    len: usize,
}

#[repr(C)]
struct SegmentPort {
    input: [PortInput; 3],
    writer: usize,
    post: [u64; MAX_PORT_WORDS],
}

impl NativeSegmentProgram {
    #[expect(
        clippy::too_many_arguments,
        reason = "the generated writer borrows disjoint scout buffers for one synchronous call"
    )]
    pub(crate) fn run(
        &self,
        execution: &mut SourceExecution,
        data: &mut SegmentData,
        undo: &mut Vec<SegmentUndo>,
        dirty: &mut DirtyPages,
        census: &mut Census,
        scratch: &mut [PortWords; 3],
        calls: &mut CallCounts,
        terminal: &mut Option<(TerminalEffect, bool)>,
    ) -> Result<Result<bool, SourceTraceError>, SegmentError> {
        // The low half of a GF pair may extend the budget by one row.
        const MAX_ROWS: usize = SEGMENT_ROWS + 1;
        let words = MAX_ROWS * self.words_per_row;
        reserve(&mut data.tape, words)?;
        reserve(&mut data.ports, MAX_ROWS)?;
        reserve(&mut data.post_words, words)?;
        reserve(undo, words)?;
        let pages = words.min(dirty.bits.len() * 64 - dirty.pages.len());
        reserve(&mut dirty.pages, pages)?;
        let mut base = NativeBaseLog::new(&mut execution.cpu, &execution.program.table)?;
        base.source_row = execution.dimensions.trace_length;
        let first_row = base.source_row;
        let post = spare(&mut data.post_words);
        let mut log = SegmentLog {
            tape: spare(&mut data.tape),
            undo: spare(undo),
            ports: spare(&mut data.ports),
            post,
            dirty_pages: spare(&mut dirty.pages),
            dirty_bits: dirty.bits.as_mut_ptr(),
            counts: data.record_counts[census.record_start as usize..].as_mut_ptr(),
            census,
            calls,
            post_origin: data.post_words.len() as u64,
            tape_start: data.tape.as_ptr(),
            post_start: post,
            port: segment_port,
            scratch,
        };
        base.segment = std::ptr::from_mut(&mut log).cast();
        let stop = self.native.run_native(
            &execution.program,
            &mut execution.cpu,
            &mut execution.dimensions,
            NativeOutput::Segment(&mut base, terminal),
            SEGMENT_ROWS,
        );
        // SAFETY: each row appends at most the decoded port width or two
        // scalar words. Each dirty page needs a write and is appended once.
        unsafe {
            extend(&mut data.tape, log.tape);
            extend(undo, log.undo);
            extend(&mut data.ports, log.ports);
            extend(&mut data.post_words, log.post);
            extend(&mut dirty.pages, log.dirty_pages);
        }
        census.rows = (execution.dimensions.trace_length - first_row) as u64;
        base.common
            .finish_ram(&mut execution.cpu, &mut execution.dimensions);
        match stop {
            Ok(NativeStop::Finished) => Ok(Ok(false)),
            Ok(NativeStop::Budget) => Ok(Ok(true)),
            Err(TranspileError::Trace(SourceExecutionError::Source(error))) => Ok(Err(error)),
            Err(error) => Err(error.into()),
            Ok(NativeStop::Call) => {
                Err(TranspileError::TraceLog("unexpected native scout exit").into())
            }
        }
    }
}

fn same_plan(lhs: NativeBasePlan<'_>, rhs: NativeBasePlan<'_>) -> bool {
    match (lhs, rhs) {
        (NativeBasePlan::Registered(lhs), NativeBasePlan::Registered(rhs)) => ptr::eq(lhs, rhs),
        (NativeBasePlan::Fixture(lhs), NativeBasePlan::Fixture(rhs)) => ptr::eq(lhs, rhs),
        (NativeBasePlan::Registered(_), NativeBasePlan::Fixture(_))
        | (NativeBasePlan::Fixture(_), NativeBasePlan::Registered(_)) => false,
    }
}

fn same_protected_words(lhs: Option<&ProtectedWords>, rhs: Option<&ProtectedWords>) -> bool {
    lhs.map(ProtectedWords::ranges) == rhs.map(ProtectedWords::ranges)
}

fn same_hot_regions(prepared: &[u64], options: NativeSegmentOptions<'_>) -> bool {
    if options.hot_pcs.is_empty() {
        prepared.is_empty()
    } else {
        prepared == options.hot_regions().as_slice()
    }
}

fn same_domains(lhs: &RecordDomains, rhs: &RecordDomains) -> bool {
    lhs.count() == rhs.count() && lhs.straddles() == rhs.straddles() && lhs.starts() == rhs.starts()
}

fn reserve<T>(slab: &mut Vec<T>, additional: usize) -> Result<(), TranspileError> {
    slab.try_reserve(additional)
        .map_err(|error| TranspileError::Allocation(error.to_string()))
}

fn spare<T>(slab: &mut Vec<T>) -> *mut T {
    slab.as_mut_ptr().wrapping_add(slab.len())
}

unsafe fn extend<T>(slab: &mut Vec<T>, end: *mut T) {
    // SAFETY: the caller proves that the cursor bounds the initialized prefix.
    unsafe {
        let count = end.offset_from(spare(slab)) as usize;
        slab.set_len(slab.len() + count);
    }
}

unsafe extern "C" fn segment_port(
    context: *mut c_void,
    scratch: *mut [PortWords; 3],
    pc: u64,
    row: usize,
    bases: *const [u64; 3],
    output: *mut SegmentPort,
    ram: *mut *mut u64,
) -> c_int {
    // SAFETY: all pointers are synchronous loans from this scout's run and the
    // emitted call site. Scratch words remain borrowed until C appends the port.
    let (context, scratch, bases, output) = unsafe {
        (
            &mut *context.cast::<Context<'_>>(),
            &mut *scratch,
            *bases,
            &mut *output,
        )
    };
    context.callback(|context| {
        let invalid = || TranspileError::TraceLog("unknown native scout port");
        let index = context.program.table.lookup(pc).ok_or_else(invalid)?;
        let decoded = &context.program.instructions[index as usize];
        let call = decoded
            .instruction
            .source_instruction()
            .row()
            .inline
            .and_then(PortCall::from_key)
            .ok_or_else(invalid)?;
        let _ = context.run_fixture_call(pc, row, bases, Some(scratch))?;
        output.input.fill(PortInput {
            address: 0,
            words: null(),
            len: 0,
        });
        for (index, (port, snapshot)) in call.ports().zip(scratch).enumerate() {
            output.input[index] = PortInput {
                address: snapshot.first_address,
                words: snapshot.pre_words.as_ptr(),
                len: snapshot.pre_words.len(),
            };
            if port.access.writes() {
                output.writer = index;
                for (lane, word) in output.post[..port.words].iter_mut().enumerate() {
                    *word = context
                        .cpu
                        .ram
                        .load_doubleword_raw(snapshot.first_address + 8 * lane as u64);
                }
            }
        }
        // SAFETY: the native caller owns this pointer slot.
        unsafe { *ram = context.cpu.ram.data.native_flat_parts_tracked().0 };
        Ok(())
    })
}
