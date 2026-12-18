use binary_jolt_arith::{Configuration, TraceExponent};
#[cfg(all(test, feature = "cuda", feature = "test-utils"))]
use binary_jolt_cuda::device::telemetry::ProofExecution;
use binary_jolt_cuda::{
    continuation_plan::{AdvisedCut, StrictReleaseStreamPlan},
    strict_release_configuration_capability, CapabilityMiss, CudaBackend, MemoryWork,
};
#[cfg(feature = "test-utils")]
use binary_jolt_cuda::{
    continuation_plan::{ReleaseOracles, ReleaseStream, WorkingCut},
    device::telemetry::{monotonic_ns as cuda_monotonic_ns, reset_request_telemetry},
    prime_expansion_prebuild_pool, prime_sparse_round_matrices, prime_staging_pack_pool,
    ContinuationPlanError, CudaSession, WarmPool,
};
#[cfg(feature = "test-utils")]
use binary_jolt_isa::DecodeMode;
#[cfg(all(
    feature = "test-utils",
    unix,
    any(target_arch = "aarch64", target_arch = "x86_64")
))]
use binary_jolt_prover::continuation::RecordBudget;
#[cfg(all(
    feature = "test-utils",
    unix,
    any(target_arch = "aarch64", target_arch = "x86_64")
))]
use binary_jolt_prover::prover::enter_warm_teardown_lease;
#[cfg(feature = "test-utils")]
use binary_jolt_prover::{
    continuation::{
        AssembledChunk, ChunkSealer, ChunkingError, OverlappedStream, PlannedChunk, ScoutTimings,
        StreamChunk,
    },
    error::BinaryJoltProverError,
    prover::{
        clear_request_caches, dispose_panic_payload, latch_warm_teardown, latch_warm_teardown_join,
        prime_program_tables, record_warm_teardown_fault, ProverPreprocessing, ProvingBackend,
        WarmFaultScope, WarmRequestFault, WarmTeardownWatchdog,
    },
};
#[cfg(all(
    feature = "test-utils",
    unix,
    any(target_arch = "aarch64", target_arch = "x86_64")
))]
use binary_jolt_tracer::transpile::{NativeSegmentOptions, NativeSegmentProgram};
#[cfg(feature = "test-utils")]
use binary_jolt_tracer::{BinaryJoltProgram, WorkerPanicContext, WorkerPanicScope};
use binary_jolt_verifier::{
    admission::{Admission, AdmissionError, ContinuationPolicy, DescriptorPolicy},
    advice::AdviceRegion,
};
#[cfg(feature = "test-utils")]
use binary_jolt_verifier::{
    advice::check_context,
    statement::Statement,
    whir::{params::ParameterSet, WhirBits},
};
#[cfg(feature = "test-utils")]
use common::jolt_device::{MemoryConfig, MemoryLayout};
#[cfg(all(unix, feature = "test-utils"))]
use libc::{_exit, clock_gettime, timespec, CLOCK_THREAD_CPUTIME_ID};
#[cfg(feature = "test-utils")]
use serde_json::Value;
#[cfg(feature = "test-utils")]
use std::any::Any;
#[cfg(feature = "test-utils")]
use std::cell::Cell;
#[cfg(feature = "test-utils")]
use std::env;
#[cfg(feature = "test-utils")]
use std::ffi::OsStr;
#[cfg(feature = "test-utils")]
use std::mem;
#[cfg(feature = "test-utils")]
use std::panic::{self, catch_unwind, AssertUnwindSafe};
#[cfg(all(not(unix), feature = "test-utils"))]
use std::process;
#[cfg(feature = "test-utils")]
use std::sync::{
    atomic::{AtomicBool, Ordering},
    mpsc::{channel, sync_channel, SyncSender},
    Arc, Condvar, Mutex, MutexGuard, OnceLock, PoisonError, TryLockError,
};
#[cfg(feature = "test-utils")]
use std::thread::{self, Builder, JoinHandle, ScopedJoinHandle};
#[cfg(feature = "test-utils")]
use std::time::{Duration, Instant};
use std::{
    error::Error,
    fmt::{Display, Formatter, Result as FmtResult},
};

#[cfg(feature = "test-utils")]
use super::{
    check_guest_layout, monotonic_ns, AdmittedBlockProgram, BlockChunkTiming, BlockChunkWire,
    BlockProgram, BlockSource, CutPlanner, PreStartedScout, PreparedBlock, PreparedProgram,
    RamPlan, ScoutRetentionOutcome, ScoutWorkerPanic, ScoutedBlock, StreamResult,
};
#[cfg(all(
    feature = "test-utils",
    unix,
    any(target_arch = "aarch64", target_arch = "x86_64")
))]
use super::{load_native_scout_isolated, native_scout_enabled, NativeLoadOutcome};
use super::{ProgramRequest, StreamEvent, StreamPurpose};
use crate::{tree::check_chunks, ChunkSource, PipelineResult};

#[cfg(all(
    feature = "test-utils",
    unix,
    any(target_arch = "aarch64", target_arch = "x86_64")
))]
struct CancelAndJoin {
    cancel: Arc<AtomicBool>,
    handle: Option<JoinHandle<()>>,
}

#[cfg(all(
    feature = "test-utils",
    unix,
    any(target_arch = "aarch64", target_arch = "x86_64")
))]
impl CancelAndJoin {
    fn finish(mut self) -> Result<(), &'static str> {
        self.cancel.store(true, Ordering::Release);
        let Some(handle) = self.handle.take() else {
            return Ok(());
        };
        handle.join().map_err(|payload| {
            dispose_panic_payload(payload);
            "native compiler warmup thread panicked"
        })
    }
}

#[cfg(all(
    feature = "test-utils",
    unix,
    any(target_arch = "aarch64", target_arch = "x86_64")
))]
impl Drop for CancelAndJoin {
    fn drop(&mut self) {
        self.cancel.store(true, Ordering::Release);
        if let Some(handle) = self.handle.take() {
            if let Err(payload) = handle.join() {
                dispose_panic_payload(payload);
            }
        }
    }
}

#[cfg(all(
    test,
    feature = "test-utils",
    unix,
    any(target_arch = "aarch64", target_arch = "x86_64")
))]
pub(super) mod key_prep_hook {
    use std::sync::{
        atomic::{AtomicBool, AtomicUsize, Ordering},
        Mutex, MutexGuard, PoisonError,
    };

    static LOCK: Mutex<()> = Mutex::new(());
    static STARTS: AtomicUsize = AtomicUsize::new(0);
    static PANIC_ON_PREP: AtomicBool = AtomicBool::new(false);

    pub(in crate::block_stream) struct Guard<'a> {
        _lock: MutexGuard<'a, ()>,
        starts: &'static AtomicUsize,
    }

    impl Guard<'_> {
        pub(in crate::block_stream) fn starts(&self) -> usize {
            self.starts.load(Ordering::Acquire)
        }
    }

    impl Drop for Guard<'_> {
        fn drop(&mut self) {
            PANIC_ON_PREP.store(false, Ordering::Release);
            STARTS.store(0, Ordering::Release);
        }
    }

    pub(in crate::block_stream) fn install(panic_on_prep: bool) -> Guard<'static> {
        let lock = LOCK.lock().unwrap_or_else(PoisonError::into_inner);
        STARTS.store(0, Ordering::Release);
        PANIC_ON_PREP.store(panic_on_prep, Ordering::Release);
        Guard {
            _lock: lock,
            starts: &STARTS,
        }
    }

    pub(super) fn on_prep_start() {
        let _ = STARTS.fetch_add(1, Ordering::AcqRel);
        assert!(
            !PANIC_ON_PREP.load(Ordering::Acquire),
            "injected native key-prep panic"
        );
    }
}

#[cfg(all(
    feature = "test-utils",
    unix,
    any(target_arch = "aarch64", target_arch = "x86_64")
))]
struct KeyPrepJoinGuard<'s, T> {
    handle: Option<ScopedJoinHandle<'s, Option<T>>>,
    warm: bool,
}

#[cfg(all(
    feature = "test-utils",
    unix,
    any(target_arch = "aarch64", target_arch = "x86_64")
))]
impl<T> KeyPrepJoinGuard<'_, T> {
    fn join(&mut self) -> Result<Option<T>, &'static str> {
        let Some(handle) = self.handle.take() else {
            return Ok(None);
        };
        if !self.warm {
            return handle.join().map_err(|payload| {
                dispose_panic_payload(payload);
                "native key-prep thread panicked"
            });
        }
        let join_latch = latch_warm_teardown_join();
        match handle.join() {
            Ok(key) => {
                if let Some(latch) = join_latch {
                    latch.release();
                }
                Ok(key)
            }
            Err(payload) => {
                latch_warm_teardown(true);
                record_warm_teardown_fault(|| "native key-prep thread panicked".to_owned());
                dispose_panic_payload(payload);
                Err("native key-prep thread panicked")
            }
        }
    }
}

#[cfg(all(
    feature = "test-utils",
    unix,
    any(target_arch = "aarch64", target_arch = "x86_64")
))]
impl<T> Drop for KeyPrepJoinGuard<'_, T> {
    fn drop(&mut self) {
        if let Some(handle) = self.handle.take() {
            if !self.warm {
                if let Err(payload) = handle.join() {
                    dispose_panic_payload(payload);
                }
                return;
            }
            let _lease = enter_warm_teardown_lease(thread::panicking());
            if let Err(payload) = handle.join() {
                record_warm_teardown_fault(|| "native key-prep thread panicked".to_owned());
                dispose_panic_payload(payload);
            }
        }
    }
}

#[cfg(feature = "test-utils")]
struct PrecheckedReleaseStream {
    region: AdviceRegion,
    trace: TraceExponent,
    genesis: Statement,
    parameters: ParameterSet,
}

#[cfg(feature = "test-utils")]
fn precheck_release_stream(
    scout_program: &BlockProgram,
    public_input: &[u8],
    expected_output: &[u8],
    advice_len: usize,
    chunk_cap: u32,
    log_t: u8,
) -> PipelineResult<PrecheckedReleaseStream> {
    let layout = MemoryLayout::try_new(&scout_program.memory)?;
    let region = AdviceRegion::new(&layout, u64::try_from(advice_len)?)?;
    let trace = TraceExponent::try_from(u64::from(log_t))?;
    let genesis = scout_program
        .genesis(public_input.to_vec(), expected_output.to_vec())
        .map_err(|error| -> Box<dyn Error> { error })?;
    let parameters = scout_program.preprocessing.registered_parameters()?;
    if chunk_cap == 0 {
        return Err(ChunkingError::Dimension.into());
    }
    check_context(scout_program.preprocessing.verifier(), &genesis, trace)
        .map_err(|error| ChunkingError::from(BinaryJoltProverError::from(error)))?;
    Ok(PrecheckedReleaseStream {
        region,
        trace,
        genesis,
        parameters,
    })
}

#[cfg(feature = "test-utils")]
fn run_scoped_pair<A, B>(
    background_panic: &'static str,
    foreground_panic: &'static str,
    background: impl FnOnce() -> StreamResult<A> + Send,
    foreground: impl FnOnce() -> StreamResult<B>,
) -> StreamResult<(A, B)>
where
    A: Send,
{
    thread::scope(|scope| {
        let handle = Builder::new().spawn_scoped(scope, background)?;
        let fg = catch_unwind(AssertUnwindSafe(foreground))
            .unwrap_or_else(|_| Err(foreground_panic.into()));
        let bg = handle
            .join()
            .unwrap_or_else(|_| Err(background_panic.into()));
        Ok((bg?, fg?))
    })
}

#[cfg(feature = "test-utils")]
struct JoinOnDrop<T>(Option<JoinHandle<T>>);

#[cfg(feature = "test-utils")]
impl<T> JoinOnDrop<T> {
    const fn new(handle: JoinHandle<T>) -> Self {
        Self(Some(handle))
    }

    fn join(mut self) -> Result<T, Box<dyn Any + Send>> {
        match self.0.take() {
            Some(handle) => handle.join(),
            None => Err(Box::new("thread handle already joined")),
        }
    }
}

#[cfg(feature = "test-utils")]
impl<T> Drop for JoinOnDrop<T> {
    fn drop(&mut self) {
        if let Some(handle) = self.0.take() {
            let _ = handle.join();
        }
    }
}

/// A failed live proof may have already delivered a prefix to the wire observer.
#[cfg(feature = "test-utils")]
#[derive(Debug)]
pub struct ReleaseStreamError {
    pub published: usize,
    pub source: Box<dyn Error>,
}

#[cfg(feature = "test-utils")]
impl Display for ReleaseStreamError {
    fn fmt(&self, f: &mut Formatter<'_>) -> FmtResult {
        write!(
            f,
            "stream failed after {} publications: {}",
            self.published, self.source
        )
    }
}

#[cfg(feature = "test-utils")]
impl Error for ReleaseStreamError {
    fn source(&self) -> Option<&(dyn Error + 'static)> {
        Some(self.source.as_ref())
    }
}

#[cfg(feature = "test-utils")]
pub(super) struct Streaming<'a> {
    session: &'a ReleaseStream<'a>,
    trace: TraceExponent,
    #[cfg(all(test, feature = "cuda"))]
    hold_plan_until_assemble: bool,
}

#[cfg(feature = "test-utils")]
impl Streaming<'_> {
    pub(super) fn prove(
        &self,
        request: ProgramRequest<'_>,
        prepared: PreparedBlock<'_>,
        admission: &Admission,
        (run, workload, route): (&str, &str, &str),
        mut observe: impl FnMut(BlockChunkTiming, BlockChunkWire<'_>) -> PipelineResult<()>,
        emit_marker: impl FnMut(Value) -> PipelineResult<()>,
    ) -> PipelineResult<()> {
        let mut published = 0;
        request
            .prove_markers_inner(
                Some(prepared),
                admission,
                (self.session.oracles(), self),
                run,
                workload,
                route,
                |timing, wire| {
                    observe(timing, wire)?;
                    published += 1;
                    Ok(())
                },
                emit_marker,
            )
            .map_err(|source| ReleaseStreamError { published, source }.into())
    }
}

#[cfg(feature = "test-utils")]
impl CutPlanner for Streaming<'_> {
    type Plan = WorkingCut;
    const BUFFERED_CUTS: usize = 1;

    fn prepare(&self, plan: &WorkingCut, chunk: &AssembledChunk) {
        plan.prepare_expansion(chunk.witness());
        self.session.prepare_ingress(plan, chunk);
    }

    fn plan(
        &self,
        preprocessing: &ProverPreprocessing<WhirBits>,
        genesis: &Statement,
        cut: &PlannedChunk,
    ) -> StreamResult<WorkingCut> {
        let _span = tracing::info_span!("continuation.cut.plan", chunk = cut.index()).entered();
        let families = cut.family_descriptor(preprocessing, genesis, self.trace)?;
        let refusal = |error: Box<dyn Error>| ContinuationPlanError::StreamCut {
            index: cut.index(),
            reason: error.to_string(),
        };
        let descriptor =
            AdvisedCut::new(&families, cut.snapshot_out_log_words()?).map_err(refusal)?;
        self.session
            .plan_cut(
                preprocessing,
                self.trace.get(),
                cut.index(),
                cut.geometry().role,
                &descriptor,
            )
            .map_err(|error| refusal(error).into())
    }

    fn plan_and_assemble(
        &self,
        preprocessing: &ProverPreprocessing<WhirBits>,
        genesis: &Statement,
        cut: PlannedChunk,
        assemble: impl FnOnce(PlannedChunk) -> StreamResult<AssembledChunk>,
    ) -> StreamResult<(WorkingCut, AssembledChunk)> {
        let index = cut.index();
        let role = cut.geometry().role;
        let families = cut.family_descriptor(preprocessing, genesis, self.trace)?;
        let refusal = |error: Box<dyn Error>| ContinuationPlanError::StreamCut {
            index,
            reason: error.to_string(),
        };
        let descriptor =
            AdvisedCut::new(&families, cut.snapshot_out_log_words()?).map_err(refusal)?;
        self.session
            .prepare_snapshot_slots(role, &descriptor)
            .map_err(refusal)?;
        let dispatch = tracing::dispatcher::get_default(Clone::clone);
        let strict_teardown = self.session.is_strict_teardown();
        if !strict_teardown {
            #[cfg(all(test, feature = "cuda"))]
            let (release, wait) = self.hold_plan_until_assemble.then(channel::<()>).unzip();
            return run_scoped_pair(
                "cut planning thread panicked",
                "chunk assembly panicked",
                move || {
                    #[cfg(all(test, feature = "cuda"))]
                    if let Some(rx) = wait {
                        let _ = rx.recv();
                    }
                    tracing::dispatcher::with_default(&dispatch, || {
                        let _span =
                            tracing::info_span!("continuation.cut.plan", chunk = index).entered();
                        self.session
                            .plan_cut(preprocessing, self.trace.get(), index, role, &descriptor)
                            .map_err(|error| -> Box<dyn Error + Send + Sync> {
                                ContinuationPlanError::StreamCut {
                                    index,
                                    reason: error.to_string(),
                                }
                                .into()
                            })
                    })
                },
                move || {
                    #[cfg(all(test, feature = "cuda"))]
                    let _release = release;
                    assemble(cut)
                },
            );
        }
        thread::scope(|scope| {
            #[cfg(all(test, feature = "cuda"))]
            let (release, wait) = self.hold_plan_until_assemble.then(channel::<()>).unzip();
            let plan = Builder::new().spawn_scoped(scope, move || {
                #[cfg(all(test, feature = "cuda"))]
                if let Some(rx) = wait {
                    let _ = rx.recv();
                }
                tracing::dispatcher::with_default(&dispatch, || {
                    let _span =
                        tracing::info_span!("continuation.cut.plan", chunk = index).entered();
                    self.session
                        .plan_cut(preprocessing, self.trace.get(), index, role, &descriptor)
                        .map_err(|error| -> Box<dyn Error + Send + Sync> {
                            ContinuationPlanError::StreamCut {
                                index,
                                reason: error.to_string(),
                            }
                            .into()
                        })
                })
            })?;
            struct PlanJoinGuard<'s>(Option<ScopedJoinHandle<'s, StreamResult<WorkingCut>>>);
            impl Drop for PlanJoinGuard<'_> {
                fn drop(&mut self) {
                    if let Some(handle) = self.0.take() {
                        latch_warm_teardown(true);
                        if let Err(payload) = handle.join() {
                            record_warm_teardown_fault(|| {
                                "cut planning thread panicked".to_owned()
                            });
                            dispose_panic_payload(payload);
                        }
                    }
                }
            }
            let mut plan_guard = PlanJoinGuard(Some(plan));
            let witness = assemble(cut);
            #[cfg(all(test, feature = "cuda"))]
            drop(release);
            if witness.is_err() {
                latch_warm_teardown(true);
            }
            let join_latch = witness.is_ok().then(latch_warm_teardown_join).flatten();
            let plan = match plan_guard.0.take() {
                Some(handle) => match handle.join() {
                    Ok(result) => {
                        if let Some(latch) = join_latch {
                            latch.release();
                        }
                        result
                    }
                    Err(payload) => {
                        latch_warm_teardown(true);
                        record_warm_teardown_fault(|| "cut planning thread panicked".to_owned());
                        dispose_panic_payload(payload);
                        return Err("cut planning thread panicked".into());
                    }
                },
                None => return Err("cut planning thread missing".into()),
            };
            Ok((plan?, witness?))
        })
    }

    fn push(
        &self,
        plan: WorkingCut,
        preprocessing: &ProverPreprocessing<WhirBits>,
        stream: &mut OverlappedStream,
        sealer: &mut ChunkSealer<'_, WhirBits, impl ProvingBackend>,
        witness: AssembledChunk,
    ) -> StreamResult<Option<StreamChunk>> {
        self.session
            .with_cut(plan, preprocessing, |session| {
                sealer.with_cut_backend(session, |cut| stream.push(cut, witness))
            })?
            .map_err(Into::into)
    }
}

#[cfg(all(unix, feature = "test-utils"))]
fn thread_cpu_ns() -> u64 {
    let mut stamp = timespec {
        tv_sec: 0,
        tv_nsec: 0,
    };
    // SAFETY: `stamp` is a writable, properly aligned `timespec` on the stack.
    if unsafe { clock_gettime(CLOCK_THREAD_CPUTIME_ID, &raw mut stamp) } != 0 {
        return 0;
    }
    let secs = u64::try_from(stamp.tv_sec).unwrap_or(0);
    let nanos = u64::try_from(stamp.tv_nsec).unwrap_or(0);
    secs.saturating_mul(1_000_000_000).saturating_add(nanos)
}

#[cfg(all(not(unix), feature = "test-utils"))]
fn thread_cpu_ns() -> u64 {
    0
}

#[cfg(feature = "test-utils")]
pub(super) struct PrestartedScoutInput<'a> {
    pub(super) scout: &'a BlockProgram,
    pub(super) genesis: &'a Statement,
    pub(super) parameters: &'a ParameterSet,
    pub(super) advice: &'a [u8],
    pub(super) ram: RamPlan<'a>,
    pub(super) chunk_cap: u32,
    pub(super) log_t: u8,
    pub(super) stream_started: Instant,
    pub(super) cancel: Arc<AtomicBool>,
}

#[cfg(feature = "test-utils")]
fn scout_worker_panic_error(message: &'static str) -> Box<dyn Error + Send + Sync> {
    Box::new(ScoutWorkerPanic(message))
}

#[cfg(all(
    test,
    feature = "test-utils",
    unix,
    any(target_arch = "aarch64", target_arch = "x86_64")
))]
pub(super) fn run_prestarted_scout(
    input: PrestartedScoutInput<'_>,
    send: SyncSender<PlannedChunk>,
) -> StreamResult<()> {
    run_prestarted_scout_with_mode(input, send, false).0
}

#[cfg(feature = "test-utils")]
pub(super) fn run_prestarted_scout_checked(
    input: PrestartedScoutInput<'_>,
    send: SyncSender<PlannedChunk>,
) -> (StreamResult<()>, Option<&'static str>) {
    run_prestarted_scout_with_mode(input, send, false)
}

#[cfg(feature = "test-utils")]
fn run_prestarted_scout_with_mode(
    input: PrestartedScoutInput<'_>,
    send: SyncSender<PlannedChunk>,
    warm: bool,
) -> (StreamResult<()>, Option<&'static str>) {
    let PrestartedScoutInput {
        scout: scout_ref,
        genesis,
        parameters,
        advice,
        ram,
        chunk_cap,
        log_t,
        stream_started,
        cancel,
    } = input;
    let (result, worker_panic) = thread::scope(|_scout_scope| {
        let scout_spawned = Instant::now();
        let _span =
            tracing::info_span!("continuation.block.trace", start_ns = monotonic_ns()).entered();
        let preprocessing = &scout_ref.preprocessing;
        #[cfg(all(unix, any(target_arch = "aarch64", target_arch = "x86_64")))]
        let mut key_prep = KeyPrepJoinGuard {
            handle: native_scout_enabled()
                .then(|| {
                    let panic_context = WorkerPanicContext::current();
                    Builder::new()
                        .name("jolt-native-key-prep".into())
                        .spawn_scoped(_scout_scope, move || {
                            panic_context.in_scope(|| {
                                #[cfg(test)]
                                key_prep_hook::on_prep_start();
                                let domains =
                                    RecordBudget::scout_domains_for(preprocessing, log_t).ok()?;
                                NativeSegmentProgram::prepare_key(
                                    &scout_ref.source,
                                    DecodeMode::DataHoles,
                                    preprocessing.bytecode(),
                                    Some(&scout_ref.protected),
                                    domains,
                                    NativeSegmentOptions::default(),
                                )
                                .ok()
                            })
                        })
                        .ok()
                })
                .flatten(),
            warm,
        };
        let body_result = (|| -> StreamResult<()> {
            let builder = ram
                .builder(preprocessing, genesis, log_t, parameters)?
                .with_scout_advice(advice, chunk_cap)?;
            let cutter = builder
                .into_scout_cutter()?
                .with_chunk0_streaming()
                .with_cancel(Arc::clone(&cancel));
            let cutter = if warm {
                cutter.with_warm_teardown()
            } else {
                cutter
            };
            let source = BlockSource {
                genesis,
                source: &scout_ref.source,
                preprocessing,
                memory: scout_ref.memory,
                protected: &scout_ref.protected,
                advice,
            };
            let native_scout = Cell::new(false);
            let chunk_start = Cell::new(Instant::now());
            let chunk_cpu_start = Cell::new(0_u64);
            let builder_ms = Cell::new(0.0_f64);
            let native_load_ms = Cell::new(0.0_f64);
            let interp_start_ms = Cell::new(0.0_f64);
            let mut exec_elapsed = Duration::ZERO;
            let mut total_cpu_ns = 0_u64;
            let mut total_timings = ScoutTimings::default();
            let _ = cutter.plan_execution(
                |domains, image| {
                    let b_ms = scout_spawned.elapsed().as_secs_f64() * 1e3;
                    builder_ms.set(b_ms);
                    if cancel.load(Ordering::Acquire) {
                        return Err("scout cancelled".into());
                    }
                    #[cfg(all(unix, any(target_arch = "aarch64", target_arch = "x86_64")))]
                    let (scout, status) = {
                        let load_started = Instant::now();
                        let prepared_key = key_prep
                            .join()
                            .map_err(scout_worker_panic_error)?
                            .filter(|key| key.domains() == &domains);
                        let load_outcome = load_native_scout_isolated(
                            source.source,
                            source.preprocessing,
                            source.protected,
                            &domains,
                            prepared_key,
                        );
                        let load_ms = if matches!(load_outcome, NativeLoadOutcome::Disabled) {
                            0.0
                        } else {
                            load_started.elapsed().as_secs_f64() * 1e3
                        };
                        source.start_with_outcome(domains, image, load_outcome, load_ms)?
                    };
                    #[cfg(not(all(unix, any(target_arch = "aarch64", target_arch = "x86_64"))))]
                    let (scout, status) = source.start_with_mode(domains, image)?;
                    native_scout.set(status.used_native);
                    native_load_ms.set(status.load_ms);
                    interp_start_ms.set(status.interp_ms);
                    tracing::info_span!(
                        "continuation.block.pre.native_scout",
                        used_native = status.used_native,
                        reason = status.reason.as_str(),
                        builder_ms = b_ms,
                        load_ms = status.load_ms,
                        interp_ms = status.interp_ms,
                        since_stream_ms = stream_started.elapsed().as_secs_f64() * 1e3
                    )
                    .in_scope(|| {});
                    chunk_start.set(Instant::now());
                    chunk_cpu_start.set(thread_cpu_ns());
                    Ok(scout)
                },
                |scout| source.check_halt(scout, None),
                |cut| {
                    let chunk_elapsed = chunk_start.get().elapsed();
                    let chunk_cpu_ns = thread_cpu_ns().saturating_sub(chunk_cpu_start.get());
                    exec_elapsed += chunk_elapsed;
                    total_cpu_ns = total_cpu_ns.saturating_add(chunk_cpu_ns);
                    let timings = cut.scout_timings();
                    total_timings.cut_state_ms += timings.cut_state_ms;
                    total_timings.next_seg_ms += timings.next_seg_ms;
                    total_timings.try_seg_ms += timings.try_seg_ms;
                    total_timings.boundary_ms += timings.boundary_ms;
                    total_timings.publish_ms += timings.publish_ms;
                    total_timings.stream_ms += timings.stream_ms;
                    total_timings.segments += timings.segments;
                    total_timings.boundary_replays += timings.boundary_replays;
                    let chunk_idx = cut.index();
                    let chunk_rows = cut.admitted_rows() as u64;
                    let total_rows = cut.geometry().end;
                    let is_last = cut.is_terminal();
                    let chunk_ms = chunk_elapsed.as_secs_f64() * 1e3;
                    let chunk_cpu_ms = chunk_cpu_ns as f64 / 1e6;
                    let chunk_cps = if chunk_elapsed.is_zero() {
                        0.0
                    } else {
                        chunk_rows as f64 / chunk_elapsed.as_secs_f64()
                    };
                    let since_stream_ms = stream_started.elapsed().as_secs_f64() * 1e3;
                    let is_native = native_scout.get();
                    tracing::info_span!(
                        "continuation.block.pre.trace_chunk",
                        chunk = chunk_idx,
                        last = is_last,
                        rows = chunk_rows,
                        total_rows,
                        chunk_trace_ms = chunk_ms,
                        cpu_ms = chunk_cpu_ms,
                        cut_state_ms = timings.cut_state_ms,
                        next_seg_ms = timings.next_seg_ms,
                        try_seg_ms = timings.try_seg_ms,
                        boundary_ms = timings.boundary_ms,
                        publish_ms = timings.publish_ms,
                        stream_ms = timings.stream_ms,
                        segments = timings.segments,
                        boundary_replays = timings.boundary_replays,
                        cycles_per_sec = chunk_cps,
                        mips = chunk_cps / 1e6,
                        since_stream_ms,
                        native_scout = is_native,
                        end_ns = monotonic_ns()
                    )
                    .in_scope(|| {});
                    if is_last {
                        let trace_exec_ms = exec_elapsed.as_secs_f64() * 1e3;
                        let trace_wall_ms = scout_spawned.elapsed().as_secs_f64() * 1e3;
                        let total_cps = if exec_elapsed.is_zero() {
                            0.0
                        } else {
                            total_rows as f64 / exec_elapsed.as_secs_f64()
                        };
                        tracing::info_span!(
                            "continuation.block.pre.trace_done",
                            chunks = chunk_idx + 1,
                            rows = total_rows,
                            trace_exec_ms,
                            trace_wall_ms,
                            cpu_ms = total_cpu_ns as f64 / 1e6,
                            builder_ms = builder_ms.get(),
                            load_ms = native_load_ms.get(),
                            interp_ms = interp_start_ms.get(),
                            cut_state_ms = total_timings.cut_state_ms,
                            next_seg_ms = total_timings.next_seg_ms,
                            try_seg_ms = total_timings.try_seg_ms,
                            boundary_ms = total_timings.boundary_ms,
                            publish_ms = total_timings.publish_ms,
                            stream_ms = total_timings.stream_ms,
                            segments = total_timings.segments,
                            boundary_replays = total_timings.boundary_replays,
                            cycles_per_sec = total_cps,
                            mips = total_cps / 1e6,
                            since_stream_ms,
                            native_scout = is_native,
                            end_ns = monotonic_ns()
                        )
                        .in_scope(|| {});
                    }
                    tracing::info_span!(
                        "continuation.block.trace_wait",
                        chunk = chunk_idx,
                        start_ns = monotonic_ns()
                    )
                    .in_scope(|| send.send(cut).map_err(|_| "chunk assembler stopped"))?;
                    chunk_start.set(Instant::now());
                    chunk_cpu_start.set(thread_cpu_ns());
                    Ok::<_, Box<dyn Error + Send + Sync>>(true)
                },
            )?;
            Ok(())
        })();
        #[cfg(all(unix, any(target_arch = "aarch64", target_arch = "x86_64")))]
        let key_prep_result = key_prep.join();
        #[cfg(not(all(unix, any(target_arch = "aarch64", target_arch = "x86_64"))))]
        let key_prep_result: Result<Option<()>, &'static str> = Ok(None);
        let body_panic = body_result
            .as_ref()
            .err()
            .and_then(|error| error.downcast_ref::<ScoutWorkerPanic>())
            .map(|panic| panic.0);
        let key_prep_panic = key_prep_result.err();
        let worker_panic = body_panic.or(key_prep_panic);
        let result = match (body_result, key_prep_panic) {
            (Ok(()), None) => Ok(()),
            (Ok(()), Some(msg)) => Err(scout_worker_panic_error(msg)),
            (Err(error), None) => Err(error),
            (Err(error), Some(msg)) => Err(format!("{error}; {msg}").into()),
        };
        (result, worker_panic)
    });
    drop(send);
    (result, worker_panic)
}

/// Per-block inputs for one [`WarmProgramRunner::with_release_stream`] request.
/// Owned by the request and dropped whole when the request finishes.
#[cfg(feature = "test-utils")]
pub struct WarmBlockInput<'a> {
    pub public_input: Vec<u8>,
    pub advice: &'a [u8],
    pub expected_output: Vec<u8>,
    pub chunk_cap: u32,
    pub ram: RamPlan<'a>,
}

/// Normal warm teardown watchdog bound (30 s): >250x typical ~60-115 ms
/// teardown and 2x the 15 s deferred-drop flush budget, while exiting well
/// before a 60 s external timeout if a CUDA sync, lock, or worker join stalls.
#[cfg(feature = "test-utils")]
pub const WARM_TEARDOWN_TIMEOUT_MS: u64 = 30_000;

/// Fault/panic teardown watchdog bound (10 s): 5x the 2 s unwind flush budget
/// while tightly bounding hung unwinds or worker retirements.
#[cfg(feature = "test-utils")]
pub const WARM_FAULT_TEARDOWN_TIMEOUT_MS: u64 = 10_000;

#[cfg(feature = "test-utils")]
const TEARDOWN_TIMEOUT_EXIT_CODE: i32 = 124;

#[cfg(feature = "test-utils")]
#[derive(Default)]
struct WatchdogState {
    next_generation: u64,
    active: Vec<(u64, Instant)>,
    #[cfg(test)]
    shutdown: bool,
}

#[cfg(feature = "test-utils")]
struct ProcessWatchdog {
    state: Mutex<WatchdogState>,
    notify: Condvar,
    on_expiry: Arc<dyn Fn() + Send + Sync>,
}

#[cfg(feature = "test-utils")]
impl ProcessWatchdog {
    fn spawn(
        name: &'static str,
        on_expiry: impl Fn() + Send + Sync + 'static,
    ) -> Result<Arc<Self>, &'static str> {
        let watchdog = Arc::new(Self {
            state: Mutex::new(WatchdogState::default()),
            notify: Condvar::new(),
            on_expiry: Arc::new(on_expiry),
        });
        let worker = Arc::clone(&watchdog);
        let _ = Builder::new()
            .name(name.to_owned())
            .spawn(move || worker.run())
            .map_err(|_| "failed to spawn warm teardown watchdog thread")?;
        Ok(watchdog)
    }

    fn try_lock_now(&self) -> Option<MutexGuard<'_, WatchdogState>> {
        match self.state.try_lock() {
            Ok(guard) => Some(guard),
            Err(TryLockError::Poisoned(poisoned)) => Some(poisoned.into_inner()),
            Err(TryLockError::WouldBlock) => None,
        }
    }

    fn lock_until(&self, deadline: Instant) -> Option<MutexGuard<'_, WatchdogState>> {
        loop {
            if let Some(guard) = self.try_lock_now() {
                return Some(guard);
            }
            let now = Instant::now();
            if now >= deadline {
                return None;
            }
            let remaining = deadline.saturating_duration_since(now);
            thread::sleep(remaining.min(Duration::from_millis(1)));
        }
    }

    fn run(&self) {
        let mut guard = self.state.lock().unwrap_or_else(PoisonError::into_inner);
        loop {
            #[cfg(test)]
            if guard.shutdown {
                return;
            }
            let earliest = guard.active.iter().map(|&(_, deadline)| deadline).min();
            if let Some(deadline) = earliest {
                let now = Instant::now();
                if now >= deadline {
                    guard.active.retain(|&(_, entry)| entry > now);
                    if guard.active.is_empty() {
                        guard.active.shrink_to_fit();
                    }
                    drop(guard);
                    (self.on_expiry)();
                    guard = self.state.lock().unwrap_or_else(PoisonError::into_inner);
                } else {
                    let wait = deadline.saturating_duration_since(now);
                    let (next, _) = self
                        .notify
                        .wait_timeout(guard, wait)
                        .unwrap_or_else(PoisonError::into_inner);
                    guard = next;
                }
            } else {
                guard = self
                    .notify
                    .wait(guard)
                    .unwrap_or_else(PoisonError::into_inner);
            }
        }
    }

    fn arm(self: &Arc<Self>, timeout: Duration) -> TeardownWatchdogGuard {
        let deadline = Instant::now() + timeout;
        let Some(mut guard) = self.lock_until(deadline) else {
            (self.on_expiry)();
            return TeardownWatchdogGuard {
                watchdog: Arc::clone(self),
                generation: None,
                deadline,
            };
        };
        if Instant::now() >= deadline {
            drop(guard);
            (self.on_expiry)();
            return TeardownWatchdogGuard {
                watchdog: Arc::clone(self),
                generation: None,
                deadline,
            };
        }
        guard.next_generation = guard.next_generation.wrapping_add(1);
        let generation = guard.next_generation;
        guard.active.push((generation, deadline));
        self.notify.notify_all();
        TeardownWatchdogGuard {
            watchdog: Arc::clone(self),
            generation: Some(generation),
            deadline,
        }
    }
}

/// Active lease on the independent warm-runner teardown watchdog. Dropping it
/// disarms its deadline entry and triggers expiry if the deadline has passed.
#[cfg(feature = "test-utils")]
pub struct TeardownWatchdogGuard {
    watchdog: Arc<ProcessWatchdog>,
    generation: Option<u64>,
    deadline: Instant,
}

#[cfg(feature = "test-utils")]
impl Drop for TeardownWatchdogGuard {
    fn drop(&mut self) {
        let Some(generation) = self.generation.take() else {
            return;
        };
        if Instant::now() >= self.deadline {
            if let Some(mut guard) = self.watchdog.try_lock_now() {
                guard.active.retain(|&(entry, _)| entry != generation);
                if guard.active.is_empty() {
                    guard.active.shrink_to_fit();
                }
                self.watchdog.notify.notify_all();
            }
            (self.watchdog.on_expiry)();
            return;
        }
        if let Some(mut guard) = self.watchdog.lock_until(self.deadline) {
            guard.active.retain(|&(entry, _)| entry != generation);
            if guard.active.is_empty() {
                guard.active.shrink_to_fit();
            }
            self.watchdog.notify.notify_all();
            if Instant::now() >= self.deadline {
                drop(guard);
                (self.watchdog.on_expiry)();
            }
        } else {
            (self.watchdog.on_expiry)();
        }
    }
}

#[cfg(feature = "test-utils")]
fn terminate_on_teardown_timeout() {
    #[cfg(unix)]
    // SAFETY: `_exit` terminates directly without stdio writes or lock acquisition.
    unsafe {
        _exit(TEARDOWN_TIMEOUT_EXIT_CODE);
    }
    #[cfg(not(unix))]
    {
        process::exit(TEARDOWN_TIMEOUT_EXIT_CODE);
    }
}

#[cfg(feature = "test-utils")]
static WARM_WATCHDOG: OnceLock<Result<Arc<ProcessWatchdog>, &'static str>> = OnceLock::new();

#[cfg(feature = "test-utils")]
fn warm_watchdog() -> Result<&'static Arc<ProcessWatchdog>, &'static str> {
    WARM_WATCHDOG
        .get_or_init(|| {
            ProcessWatchdog::spawn("warm-teardown-watchdog", terminate_on_teardown_timeout)
        })
        .as_ref()
        .map_err(|&err| err)
}

/// Arms the independent process teardown watchdog for `timeout`. If the
/// returned guard is not dropped before expiry, the process exits non-zero.
#[cfg(feature = "test-utils")]
pub fn arm_warm_teardown_watchdog(
    timeout: Duration,
) -> Result<TeardownWatchdogGuard, &'static str> {
    Ok(warm_watchdog()?.arm(timeout))
}

#[cfg(feature = "test-utils")]
#[derive(Default)]
struct RequestWatchdogState {
    next_token: u64,
    request: Option<(TeardownWatchdogGuard, bool)>,
    joins: Vec<(u64, TeardownWatchdogGuard)>,
}

#[cfg(feature = "test-utils")]
struct RequestWatchdogHook {
    slot: Mutex<RequestWatchdogState>,
    fault: Arc<WarmRequestFault>,
}

#[cfg(feature = "test-utils")]
impl RequestWatchdogHook {
    fn new(fault: Arc<WarmRequestFault>) -> Self {
        Self {
            slot: Mutex::new(RequestWatchdogState::default()),
            fault,
        }
    }

    fn arm_request_inner(&self, fault: bool, escalate: bool) {
        let mut guard = self.slot.lock().unwrap_or_else(PoisonError::into_inner);
        let needs_arm = match guard.request.as_ref() {
            None => true,
            Some((_, is_fault)) => escalate && fault && !*is_fault,
        };
        if !needs_arm {
            return;
        }
        let timeout_ms = if fault {
            WARM_FAULT_TEARDOWN_TIMEOUT_MS
        } else {
            WARM_TEARDOWN_TIMEOUT_MS
        };
        match arm_warm_teardown_watchdog(Duration::from_millis(timeout_ms)) {
            Ok(armed) => {
                // Keep the tighter lease armed before dropping any wider normal lease.
                let previous = guard.request.replace((armed, fault));
                drop(guard);
                drop(previous);
            }
            Err(error) => self.fault.record(error),
        }
    }

    fn arm(&self, fault: bool) {
        self.arm_request_inner(fault, true);
    }

    fn arm_if_unarmed(&self, fault: bool) {
        self.arm_request_inner(fault, false);
    }

    fn arm_join(&self) -> Option<u64> {
        let mut guard = self.slot.lock().unwrap_or_else(PoisonError::into_inner);
        match arm_warm_teardown_watchdog(Duration::from_millis(WARM_TEARDOWN_TIMEOUT_MS)) {
            Ok(armed) => {
                guard.next_token = guard.next_token.wrapping_add(1);
                let token = guard.next_token;
                guard.joins.push((token, armed));
                Some(token)
            }
            Err(error) => {
                self.fault.record(error);
                None
            }
        }
    }

    fn disarm_join(&self, token: u64) {
        let mut guard = self.slot.lock().unwrap_or_else(PoisonError::into_inner);
        let removed = guard
            .joins
            .iter()
            .position(|(id, _)| *id == token)
            .map(|index| guard.joins.swap_remove(index));
        if guard.joins.is_empty() {
            guard.joins.shrink_to_fit();
        }
        drop(guard);
        drop(removed);
    }

    fn disarm(&self) {
        let mut guard = self.slot.lock().unwrap_or_else(PoisonError::into_inner);
        let request = guard.request.take();
        let joins = mem::take(&mut guard.joins);
        drop(guard);
        drop(request);
        drop(joins);
    }
}

#[cfg(feature = "test-utils")]
impl WarmTeardownWatchdog for RequestWatchdogHook {
    fn latch_request(&self, fault: bool) {
        self.arm(fault);
    }

    fn latch_request_join(&self) -> Option<u64> {
        self.arm_join()
    }

    fn release_request_join(&self, token: u64) {
        self.disarm_join(token);
    }

    fn enter_scoped(&self, fault: bool) -> Box<dyn Any + Send> {
        let timeout_ms = if fault {
            WARM_FAULT_TEARDOWN_TIMEOUT_MS
        } else {
            WARM_TEARDOWN_TIMEOUT_MS
        };
        match arm_warm_teardown_watchdog(Duration::from_millis(timeout_ms)) {
            Ok(armed) => Box::new(armed),
            Err(error) => {
                self.fault.record(error);
                Box::new(())
            }
        }
    }
}

/// Disposes of a secondary panic payload caught during cleanup without ever
/// dropping an arbitrary payload during active unwinding.
#[cfg(feature = "test-utils")]
pub fn swallow_cleanup_panic(payload: Box<dyn Any + Send>) {
    dispose_panic_payload(payload);
}

#[cfg(feature = "test-utils")]
fn drop_guarded<T>(value: T) -> bool {
    if let Err(payload) = catch_unwind(AssertUnwindSafe(move || drop(value))) {
        swallow_cleanup_panic(payload);
        false
    } else {
        true
    }
}

#[cfg(feature = "test-utils")]
fn reset_telemetry_checked(first_error: &mut Option<String>) {
    match catch_unwind(AssertUnwindSafe(reset_request_telemetry)) {
        Ok(Ok(())) => {}
        Ok(Err(error)) => {
            let _ = first_error.get_or_insert_with(|| error.to_owned());
        }
        Err(payload) => {
            swallow_cleanup_panic(payload);
            let message = "reset_request_telemetry panicked";
            let _ = first_error.get_or_insert_with(|| message.to_owned());
        }
    }
}

#[cfg(feature = "test-utils")]
struct RunnerState {
    program: AdmittedBlockProgram,
    warm: WarmPool,
}

#[cfg(feature = "test-utils")]
struct OraclesGuard<'a> {
    oracles: Option<ReleaseOracles>,
    oracle_idle: &'a mut Result<(), String>,
    teardown_started: &'a Cell<Option<Instant>>,
    teardown_watchdog: &'a RequestWatchdogHook,
}

#[cfg(feature = "test-utils")]
impl Drop for OraclesGuard<'_> {
    fn drop(&mut self) {
        if self.teardown_started.get().is_none() {
            self.teardown_started.set(Some(Instant::now()));
        }
        if thread::panicking() {
            self.teardown_watchdog.arm(true);
        } else {
            self.teardown_watchdog.arm_if_unarmed(true);
        }
        if let Some(oracles) = self.oracles.take() {
            match catch_unwind(AssertUnwindSafe(|| oracles.finish())) {
                Ok(Ok(())) => {}
                Ok(Err(error)) => {
                    *self.oracle_idle = Err(error.to_string());
                }
                Err(payload) => {
                    swallow_cleanup_panic(payload);
                    *self.oracle_idle = Err("warm release oracles teardown panicked".to_owned());
                }
            }
        }
    }
}

#[cfg(feature = "test-utils")]
struct SessionGuard<'a, 'b> {
    session: Option<ReleaseStream<'a>>,
    warm: &'b mut Option<WarmPool>,
    session_teardown: &'b mut Result<(), String>,
    teardown_started: &'b Cell<Option<Instant>>,
    teardown_watchdog: &'b RequestWatchdogHook,
}

#[cfg(feature = "test-utils")]
impl Drop for SessionGuard<'_, '_> {
    fn drop(&mut self) {
        if self.teardown_started.get().is_none() {
            self.teardown_started.set(Some(Instant::now()));
        }
        if thread::panicking() {
            self.teardown_watchdog.arm(true);
        } else {
            self.teardown_watchdog.arm_if_unarmed(true);
        }
        if let Some(session) = self.session.take() {
            match catch_unwind(AssertUnwindSafe(|| session.finish())) {
                Ok((warm, status)) => {
                    *self.warm = Some(warm);
                    if let Err(error) = status {
                        *self.session_teardown = Err(error.to_string());
                    }
                }
                Err(payload) => {
                    swallow_cleanup_panic(payload);
                    *self.session_teardown =
                        Err("warm release stream teardown panicked".to_owned());
                }
            }
        }
    }
}

#[cfg(feature = "test-utils")]
struct RequestCleanupGuard<'a> {
    slot: &'a mut Option<RunnerState>,
    program: Option<AdmittedBlockProgram>,
    warm: Option<WarmPool>,
    fault: Arc<WarmRequestFault>,
    request_ok: bool,
    callback_panicked: bool,
    finished: bool,
    session_teardown: Result<(), String>,
    oracle_idle: Result<(), String>,
    scout_ok: Result<(), String>,
    log_t: u8,
    teardown_started: Cell<Option<Instant>>,
    teardown_watchdog: Arc<RequestWatchdogHook>,
}

#[cfg(feature = "test-utils")]
impl RequestCleanupGuard<'_> {
    fn run_request<T>(
        &mut self,
        stream_started: Instant,
        trace: TraceExponent,
        max_log_words: u8,
        input: WarmBlockInput<'_>,
        run: impl FnOnce(ScoutedBlock<'_>, &CudaSession<'_>) -> PipelineResult<T>,
    ) -> Result<PipelineResult<T>, Box<dyn Any + Send>> {
        let log_t = self.log_t;
        let Some(program) = self.program.as_ref() else {
            return Ok(Err("warm runner program missing".into()));
        };
        let PrecheckedReleaseStream {
            region,
            trace: _,
            genesis,
            parameters,
        } = match precheck_release_stream(
            &program.program,
            &input.public_input,
            &input.expected_output,
            input.advice.len(),
            input.chunk_cap,
            log_t,
        ) {
            Ok(prechecked) => prechecked,
            Err(error) => return Ok(Err(error)),
        };
        let request = ProgramRequest {
            program: Vec::new(),
            public_input: input.public_input,
            advice: input.advice,
            chunk_cap: input.chunk_cap,
            expected_output: input.expected_output,
            memory: program.requested_memory,
            configuration: program.configuration,
            log_T: log_t,
            ram: input.ram,
            replay_cuts: None,
        };
        let warm = &mut self.warm;
        let fault = &self.fault;
        let session_teardown = &mut self.session_teardown;
        let oracle_idle = &mut self.oracle_idle;
        let scout_ok = &mut self.scout_ok;
        let teardown_started = &self.teardown_started;
        let teardown_watchdog = self.teardown_watchdog.as_ref();
        let mut callback_panic: Option<Box<dyn Any + Send>> = None;
        let result = thread::scope(|scope| {
            let (send, receive) = sync_channel::<PlannedChunk>(Streaming::BUFFERED_CUTS);
            let (done_tx, done_rx) = channel::<StreamResult<()>>();
            let cancel = Arc::new(AtomicBool::new(false));
            let scout_input = PrestartedScoutInput {
                scout: &program.program,
                genesis: &genesis,
                parameters: &parameters,
                advice: request.advice,
                ram: request.ram,
                chunk_cap: request.chunk_cap,
                log_t,
                stream_started,
                cancel: Arc::clone(&cancel),
            };
            let dispatch = tracing::dispatcher::get_default(Clone::clone);
            let panic_context = WorkerPanicContext::current();
            let scout_handle = scope.spawn(move || {
                panic_context.in_scope(|| {
                    tracing::dispatcher::with_default(&dispatch, || {
                        let (result, _) = run_prestarted_scout_with_mode(scout_input, send, true);
                        let _ = done_tx.send(result);
                    });
                });
            });
            struct ScoutJoinGuard<'s, 'a> {
                handle: Option<ScopedJoinHandle<'s, ()>>,
                teardown_watchdog: &'a RequestWatchdogHook,
                scout_ok: &'a mut Result<(), String>,
                fault: &'a WarmRequestFault,
            }
            impl Drop for ScoutJoinGuard<'_, '_> {
                fn drop(&mut self) {
                    if let Some(handle) = self.handle.take() {
                        self.teardown_watchdog.arm(true);
                        if let Err(payload) = handle.join() {
                            swallow_cleanup_panic(payload);
                            let message = "warm scout thread panicked";
                            *self.scout_ok = Err(message.to_owned());
                            self.fault.record(message);
                        }
                    }
                }
            }
            let mut scout_guard = ScoutJoinGuard {
                handle: Some(scout_handle),
                teardown_watchdog,
                scout_ok,
                fault,
            };
            let prestarted = Some(PreStartedScout {
                receive: Some(receive),
                cancel,
                done: done_rx,
                warm: true,
            });
            let result = (|| -> PipelineResult<T> {
                let mut prestarted = prestarted;
                let oracles_guard = OraclesGuard {
                    oracles: Some(
                        tracing::info_span!("continuation.block.pre.oracles").in_scope(|| {
                            ReleaseOracles::new_warm(program.preprocessing(), region, max_log_words)
                        })?,
                    ),
                    oracle_idle,
                    teardown_started,
                    teardown_watchdog,
                };
                {
                    let oracles = oracles_guard
                        .oracles
                        .as_ref()
                        .ok_or("warm release oracles missing")?;
                    let warm_pool = warm.take().ok_or("warm CUDA pool already taken")?;
                    let session_guard = SessionGuard {
                        session: Some(oracles.stream(warm_pool)?),
                        warm,
                        session_teardown,
                        teardown_started,
                        teardown_watchdog,
                    };
                    let session = session_guard
                        .session
                        .as_ref()
                        .ok_or("warm release stream missing")?;
                    let planner = Streaming {
                        session,
                        trace,
                        #[cfg(all(test, feature = "cuda"))]
                        hold_plan_until_assemble: HOLD_PLAN_UNTIL_ASSEMBLE.get(),
                    };
                    let block = ScoutedBlock {
                        streaming: Some(planner),
                        retention: ScoutRetentionOutcome::Disabled,
                        request,
                        prepared: PreparedBlock {
                            admitted: PreparedProgram::Bound(program),
                            plans: None,
                            prestarted: prestarted.take(),
                        },
                    };
                    let callback_outcome = {
                        // Mask the warm request's tracer panic sink on the callback
                        // thread so independent CPU scouts cannot inherit it while
                        // the prestarted warm scout retains its captured context.
                        let _suppress_tracer_sink = WorkerPanicScope::suppress();
                        catch_unwind(AssertUnwindSafe(|| run(block, session.oracles())))
                    };
                    let callback_fault = matches!(&callback_outcome, Ok(Err(_)) | Err(_));
                    teardown_watchdog.arm(callback_fault);
                    match callback_outcome {
                        Ok(value) => value,
                        Err(payload) => {
                            callback_panic = Some(payload);
                            Err("warm request callback panicked".into())
                        }
                    }
                }
            })();
            if result.is_err() || callback_panic.is_some() {
                teardown_watchdog.arm(true);
            } else {
                teardown_watchdog.arm_if_unarmed(false);
            }
            if let Some(handle) = scout_guard.handle.take() {
                if let Err(payload) = handle.join() {
                    swallow_cleanup_panic(payload);
                    let message = "warm scout thread panicked";
                    *scout_guard.scout_ok = Err(message.to_owned());
                    fault.record(message);
                }
            }
            result
        });
        if let Some(payload) = callback_panic {
            return Err(payload);
        }
        if result.is_ok() {
            self.request_ok = true;
        }
        Ok(result)
    }

    fn finish_cleanup(&mut self) -> Result<Duration, String> {
        self.finished = true;
        if self.teardown_started.get().is_none() {
            self.teardown_started.set(Some(Instant::now()));
        }
        let is_fault = self.callback_panicked || !self.request_ok || self.fault.is_faulted();
        self.teardown_watchdog.arm(is_fault);
        let mut first_error = self.session_teardown.clone().err();
        if let Err(error) = &self.oracle_idle {
            let _ = first_error.get_or_insert_with(|| error.clone());
        }
        if let Err(error) = &self.scout_ok {
            let _ = first_error.get_or_insert_with(|| error.clone());
        }
        if let Some(error) = self.fault.take_error() {
            let _ = first_error.get_or_insert(error);
        }
        match catch_unwind(AssertUnwindSafe(clear_request_caches)) {
            Ok(Ok(())) => {}
            Ok(Err(error)) => {
                let _ = first_error.get_or_insert_with(|| error.to_owned());
            }
            Err(payload) => {
                swallow_cleanup_panic(payload);
                let _ =
                    first_error.get_or_insert_with(|| "clear_request_caches panicked".to_owned());
            }
        }
        if let Some(error) = self.fault.take_error() {
            let _ = first_error.get_or_insert(error);
        }
        let mut program = self.program.take();
        let mut warm = self.warm.take();
        if !self.callback_panicked && self.request_ok && first_error.is_none() {
            if let Some(admitted) = program.as_mut() {
                match catch_unwind(AssertUnwindSafe(|| admitted.reset_request_caches())) {
                    Ok(Ok(())) => {}
                    Ok(Err(error)) => {
                        let _ = first_error.get_or_insert_with(|| error.to_string());
                    }
                    Err(payload) => {
                        swallow_cleanup_panic(payload);
                        let _ = first_error
                            .get_or_insert_with(|| "reset_request_caches panicked".to_owned());
                    }
                }
            } else {
                let _ = first_error.get_or_insert_with(|| "warm runner program missing".to_owned());
            }
            if first_error.is_none() && !self.fault.is_faulted() {
                if let Some(pool) = warm.as_mut() {
                    let log_t = self.log_t;
                    match catch_unwind(AssertUnwindSafe(|| pool.scrub_for_reuse(log_t))) {
                        Ok(Ok(())) => {}
                        Ok(Err(error)) => {
                            let _ = first_error.get_or_insert_with(|| error.to_string());
                        }
                        Err(payload) => {
                            swallow_cleanup_panic(payload);
                            let _ = first_error.get_or_insert_with(|| {
                                "warm pool scrub_for_reuse panicked".to_owned()
                            });
                        }
                    }
                } else {
                    let _ = first_error.get_or_insert_with(|| {
                        "warm CUDA pool not returned after request".to_owned()
                    });
                }
            }
            if first_error.is_none() && !self.fault.is_faulted() {
                reset_telemetry_checked(&mut first_error);
            }
        }
        if let Some(error) = self.fault.take_error() {
            let _ = first_error.get_or_insert(error);
        }
        let teardown = self
            .teardown_started
            .get()
            .map_or(Duration::ZERO, |started| started.elapsed());
        if !self.callback_panicked && self.request_ok && first_error.is_none() {
            if let (Some(program), Some(warm)) = (program.take(), warm.take()) {
                *self.slot = Some(RunnerState { program, warm });
                self.teardown_watchdog.disarm();
                return Ok(teardown);
            }
        }
        if let Some(pool) = warm.take() {
            match catch_unwind(AssertUnwindSafe(|| pool.finish())) {
                Ok(Ok(())) => {}
                Ok(Err(error)) => {
                    let _ = first_error.get_or_insert_with(|| error.to_string());
                }
                Err(payload) => {
                    swallow_cleanup_panic(payload);
                    let _ =
                        first_error.get_or_insert_with(|| "warm pool finish panicked".to_owned());
                }
            }
        }
        if let Some(admitted) = program.take() {
            if !drop_guarded(admitted) {
                let _ = first_error.get_or_insert_with(|| "warm program drop panicked".to_owned());
            }
        }
        reset_telemetry_checked(&mut first_error);
        if let Some(error) = self.fault.take_error() {
            let _ = first_error.get_or_insert(error);
        }
        self.teardown_watchdog.disarm();
        if !self.callback_panicked && !self.request_ok && first_error.is_none() {
            return Ok(teardown);
        }
        let message =
            first_error.unwrap_or_else(|| "warm runner torn down after request panic".to_owned());
        Err(message)
    }
}

#[cfg(feature = "test-utils")]
impl Drop for RequestCleanupGuard<'_> {
    fn drop(&mut self) {
        if self.finished {
            return;
        }
        if !thread::panicking() {
            let _ = self.finish_cleanup();
            return;
        }
        self.teardown_watchdog.arm(true);
        if let Some(pool) = self.warm.take() {
            let _ = drop_guarded(pool);
        }
        if let Some(program) = self.program.take() {
            let _ = drop_guarded(program);
        }
        if let Err(payload) = catch_unwind(AssertUnwindSafe(reset_request_telemetry)) {
            swallow_cleanup_panic(payload);
        }
        self.teardown_watchdog.disarm();
    }
}

/// Persistent program-only state shared across sequential strict-release CUDA
/// block requests against one admitted ELF.
///
/// Holds only program-keyed state (`AdmittedBlockProgram`, `Admission`, `log_t`,
/// `max_log_words`) and an idle [`WarmPool`] whose pinned upload slabs are
/// zeroed between requests. Has no field for block inputs, traces, witnesses,
/// advice, oracles, snapshot registries, host scratch, or crossing maps.
#[cfg(feature = "test-utils")]
pub struct WarmProgramRunner {
    state: Option<RunnerState>,
    admission: Admission,
    trace: TraceExponent,
    max_log_words: u8,
}

#[cfg(feature = "test-utils")]
fn fault_warm_request_on_tracer_panic(
    fault: &WarmRequestFault,
    watchdog: &RequestWatchdogHook,
    message: &'static str,
) {
    watchdog.arm(true);
    fault.record(message);
}

#[cfg(feature = "test-utils")]
fn enter_warm_tracer_panic_scope(
    fault: Arc<WarmRequestFault>,
    watchdog: Arc<RequestWatchdogHook>,
) -> WorkerPanicScope {
    WorkerPanicScope::enter(move |message| {
        fault_warm_request_on_tracer_panic(&fault, &watchdog, message);
    })
}

#[cfg(feature = "test-utils")]
pub(super) fn check_vram_audit_disabled(value: Option<&OsStr>) -> Result<(), &'static str> {
    if value.is_some_and(|path| !path.is_empty()) {
        return Err(
            "warm program-only runner refuses BINARY_JOLT_VRAM_FILE process-wide VRAM audit mode",
        );
    }
    Ok(())
}

#[cfg(feature = "test-utils")]
impl WarmProgramRunner {
    /// Admits `elf` once and pre-warms the CUDA device pool, compiler identity,
    /// program-independent lazy tables, and process reference clocks.
    pub fn new(
        elf: Vec<u8>,
        memory: MemoryConfig,
        configuration: Configuration,
        admission: Admission,
        log_t: u8,
        max_log_words: u8,
    ) -> PipelineResult<Self> {
        check_vram_audit_disabled(env::var_os("BINARY_JOLT_VRAM_FILE").as_deref())?;
        if rayon::current_thread_index().is_some() {
            return Err("warm program-only runner must initialize outside a Rayon pool".into());
        }
        let host_threads = rayon::current_num_threads();
        let trace = TraceExponent::try_from(u64::from(log_t))?;
        let warmup = thread::spawn(move || WarmPool::for_warm_runner(0, log_t));
        #[cfg(all(unix, any(target_arch = "aarch64", target_arch = "x86_64")))]
        let clang_warm = (native_scout_enabled()
            && !NativeSegmentProgram::has_warm_compiler_identity(NativeSegmentOptions::default()))
        .then(|| {
            thread::spawn(|| {
                NativeSegmentProgram::warm_compiler_identity(NativeSegmentOptions::default());
            })
        });
        let admitted = tracing::info_span!("continuation.block.pre.admit_program").in_scope(|| {
            AdmittedBlockProgram::admit_predecoded(elf, memory, configuration, &admission)
        });
        let primed = prime_program_tables();
        prime_sparse_round_matrices();
        let prebuild_pool_ready = prime_expansion_prebuild_pool(host_threads);
        let staging_pool_ready = prime_staging_pack_pool();
        let watchdog_ready = warm_watchdog().map(|_| ());
        let _ = monotonic_ns();
        let _ = cuda_monotonic_ns();
        let warm = warmup.join().map_err(|payload| {
            swallow_cleanup_panic(payload);
            "CUDA device warmup thread panicked"
        });
        #[cfg(all(unix, any(target_arch = "aarch64", target_arch = "x86_64")))]
        let clang_joined = clang_warm
            .map(|handle| {
                handle.join().map_err(|payload| {
                    swallow_cleanup_panic(payload);
                    "native compiler warmup thread panicked"
                })
            })
            .transpose();
        primed?;
        prebuild_pool_ready?;
        staging_pool_ready?;
        watchdog_ready?;
        let program = admitted?;
        program.join_prebuilt_source()?;
        let warm = warm??;
        #[cfg(all(unix, any(target_arch = "aarch64", target_arch = "x86_64")))]
        let _ = clang_joined?;
        reset_request_telemetry()?;
        Ok(Self {
            state: Some(RunnerState { program, warm }),
            admission,
            trace,
            max_log_words,
        })
    }

    pub fn admission(&self) -> &Admission {
        &self.admission
    }

    /// Releases retained program-only CUDA handles and reports any teardown error.
    pub fn finish(mut self) -> Result<(), String> {
        let Some(state) = self.state.take() else {
            return Ok(());
        };
        let _watchdog = arm_warm_teardown_watchdog(Duration::from_millis(WARM_TEARDOWN_TIMEOUT_MS))
            .map_err(str::to_owned)?;
        let RunnerState { program, warm } = state;
        let result = warm.finish().map_err(|error| error.to_string());
        drop(program);
        let telemetry_reset = reset_request_telemetry().map_err(str::to_owned);
        result.and(telemetry_reset)
    }

    /// Whether the runner still holds a clean program and idle CUDA pool for another request.
    pub fn is_usable(&self) -> bool {
        self.state.is_some()
    }

    #[cfg(all(test, feature = "cuda"))]
    pub(super) fn verifier_generation(&self) -> Option<u64> {
        self.state
            .as_ref()
            .map(|state| state.program.preprocessing().verifier_generation())
    }

    #[cfg(all(test, feature = "cuda"))]
    pub(super) fn upload_slabs_clean(&self) -> bool {
        self.state
            .as_ref()
            .is_some_and(|state| state.warm.upload_slabs_clean_for_log_t(self.trace.get()))
    }

    /// Proves one block request on the retained program-only runner, then drops
    /// every block-derived owner, flushes deferred drops, clears all request
    /// caches, and zeroes the kept pinned upload slabs before returning.
    /// Every exit path (success, error, refusal, or callback panic) runs the
    /// same cleanup guard and fails closed on any reset or scrub failure.
    pub fn with_release_stream<T>(
        &mut self,
        input: WarmBlockInput<'_>,
        run: impl FnOnce(ScoutedBlock<'_>, &CudaSession<'_>) -> PipelineResult<T>,
    ) -> PipelineResult<(T, Duration)> {
        let stream_started = Instant::now();
        let log_t = self.trace.get();
        let trace = self.trace;
        let max_log_words = self.max_log_words;
        let state = self
            .state
            .take()
            .ok_or("warm runner unavailable after a previous failed or panicked request")?;
        let fault = Arc::new(WarmRequestFault::default());
        let teardown_watchdog = Arc::new(RequestWatchdogHook::new(Arc::clone(&fault)));
        let hook = Arc::clone(&teardown_watchdog);
        let fault_scope = WarmFaultScope::enter_with_watchdog(Arc::clone(&fault), hook);
        let tracer_panic_scope =
            enter_warm_tracer_panic_scope(Arc::clone(&fault), Arc::clone(&teardown_watchdog));
        let mut guard = RequestCleanupGuard {
            slot: &mut self.state,
            program: Some(state.program),
            warm: Some(state.warm),
            fault: Arc::clone(&fault),
            request_ok: false,
            callback_panicked: false,
            finished: false,
            session_teardown: Ok(()),
            oracle_idle: Ok(()),
            scout_ok: Ok(()),
            log_t,
            teardown_started: Cell::new(None),
            teardown_watchdog,
        };
        let run_outcome = catch_unwind(AssertUnwindSafe(|| {
            guard.run_request(stream_started, trace, max_log_words, input, run)
        }));
        let (run_result, callback_panic) = match run_outcome {
            Ok(Ok(value)) => (Some(value), None),
            Ok(Err(payload)) | Err(payload) => (None, Some(payload)),
        };
        guard.callback_panicked = callback_panic.is_some();
        let cleanup_outcome = guard.finish_cleanup();
        drop(guard);
        drop(tracer_panic_scope);
        drop(fault_scope);
        if let Some(payload) = callback_panic {
            panic::resume_unwind(payload);
        }
        let run_result = run_result.ok_or("warm request did not produce a result")?;
        let teardown = match cleanup_outcome {
            Ok(teardown) => teardown,
            Err(message) => match run_result {
                Err(error) => {
                    return Err(format!("{error}; warm runner cleanup failed: {message}").into());
                }
                Ok(_) => return Err(message.into()),
            },
        };
        let value = run_result?;
        Ok((value, teardown))
    }
}

#[cfg(feature = "test-utils")]
impl Drop for WarmProgramRunner {
    fn drop(&mut self) {
        let Some(state) = self.state.take() else {
            return;
        };
        let _watchdog =
            arm_warm_teardown_watchdog(Duration::from_millis(WARM_FAULT_TEARDOWN_TIMEOUT_MS)).ok();
        let RunnerState { program, warm } = state;
        let _ = drop_guarded(warm);
        let _ = drop_guarded(program);
        if let Err(payload) = catch_unwind(AssertUnwindSafe(reset_request_telemetry)) {
            swallow_cleanup_panic(payload);
        }
    }
}

#[cfg(feature = "test-utils")]
fn combine_worker_panic<T>(
    result: PipelineResult<T>,
    worker_panic: Result<(), &'static str>,
) -> PipelineResult<T> {
    match (result, worker_panic) {
        (Ok(value), Ok(())) => Ok(value),
        (Ok(_), Err(msg)) => Err(msg.into()),
        (Err(error), Ok(())) => Err(error),
        (Err(error), Err(msg)) => {
            if error.to_string().contains(msg) {
                Err(error)
            } else {
                Err(format!("{error}; {msg}").into())
            }
        }
    }
}

#[cfg(feature = "test-utils")]
fn finish_fresh_release_stream<T>(
    run_result: PipelineResult<T>,
    scout_join: Result<Option<&'static str>, Box<dyn Any + Send>>,
    prebuilt: Result<(), &'static str>,
) -> PipelineResult<T> {
    let scout_result = match scout_join {
        Ok(None) => Ok(()),
        Ok(Some(msg)) => Err(msg),
        Err(payload) => {
            dispose_panic_payload(payload);
            Err("block scout thread panicked")
        }
    };
    let result = combine_worker_panic(run_result, scout_result);
    combine_worker_panic(result, prebuilt)
}

#[cfg(feature = "test-utils")]
impl ProgramRequest<'_> {
    /// Supply a live block and its oracle backend to the flat runner. Both are
    /// scoped to this request, even when a later cut fails after publication.
    pub fn with_release_stream<T>(
        self,
        admission: &Admission,
        max_log_words: u8,
        run: impl FnOnce(ScoutedBlock<'_>, &CudaSession<'_>) -> PipelineResult<T>,
    ) -> PipelineResult<T> {
        let stream_started = Instant::now();
        let log_t = self.log_T;
        let warmup = JoinOnDrop::new(thread::spawn(move || WarmPool::for_log_t(0, log_t)));
        if self.replay_cuts.is_some() {
            let program =
                tracing::info_span!("continuation.block.pre.admit_program").in_scope(|| {
                    AdmittedBlockProgram::admit(
                        self.program.clone(),
                        self.memory,
                        self.configuration,
                        admission,
                    )
                })?;
            let layout = MemoryLayout::try_new(&program.program.memory)?;
            let region = AdviceRegion::new(&layout, u64::try_from(self.advice.len())?)?;
            let warm = warmup
                .join()
                .map_err(|_| "CUDA device warmup thread panicked")??;
            let oracles = tracing::info_span!("continuation.block.pre.oracles")
                .in_scope(|| ReleaseOracles::new(program.preprocessing(), region, max_log_words))?;
            let session = oracles.stream(warm)?;
            let planner = Streaming {
                session: &session,
                trace: TraceExponent::try_from(u64::from(log_t))?,
                #[cfg(all(test, feature = "cuda"))]
                hold_plan_until_assemble: HOLD_PLAN_UNTIL_ASSEMBLE.get(),
            };
            let block = ScoutedBlock {
                streaming: Some(planner),
                retention: ScoutRetentionOutcome::Disabled,
                request: self,
                prepared: PreparedBlock {
                    admitted: PreparedProgram::Borrowed(&program),
                    plans: None,
                    prestarted: None,
                },
            };
            return run(block, session.oracles());
        }

        #[cfg(all(unix, any(target_arch = "aarch64", target_arch = "x86_64")))]
        let clang_warm = {
            let cancel = Arc::new(AtomicBool::new(false));
            let handle = (native_scout_enabled()
                && !NativeSegmentProgram::has_warm_compiler_identity(
                    NativeSegmentOptions::default(),
                ))
            .then(|| {
                let cancel = Arc::clone(&cancel);
                Builder::new()
                    .name("jolt-clang-warm".into())
                    .spawn(move || {
                        NativeSegmentProgram::warm_compiler_identity_until(
                            NativeSegmentOptions::default(),
                            &cancel,
                        );
                    })
                    .ok()
            })
            .flatten();
            CancelAndJoin { cancel, handle }
        };

        let stream_result = (|| -> PipelineResult<T> {
            let prepared = tracing::info_span!("continuation.block.pre.admit_program")
                .in_scope(|| -> StreamResult<(BlockProgram, _)> {
                    let elf = self.program.clone();
                    let memory = self.memory;
                    let ((), (scout, pending, admitted)) = {
                        let elf_ref = &elf;
                        run_scoped_pair(
                            "guest layout check thread panicked",
                            "advice scout preparation panicked",
                            move || check_guest_layout(elf_ref, memory),
                            || {
                                ProverPreprocessing::<WhirBits>::prepare_advice_scout(
                                    elf_ref,
                                    memory,
                                    DecodeMode::DataHoles,
                                    self.configuration.ap(),
                                    self.configuration,
                                    admission,
                                )
                                .map_err(Into::into)
                            },
                        )?
                    };
                    let _span = tracing::info_span!("continuation.block.pre.program").entered();
                    let (mut decoded, memory, protected) = admitted.into_parts();
                    decoded.memory_init = Vec::new();
                    let source = BinaryJoltProgram::from_predecoded_with_mode(
                        elf,
                        decoded,
                        scout.bytecode().configuration().source_profile(),
                        DecodeMode::DataHoles,
                    );
                    Ok((
                        BlockProgram {
                            source,
                            preprocessing: scout,
                            memory,
                            protected,
                        },
                        pending,
                    ))
                })
                .map_err(|error| -> Box<dyn Error> { error });
            let (scout_program, pending) = prepared?;
            let PrecheckedReleaseStream {
                region,
                trace,
                genesis,
                parameters,
            } = match precheck_release_stream(
                &scout_program,
                &self.public_input,
                &self.expected_output,
                self.advice.len(),
                self.chunk_cap,
                log_t,
            ) {
                Ok(prechecked) => prechecked,
                Err(error) => {
                    return combine_worker_panic(
                        Err(error),
                        scout_program.source.join_prebuilt_segment_source(),
                    );
                }
            };
            thread::scope(|scope| {
                let (send, receive) = sync_channel::<PlannedChunk>(Streaming::BUFFERED_CUTS);
                let (done_tx, done_rx) = channel::<StreamResult<()>>();
                let cancel = Arc::new(AtomicBool::new(false));
                let scout_ref = &scout_program;
                let scout_input = PrestartedScoutInput {
                    scout: scout_ref,
                    genesis: &genesis,
                    parameters: &parameters,
                    advice: self.advice,
                    ram: self.ram,
                    chunk_cap: self.chunk_cap,
                    log_t,
                    stream_started,
                    cancel: Arc::clone(&cancel),
                };
                let dispatch = tracing::dispatcher::get_default(Clone::clone);
                let panic_context = WorkerPanicContext::current();
                let scout_handle = scope.spawn(move || {
                    panic_context.in_scope(|| {
                        tracing::dispatcher::with_default(&dispatch, || {
                            let (result, worker_panic) =
                                run_prestarted_scout_checked(scout_input, send);
                            let _ = done_tx.send(result);
                            worker_panic
                        })
                    })
                });
                let prestarted = Some(PreStartedScout {
                    receive: Some(receive),
                    cancel,
                    done: done_rx,
                    warm: false,
                });
                let run_result = (|| -> PipelineResult<T> {
                    let preprocessing = match pending.finish(admission) {
                        Ok(preprocessing) => preprocessing,
                        Err(error) => {
                            drop(prestarted);
                            drop(warmup);
                            return Err(error.into());
                        }
                    };
                    let program = AdmittedBlockProgram {
                        program: BlockProgram {
                            source: scout_ref.source.clone(),
                            preprocessing,
                            memory: scout_ref.memory,
                            protected: scout_ref.protected.clone(),
                        },
                        requested_memory: self.memory,
                        configuration: self.configuration,
                    };
                    let warm = warmup
                        .join()
                        .map_err(|_| "CUDA device warmup thread panicked")??;
                    let oracles =
                        tracing::info_span!("continuation.block.pre.oracles").in_scope(|| {
                            ReleaseOracles::new(program.preprocessing(), region, max_log_words)
                        })?;
                    let session = oracles.stream(warm)?;
                    let planner = Streaming {
                        session: &session,
                        trace,
                        #[cfg(all(test, feature = "cuda"))]
                        hold_plan_until_assemble: HOLD_PLAN_UNTIL_ASSEMBLE.get(),
                    };
                    let block = ScoutedBlock {
                        streaming: Some(planner),
                        retention: ScoutRetentionOutcome::Disabled,
                        request: self,
                        prepared: PreparedBlock {
                            admitted: PreparedProgram::Borrowed(&program),
                            plans: None,
                            prestarted,
                        },
                    };
                    run(block, session.oracles())
                })();
                finish_fresh_release_stream(
                    run_result,
                    scout_handle.join(),
                    scout_program.source.join_prebuilt_segment_source(),
                )
            })
        })();
        #[cfg(all(unix, any(target_arch = "aarch64", target_arch = "x86_64")))]
        let stream_result = combine_worker_panic(stream_result, clang_warm.finish());
        stream_result
    }
}

#[cfg(all(test, feature = "cuda", feature = "test-utils"))]
pub(super) fn check_seam(request: ProgramRequest<'_>, admission: &Admission) -> PipelineResult<()> {
    use binary_jolt_prover::prover::CpuBackend;

    let mut expected = Vec::new();
    request
        .clone()
        .prove_with_backend_wire(admission, &CpuBackend, |_, wire| {
            expected.push((wire.proof.to_vec(), wire.certificate.map(ToOwned::to_owned)));
            Ok(())
        })?;
    assert_eq!(expected.len(), 2);
    let mut wrong = request.clone();
    wrong.expected_output.clear();
    let mut expected = expected.into_iter();
    request.with_release_stream(admission, 16, |block, proving| {
        block.prove_with_backend_markers(
            admission,
            proving,
            "stream",
            "advice",
            "strict_release_cuda_stream",
            |_, wire| {
                let (proof, certificate) = expected.next().ok_or("unexpected chunk")?;
                assert_eq!(wire.proof, proof.as_slice());
                assert_eq!(wire.certificate, certificate.as_deref());
                Ok(())
            },
            |_| Ok(()),
        )
    })?;
    assert!(expected.next().is_none());

    let mut prefix = Vec::new();
    let mut failed = false;
    let result = wrong.with_release_stream(admission, 16, |block, proving| {
        block.prove_with_backend_markers(
            admission,
            proving,
            "stream",
            "wrong_output",
            "strict_release_cuda_stream",
            |timing, wire| {
                prefix.push((timing.index, wire.certificate.is_some()));
                Ok(())
            },
            |row| {
                if row["kind"] == "runner_failure" {
                    assert_eq!(row["cut"], 1);
                    assert_eq!(row["published_chunks"], 1);
                    assert_eq!(row["released"].as_bool(), Some(false));
                    failed = true;
                }
                assert_ne!(row["kind"], "exclusive_summary");
                Ok(())
            },
        )
    });
    let Err(error) = result else {
        return Err("accepted unexpected terminal output".into());
    };
    let error = error.downcast::<ReleaseStreamError>()?;
    assert_eq!(
        error.source.to_string(),
        "trace public I/O differs from statement"
    );
    assert_eq!(error.published, 1);
    assert_eq!(prefix, [(0, false)]);
    assert!(failed);
    Ok(())
}

#[cfg(all(test, feature = "cuda", feature = "test-utils"))]
pub(super) fn check_seam_with_late_plan(
    request: ProgramRequest<'_>,
    admission: &Admission,
) -> PipelineResult<()> {
    struct ResetHold(bool);
    impl Drop for ResetHold {
        fn drop(&mut self) {
            HOLD_PLAN_UNTIL_ASSEMBLE.set(self.0);
        }
    }
    let _reset = ResetHold(HOLD_PLAN_UNTIL_ASSEMBLE.replace(true));
    check_seam(request, admission)
}

#[cfg(all(test, feature = "cuda", feature = "test-utils"))]
type ExecutionCheck = fn(&[ProofExecution]);

#[cfg(all(test, feature = "cuda", feature = "test-utils"))]
thread_local! {
    pub(crate) static CHECK_EXECUTIONS: Cell<Option<ExecutionCheck>> = const { Cell::new(None) };
    static HOLD_PLAN_UNTIL_ASSEMBLE: Cell<bool> = const { Cell::new(false) };
}

/// Typed refusal for strict release CUDA chunk proving before or after device execution.
#[derive(Debug, PartialEq, Eq)]
pub enum CudaChunkError {
    UnsupportedSource(&'static str),
    StageImage,
    Incomplete {
        expected_chunks: usize,
        generation: u64,
        published: bool,
        work: MemoryWork,
        fallbacks: MemoryWork,
    },
}

impl Display for CudaChunkError {
    fn fmt(&self, f: &mut Formatter<'_>) -> FmtResult {
        match self {
            Self::UnsupportedSource(source) => {
                write!(f, "strict CUDA chunk proving does not support {source}")
            }
            Self::StageImage => {
                f.write_str("the CUDA session could not stage the committed program image")
            }
            Self::Incomplete {
                expected_chunks,
                generation,
                published,
                work,
                fallbacks,
            } => write!(
                f,
                "incomplete strict CUDA chunk stream: expected {expected_chunks} chunks, \
                 generation {generation}, published {published}, work {work:?}, \
                 fallbacks {fallbacks:?}"
            ),
        }
    }
}

impl Error for CudaChunkError {}

/// Re-admits the caller's base descriptor under `DescriptorPolicy::release()`
/// so strict CUDA chunk planning checks certification before scouting or device setup.
fn strict_release_admission(
    admission: &Admission,
    configuration: Configuration,
) -> PipelineResult<Admission> {
    strict_release_configuration_capability(configuration)?;
    let row = admission
        .continuation_advice_row(configuration)
        .ok_or(CapabilityMiss::Configuration { configuration })?;
    Ok(Admission::admit(
        DescriptorPolicy::release(),
        &row.encode(),
    )?)
}

/// Checks source, configuration, and release-policy preconditions before guest build or CUDA setup.
pub(crate) fn validate_source(
    source: &ChunkSource<'_>,
    admission: &Admission,
) -> PipelineResult<()> {
    let (request, purpose) = match source {
        ChunkSource::Stream(request) => (request, StreamPurpose::Recursive),
        ChunkSource::Profiled(request, profile) => (request, StreamPurpose::Profiled(profile)),
        ChunkSource::Export(_) => return Ok(()),
    };
    validate_request(request, &purpose, admission).map(|_| ())
}

fn validate_request(
    request: &ProgramRequest<'_>,
    purpose: &StreamPurpose<'_>,
    admission: &Admission,
) -> PipelineResult<Admission> {
    if request.replay_cuts.is_some() {
        return Err(CudaChunkError::UnsupportedSource("replay cuts").into());
    }
    if matches!(purpose, StreamPurpose::Profiled(_)) {
        return Err(CudaChunkError::UnsupportedSource("profiled streams").into());
    }
    let continuation = admission.policy().continuation;
    if matches!(purpose, StreamPurpose::Recursive) {
        check_chunks(request.chunk_cap as usize)?;
        if continuation == ContinuationPolicy::RequireCertified {
            return Err(AdmissionError::ContinuationNotCertified.into());
        }
    }
    if !continuation.allows_horizon(request.chunk_cap) {
        return Err(match continuation {
            ContinuationPolicy::Experimental { chunk_cap: limit } => {
                AdmissionError::ChunkCapExceeded {
                    cap: request.chunk_cap,
                    limit,
                }
            }
            ContinuationPolicy::RequireCertified => AdmissionError::ContinuationNotCertified,
        }
        .into());
    }
    strict_release_admission(admission, request.configuration)
}

/// Scouts, plans, and proves every chunk on CUDA `ordinal`, verifies strict completion
/// with zero fallbacks, releases the chunk session before emitting `StreamEvent::Released`,
/// and returns the idle [`CudaBackend`] so node proving can replan the same device setup.
pub(crate) fn run_strict_release_stream(
    ordinal: usize,
    retain_scout: bool,
    request: ProgramRequest<'_>,
    admission: &Admission,
    purpose: StreamPurpose<'_>,
    mut publish: impl FnMut(StreamEvent<'_>) -> PipelineResult<()>,
) -> PipelineResult<CudaBackend> {
    let release_admission = validate_request(&request, &purpose, admission)?;
    let mut cuts = Vec::new();
    let mut advice_region = None;
    let log_t = request.log_T;
    let advice_bytes = u64::try_from(request.advice.len())?;
    let trace = TraceExponent::try_from(u64::from(log_t))?;
    let (execution, prepared) = request.clone().scout_for_stream(
        &release_admission,
        retain_scout,
        |prep, statement, cut| {
            if advice_region.is_none() {
                advice_region = Some(AdviceRegion::new(
                    &statement.device.memory_layout,
                    advice_bytes,
                )?);
            }
            let families = cut.family_descriptor(prep, statement, trace)?;
            cuts.push(AdvisedCut::new(&families, cut.snapshot_out_log_words()?)?);
            Ok(())
        },
    )?;
    if execution.device.panic {
        return Err("an advised terminal chunk must end at a SUCCESS halt".into());
    }
    if matches!(purpose, StreamPurpose::Recursive) {
        check_chunks(cuts.len())?;
    }
    let advice = advice_region.ok_or("admitted scout produced no cuts")?;
    let plan = StrictReleaseStreamPlan::new(log_t, prepared.preprocessing(), advice, &cuts)?;
    let device = CudaBackend::new(ordinal, plan.shape())?;
    let proving = plan.session(&device)?;
    if !proving.stage_image(prepared.preprocessing()) {
        return Err(CudaChunkError::StageImage.into());
    }
    let expected_chunks = cuts.len();
    let mut saw_released = false;
    request.run_with_backend_prepared(
        prepared,
        &release_admission,
        &proving,
        purpose,
        |event| match event {
            StreamEvent::Chunk(chunk) => publish(StreamEvent::Chunk(chunk)),
            StreamEvent::Released => {
                saw_released = true;
                Ok(())
            }
        },
    )?;
    let completions = proving.strict_release_completions();
    let work = proving.memory_work();
    let fallbacks = proving.memory_fallbacks();
    let expected_work = MemoryWork {
        read: expected_chunks,
        image: 1,
        value: expected_chunks,
        bytecode: expected_chunks,
    };
    if completions.generation != u64::try_from(expected_chunks)?
        || !completions.published
        || work != expected_work
        || fallbacks != MemoryWork::default()
    {
        return Err(CudaChunkError::Incomplete {
            expected_chunks,
            generation: completions.generation,
            published: completions.published,
            work,
            fallbacks,
        }
        .into());
    }
    #[cfg(all(test, feature = "cuda", feature = "test-utils"))]
    if let Some(check) = CHECK_EXECUTIONS.take() {
        check(&proving.executions());
    }
    // Release the chunk session and plan before notifying the caller; return the idle device.
    drop(proving);
    drop(plan);
    if saw_released {
        publish(StreamEvent::Released)?;
    }
    Ok(device)
}

#[cfg(all(test, feature = "test-utils"))]
mod watchdog_tests {
    use super::{
        drop_guarded, enter_warm_tracer_panic_scope, fault_warm_request_on_tracer_panic,
        swallow_cleanup_panic, warm_watchdog, ProcessWatchdog, RequestWatchdogHook, WarmFaultScope,
        WarmRequestFault, WarmTeardownWatchdog,
    };
    use std::panic::{self, catch_unwind, AssertUnwindSafe};
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::sync::{Arc, Condvar, Mutex, PoisonError};
    use std::thread;
    use std::time::{Duration, Instant};

    // keep: (b) independent teardown watchdog disarms cleanly and fires while caller is blocked
    #[test]
    #[expect(clippy::unwrap_used, reason = "watchdog test spawn must succeed")]
    fn teardown_watchdog_fires_on_blocked_caller_and_disarms_cleanly() {
        let expired = Arc::new((Mutex::new(false), Condvar::new()));
        let signal = Arc::clone(&expired);
        let watchdog = ProcessWatchdog::spawn("test-teardown-watchdog", move || {
            let (lock, cvar) = &*signal;
            *lock.lock().unwrap_or_else(PoisonError::into_inner) = true;
            cvar.notify_all();
        })
        .unwrap();

        let disarmed = watchdog.arm(Duration::from_millis(200));
        drop(disarmed);
        thread::sleep(Duration::from_millis(40));
        assert!(!*expired.0.lock().unwrap_or_else(PoisonError::into_inner));

        let started = Instant::now();
        let _armed = watchdog.arm(Duration::from_millis(30));
        let (lock, cvar) = &*expired;
        let mut guard = lock.lock().unwrap_or_else(PoisonError::into_inner);
        while !*guard {
            let (next, wait) = cvar
                .wait_timeout(guard, Duration::from_secs(2))
                .unwrap_or_else(PoisonError::into_inner);
            guard = next;
            if wait.timed_out() {
                break;
            }
        }
        assert!(*guard);
        assert!(started.elapsed() < Duration::from_secs(1));

        let mut state = watchdog
            .state
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        state.shutdown = true;
        watchdog.notify.notify_all();
    }

    // keep: (b) secondary cleanup panics with panicking payloads never abort during unwind and preserve the original panic
    #[test]
    #[expect(
        clippy::panic,
        clippy::unwrap_used,
        reason = "test exercises nested panic handling and asserts the outer payload"
    )]
    fn swallow_cleanup_panic_handles_panicking_payload_drop_and_preserves_original_panic() {
        struct BombPayload;
        impl Drop for BombPayload {
            fn drop(&mut self) {
                panic!("secondary payload destructor panic");
            }
        }

        struct UnwindGuard(Arc<AtomicBool>);
        impl Drop for UnwindGuard {
            fn drop(&mut self) {
                let secondary = catch_unwind(AssertUnwindSafe(|| panic::panic_any(BombPayload)));
                if let Err(payload) = secondary {
                    swallow_cleanup_panic(payload);
                }
                let ran_second = Arc::new(AtomicBool::new(false));
                struct Second(Arc<AtomicBool>);
                impl Drop for Second {
                    fn drop(&mut self) {
                        self.0.store(true, Ordering::Release);
                    }
                }
                let _ = drop_guarded(BombPayload);
                let _ = drop_guarded(Second(Arc::clone(&ran_second)));
                self.0
                    .store(ran_second.load(Ordering::Acquire), Ordering::Release);
            }
        }

        let outside = catch_unwind(AssertUnwindSafe(|| panic::panic_any(BombPayload)));
        if let Err(payload) = outside {
            swallow_cleanup_panic(payload);
        }

        let second_ran = Arc::new(AtomicBool::new(false));
        let outer = catch_unwind(AssertUnwindSafe(|| {
            let _guard = UnwindGuard(Arc::clone(&second_ran));
            panic!("original outer panic");
        }));
        let payload = outer.unwrap_err();
        let message = payload.downcast_ref::<&'static str>().copied();
        assert_eq!(message, Some("original outer panic"));
        assert!(second_ran.load(Ordering::Acquire));
    }

    // keep: (b) overdue disarm and contended watchdog lock acquisition both fire expiry within budget.
    #[test]
    #[expect(clippy::unwrap_used, reason = "watchdog test spawn must succeed")]
    fn teardown_watchdog_checks_overdue_disarm_and_bounds_lock() {
        use std::sync::atomic::AtomicUsize;

        let expired = Arc::new(AtomicUsize::new(0));
        let signal = Arc::clone(&expired);
        let watchdog = ProcessWatchdog::spawn("test-watchdog-bounds", move || {
            let _ = signal.fetch_add(1, Ordering::AcqRel);
        })
        .unwrap();

        let overdue = watchdog.arm(Duration::from_millis(15));
        let hold = watchdog
            .state
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        thread::sleep(Duration::from_millis(35));
        drop(overdue);
        assert!(expired.load(Ordering::Acquire) >= 1);

        let before_arm = expired.load(Ordering::Acquire);
        let started = Instant::now();
        let bounded = watchdog.arm(Duration::from_millis(20));
        assert!(started.elapsed() < Duration::from_secs(1));
        assert!(expired.load(Ordering::Acquire) > before_arm);
        drop(bounded);

        drop(hold);
        let mut state = watchdog
            .state
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        state.shutdown = true;
        watchdog.notify.notify_all();
    }

    // keep: (b) concurrent joins hold independent deadlines and keep request/fault latches sticky.
    #[test]
    fn request_watchdog_join_latch_releases_only_own_normal_deadline() {
        let fault = Arc::new(WarmRequestFault::default());
        let hook = RequestWatchdogHook::new(fault);
        let token = hook.latch_request_join();
        assert!(token.is_some());
        assert_eq!(
            hook.slot
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .joins
                .len(),
            1
        );
        if let Some(token) = token {
            hook.release_request_join(token);
        }
        assert_eq!(
            hook.slot
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .joins
                .len(),
            0
        );

        let planner = hook.latch_request_join();
        let consumer = hook.latch_request_join();
        assert!(planner.is_some());
        assert!(consumer.is_some());
        assert_ne!(planner, consumer);
        if let Some(token) = planner {
            hook.release_request_join(token);
        }
        let remaining_gen = {
            let guard = hook.slot.lock().unwrap_or_else(PoisonError::into_inner);
            assert_eq!(guard.joins.len(), 1);
            let remaining = guard.joins.first();
            assert_eq!(remaining.map(|(id, _)| *id), consumer);
            remaining.and_then(|(_, entry)| entry.generation)
        };
        assert!(remaining_gen.is_some());
        if let (Ok(wd), Some(generation)) = (warm_watchdog(), remaining_gen) {
            let guard = wd.state.lock().unwrap_or_else(PoisonError::into_inner);
            assert!(guard.active.iter().any(|&(entry, _)| entry == generation));
        }
        if let Some(token) = consumer {
            hook.release_request_join(token);
        }
        assert_eq!(
            hook.slot
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .joins
                .len(),
            0
        );

        hook.latch_request(false);
        let token = hook.latch_request_join();
        assert!(token.is_some());
        if let Some(token) = token {
            hook.release_request_join(token);
        }
        assert!(hook
            .slot
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .request
            .is_some());
        hook.disarm();

        let token = hook.latch_request_join();
        hook.latch_request(true);
        if let Some(token) = token {
            hook.release_request_join(token);
        }
        assert!(hook
            .slot
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .request
            .as_ref()
            .is_some_and(|(_, is_fault)| *is_fault));
        hook.disarm();
    }

    // keep: (a) tracer panic callback faults only its owning warm request
    #[test]
    fn tracer_worker_panic_sink_faults_only_owning_warm_request() {
        let fault_a = Arc::new(WarmRequestFault::default());
        let hook_a = Arc::new(RequestWatchdogHook::new(Arc::clone(&fault_a)));
        let fault_b = Arc::new(WarmRequestFault::default());
        let hook_b = Arc::new(RequestWatchdogHook::new(Arc::clone(&fault_b)));
        let watchdog_b = Arc::clone(&hook_b);
        let _fault_scope_b = WarmFaultScope::enter_with_watchdog(Arc::clone(&fault_b), watchdog_b);
        let _tracer_scope_a =
            enter_warm_tracer_panic_scope(Arc::clone(&fault_a), Arc::clone(&hook_a));
        fault_warm_request_on_tracer_panic(&fault_a, &hook_a, "simulated tracer worker panic");
        assert!(fault_a.is_faulted());
        assert_eq!(
            fault_a.take_error().as_deref(),
            Some("simulated tracer worker panic")
        );
        assert!(hook_a
            .slot
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .request
            .as_ref()
            .is_some_and(|(_, is_fault)| *is_fault));
        assert!(!fault_b.is_faulted());
        assert!(hook_b
            .slot
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .request
            .is_none());
        hook_a.disarm();
        hook_b.disarm();
    }
}

#[cfg(all(test, feature = "test-utils"))]
mod tests {
    #[cfg(all(unix, any(target_arch = "aarch64", target_arch = "x86_64")))]
    use super::CancelAndJoin;
    use super::{finish_fresh_release_stream, run_scoped_pair, StreamResult};
    #[cfg(all(unix, any(target_arch = "aarch64", target_arch = "x86_64")))]
    use std::sync::Arc;
    use std::{
        sync::{
            atomic::{AtomicBool, Ordering},
            Barrier,
        },
        thread,
    };

    // keep: (a) fresh release stream surfaces prebuild, scout, key-prep, and warmup panics
    #[test]
    #[expect(clippy::panic, reason = "test injects scoped worker panics")]
    fn fresh_release_stream_reports_worker_panics() {
        let prebuilt_err = finish_fresh_release_stream(
            Ok(7_usize),
            Ok(None),
            Err("scout prebuild thread panicked"),
        );
        assert_eq!(
            prebuilt_err.err().map(|err| err.to_string()).as_deref(),
            Some("scout prebuild thread panicked")
        );

        let key_prep_err = finish_fresh_release_stream(
            Ok(7_usize),
            Ok(Some("native key-prep thread panicked")),
            Ok(()),
        );
        assert_eq!(
            key_prep_err.err().map(|err| err.to_string()).as_deref(),
            Some("native key-prep thread panicked")
        );

        let loader_err =
            finish_fresh_release_stream(Ok(7_usize), Ok(Some("native loader panicked")), Ok(()));
        assert_eq!(
            loader_err.err().map(|err| err.to_string()).as_deref(),
            Some("native loader panicked")
        );

        let dedup_err = finish_fresh_release_stream(
            Err::<usize, _>("native loader panicked".into()),
            Ok(Some("native loader panicked")),
            Ok(()),
        );
        assert_eq!(
            dedup_err.err().map(|err| err.to_string()).as_deref(),
            Some("native loader panicked")
        );

        let scout_join = thread::spawn(|| -> Option<&'static str> {
            panic!("injected scout panic");
        })
        .join();
        let scout_err = finish_fresh_release_stream(Ok(7_usize), scout_join, Ok(()));
        assert_eq!(
            scout_err.err().map(|err| err.to_string()).as_deref(),
            Some("block scout thread panicked")
        );

        #[cfg(all(unix, any(target_arch = "aarch64", target_arch = "x86_64")))]
        {
            let guard = CancelAndJoin {
                cancel: Arc::new(AtomicBool::new(false)),
                handle: Some(thread::spawn(|| panic!("injected warmup panic"))),
            };
            assert_eq!(
                guard.finish(),
                Err("native compiler warmup thread panicked")
            );
        }
    }

    // keep: (b) scoped pair joins its background worker before converting panics into errors
    #[test]
    #[expect(clippy::panic, reason = "regression test injects worker panics")]
    fn scoped_pair_converts_panics_after_worker_cleanup() {
        let barrier = Barrier::new(2);
        let worker_finished = AtomicBool::new(false);
        let result = run_scoped_pair(
            "bg panicked",
            "fg panicked",
            || {
                let _ = barrier.wait();
                worker_finished.store(true, Ordering::Release);
                Ok(())
            },
            || -> StreamResult<()> {
                let _ = barrier.wait();
                panic!("injected foreground panic");
            },
        );
        assert!(worker_finished.load(Ordering::Acquire));
        assert_eq!(
            result.err().map(|error| error.to_string()).as_deref(),
            Some("fg panicked")
        );

        let both = run_scoped_pair(
            "bg panicked",
            "fg panicked",
            || -> StreamResult<()> { panic!("injected background panic") },
            || -> StreamResult<()> { panic!("injected foreground panic") },
        );
        assert_eq!(
            both.err().map(|error| error.to_string()).as_deref(),
            Some("bg panicked")
        );
    }
}
