use binary_jolt_arith::{BitsRow, BytecodeRow, Layout};
use binary_jolt_prover::plane::{
    BinaryJoltWitness, CycleReader, DigitWord, InitialRam, WitnessReader,
};
use binary_jolt_prover::prover::{
    dispose_panic_payload, latch_warm_teardown, latch_warm_teardown_join,
    record_warm_teardown_fault,
};
use binary_jolt_verifier::{HashSuite, SuiteHasher};
use rayon::prelude::*;
use rayon::{ThreadPool, ThreadPoolBuilder};
use std::any::Any;
use std::cmp::Reverse;
#[cfg(test)]
use std::error::Error;
use std::mem::{self, size_of};
use std::ptr;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, OnceLock, PoisonError, Weak};
use std::thread::{self, Builder, JoinHandle};

use jolt_field::F128;

use super::host::PrebuildRunner;
use super::{
    static_table, ConstantSuffix, CpuWords, ExpandInput, ExpandLayout, ExpandScratch, Geometry,
    HostRows, Limits, TraceOrigin, CHECKPOINT_WORDS, INPUTS,
};
use crate::device::schedule::ram::{InputError, RamInitial};
use crate::device::table::{bytes_of, DeviceCopy};
use crate::device::upload::PinnedUpload;
use crate::device::{DeviceTable, GpuError, OpError, ProofContext, TableId};

const MAX_SCRATCH_TAPE_WORDS: usize = (512 << 20) / size_of::<u64>();
const MAX_SCRATCH_CHECKPOINT_WORDS: usize = (32 << 20) / size_of::<u64>();
const MAX_SCRATCH_EXPLICIT_WORDS: usize = (16 << 20) / size_of::<u64>();
const MAX_SCRATCH_PATCH_WORDS: usize = (64 << 20) / size_of::<u64>();
const MAX_SCRATCH_READ_RECORDS: usize = (128 << 20) / size_of::<[u64; 6]>();
const MAX_SCRATCH_READ_DELTAS: usize = (64 << 20) / size_of::<u64>();

/// Reusable host buffers for `cuda.memory.read.precompute` across cuts of one block.
#[derive(Debug, Default)]
pub(crate) struct ReadPortScratch {
    pub records: Vec<[u64; 6]>,
    pub deltas: Vec<u64>,
}

/// Request-scoped host buffer pool shared across cuts of one block stream.
/// Dropped when the block session ends so no block state persists.
#[derive(Debug, Default)]
pub(crate) struct HostScratch {
    expand: Mutex<ExpandScratch>,
    read_ports: Mutex<ReadPortScratch>,
    host_quiet: AtomicBool,
}

fn retain_vec<T>(slot: &mut Vec<T>, mut candidate: Vec<T>, max_cap: usize) {
    candidate.clear();
    if candidate.capacity() <= max_cap && candidate.capacity() > slot.capacity() {
        *slot = candidate;
    }
}

impl HostScratch {
    pub(crate) fn take_expand(&self) -> ExpandScratch {
        mem::take(&mut *self.expand.lock().unwrap_or_else(PoisonError::into_inner))
    }

    pub(crate) fn return_expand(&self, scratch: ExpandScratch) {
        let mut slot = self.expand.lock().unwrap_or_else(PoisonError::into_inner);
        retain_vec(
            &mut slot.checkpoints,
            scratch.checkpoints,
            MAX_SCRATCH_CHECKPOINT_WORDS,
        );
        retain_vec(
            &mut slot.explicit,
            scratch.explicit,
            MAX_SCRATCH_EXPLICIT_WORDS,
        );
        retain_vec(&mut slot.tape, scratch.tape, MAX_SCRATCH_TAPE_WORDS);
        retain_vec(&mut slot.patches, scratch.patches, MAX_SCRATCH_PATCH_WORDS);
    }

    pub(crate) fn take_read_ports(&self) -> ReadPortScratch {
        mem::take(
            &mut *self
                .read_ports
                .lock()
                .unwrap_or_else(PoisonError::into_inner),
        )
    }

    pub(crate) fn return_read_ports(&self, scratch: ReadPortScratch) {
        let mut slot = self
            .read_ports
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        retain_vec(&mut slot.records, scratch.records, MAX_SCRATCH_READ_RECORDS);
        retain_vec(&mut slot.deltas, scratch.deltas, MAX_SCRATCH_READ_DELTAS);
    }

    pub(crate) fn set_host_quiet(&self, quiet: bool) {
        self.host_quiet.store(quiet, Ordering::Release);
    }

    pub(crate) fn is_host_quiet(&self) -> bool {
        self.host_quiet.load(Ordering::Acquire)
    }
}

/// Only the host encoding of the bytecode can move between working arenas.
#[derive(Debug)]
pub(crate) struct ProgramStatics {
    bytecode: [u8; 32],
    words: Arc<Mutex<Option<Vec<u64>>>>,
}

#[derive(Debug, Default)]
pub(super) struct Checkpoints {
    pub(super) generation: u64,
    pub(super) words: Vec<u64>,
}

#[derive(Debug)]
pub(super) struct StagedExpand {
    pub(super) ctx: ProofContext,
    pub(super) inputs: [TableId<u64>; INPUTS],
    pub(super) updates: Option<TableId<u64>>,
    pub(super) tables: Vec<DeviceTable<u64>>,
    pub(super) checkpoint_updates: u64,
    pub(super) checkpoint_generation: u64,
}

#[derive(Debug)]
pub(crate) struct Prebuilt {
    pub(super) backing: Weak<[BitsRow]>,
    pub(super) native: usize,
    pub(super) origin: TraceOrigin,
    pub(super) geometry: Geometry,
    pub(super) limits: Limits,
    pub(super) input: ExpandInput,
    pub(super) staged: Option<StagedExpand>,
}

pub(super) struct UploadedInputs {
    pub(super) tables: Vec<DeviceTable<u64>>,
    pub(super) checkpoint_updates: u64,
}

pub(super) fn upload_inputs(
    ctx: &ProofContext,
    layout: &ExpandLayout,
    input: &ExpandInput,
    stream: Option<&Arc<StreamInputs>>,
    previous: Option<&[u64]>,
    hit: bool,
) -> Result<UploadedInputs, GpuError> {
    let values = input.tables();
    let largest = values.iter().map(|values| values.len()).max().unwrap_or(0);
    let _span = tracing::info_span!("cuda.trace.expand.upload", prebuilt = hit).entered();
    let upload = PinnedUpload::<u64>::new(ctx, largest)?;
    // Submit the largest DMA while the host stages the next table.
    let mut tables = layout.inputs.into_iter().zip(values);
    let mut inputs = Vec::with_capacity(INPUTS + 1);
    let mut checkpoint_updates = 0;
    if let (Some(cache), Some(previous), Some(updates)) = (stream, previous, layout.updates) {
        inputs.push(
            cache
                .statics
                .get(ctx, layout.inputs[0], &input.statics, |id| {
                    upload.upload(id, &input.statics)
                })?,
        );
        let id = layout.inputs[1];
        if previous.is_empty() {
            inputs.push(upload.upload(id, &input.checkpoints)?);
        } else {
            inputs.push(ctx.reserve(id, input.checkpoints.len())?);
            if previous != input.checkpoints.as_slice() {
                let changes = changes(previous, &input.checkpoints)?;
                let delta = upload.upload(updates, &changes)?;
                checkpoint_updates = delta.device().addr() as u64;
                inputs.push(delta);
            }
        }
        let _ = tables.nth(1);
    }
    let mut tables = tables.collect::<Vec<_>>();
    tables.sort_unstable_by_key(|(_, values)| Reverse(values.len()));
    tracing::info_span!("cuda.trace.expand.upload.stage").in_scope(|| {
        for (id, values) in tables {
            if values.is_empty() {
                inputs.push(ctx.reserve(id, 0)?);
            } else {
                inputs.push(upload.upload(id, values)?);
            }
        }
        Ok::<_, GpuError>(())
    })?;
    Ok(UploadedInputs {
        tables: inputs,
        checkpoint_updates,
    })
}

impl Prebuilt {
    /// Stages prebuilt expansion inputs onto `device.copy` during the WHIR
    /// commit window. Any mismatch or refusal leaves `self.staged` empty so
    /// `expand` performs its normal upload path without altering commit errors.
    pub(crate) fn stage_on(
        &mut self,
        ctx: &ProofContext,
        layout: &ExpandLayout,
        stream: &Arc<StreamInputs>,
    ) {
        if self.staged.is_some() || !layout.can_stage_at_commit() {
            return;
        }
        let plan = &ctx.device().plan;
        if layout
            .launch(plan, 0, self.geometry.clone(), &self.input)
            .is_none()
        {
            return;
        }
        let largest = self
            .input
            .tables()
            .iter()
            .map(|values| values.len())
            .max()
            .unwrap_or(0);
        if largest.saturating_mul(size_of::<u64>()) > plan.upload_bytes() {
            return;
        }
        let checkpoints = stream
            .checkpoints
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        let Ok(uploaded) = upload_inputs(
            ctx,
            layout,
            &self.input,
            Some(stream),
            Some(&checkpoints.words),
            true,
        ) else {
            return;
        };
        self.staged = Some(StagedExpand {
            ctx: ctx.clone(),
            inputs: layout.inputs,
            updates: layout.updates,
            tables: uploaded.tables,
            checkpoint_updates: uploaded.checkpoint_updates,
            checkpoint_generation: checkpoints.generation,
        });
    }
}

/// These inputs occupy disjoint tables for the lifetime of one arena session.
#[derive(Debug, Default)]
pub(crate) struct StreamInputs {
    pub(super) statics: StaticTable<u64>,
    pub(super) checkpoints: Mutex<Checkpoints>,
    pub(super) prebuilt: Mutex<Option<Prebuilt>>,
    pending: Mutex<Option<PendingPrebuild>>,
    pub(super) committed: Mutex<Weak<Mutex<Option<Prebuilt>>>>,
    fields: Mutex<Vec<StaticFields>>,
    ram_initial: Mutex<Option<CachedRamInitial>>,
    source: Arc<[BytecodeRow]>,
    bytecode: [u8; 32],
    expansion: Arc<Mutex<Option<Vec<u64>>>>,
    scratch: Arc<HostScratch>,
    prepared: Mutex<Vec<Prepared>>,
    single_cut: bool,
}

const PENDING_PREBUILD_PANIC: &str = "expansion prebuild worker panicked";

#[derive(Debug)]
enum PendingPrebuildInner {
    Cold(Option<JoinHandle<Option<Prebuilt>>>),
    Warm {
        ready: Arc<Mutex<Option<Prebuilt>>>,
        worker: Option<JoinHandle<()>>,
    },
}

#[derive(Debug)]
pub(crate) struct PendingPrebuild {
    backing: Weak<[BitsRow]>,
    boost: Arc<AtomicBool>,
    inner: PendingPrebuildInner,
}

impl PendingPrebuild {
    pub(crate) fn boost(&self) {
        self.boost.store(true, Ordering::Release);
    }

    /// Returns the prebuilt input if the background worker has already
    /// published it, without blocking or joining the worker thread.
    pub(crate) fn try_take_ready(&self) -> Option<Prebuilt> {
        match &self.inner {
            PendingPrebuildInner::Cold(_) => None,
            PendingPrebuildInner::Warm { ready, .. } => ready
                .try_lock()
                .ok()
                .and_then(|mut slot| slot.take())
                .map(|mut prebuilt| {
                    prebuilt.backing = self.backing.clone();
                    prebuilt
                }),
        }
    }

    pub(super) fn bind_backing(&mut self, backing: Weak<[BitsRow]>) {
        self.backing = backing;
    }

    pub(crate) fn finish(mut self) -> Result<Option<Prebuilt>, &'static str> {
        self.boost();
        match &mut self.inner {
            PendingPrebuildInner::Cold(worker) => {
                let Some(worker) = worker.take() else {
                    return Ok(None);
                };
                match worker.join() {
                    Ok(built) => Ok(built.map(|mut prebuilt| {
                        prebuilt.backing = self.backing.clone();
                        prebuilt
                    })),
                    Err(_) => Err(PENDING_PREBUILD_PANIC),
                }
            }
            PendingPrebuildInner::Warm { ready, worker } => {
                let Some(worker) = worker.take() else {
                    return Ok(None);
                };
                let join_latch = latch_warm_teardown_join();
                match worker.join() {
                    Ok(()) => {
                        let built = ready
                            .lock()
                            .unwrap_or_else(PoisonError::into_inner)
                            .take()
                            .map(|mut prebuilt| {
                                prebuilt.backing = self.backing.clone();
                                prebuilt
                            });
                        if let Some(latch) = join_latch {
                            latch.release();
                        }
                        Ok(built)
                    }
                    Err(payload) => {
                        latch_warm_teardown(true);
                        record_warm_teardown_fault(|| PENDING_PREBUILD_PANIC.to_owned());
                        dispose_panic_payload(payload);
                        Err(PENDING_PREBUILD_PANIC)
                    }
                }
            }
        }
    }
}

impl Drop for PendingPrebuild {
    fn drop(&mut self) {
        match &mut self.inner {
            PendingPrebuildInner::Cold(worker) => {
                if let Some(worker) = worker.take() {
                    self.boost.store(true, Ordering::Release);
                    let _ = worker.join();
                }
            }
            PendingPrebuildInner::Warm { worker, .. } => {
                if let Some(worker) = worker.take() {
                    self.boost.store(true, Ordering::Release);
                    let join_latch = if thread::panicking() {
                        latch_warm_teardown(true);
                        None
                    } else {
                        latch_warm_teardown_join()
                    };
                    match worker.join() {
                        Ok(()) => {
                            if let Some(latch) = join_latch {
                                latch.release();
                            }
                        }
                        Err(payload) => {
                            latch_warm_teardown(true);
                            record_warm_teardown_fault(|| PENDING_PREBUILD_PANIC.to_owned());
                            dispose_panic_payload(payload);
                        }
                    }
                }
            }
        }
    }
}

const QUIET_PREBUILD_THREADS: usize = 4;
const BOOST_PREBUILD_THREADS: usize = 10;

static PREBUILD_QUIET_POOL: OnceLock<Option<ThreadPool>> = OnceLock::new();
static PREBUILD_BOOST_POOL: OnceLock<Option<ThreadPool>> = OnceLock::new();

fn prebuild_quiet_threads(total_threads: usize) -> usize {
    total_threads.clamp(1, QUIET_PREBUILD_THREADS)
}

fn prebuild_boost_threads(total_threads: usize) -> usize {
    let min_threads = total_threads.clamp(1, QUIET_PREBUILD_THREADS);
    (total_threads * 5 / 8).clamp(min_threads, BOOST_PREBUILD_THREADS)
}

fn build_prebuild_pool(threads: usize, prefix: &'static str) -> Option<ThreadPool> {
    ThreadPoolBuilder::new()
        .num_threads(threads)
        .thread_name(move |idx| format!("{prefix}-{idx}"))
        .build()
        .ok()
}

fn prebuild_quiet_pool() -> Option<&'static ThreadPool> {
    PREBUILD_QUIET_POOL
        .get_or_init(|| {
            let threads = prebuild_quiet_threads(rayon::current_num_threads());
            build_prebuild_pool(threads, "bj-expand-prebuild")
        })
        .as_ref()
}

fn prebuild_boost_pool() -> Option<&'static ThreadPool> {
    PREBUILD_BOOST_POOL
        .get_or_init(|| {
            let threads = prebuild_boost_threads(rayon::current_num_threads());
            build_prebuild_pool(threads, "bj-expand-boost")
        })
        .as_ref()
}

/// Initializes the process-wide expansion prebuild thread pools deterministically
/// at warm runner setup using only the configured host thread count.
pub fn prime_expansion_prebuild_pool(total_threads: usize) -> Result<(), &'static str> {
    let quiet = PREBUILD_QUIET_POOL
        .get_or_init(|| {
            build_prebuild_pool(prebuild_quiet_threads(total_threads), "bj-expand-prebuild")
        })
        .as_ref();
    let boost = PREBUILD_BOOST_POOL
        .get_or_init(|| {
            build_prebuild_pool(prebuild_boost_threads(total_threads), "bj-expand-boost")
        })
        .as_ref();
    if quiet.is_some() && boost.is_some() {
        Ok(())
    } else {
        Err("failed to initialize CUDA expansion prebuild thread pool")
    }
}

pub(crate) fn broadcast_expansion_prebuild_pool<R: Send>(op: impl Fn() -> R + Sync) -> Vec<R> {
    let mut results = Vec::new();
    if let Some(pool) = PREBUILD_QUIET_POOL.get().and_then(Option::as_ref) {
        results.extend(pool.broadcast(|_| op()));
    }
    if let Some(pool) = PREBUILD_BOOST_POOL.get().and_then(Option::as_ref) {
        results.extend(pool.broadcast(|_| op()));
    }
    results
}

#[cfg(feature = "test-utils")]
pub fn expansion_prebuild_pool_threads() -> Option<usize> {
    let quiet = PREBUILD_QUIET_POOL
        .get()
        .and_then(|pool| pool.as_ref().map(ThreadPool::current_num_threads))?;
    let _boost = PREBUILD_BOOST_POOL
        .get()
        .and_then(|pool| pool.as_ref().map(ThreadPool::current_num_threads))?;
    Some(quiet)
}

struct AdaptivePrebuildRunner<'a> {
    quiet: Option<&'a ThreadPool>,
    boost_pool: Option<&'a ThreadPool>,
    boost: &'a AtomicBool,
    scratch: &'a HostScratch,
}

impl PrebuildRunner for AdaptivePrebuildRunner<'_> {
    fn run<R: Send>(&self, work: impl FnOnce() -> R + Send) -> R {
        let boosted = if self.boost.load(Ordering::Acquire) {
            true
        } else if self.scratch.is_host_quiet() {
            self.boost.store(true, Ordering::Release);
            true
        } else {
            false
        };
        let pool = if boosted {
            self.boost_pool.or(self.quiet)
        } else {
            self.quiet
        };
        if let Some(pool) = pool {
            pool.install(work)
        } else {
            work()
        }
    }
}

impl StreamInputs {
    pub(crate) fn set_host_quiet(&self, quiet: bool) {
        self.scratch.set_host_quiet(quiet);
    }

    pub(crate) fn start_prebuild(
        &self,
        layout: &ExpandLayout,
        witness: &BinaryJoltWitness,
        chunk: usize,
        strict_teardown: bool,
    ) {
        // The worker must not own the session that joins it on cancellation.
        let inputs = Self {
            source: Arc::clone(&self.source),
            bytecode: self.bytecode,
            expansion: Arc::clone(&self.expansion),
            scratch: Arc::clone(&self.scratch),
            ..Self::default()
        };
        let dispatch = tracing::dispatcher::get_default(Clone::clone);
        let owned = witness.clone();
        let plan = layout.clone();
        let boost = Arc::new(AtomicBool::new(self.scratch.is_host_quiet()));
        let worker_boost = Arc::clone(&boost);
        if !strict_teardown {
            let build = move || {
                // Initialize on this OS thread (outside any caller expansion pool)
                // so `rayon::current_num_threads()` sees the global pool size.
                let runner = AdaptivePrebuildRunner {
                    quiet: prebuild_quiet_pool(),
                    boost_pool: prebuild_boost_pool(),
                    boost: &worker_boost,
                    scratch: &inputs.scratch,
                };
                tracing::dispatcher::with_default(&dispatch, || {
                    let _span = tracing::info_span!("continuation.cut.prepare", chunk).entered();
                    inputs.prebuild_with(&plan, plan.upload_bytes(), &owned, &runner);
                    inputs.take_prepared(owned.bits())
                })
            };
            let Ok(worker) = Builder::new().spawn(build) else {
                return self.prebuild(layout, layout.upload_bytes(), witness);
            };
            let mut slot = self.pending.lock().unwrap_or_else(PoisonError::into_inner);
            *slot = Some(PendingPrebuild {
                backing: Arc::downgrade(witness.bits()),
                boost,
                inner: PendingPrebuildInner::Cold(Some(worker)),
            });
            return;
        }
        let ready = Arc::new(Mutex::new(None));
        let ready_slot = Arc::clone(&ready);
        let build = move || {
            let built = {
                // Initialize on this OS thread (outside any caller expansion pool)
                // so `rayon::current_num_threads()` sees the global pool size.
                let runner = AdaptivePrebuildRunner {
                    quiet: prebuild_quiet_pool(),
                    boost_pool: prebuild_boost_pool(),
                    boost: &worker_boost,
                    scratch: &inputs.scratch,
                };
                tracing::dispatcher::with_default(&dispatch, || {
                    let _span = tracing::info_span!("continuation.cut.prepare", chunk).entered();
                    inputs.prebuild_with(&plan, plan.upload_bytes(), &owned, &runner);
                    inputs.take_prepared(owned.bits())
                })
            };
            drop(owned);
            drop(inputs);
            drop(dispatch);
            if let Some(prebuilt) = built {
                *ready_slot.lock().unwrap_or_else(PoisonError::into_inner) = Some(prebuilt);
            }
        };
        let Ok(worker) = Builder::new().spawn(build) else {
            return self.prebuild(layout, layout.upload_bytes(), witness);
        };
        let mut slot = self.pending.lock().unwrap_or_else(PoisonError::into_inner);
        *slot = Some(PendingPrebuild {
            backing: Arc::downgrade(witness.bits()),
            boost,
            inner: PendingPrebuildInner::Warm {
                ready,
                worker: Some(worker),
            },
        });
    }

    pub(crate) fn take_pending(&self, rows: &Arc<[BitsRow]>) -> Option<PendingPrebuild> {
        self.pending
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .take()
            .filter(|job| job.backing.ptr_eq(&Arc::downgrade(rows)))
    }

    pub(crate) fn take_pending_warm(&self, rows: &Arc<[BitsRow]>) -> Option<PendingPrebuild> {
        let job = self
            .pending
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .take()?;
        if job.backing.ptr_eq(&Arc::downgrade(rows)) {
            Some(job)
        } else {
            drop(job);
            None
        }
    }

    pub(crate) fn take_prepared(&self, rows: &Arc<[BitsRow]>) -> Option<Prebuilt> {
        self.prebuilt
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .take_if(|built| built.backing.ptr_eq(&Arc::downgrade(rows)))
    }

    pub(super) fn install_pending(&self, job: PendingPrebuild) {
        let previous = self
            .pending
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .replace(job);
        drop(previous);
    }

    pub(super) fn start_pending_with<T: PrebuildTask>(
        &self,
        chunk: usize,
        strict_teardown: bool,
        task: T,
    ) -> Option<PendingPrebuild> {
        // The worker must not own the session that joins it on cancellation.
        let inputs = Self {
            source: Arc::clone(&self.source),
            bytecode: self.bytecode,
            expansion: Arc::clone(&self.expansion),
            scratch: Arc::clone(&self.scratch),
            ..Self::default()
        };
        let dispatch = tracing::dispatcher::get_default(Clone::clone);
        let boost = Arc::new(AtomicBool::new(self.scratch.is_host_quiet()));
        let worker_boost = Arc::clone(&boost);
        if !strict_teardown {
            let build = move || {
                let runner = AdaptivePrebuildRunner {
                    quiet: prebuild_quiet_pool(),
                    boost_pool: prebuild_boost_pool(),
                    boost: &worker_boost,
                    scratch: &inputs.scratch,
                };
                tracing::dispatcher::with_default(&dispatch, || {
                    let _span = tracing::info_span!("continuation.cut.prepare", chunk).entered();
                    task.run(&inputs, &runner)
                })
            };
            let worker = Builder::new().spawn(build).ok()?;
            return Some(PendingPrebuild {
                backing: unbound_backing(),
                boost,
                inner: PendingPrebuildInner::Cold(Some(worker)),
            });
        }
        let ready = Arc::new(Mutex::new(None));
        let ready_slot = Arc::clone(&ready);
        let build = move || {
            let built = {
                let runner = AdaptivePrebuildRunner {
                    quiet: prebuild_quiet_pool(),
                    boost_pool: prebuild_boost_pool(),
                    boost: &worker_boost,
                    scratch: &inputs.scratch,
                };
                tracing::dispatcher::with_default(&dispatch, || {
                    let _span = tracing::info_span!("continuation.cut.prepare", chunk).entered();
                    task.run(&inputs, &runner)
                })
            };
            drop(inputs);
            drop(dispatch);
            if let Some(prebuilt) = built {
                *ready_slot.lock().unwrap_or_else(PoisonError::into_inner) = Some(prebuilt);
            }
        };
        let worker = Builder::new().spawn(build).ok()?;
        Some(PendingPrebuild {
            backing: unbound_backing(),
            boost,
            inner: PendingPrebuildInner::Warm {
                ready,
                worker: Some(worker),
            },
        })
    }

    pub(crate) fn bind_prebuilt(&self, built: Prebuilt) -> Arc<Mutex<Option<Prebuilt>>> {
        // Only the live oracle owns this input, even if staged rows survive it.
        let slot = Arc::new(Mutex::new(Some(built)));
        *self
            .committed
            .lock()
            .unwrap_or_else(PoisonError::into_inner) = Arc::downgrade(&slot);
        slot
    }

    pub(crate) fn prebuild(
        &self,
        layout: &ExpandLayout,
        upload_bytes: usize,
        witness: &BinaryJoltWitness,
    ) {
        let rows = witness.bits();
        let built = match witness.reader() {
            WitnessReader::Narrow(reader) => self.build_input(layout, upload_bytes, rows, &reader),
            WitnessReader::Wide(reader) => self.build_input(layout, upload_bytes, rows, &reader),
        };
        *self.prebuilt.lock().unwrap_or_else(PoisonError::into_inner) = built;
    }

    fn prebuild_with(
        &self,
        layout: &ExpandLayout,
        upload_bytes: usize,
        witness: &BinaryJoltWitness,
        runner: &impl PrebuildRunner,
    ) {
        let rows = witness.bits();
        let built = match witness.reader() {
            WitnessReader::Narrow(reader) => {
                self.build_input_with(layout, upload_bytes, rows, &reader, runner)
            }
            WitnessReader::Wide(reader) => {
                self.build_input_with(layout, upload_bytes, rows, &reader, runner)
            }
        };
        *self.prebuilt.lock().unwrap_or_else(PoisonError::into_inner) = built;
    }

    pub(crate) fn build_input<D: DigitWord>(
        &self,
        layout: &ExpandLayout,
        upload_bytes: usize,
        backing: &Arc<[BitsRow]>,
        reader: &CycleReader<'_, D>,
    ) -> Option<Prebuilt> {
        struct Direct;
        impl PrebuildRunner for Direct {
            fn run<R: Send>(&self, work: impl FnOnce() -> R + Send) -> R {
                work()
            }
        }
        self.build_input_with(layout, upload_bytes, backing, reader, &Direct)
    }

    fn build_input_with<D: DigitWord>(
        &self,
        layout: &ExpandLayout,
        upload_bytes: usize,
        backing: &Arc<[BitsRow]>,
        reader: &CycleReader<'_, D>,
        runner: &impl PrebuildRunner,
    ) -> Option<Prebuilt> {
        let view = reader.common();
        let rows = view.bits().ok()?;
        if !reader.canonical_rows(backing.get(..rows.len())?) {
            return None;
        }
        let bytecode = view.bytecode().rows();
        let origin = self.origin(view.layout(), bytecode).ok()?;
        let mut geometry = Geometry::new(view.layout(), view.cycle_count(), rows.len()).ok()?;
        geometry.suffix = ConstantSuffix::of_reader(reader, geometry.cycles);
        let limits = layout.limits(&geometry, bytecode.len(), upload_bytes)?;
        let statics = self
            .take_statics()
            .map_or_else(|| static_table(bytecode), Ok)
            .ok()?;
        let host = HostRows(rows, geometry.cycles);
        let scratch = self.take_expand_scratch();
        let input = ExpandInput::build_reusing_with(
            &geometry, host, statics, reader, limits, scratch, runner,
        )
        .ok()?;
        Some(Prebuilt {
            backing: Arc::downgrade(backing),
            native: rows.len(),
            origin,
            geometry,
            limits,
            input,
            staged: None,
        })
    }

    pub(super) fn take_prebuilt(
        &self,
        rows: &[BitsRow],
        truth: &impl CpuWords,
        origin: &TraceOrigin,
        geometry: &Geometry,
        limits: Limits,
    ) -> Option<Prebuilt> {
        let committed = self
            .committed
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .upgrade();
        let mut slot = committed
            .as_deref()
            .unwrap_or(&self.prebuilt)
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        slot.take_if(|built| {
            built.native == rows.len()
                && built
                    .backing
                    .upgrade()
                    .is_some_and(|host| std::ptr::eq(host.as_ptr(), rows.as_ptr()))
                && built.origin == *origin
                && built.geometry == *geometry
                && built.limits == limits
                && truth.canonical_rows(rows)
        })
    }

    pub(super) fn release_staged(&self, ctx: &ProofContext) {
        let committed = self
            .committed
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .upgrade();
        let mut slot = committed
            .as_deref()
            .unwrap_or(&self.prebuilt)
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        if let Some(built) = slot.as_mut() {
            drop(built.staged.take_if(|staged| staged.ctx.same_context(ctx)));
        }
    }
}

pub(super) fn unbound_backing() -> Weak<[BitsRow]> {
    Weak::<[BitsRow; 0]>::new()
}

pub(super) trait PrebuildTask: Send + 'static {
    fn run(self, inputs: &StreamInputs, runner: &impl PrebuildRunner) -> Option<Prebuilt>;
}

#[derive(Debug)]
pub(crate) struct RamDigest {
    source: Weak<Vec<(u64, u64)>>,
    digest: [u8; 32],
}

impl RamDigest {
    pub(crate) fn prepare(initial: InitialRam<'_>) -> Option<Self> {
        let InitialRam::Shared(words) = initial else {
            return None;
        };
        Some(Self {
            source: Arc::downgrade(words),
            digest: hash_initial_ram(words),
        })
    }

    fn for_input(self, initial: InitialRam<'_>) -> Option<[u8; 32]> {
        let InitialRam::Shared(words) = initial else {
            return None;
        };
        Arc::ptr_eq(&self.source.upgrade()?, words).then_some(self.digest)
    }
}

#[derive(Debug)]
struct CachedRamInitial {
    id: TableId<F128>,
    address_bits: usize,
    len: usize,
    shared: Option<Weak<Vec<(u64, u64)>>>,
    digest: [u8; 32],
    table: DeviceTable<F128>,
}

#[derive(Debug)]
struct Prepared {
    origin: TraceOrigin,
    input: Arc<dyn Any + Send + Sync>,
}

#[derive(Debug)]
enum StaticKey {
    Bytes(Vec<u8>),
    Source,
}

impl StaticKey {
    fn matches_bytes(&self, bytes: &[u8]) -> bool {
        matches!(self, Self::Bytes(p) if p.as_slice() == bytes)
    }
}

#[derive(Debug)]
struct StaticFields {
    id: TableId<F128>,
    key: StaticKey,
    table: DeviceTable<F128>,
}

fn lookup_source(
    fields: &[StaticFields],
    ctx: &ProofContext,
    id: TableId<F128>,
    len: usize,
) -> Result<Option<DeviceTable<F128>>, GpuError> {
    let Some(item) = fields.iter().find(|item| item.id == id) else {
        return Ok(None);
    };
    let same_key = matches!(item.key, StaticKey::Source);
    if !item.table.ctx.same_context(ctx) || !same_key || item.table.len() != len {
        return Err(OpError::ForeignTable.into());
    }
    Ok(Some(item.table.clone()))
}

impl StreamInputs {
    pub(crate) fn new(source: Arc<[BytecodeRow]>, origin: &TraceOrigin) -> Self {
        Self {
            source,
            bytecode: origin.bytecode,
            ..Self::default()
        }
    }

    pub(crate) fn set_single_cut(&mut self) {
        self.single_cut = true;
    }

    fn same_source(&self, rows: &[BytecodeRow]) -> bool {
        let src = self.source.as_ref();
        let same_ptr = ptr::eq(src.as_ptr(), rows.as_ptr()) && src.len() == rows.len();
        same_ptr || src == rows
    }

    pub(crate) fn origin(
        &self,
        layout: &Layout,
        rows: &[BytecodeRow],
    ) -> Result<TraceOrigin, GpuError> {
        if !self.same_source(rows) {
            return Err(OpError::ForeignTable.into());
        }
        Ok(TraceOrigin {
            layout: layout.clone(),
            bytecode: self.bytecode,
        })
    }

    pub(crate) fn share_statics(&mut self, cache: &OnceLock<ProgramStatics>) {
        let program = cache.get_or_init(|| ProgramStatics {
            bytecode: self.bytecode,
            words: Arc::clone(&self.expansion),
        });
        if self.bytecode == program.bytecode {
            self.expansion.clone_from(&program.words);
        }
    }

    pub(crate) fn share_scratch(&mut self, scratch: &Arc<HostScratch>) {
        self.scratch.clone_from(scratch);
    }

    pub(crate) fn shared_scratch(&self) -> Arc<HostScratch> {
        Arc::clone(&self.scratch)
    }

    pub(super) fn take_expand_scratch(&self) -> ExpandScratch {
        self.scratch.take_expand()
    }

    pub(super) fn return_expand_scratch(&self, scratch: ExpandScratch) {
        self.scratch.return_expand(scratch);
    }

    pub(super) fn take_statics(&self) -> Option<Vec<u64>> {
        self.expansion
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .take()
    }

    pub(super) fn return_statics(&self, words: Vec<u64>) {
        *self
            .expansion
            .lock()
            .unwrap_or_else(PoisonError::into_inner) = Some(words);
    }

    pub(crate) fn prepared<T: Send + Sync + 'static>(
        &self,
        origin: &TraceOrigin,
        build: impl FnOnce() -> Option<T>,
    ) -> Option<Arc<T>> {
        let mut prepared = self.prepared.lock().unwrap_or_else(PoisonError::into_inner);
        if let Some(entry) = prepared
            .iter()
            .find(|v| &v.origin == origin && v.input.is::<T>())
        {
            return Arc::clone(&entry.input).downcast().ok();
        }
        let input = Arc::new(build()?);
        prepared.push(Prepared {
            origin: origin.clone(),
            input: input.clone(),
        });
        Some(input)
    }

    pub(crate) fn fetched(
        &self,
        ctx: &ProofContext,
        id: TableId<F128>,
        rows: &[BytecodeRow],
        pack: impl Fn(&BytecodeRow) -> F128,
    ) -> Result<DeviceTable<F128>, GpuError> {
        let pack = || rows.iter().map(pack).collect();
        self.source_fields(ctx, id, rows.len(), rows, pack)
    }

    pub(crate) fn source_fields(
        &self,
        ctx: &ProofContext,
        id: TableId<F128>,
        len: usize,
        rows: &[BytecodeRow],
        pack: impl FnOnce() -> Vec<F128>,
    ) -> Result<DeviceTable<F128>, GpuError> {
        if !self.same_source(rows) {
            return Err(OpError::ForeignTable.into());
        }
        {
            let fields = self.fields.lock().unwrap_or_else(PoisonError::into_inner);
            if let Some(table) = lookup_source(&fields, ctx, id, len)? {
                return Ok(table);
            }
        }
        let packed = pack();
        if packed.len() != len {
            return Err(GpuError::Op(OpError::LengthMismatch {
                left: packed.len(),
                right: len,
            }));
        }
        let mut fields = self.fields.lock().unwrap_or_else(PoisonError::into_inner);
        if let Some(table) = lookup_source(&fields, ctx, id, len)? {
            return Ok(table);
        }
        let table = ctx.reserve(id, len)?;
        ctx.stage_table(&table, &packed)?;
        let table = table.into_read_only();
        fields.push(StaticFields {
            id,
            key: StaticKey::Source,
            table: table.clone(),
        });
        Ok(table)
    }

    pub(crate) fn fields<T: DeviceCopy>(
        &self,
        ctx: &ProofContext,
        id: TableId<F128>,
        len: usize,
        source: &[T],
    ) -> Result<DeviceTable<F128>, GpuError> {
        if self.single_cut {
            let table = ctx.reserve(id, len)?;
            ctx.stage_table(&table, source)?;
            return Ok(table.into_read_only());
        }
        let mut fields = self.fields.lock().unwrap_or_else(PoisonError::into_inner);
        let bytes = bytes_of(source);
        if let Some(index) = fields.iter().position(|item| item.id == id) {
            let cached = &fields[index];
            if !cached.table.ctx.same_context(ctx) {
                return Err(OpError::ForeignTable.into());
            }
            if cached.key.matches_bytes(bytes) && cached.table.len() == len {
                return Ok(cached.table.clone());
            }
            // A changed RAM layout can change the router's packed lookup tables.
            drop(fields.swap_remove(index));
        }
        let table = ctx.reserve(id, len)?;
        ctx.stage_table(&table, source)?;
        let table = table.into_read_only();
        fields.push(StaticFields {
            id,
            key: StaticKey::Bytes(bytes.to_vec()),
            table: table.clone(),
        });
        Ok(table)
    }

    pub(crate) fn can_cache_initial(ctx: &ProofContext, id: TableId<F128>) -> bool {
        id.plan == ctx.device().plan.id
            && ctx
                .device()
                .plan
                .tables
                .get(id.index)
                .is_some_and(|placement| placement.shares.is_empty())
    }

    /// Reuses a non-aliased initial RAM table when its content matches, avoiding
    /// redundant host sorting, packing and H2D staging on warm invocations.
    pub(crate) fn ram_initial(
        &self,
        ctx: &ProofContext,
        id: TableId<F128>,
        address_bits: usize,
        initial: InitialRam<'_>,
        prepared: Option<RamDigest>,
    ) -> Result<RamInitial, InputError> {
        let can_cache = Self::can_cache_initial(ctx, id);
        let mut slot = self
            .ram_initial
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        if let Some(cached) = slot.as_ref() {
            if !cached.table.ctx.same_context(ctx) {
                return Err(InputError::Gpu(OpError::ForeignTable.into()));
            }
            if let InitialRam::Shared(words) = initial {
                if cached.id == id
                    && cached.address_bits == address_bits
                    && cached.len == words.len()
                    && cached
                        .shared
                        .as_ref()
                        .and_then(Weak::upgrade)
                        .is_some_and(|prior| Arc::ptr_eq(&prior, words))
                {
                    return Ok(RamInitial::from_cached(cached.table.clone(), address_bits));
                }
            }
        }
        let mut sorted = Vec::new();
        let words = sorted_initial_ram(initial, &mut sorted);
        if !can_cache {
            return RamInitial::stage(ctx, id, words, address_bits);
        }
        let digest = prepared
            .and_then(|digest| digest.for_input(initial))
            .unwrap_or_else(|| hash_initial_ram(words));
        if let Some(cached) = slot.as_mut() {
            if cached.id == id
                && cached.address_bits == address_bits
                && cached.len == words.len()
                && cached.digest == digest
            {
                if let InitialRam::Shared(shared) = initial {
                    cached.shared = Some(Arc::downgrade(shared));
                }
                return Ok(RamInitial::from_cached(cached.table.clone(), address_bits));
            }
            *slot = None;
        }
        let staged = RamInitial::stage(ctx, id, words, address_bits)?;
        *slot = Some(CachedRamInitial {
            id,
            address_bits,
            len: words.len(),
            shared: match initial {
                InitialRam::Shared(shared) => Some(Arc::downgrade(shared)),
                InitialRam::Host(_) | InitialRam::Split { .. } => None,
            },
            digest,
            table: staged.table().clone(),
        });
        Ok(staged)
    }

    /// Stages `initial` directly without caching when no session stream cache is active.
    pub(crate) fn stage_ram_initial(
        ctx: &ProofContext,
        id: TableId<F128>,
        address_bits: usize,
        initial: InitialRam<'_>,
    ) -> Result<RamInitial, InputError> {
        let mut sorted = Vec::new();
        let words = sorted_initial_ram(initial, &mut sorted);
        RamInitial::stage(ctx, id, words, address_bits)
    }
}

fn sorted_initial_ram<'a>(
    initial: InitialRam<'a>,
    sorted: &'a mut Vec<(u64, u64)>,
) -> &'a [(u64, u64)] {
    match initial {
        InitialRam::Shared(words) => words.as_slice(),
        InitialRam::Host(_) | InitialRam::Split { .. } => {
            *sorted = initial.iter().copied().collect();
            sorted.sort_unstable_by_key(|&(address, _)| address);
            sorted.as_slice()
        }
    }
}

fn hash_initial_ram(words: &[(u64, u64)]) -> [u8; 32] {
    const CHUNK: usize = 8192;
    let hash_slice = |slice: &[(u64, u64)]| {
        let mut hash = SuiteHasher::new(HashSuite::Sha3_256);
        for &(address, value) in slice {
            hash.update(address.to_le_bytes());
            hash.update(value.to_le_bytes());
        }
        hash.finalize()
    };
    if words.len() <= CHUNK {
        return hash_slice(words);
    }
    let digests: Vec<[u8; 32]> = words.par_chunks(CHUNK).map(hash_slice).collect();
    let mut hash = SuiteHasher::new(HashSuite::Sha3_256);
    hash.update(digests.as_flattened());
    hash.finalize()
}

#[derive(Debug, Default)]
pub(crate) struct StaticTable<T>(Mutex<Option<(Vec<u64>, DeviceTable<T>)>>);

impl<T: Clone> StaticTable<T> {
    pub(crate) fn get(
        &self,
        ctx: &ProofContext,
        id: TableId<T>,
        words: &[u64],
        upload: impl FnOnce(TableId<T>) -> Result<DeviceTable<T>, GpuError>,
    ) -> Result<DeviceTable<T>, GpuError> {
        let mut slot = self.0.lock().unwrap_or_else(PoisonError::into_inner);
        if let Some((prior, table)) = slot.as_ref() {
            if !table.ctx.same_context(ctx) || prior != words {
                return Err(OpError::ForeignTable.into());
            }
            return Ok(table.clone());
        }
        let table = upload(id)?.into_read_only();
        *slot = Some((words.to_vec(), table.clone()));
        Ok(table)
    }
}

// Register zero never changes. Each segment has a 33-bit change mask and
// a 31-bit offset into the packed values. Even a dense update fits 34 words.
pub(super) fn changes(previous: &[u64], current: &[u64]) -> Result<Vec<u64>, OpError> {
    const BITS: usize = CHECKPOINT_WORDS - 1;
    let mut packed = vec![0; current.len() / CHECKPOINT_WORDS];
    for (segment, row) in current.as_chunks::<CHECKPOINT_WORDS>().0.iter().enumerate() {
        let offset = packed.len() as u64;
        if offset > u64::MAX >> BITS {
            return Err(OpError::Address);
        }
        let mut header = offset << BITS;
        for (index, &value) in row.iter().enumerate().skip(1) {
            if previous.get(segment * CHECKPOINT_WORDS + index) != Some(&value) {
                header |= 1 << (index - 1);
                packed.push(value);
            }
        }
        packed[segment] = header;
    }
    Ok(packed)
}

// keep: (b) a second cut can borrow a static table while the first lease remains live.
#[cfg(not(feature = "cuda"))]
#[test]
fn static_tables_reuse_the_session_lease() -> Result<(), Box<dyn Error>> {
    use crate::device::{Device, Shape};

    let mut shape = Shape::new(8, 1, Vec::new());
    let id = shape.table(2, 0..=u32::MAX)?;
    let ctx = Device::emulated(&shape)?.begin()?;
    let cache = StreamInputs::default();
    let rows = [1_u64, 2, 3];
    let first = cache.fields(&ctx, id, 2, &rows)?;
    let second = cache.fields(&ctx, id, 2, &rows)?;
    assert!(first.is_read_only() && second.is_read_only());
    assert_eq!(first.device(), second.device());
    let foreign = Device::emulated(&shape)?.begin()?;
    assert!(cache.fields(&foreign, id, 2, &rows).is_err());
    drop((first, second, cache));
    let _released = ctx.reserve(id, 2)?;
    Ok(())
}

// keep: (b) single-cut StreamInputs drops one-shot fields while reusing source-keyed tables.
#[cfg(not(feature = "cuda"))]
#[test]
fn single_cut_skips_one_shot_fields_and_reuses_source() -> Result<(), Box<dyn Error>> {
    use crate::device::{Device, Shape};

    let mut shape = Shape::new(8, 1, Vec::new());
    let once = shape.table(2, 0..=u32::MAX)?;
    let reused = shape.table(2, 0..=u32::MAX)?;
    let ctx = Device::emulated(&shape)?.begin()?;
    let mut cache = StreamInputs::default();
    cache.set_single_cut();
    let first = cache.fields(&ctx, once, 2, &[1_u64, 2, 3])?;
    drop(first);
    let _released = ctx.reserve(once, 2)?;
    let mut packs = 0;
    let a = cache.source_fields(&ctx, reused, 2, &[], || {
        packs += 1;
        vec![F128::from_raw(7); 2]
    })?;
    let b = cache.source_fields(&ctx, reused, 2, &[], || {
        packs += 1;
        vec![F128::from_raw(9); 2]
    })?;
    assert_eq!(packs, 1);
    assert_eq!(a.device(), b.device());
    Ok(())
}

// keep: (c) Equal lengths do not bind a speculative digest to a different initial image.
#[test]
fn prepared_digest_requires_shared_identity() {
    let words = Arc::new(vec![(1, 0xaa)]);
    let other = Arc::new(vec![(1, 0xbb)]);
    let initial = InitialRam::Shared(&words);
    let digest = RamDigest::prepare(initial).and_then(|d| d.for_input(initial));
    assert_eq!(digest, Some(hash_initial_ram(&words)));
    let foreign = RamDigest::prepare(initial).and_then(|d| d.for_input(InitialRam::Shared(&other)));
    assert_eq!(foreign, None);
}

// keep: (b) initial RAM caching hits on warm shared/identical inputs, replaces on miss, and rejects foreign contexts
#[cfg(not(feature = "cuda"))]
#[test]
fn ram_initial_cache_hits_misses_and_rejects_foreign_context() -> Result<(), Box<dyn Error>> {
    use crate::device::{emulation, Device, Shape};

    let mut shape = Shape::new(8, 1, Vec::new());
    let id = shape.table(4, 0..=u32::MAX)?;
    let ctx = Device::emulated(&shape)?.begin()?;
    let cache = StreamInputs::default();
    let shared = Arc::new(vec![(1, 0xaa), (3, 0xbb)]);

    let first = cache.ram_initial(&ctx, id, 4, InitialRam::Shared(&shared), None)?;
    let after_first = emulation::calls().ok_or("missing emulation calls")?;
    let warm = cache.ram_initial(&ctx, id, 4, InitialRam::Shared(&shared), None)?;
    assert_eq!(first.table().device(), warm.table().device());
    assert_eq!(emulation::calls(), Some(after_first));

    let same_host = [(3, 0xbb), (1, 0xaa)];
    let host_hit = cache.ram_initial(&ctx, id, 4, InitialRam::Host(&same_host), None)?;
    assert_eq!(first.table().device(), host_hit.table().device());
    assert_eq!(emulation::calls(), Some(after_first));

    let foreign = Device::emulated(&shape)?.begin()?;
    assert!(cache
        .ram_initial(&foreign, id, 4, InitialRam::Shared(&shared), None)
        .is_err());

    drop((first, warm, host_hit));
    let before_miss = emulation::calls().ok_or("missing emulation calls")?;
    let next = Arc::new(vec![(2, 0xcc)]);
    let miss = cache.ram_initial(&ctx, id, 4, InitialRam::Shared(&next), None)?;
    assert_eq!(miss.table().len(), 1);
    assert!(emulation::calls().unwrap_or(0) > before_miss);
    Ok(())
}

// keep: (c) replay changes include register resets, carry and tape offsets across prefix changes.
#[test]
fn packed_checkpoints_reconstruct_each_cut() -> Result<(), OpError> {
    let mut previous = vec![0; CHECKPOINT_WORDS * 2];
    for count in [2, 1, 3] {
        let mut current = previous.clone();
        current.resize(count * CHECKPOINT_WORDS, 0);
        current[31] ^= 7;
        current[32] ^= 0xb;
        current[count * CHECKPOINT_WORDS - 1] ^= 5;
        let packed = changes(&previous, &current)?;
        assert!(packed.len() <= current.len());
        previous.resize(current.len(), u64::MAX);
        for (index, row) in previous
            .as_chunks_mut::<CHECKPOINT_WORDS>()
            .0
            .iter_mut()
            .enumerate()
        {
            let header = packed[index];
            row[0] = 0;
            for (bit, word) in row[1..].iter_mut().enumerate() {
                let flag = 1_u64 << bit;
                if header & flag != 0 {
                    let rank = (header & (flag - 1)).count_ones() as usize;
                    *word = packed[(header >> 33) as usize + rank];
                }
            }
        }
        assert_eq!(previous, current);
    }
    Ok(())
}

// keep: (c) adaptive prebuild runner widens on host_quiet and latches across subsequent resets.
#[test]
fn adaptive_prebuild_runner_widens_and_latches_boost() -> Result<(), Box<dyn Error>> {
    let quiet = ThreadPoolBuilder::new().num_threads(1).build()?;
    let boost_pool = ThreadPoolBuilder::new().num_threads(2).build()?;
    let scratch = HostScratch::default();
    let boost = AtomicBool::new(false);
    let runner = AdaptivePrebuildRunner {
        quiet: Some(&quiet),
        boost_pool: Some(&boost_pool),
        boost: &boost,
        scratch: &scratch,
    };
    assert_eq!(runner.run(rayon::current_num_threads), 1);
    scratch.set_host_quiet(true);
    assert_eq!(runner.run(rayon::current_num_threads), 2);
    scratch.set_host_quiet(false);
    assert_eq!(runner.run(rayon::current_num_threads), 2);
    Ok(())
}

// keep: (b) prebuild pools size deterministically from explicit thread count
#[cfg(test)]
#[test]
#[expect(clippy::unwrap_used, reason = "test pool setup must succeed")]
fn prebuild_pool_sizes_from_explicit_thread_count_only() {
    assert_eq!(prebuild_quiet_threads(0), 1);
    assert_eq!(prebuild_quiet_threads(1), 1);
    assert_eq!(prebuild_quiet_threads(2), 2);
    assert_eq!(prebuild_quiet_threads(4), 4);
    assert_eq!(prebuild_quiet_threads(32), 4);
    assert_eq!(prebuild_boost_threads(0), 1);
    assert_eq!(prebuild_boost_threads(1), 1);
    assert_eq!(prebuild_boost_threads(2), 2);
    assert_eq!(prebuild_boost_threads(4), 4);
    assert_eq!(prebuild_boost_threads(8), 5);
    assert_eq!(prebuild_boost_threads(16), 10);
    assert_eq!(prebuild_boost_threads(32), 10);

    let sub_pool = ThreadPoolBuilder::new().num_threads(1).build().unwrap();
    sub_pool
        .install(|| prime_expansion_prebuild_pool(3))
        .unwrap();
    let quiet = PREBUILD_QUIET_POOL
        .get()
        .and_then(|pool| pool.as_ref().map(ThreadPool::current_num_threads));
    let boost = PREBUILD_BOOST_POOL
        .get()
        .and_then(|pool| pool.as_ref().map(ThreadPool::current_num_threads));
    assert_eq!(quiet, Some(3));
    assert_eq!(boost, Some(3));
}

// keep: (b) cold pending drop disposes panic payload on unwind; warm forgets and faults.
#[cfg(test)]
#[test]
#[expect(
    clippy::panic,
    reason = "simulates unwind with a panicked pending prebuild worker"
)]
fn pending_prebuild_drop_disposes_payload_ordinarily_when_cold() {
    use binary_jolt_prover::prover::{WarmFaultScope, WarmRequestFault};
    use std::panic::{catch_unwind, panic_any, AssertUnwindSafe};

    struct DropFlag(Arc<AtomicBool>);
    impl Drop for DropFlag {
        fn drop(&mut self) {
            self.0.store(true, Ordering::Release);
        }
    }

    let backing: Arc<[BitsRow]> = Arc::from([]);
    let cold_dropped = Arc::new(AtomicBool::new(false));
    let cold_flag = Arc::clone(&cold_dropped);
    let cold_fault = Arc::new(WarmRequestFault::default());
    let _cold_scope = WarmFaultScope::enter(Arc::clone(&cold_fault));
    let cold = catch_unwind(AssertUnwindSafe(|| {
        let worker = thread::spawn(move || -> Option<Prebuilt> {
            let flag = DropFlag(cold_flag);
            panic_any(flag);
        });
        let _pending = PendingPrebuild {
            backing: Arc::downgrade(&backing),
            boost: Arc::new(AtomicBool::new(false)),
            inner: PendingPrebuildInner::Cold(Some(worker)),
        };
        panic!("simulated cold unwind");
    }));
    assert!(cold.is_err());
    assert!(cold_dropped.load(Ordering::Acquire));
    assert!(!cold_fault.is_faulted());

    let fault = Arc::new(WarmRequestFault::default());
    let _scope = WarmFaultScope::enter(Arc::clone(&fault));
    let warm_dropped = Arc::new(AtomicBool::new(false));
    let warm_flag = Arc::clone(&warm_dropped);
    let warm = catch_unwind(AssertUnwindSafe(|| {
        let worker = thread::spawn(move || {
            let flag = DropFlag(warm_flag);
            panic_any(flag);
        });
        let _pending = PendingPrebuild {
            backing: Arc::downgrade(&backing),
            boost: Arc::new(AtomicBool::new(false)),
            inner: PendingPrebuildInner::Warm {
                ready: Arc::new(Mutex::new(None)),
                worker: Some(worker),
            },
        };
        panic!("simulated warm unwind");
    }));
    assert!(warm.is_err());
    assert!(!warm_dropped.load(Ordering::Acquire));
    assert!(fault.is_faulted());
}

// keep: (b) mismatched warm pending drop keeps its own join deadline across planner release.
#[cfg(test)]
#[test]
fn warm_mismatched_pending_drop_latches_and_releases_join_deadline() {
    use binary_jolt_prover::prover::{WarmFaultScope, WarmRequestFault, WarmTeardownWatchdog};
    use std::sync::mpsc::channel;
    use std::sync::Condvar;
    use std::time::Duration;

    #[derive(Default)]
    struct JoinWatchdogState {
        next_token: u64,
        request: Option<bool>,
        joins: Vec<u64>,
    }

    #[derive(Default)]
    struct JoinWatchdog {
        state: Mutex<JoinWatchdogState>,
        notify: Condvar,
    }

    impl JoinWatchdog {
        fn join_count(&self) -> usize {
            self.state
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .joins
                .len()
        }

        fn wait_joins(&self, expected: usize) -> bool {
            let guard = self.state.lock().unwrap_or_else(PoisonError::into_inner);
            let (guard, _) = self
                .notify
                .wait_timeout_while(guard, Duration::from_secs(2), |state| {
                    state.joins.len() < expected
                })
                .unwrap_or_else(PoisonError::into_inner);
            guard.joins.len() >= expected
        }
    }

    impl WarmTeardownWatchdog for JoinWatchdog {
        fn latch_request(&self, fault: bool) {
            let mut state = self.state.lock().unwrap_or_else(PoisonError::into_inner);
            let needs_arm = match state.request {
                None => true,
                Some(is_fault) => fault && !is_fault,
            };
            if needs_arm {
                state.request = Some(fault);
                self.notify.notify_all();
            }
        }

        fn latch_request_join(&self) -> Option<u64> {
            let mut state = self.state.lock().unwrap_or_else(PoisonError::into_inner);
            state.next_token = state.next_token.wrapping_add(1);
            let token = state.next_token;
            state.joins.push(token);
            self.notify.notify_all();
            Some(token)
        }

        fn release_request_join(&self, token: u64) {
            let mut state = self.state.lock().unwrap_or_else(PoisonError::into_inner);
            if let Some(index) = state.joins.iter().position(|&id| id == token) {
                let _ = state.joins.swap_remove(index);
                self.notify.notify_all();
            }
        }

        fn enter_scoped(&self, _fault: bool) -> Box<dyn Any + Send> {
            Box::new(())
        }
    }

    let watchdog = Arc::new(JoinWatchdog::default());
    let fault = Arc::new(WarmRequestFault::default());
    let _scope = WarmFaultScope::enter_with_watchdog(
        Arc::clone(&fault),
        Arc::clone(&watchdog) as Arc<dyn WarmTeardownWatchdog>,
    );
    let saw_latch = Arc::new(AtomicBool::new(false));
    let worker_wd = Arc::clone(&watchdog);
    let worker_saw = Arc::clone(&saw_latch);
    let worker = thread::spawn(move || {
        worker_saw.store(worker_wd.wait_joins(1), Ordering::Release);
    });
    let inputs = StreamInputs::default();
    let owner: Arc<[BitsRow]> = Arc::from([]);
    let other: Arc<[BitsRow]> = Arc::from([]);
    *inputs
        .pending
        .lock()
        .unwrap_or_else(PoisonError::into_inner) = Some(PendingPrebuild {
        backing: Arc::downgrade(&owner),
        boost: Arc::new(AtomicBool::new(false)),
        inner: PendingPrebuildInner::Warm {
            ready: Arc::new(Mutex::new(None)),
            worker: Some(worker),
        },
    });
    assert!(inputs.take_pending_warm(&other).is_none());
    assert!(saw_latch.load(Ordering::Acquire));
    assert_eq!(watchdog.join_count(), 0);
    assert!(!fault.is_faulted());

    // Concurrent planner release must not disarm a mismatched warm pending drop's join deadline.
    let planner_latch = latch_warm_teardown_join();
    assert_eq!(watchdog.join_count(), 1);
    let (consumer_armed_tx, consumer_armed_rx) = channel();
    let (planner_released_tx, planner_released_rx) = channel();
    let saw_both = Arc::new(AtomicBool::new(false));
    let still_armed = Arc::new(AtomicBool::new(false));
    let worker_wd = Arc::clone(&watchdog);
    let worker_both = Arc::clone(&saw_both);
    let worker_still = Arc::clone(&still_armed);
    thread::scope(|scope| {
        let releaser = scope.spawn(move || {
            let _ = consumer_armed_rx.recv();
            if let Some(latch) = planner_latch {
                latch.release();
            }
            let _ = planner_released_tx.send(());
        });
        let worker = thread::spawn(move || {
            worker_both.store(worker_wd.wait_joins(2), Ordering::Release);
            let _ = consumer_armed_tx.send(());
            let _ = planner_released_rx.recv();
            worker_still.store(worker_wd.join_count() == 1, Ordering::Release);
        });
        *inputs
            .pending
            .lock()
            .unwrap_or_else(PoisonError::into_inner) = Some(PendingPrebuild {
            backing: Arc::downgrade(&owner),
            boost: Arc::new(AtomicBool::new(false)),
            inner: PendingPrebuildInner::Warm {
                ready: Arc::new(Mutex::new(None)),
                worker: Some(worker),
            },
        });
        assert!(inputs.take_pending_warm(&other).is_none());
        let _ = releaser.join();
    });
    assert!(saw_both.load(Ordering::Acquire));
    assert!(still_armed.load(Ordering::Acquire));
    assert_eq!(watchdog.join_count(), 0);
    assert!(!fault.is_faulted());
}
