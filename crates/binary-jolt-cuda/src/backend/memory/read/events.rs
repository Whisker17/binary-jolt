use binary_jolt_arith::straddle::{kind_code, Pair};
use binary_jolt_arith::{Bytecode, Configuration, Layout};
use binary_jolt_isa::PortCall;
use binary_jolt_kernels::memory::ports::{RamPortError, RamPortEvents, RamPortId, RamPortWord};
use binary_jolt_prover::plane::CycleReader;
use binary_jolt_prover::prover::{
    dispose_panic_payload, latch_warm_teardown, latch_warm_teardown_join,
    record_warm_teardown_fault,
};
use binary_jolt_verifier::stages::memory::read::ports::RamPortFamily;
use binary_jolt_verifier::stages::memory::read::RamPortPlan;
use std::ops::Range;
use std::sync::{Arc, PoisonError};
use std::thread::{self, Builder, ScopedJoinHandle};
use tracing::Dispatch;

use super::{
    device_error, BinaryJoltProverError, BinaryWitnessView, BitsCommitmentScheme, CheckedInputs,
    CpuKernels, CudaSession, DigitWord, ProofScope, RamPortCounts,
};
use crate::device::schedule::ram::ports::{CallCounts, PortLease};
use crate::device::{RamDigest, ReadPortScratch, StreamInputs};

#[derive(Debug, Default)]
pub(in crate::backend) struct ReadPorts {
    prepared: Option<Box<PreparedEvents>>,
    pub(super) digest: Option<RamDigest>,
    pub(in crate::backend::memory) lease: Option<PortLease>,
}

#[derive(Debug)]
struct PreparedEvents {
    scope: ProofScope,
    events: RamPortEvents,
    bytecode: Arc<Bytecode>,
    layout: Layout,
    cycles: usize,
    plan: RamPortPlan,
    encoded: Encoded,
}

const READ_PRECOMPUTE_PANIC: &str = "read precompute worker panicked";

struct ReadPrepUnwindGuard;

impl Drop for ReadPrepUnwindGuard {
    fn drop(&mut self) {
        if thread::panicking() {
            latch_warm_teardown(true);
        }
    }
}

fn join_read_precompute<T>(worker: ScopedJoinHandle<'_, T>, strict_teardown: bool) -> Option<T> {
    if !strict_teardown {
        return worker.join().ok();
    }
    let join_latch = latch_warm_teardown_join();
    match worker.join() {
        Ok(value) => {
            if let Some(latch) = join_latch {
                latch.release();
            }
            Some(value)
        }
        Err(payload) => {
            latch_warm_teardown(true);
            record_warm_teardown_fault(|| READ_PRECOMPUTE_PANIC.to_owned());
            dispose_panic_payload(payload);
            None
        }
    }
}

struct ReadPrecomputeGuard<'s, T> {
    worker: Option<ScopedJoinHandle<'s, T>>,
    strict_teardown: bool,
}

impl<'s, T> ReadPrecomputeGuard<'s, T> {
    fn new(worker: Option<ScopedJoinHandle<'s, T>>, strict_teardown: bool) -> Self {
        Self {
            worker,
            strict_teardown,
        }
    }

    fn finish(&mut self) -> Option<T> {
        let worker = self.worker.take()?;
        join_read_precompute(worker, self.strict_teardown)
    }
}

impl<T> Drop for ReadPrecomputeGuard<'_, T> {
    fn drop(&mut self) {
        if !self.strict_teardown {
            return;
        }
        if let Some(worker) = self.worker.take() {
            latch_warm_teardown(true);
            let _ = join_read_precompute(worker, true);
        }
    }
}

type LeftHalfResult = Result<HeadHalf, (BinaryJoltProverError, ReadPortScratch)>;
type RightHalfResult = Result<TailHalf, BinaryJoltProverError>;

enum WarmLeftOutcome {
    Inline(Result<Encoded, ReadPortScratch>),
    Split(LeftHalfResult),
}

fn finish_two_core(
    left: LeftHalfResult,
    right: Option<RightHalfResult>,
) -> Result<Encoded, ReadPortScratch> {
    let head = left.map_err(|(_, scratch)| scratch)?;
    match right {
        Some(Ok(tail)) => merge_encoded_halves(head, tail),
        Some(Err(_)) | None => Err(head.state.into_scratch()),
    }
}

fn collect_two_core_warm(
    left_worker: &mut ReadPrecomputeGuard<'_, WarmLeftOutcome>,
    right_worker: &mut ReadPrecomputeGuard<'_, RightHalfResult>,
) -> Option<Result<Encoded, ReadPortScratch>> {
    let left = left_worker.finish();
    let right = right_worker.finish();
    match left? {
        WarmLeftOutcome::Inline(encoded) => Some(encoded),
        WarmLeftOutcome::Split(left) => Some(finish_two_core(left, right)),
    }
}

impl CudaSession<'_> {
    pub(in crate::backend) fn with_read_preparation<S: BitsCommitmentScheme, D: DigitWord, R>(
        &self,
        checked: &CheckedInputs<'_, S>,
        kernels: &CpuKernels<'_, D>,
        witness: BinaryWitnessView<'_>,
        run: impl FnOnce() -> Result<R, BinaryJoltProverError>,
    ) -> Result<R, BinaryJoltProverError> {
        let layouts = self.shape.memory_layouts_for(checked.families());
        let Some((binding, read)) = self.binding.as_ref().zip(layouts.read.as_ref()) else {
            return run();
        };
        if read.ingress.is_none() || witness.ram_port_events().is_empty() || !read.holds(checked) {
            return run();
        }
        let Ok(reader) = kernels.session().cycle_reader(witness) else {
            return run();
        };
        let plan = checked.port_plan();
        let hash = checked.continuation().is_none()
            && self.stream.is_some()
            && StreamInputs::can_cache_initial(self.context(), read.initial);
        let strict_teardown = self.context.is_strict_teardown();
        let scratch = self.host_scratch.take_read_ports();
        // Keep CUDA and transcript access on the caller, including on a single-worker pool.
        let _overlap = tracing::info_span!("cuda.router_cycles.with_read_preparation").entered();
        let (result, outcome) = if checked.role().has_input() {
            let mut prepared = None;
            let result = rayon::in_place_scope(|scope| {
                scope.spawn(|_| {
                    let _span = tracing::info_span!("cuda.memory.read.precompute").entered();
                    // A miss repeats the checked encoding at memory.read, preserving error order.
                    let Ok(encoded) = encode_reader_reusing(&reader, plan, scratch) else {
                        return;
                    };
                    let digest = if hash {
                        RamDigest::prepare(reader.common().initial_ram())
                    } else {
                        None
                    };
                    prepared = Some((encoded, digest));
                });
                let _unwind = if strict_teardown {
                    Some(ReadPrepUnwindGuard)
                } else {
                    None
                };
                let result = run();
                if strict_teardown && result.is_err() {
                    latch_warm_teardown(true);
                }
                result
            });
            (result, prepared.map(Ok))
        } else if !strict_teardown {
            let dispatch = tracing::dispatcher::get_default(Clone::clone);
            let mut digest = None;
            let (result, encoded) = rayon::in_place_scope(|pool_scope| {
                if hash {
                    let slot = &mut digest;
                    let initial_ram = reader.common().initial_ram();
                    let pool_dispatch = dispatch.clone();
                    pool_scope.spawn(move |_| {
                        tracing::dispatcher::with_default(&pool_dispatch, || {
                            let _span =
                                tracing::info_span!("cuda.memory.read.precompute.digest").entered();
                            *slot = RamDigest::prepare(initial_ram);
                        });
                    });
                }
                // Run first-chunk encoding on two dedicated off-pool threads joined before
                // exiting the pool scope, so a one-worker global pool cannot deadlock.
                thread::scope(|os_scope| {
                    let worker = Builder::new()
                        .name("read-precompute-0".into())
                        .spawn_scoped(os_scope, || {
                            tracing::dispatcher::with_default(&dispatch, || {
                                let _span =
                                    tracing::info_span!("cuda.memory.read.precompute").entered();
                                encode_two_core(&reader, plan, scratch, &dispatch)
                            })
                        });
                    let result = run();
                    let encoded = worker.ok().and_then(|handle| handle.join().ok());
                    (result, encoded)
                })
            });
            let outcome = encoded.map(|res| res.map(|enc| (enc, digest)));
            (result, outcome)
        } else {
            let dispatch = tracing::dispatcher::get_default(Clone::clone);
            let mut digest = None;
            let (result, encoded) = rayon::in_place_scope(|pool_scope| {
                if hash {
                    let slot = &mut digest;
                    let initial_ram = reader.common().initial_ram();
                    let pool_dispatch = dispatch.clone();
                    pool_scope.spawn(move |_| {
                        tracing::dispatcher::with_default(&pool_dispatch, || {
                            let _span =
                                tracing::info_span!("cuda.memory.read.precompute.digest").entered();
                            *slot = RamDigest::prepare(initial_ram);
                        });
                    });
                }
                let _pool_unwind = ReadPrepUnwindGuard;
                let reader = &reader;
                let dispatch = &dispatch;
                let total = reader.common().ram_port_events().record_count();
                // Keep both dedicated workers in the caller's scope so every join happens
                // after `run()` finishes or its unwind guard latches teardown.
                thread::scope(|os_scope| {
                    let (mut left_worker, mut right_worker) = if total < 2 {
                        let left_handle = Builder::new()
                            .name("read-precompute-0".into())
                            .spawn_scoped(os_scope, move || {
                                tracing::dispatcher::with_default(dispatch, || {
                                    let _span = tracing::info_span!("cuda.memory.read.precompute")
                                        .entered();
                                    let encoded =
                                        encode_range_head(reader, plan, 0..total, total, scratch)
                                            .map_err(|(_, scratch)| scratch)
                                            .and_then(|head| {
                                                finish_head(head).map_err(|(_, scratch)| scratch)
                                            });
                                    WarmLeftOutcome::Inline(encoded)
                                })
                            })
                            .ok();
                        (
                            ReadPrecomputeGuard::new(left_handle, true),
                            ReadPrecomputeGuard::new(None, true),
                        )
                    } else {
                        let mid = total / 2;
                        let right_handle = Builder::new()
                            .name("read-precompute-1".into())
                            .spawn_scoped(os_scope, move || {
                                tracing::dispatcher::with_default(dispatch, || {
                                    encode_right_half(reader, plan, mid..total)
                                })
                            })
                            .ok();
                        let right_spawned = right_handle.is_some();
                        let left_handle = Builder::new()
                            .name("read-precompute-0".into())
                            .spawn_scoped(os_scope, move || {
                                tracing::dispatcher::with_default(dispatch, || {
                                    let _span = tracing::info_span!("cuda.memory.read.precompute")
                                        .entered();
                                    let left = {
                                        let _half = tracing::info_span!(
                                            "cuda.memory.read.precompute.half0"
                                        )
                                        .entered();
                                        encode_range_head(reader, plan, 0..mid, total, scratch)
                                    };
                                    if right_spawned {
                                        WarmLeftOutcome::Split(left)
                                    } else {
                                        let right = left
                                            .is_ok()
                                            .then(|| encode_right_half(reader, plan, mid..total));
                                        WarmLeftOutcome::Inline(finish_two_core(left, right))
                                    }
                                })
                            })
                            .ok();
                        (
                            ReadPrecomputeGuard::new(left_handle, true),
                            ReadPrecomputeGuard::new(right_handle, true),
                        )
                    };
                    let result = run();
                    if result.is_err() {
                        latch_warm_teardown(true);
                    }
                    let encoded = collect_two_core_warm(&mut left_worker, &mut right_worker);
                    (result, encoded)
                })
            });
            let outcome = encoded.map(|res| res.map(|enc| (enc, digest)));
            (result, outcome)
        };
        let value = match result {
            Ok(value) => value,
            Err(error) => {
                if let Some(outcome) = outcome {
                    let recycled = match outcome {
                        Ok((encoded, _)) => ReadPortScratch {
                            records: encoded.records,
                            deltas: encoded.deltas,
                        },
                        Err(scratch) => scratch,
                    };
                    self.host_scratch.return_read_ports(recycled);
                }
                return Err(error);
            }
        };
        if let Some(outcome) = outcome {
            match outcome {
                Ok((encoded, digest)) => {
                    let mut ports = binding
                        .ram_ports
                        .lock()
                        .unwrap_or_else(PoisonError::into_inner);
                    ports.prepared = Some(Box::new(PreparedEvents {
                        scope: kernels.session().proof_scope(),
                        events: witness.ram_port_events().clone(),
                        bytecode: Arc::clone(witness.bytecode()),
                        layout: witness.layout().clone(),
                        cycles: witness.cycle_count(),
                        plan: plan.clone(),
                        encoded,
                    }));
                    ports.digest = digest;
                }
                Err(scratch) => self.host_scratch.return_read_ports(scratch),
            }
        }
        Ok(value)
    }

    pub(super) fn take_read_events(
        &self,
        scope: ProofScope,
        witness: BinaryWitnessView<'_>,
        plan: &RamPortPlan,
    ) -> Option<Encoded> {
        let prepared = self
            .binding
            .as_ref()?
            .ram_ports
            .lock()
            .ok()?
            .prepared
            .take()?;
        if prepared.scope == scope
            && &prepared.plan == plan
            && prepared.events.shares_source(witness.ram_port_events())
            && Arc::ptr_eq(&prepared.bytecode, witness.bytecode())
            && prepared.layout == *witness.layout()
            && prepared.cycles == witness.cycle_count()
        {
            Some(prepared.encoded)
        } else {
            self.return_read_port_buffers(prepared.encoded.records, prepared.encoded.deltas);
            None
        }
    }

    pub(super) fn take_read_port_scratch(&self) -> ReadPortScratch {
        self.host_scratch.take_read_ports()
    }

    pub(super) fn return_read_port_buffers(&self, records: Vec<[u64; 6]>, deltas: Vec<u64>) {
        self.host_scratch
            .return_read_ports(ReadPortScratch { records, deltas });
    }
}

#[derive(Debug)]
pub(super) struct Encoded {
    pub(super) records: Vec<[u64; 6]>,
    pub(super) deltas: Vec<u64>,
    pub(super) calls: CallCounts,
    pub(super) counts: RamPortCounts,
}

struct EncodeState {
    configuration: Configuration,
    records: Vec<[u64; 6]>,
    deltas: Vec<u64>,
    calls: Vec<(PortCall, u32)>,
    counts: RamPortCounts,
}

impl EncodeState {
    fn new(
        configuration: Configuration,
        plan: &RamPortPlan,
        records: Vec<[u64; 6]>,
        deltas: Vec<u64>,
    ) -> Self {
        let calls = plan
            .families()
            .iter()
            .flat_map(|family| family.lowering.flavours())
            .filter(|flavour| flavour.active)
            .map(|flavour| (flavour.call, 0_u32))
            .collect();
        let writer_families = plan.writers().count();
        let counts = RamPortCounts {
            families: plan.families().len(),
            writer_families,
            protected: writer_families != 0,
            ..RamPortCounts::default()
        };
        Self {
            configuration,
            records,
            deltas,
            calls,
            counts,
        }
    }

    fn into_scratch(self) -> ReadPortScratch {
        ReadPortScratch {
            records: self.records,
            deltas: self.deltas,
        }
    }

    fn encode_record<D: DigitWord>(
        &mut self,
        reader: &CycleReader<'_, D>,
        family: &RamPortFamily,
        cycle: usize,
        words: &[RamPortWord],
        id: RamPortId,
    ) -> Result<(), BinaryJoltProverError> {
        let fetch = reader.port_fetch(cycle)?;
        let tag = u64::from(u32::try_from(cycle).map_err(|_| RamPortError::Capacity)?);
        let record = if let Some(crossing) = family.lowering.straddle_family() {
            let invalid = || RamPortError::Straddle { cycle };
            let [low, high] = words else {
                return Err(invalid().into());
            };
            let kind = fetch
                .variant
                .line_for(self.configuration)
                .access
                .and_then(|access| access.kind)
                .ok_or_else(invalid)?;
            let offset = fetch.pos & 7;
            if !crossing.pairs().contains(&Pair { kind, offset })
                || fetch.ram_index != low.address as u64
                || high.id != (RamPortId { lane: 1, ..id })
                || high.address != low.address + 1
                || words
                    .iter()
                    .any(|word| word.access.delta().is_some() != family.writes)
            {
                return Err(invalid().into());
            }
            self.counts.writers += usize::from(family.writes) * words.len();
            let code = kind_code(kind).ok_or_else(invalid)?;
            [
                tag | (u64::from(code) << 32) | (u64::from(offset) << 40),
                low.address as u64,
                low.access.old().ok_or_else(invalid)?,
                high.access.old().ok_or_else(invalid)?,
                low.access.delta().unwrap_or(0),
                high.access.delta().unwrap_or(0),
            ]
        } else {
            let (call, live) = self
                .calls
                .iter_mut()
                .find(|(call, _)| u64::from(call.advice_code()) == fetch.fetched.imm)
                .ok_or(RamPortError::Shape)?;
            if RamPortPlan::family(*call) != id.family {
                return Err(RamPortError::Shape.into());
            }
            *live += 1;
            let start = self.deltas.len();
            let [a, b, c] = call_bases(*call, id, words, &mut self.deltas)?;
            self.counts.writers += self.deltas.len() - start;
            [
                tag | (fetch.fetched.imm << 32) | (1 << 63),
                a,
                b,
                c,
                start as u64,
                id.record as u64,
            ]
        };
        self.counts.occurrences += words.len();
        self.counts.writer_groups += usize::from(family.writes);
        self.records.push(record);
        Ok(())
    }
}

struct HeadHalf {
    state: EncodeState,
    ranks: Vec<usize>,
}

struct TailHalf {
    state: EncodeState,
    first_ranks: Vec<Option<usize>>,
}

// Crossing deltas are inline. Calls index a separate stream in writing-port order,
// including zero deltas, as consumed by port_emit in ram/ports.cuh.
#[cfg(all(test, feature = "test-utils"))]
pub(super) fn encode<D: DigitWord>(
    kernels: &CpuKernels<'_, D>,
    witness: BinaryWitnessView<'_>,
    plan: &RamPortPlan,
) -> Result<Encoded, BinaryJoltProverError> {
    encode_reusing(kernels, witness, plan, ReadPortScratch::default())
}

pub(super) fn encode_reusing<D: DigitWord>(
    kernels: &CpuKernels<'_, D>,
    witness: BinaryWitnessView<'_>,
    plan: &RamPortPlan,
    scratch: ReadPortScratch,
) -> Result<Encoded, BinaryJoltProverError> {
    let reader = kernels
        .session()
        .cycle_reader(witness)
        .map_err(device_error)?;
    encode_reader_reusing(&reader, plan, scratch)
}

fn encode_reader_reusing<D: DigitWord>(
    reader: &CycleReader<'_, D>,
    plan: &RamPortPlan,
    scratch: ReadPortScratch,
) -> Result<Encoded, BinaryJoltProverError> {
    let witness = reader.common();
    let expected_records = witness.ram_port_events().record_count();
    let expected_deltas = witness.ram_port_events().word_count();
    let ReadPortScratch {
        mut records,
        mut deltas,
    } = scratch;
    records.clear();
    if records.capacity() < expected_records {
        records.reserve_exact(expected_records);
    }
    deltas.clear();
    if deltas.capacity() < expected_deltas {
        deltas.reserve(expected_deltas);
    }
    let mut state = EncodeState::new(witness.layout().configuration(), plan, records, deltas);
    let mut ranks = vec![0; plan.families().len()];
    for (cycle, words) in witness.ram_port_events().records() {
        let id = words.first().ok_or(RamPortError::Shape)?.id;
        let (family, rank) = plan
            .families()
            .iter()
            .zip(&mut ranks)
            .find(|(family, _)| family.id == id.family)
            .ok_or(RamPortError::Shape)?;
        if id.record != *rank || id.port != 0 || id.lane != 0 {
            return Err(RamPortError::Shape.into());
        }
        *rank += 1;
        state.encode_record(reader, family, cycle, words, id)?;
    }
    finish_head(HeadHalf { state, ranks }).map_err(|(err, _)| err)
}

fn finish_head(mut head: HeadHalf) -> Result<Encoded, (BinaryJoltProverError, ReadPortScratch)> {
    head.state.counts.groups = head.state.records.len();
    head.state.counts.cycles = head.state.records.len();
    let calls = match CallCounts::new(&head.state.calls) {
        Ok(calls) => calls,
        Err(err) => return Err((device_error(err), head.state.into_scratch())),
    };
    Ok(Encoded {
        records: head.state.records,
        deltas: head.state.deltas,
        calls,
        counts: head.state.counts,
    })
}

fn encode_range_head<D: DigitWord>(
    reader: &CycleReader<'_, D>,
    plan: &RamPortPlan,
    range: Range<usize>,
    reserve_records: usize,
    scratch: ReadPortScratch,
) -> Result<HeadHalf, (BinaryJoltProverError, ReadPortScratch)> {
    let witness = reader.common();
    let events = witness.ram_port_events();
    let ReadPortScratch {
        mut records,
        mut deltas,
    } = scratch;
    records.clear();
    if records.capacity() < reserve_records {
        records.reserve_exact(reserve_records);
    }
    let expected_deltas = events.word_count();
    deltas.clear();
    if deltas.capacity() < expected_deltas {
        deltas.reserve(expected_deltas);
    }
    let mut state = EncodeState::new(witness.layout().configuration(), plan, records, deltas);
    let mut ranks = vec![0; plan.families().len()];
    for index in range {
        let Some((cycle, words)) = events.record_at(index) else {
            return Err((RamPortError::Shape.into(), state.into_scratch()));
        };
        let Some(first) = words.first() else {
            return Err((RamPortError::Shape.into(), state.into_scratch()));
        };
        let id = first.id;
        let Some((family, rank)) = plan
            .families()
            .iter()
            .zip(&mut ranks)
            .find(|(family, _)| family.id == id.family)
        else {
            return Err((RamPortError::Shape.into(), state.into_scratch()));
        };
        if id.record != *rank || id.port != 0 || id.lane != 0 {
            return Err((RamPortError::Shape.into(), state.into_scratch()));
        }
        *rank += 1;
        if let Err(err) = state.encode_record(reader, family, cycle, words, id) {
            return Err((err, state.into_scratch()));
        }
    }
    Ok(HeadHalf { state, ranks })
}

fn encode_range_tail<D: DigitWord>(
    reader: &CycleReader<'_, D>,
    plan: &RamPortPlan,
    range: Range<usize>,
) -> Result<TailHalf, BinaryJoltProverError> {
    let witness = reader.common();
    let events = witness.ram_port_events();
    let records = Vec::with_capacity(range.len());
    let mut state = EncodeState::new(witness.layout().configuration(), plan, records, Vec::new());
    let mut first_ranks = vec![None; plan.families().len()];
    let mut next_ranks = vec![0_usize; plan.families().len()];
    for index in range {
        let (cycle, words) = events.record_at(index).ok_or(RamPortError::Shape)?;
        let id = words.first().ok_or(RamPortError::Shape)?.id;
        let (family, (first_rank, next_rank)) = plan
            .families()
            .iter()
            .zip(first_ranks.iter_mut().zip(&mut next_ranks))
            .find(|(family, _)| family.id == id.family)
            .ok_or(RamPortError::Shape)?;
        if id.port != 0 || id.lane != 0 {
            return Err(RamPortError::Shape.into());
        }
        if first_rank.is_none() {
            *first_rank = Some(id.record);
            *next_rank = id.record.checked_add(1).ok_or(RamPortError::Shape)?;
        } else {
            if id.record != *next_rank {
                return Err(RamPortError::Shape.into());
            }
            *next_rank = next_rank.checked_add(1).ok_or(RamPortError::Shape)?;
        }
        state.encode_record(reader, family, cycle, words, id)?;
    }
    Ok(TailHalf { state, first_ranks })
}

fn merge_encoded_halves(
    mut head: HeadHalf,
    mut tail: TailHalf,
) -> Result<Encoded, ReadPortScratch> {
    for (&head_count, &tail_first) in head.ranks.iter().zip(&tail.first_ranks) {
        if tail_first.is_some_and(|first| first != head_count) {
            return Err(head.state.into_scratch());
        }
    }
    let delta_offset = head.state.deltas.len() as u64;
    if delta_offset != 0 {
        for [tag, _, _, _, start, _] in &mut tail.state.records {
            if *tag & (1 << 63) != 0 {
                let Some(shifted) = start.checked_add(delta_offset) else {
                    return Err(head.state.into_scratch());
                };
                *start = shifted;
            }
        }
    }
    for ((_, left), (_, right)) in head.state.calls.iter_mut().zip(&tail.state.calls) {
        let Some(sum) = left.checked_add(*right) else {
            return Err(head.state.into_scratch());
        };
        *left = sum;
    }
    head.state.records.extend_from_slice(&tail.state.records);
    head.state.deltas.extend_from_slice(&tail.state.deltas);
    head.state.counts.occurrences += tail.state.counts.occurrences;
    head.state.counts.writers += tail.state.counts.writers;
    head.state.counts.writer_groups += tail.state.counts.writer_groups;
    finish_head(head).map_err(|(_, scratch)| scratch)
}

fn encode_two_core<D: DigitWord>(
    reader: &CycleReader<'_, D>,
    plan: &RamPortPlan,
    scratch: ReadPortScratch,
    dispatch: &Dispatch,
) -> Result<Encoded, ReadPortScratch> {
    let total = reader.common().ram_port_events().record_count();
    if total < 2 {
        // A miss repeats the checked encoding at memory.read, preserving error order.
        let head = encode_range_head(reader, plan, 0..total, total, scratch)
            .map_err(|(_, scratch)| scratch)?;
        return finish_head(head).map_err(|(_, scratch)| scratch);
    }
    let mid = total / 2;
    let (left, right) = thread::scope(|scope| {
        let right_worker = Builder::new()
            .name("read-precompute-1".into())
            .spawn_scoped(scope, || {
                tracing::dispatcher::with_default(dispatch, || {
                    encode_right_half(reader, plan, mid..total)
                })
            });
        let left = {
            let _span = tracing::info_span!("cuda.memory.read.precompute.half0").entered();
            encode_range_head(reader, plan, 0..mid, total, scratch)
        };
        let right = match right_worker {
            Ok(handle) => handle.join().ok(),
            Err(_) => Some(encode_right_half(reader, plan, mid..total)),
        };
        (left, right)
    });
    let head = left.map_err(|(_, scratch)| scratch)?;
    match right {
        Some(Ok(tail)) => merge_encoded_halves(head, tail),
        Some(Err(_)) | None => Err(head.state.into_scratch()),
    }
}

fn encode_right_half<D: DigitWord>(
    reader: &CycleReader<'_, D>,
    plan: &RamPortPlan,
    range: Range<usize>,
) -> Result<TailHalf, BinaryJoltProverError> {
    let _span = tracing::info_span!("cuda.memory.read.precompute.half1").entered();
    encode_range_tail(reader, plan, range)
}

fn call_bases(
    call: PortCall,
    id: RamPortId,
    mut words: &[RamPortWord],
    deltas: &mut Vec<u64>,
) -> Result<[u64; 3], RamPortError> {
    let mut bases = [0; 3];
    for (port, abi) in call.ports().enumerate() {
        let (lanes, rest) = words
            .split_at_checked(abi.words)
            .ok_or(RamPortError::Shape)?;
        words = rest;
        bases[port] = lanes.first().ok_or(RamPortError::Shape)?.address as u64;
        for (lane, word) in lanes.iter().enumerate() {
            if word.id != (RamPortId { port, lane, ..id })
                || word.access.delta().is_some() != abi.access.writes()
            {
                return Err(RamPortError::Shape);
            }
            if let Some(delta) = word.access.delta() {
                deltas.push(delta);
            }
        }
    }
    if !words.is_empty() {
        return Err(RamPortError::Shape);
    }
    Ok(bases)
}

#[cfg(test)]
mod tests {
    use std::any::Any;
    use std::panic::{catch_unwind, panic_any, AssertUnwindSafe};
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::sync::mpsc::channel;
    use std::sync::{Arc, Condvar, Mutex, PoisonError};
    use std::thread;
    use std::time::Duration;

    use binary_jolt_prover::prover::{
        latch_warm_teardown, latch_warm_teardown_join, WarmFaultScope, WarmRequestFault,
        WarmTeardownWatchdog,
    };

    use super::{collect_two_core_warm, ReadPortScratch, ReadPrecomputeGuard, WarmLeftOutcome};
    use binary_jolt_kernels::memory::ports::RamPortError;

    #[derive(Default)]
    struct LatchState {
        next_token: u64,
        request: Option<bool>,
        joins: Vec<u64>,
    }

    #[derive(Default)]
    struct LatchWatchdog {
        state: Mutex<LatchState>,
        notify: Condvar,
    }

    impl LatchWatchdog {
        fn is_latched(&self) -> bool {
            let state = self.state.lock().unwrap_or_else(PoisonError::into_inner);
            state.request.is_some() || !state.joins.is_empty()
        }

        fn is_fault_latched(&self) -> bool {
            self.state
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .request
                == Some(true)
        }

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

        fn wait_latched(&self) -> bool {
            let guard = self.state.lock().unwrap_or_else(PoisonError::into_inner);
            let (guard, _) = self
                .notify
                .wait_timeout_while(guard, Duration::from_secs(2), |state| {
                    state.request.is_none() && state.joins.is_empty()
                })
                .unwrap_or_else(PoisonError::into_inner);
            guard.request.is_some() || !guard.joins.is_empty()
        }

        fn wait_fault_latched(&self) -> bool {
            let guard = self.state.lock().unwrap_or_else(PoisonError::into_inner);
            let (guard, _) = self
                .notify
                .wait_timeout_while(guard, Duration::from_secs(2), |state| {
                    state.request != Some(true)
                })
                .unwrap_or_else(PoisonError::into_inner);
            guard.request == Some(true)
        }
    }

    impl WarmTeardownWatchdog for LatchWatchdog {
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

    // keep: (b) warm read precompute guard latches before join on unwind and records panics;
    // cold preserves head panic disposal without faulting.
    #[test]
    #[expect(
        clippy::panic,
        reason = "simulates unwind with panicked read precompute worker"
    )]
    fn read_precompute_guard_latches_and_reports_warm_panics_only() {
        struct DropFlag(Arc<AtomicBool>);
        impl Drop for DropFlag {
            fn drop(&mut self) {
                self.0.store(true, Ordering::Release);
            }
        }

        let cold_dropped = Arc::new(AtomicBool::new(false));
        let flag = Arc::clone(&cold_dropped);
        let cold_result: Option<u8> = thread::scope(|scope| {
            let handle = scope.spawn(move || -> u8 {
                panic_any(DropFlag(flag));
            });
            let mut guard = ReadPrecomputeGuard::new(Some(handle), false);
            guard.finish()
        });
        assert!(cold_result.is_none());
        assert!(cold_dropped.load(Ordering::Acquire));

        let watchdog = Arc::new(LatchWatchdog::default());
        let hook = Arc::clone(&watchdog);
        let fault = Arc::new(WarmRequestFault::default());
        let _scope = WarmFaultScope::enter_with_watchdog(Arc::clone(&fault), hook);
        let observed_latch = Arc::new(AtomicBool::new(false));
        let warm_dropped = Arc::new(AtomicBool::new(false));
        let worker_watchdog = Arc::clone(&watchdog);
        let worker_observed = Arc::clone(&observed_latch);
        let worker_flag = Arc::clone(&warm_dropped);
        let unwind = catch_unwind(AssertUnwindSafe(|| {
            thread::scope(|scope| {
                let handle = scope.spawn(move || -> u8 {
                    worker_observed.store(worker_watchdog.wait_fault_latched(), Ordering::Release);
                    panic_any(DropFlag(worker_flag));
                });
                let _guard = ReadPrecomputeGuard::new(Some(handle), true);
                panic!("simulated warm run unwind");
            });
        }));
        assert!(unwind.is_err());
        assert!(observed_latch.load(Ordering::Acquire));
        assert!(!warm_dropped.load(Ordering::Acquire));
        assert!(fault.is_faulted());
    }

    // keep: (b) warm two-core collection latches right join on left error, releases on clean
    // fallback, and preserves a fault latch across both worker joins.
    #[test]
    fn warm_two_core_collect_latches_right_join_on_left_error() {
        let watchdog = Arc::new(LatchWatchdog::default());
        let fault = Arc::new(WarmRequestFault::default());
        let _scope = WarmFaultScope::enter_with_watchdog(
            Arc::clone(&fault),
            Arc::clone(&watchdog) as Arc<dyn WarmTeardownWatchdog>,
        );
        let right_saw_latch = Arc::new(AtomicBool::new(false));
        let right_wd = Arc::clone(&watchdog);
        let right_flag = Arc::clone(&right_saw_latch);
        let outcome = thread::scope(|scope| {
            let left = scope.spawn(|| {
                WarmLeftOutcome::Split(Err((
                    RamPortError::Shape.into(),
                    ReadPortScratch::default(),
                )))
            });
            let right = scope.spawn(move || {
                right_flag.store(right_wd.wait_latched(), Ordering::Release);
                Err(RamPortError::Shape.into())
            });
            let mut left_guard = ReadPrecomputeGuard::new(Some(left), true);
            let mut right_guard = ReadPrecomputeGuard::new(Some(right), true);
            collect_two_core_warm(&mut left_guard, &mut right_guard)
        });
        assert!(matches!(outcome, Some(Err(_))));
        assert!(right_saw_latch.load(Ordering::Acquire));
        assert!(!watchdog.is_latched());
        assert!(!fault.is_faulted());

        latch_warm_teardown(true);
        let fault_saw = Arc::new(AtomicBool::new(false));
        let fault_wd = Arc::clone(&watchdog);
        let fault_flag = Arc::clone(&fault_saw);
        let _ = thread::scope(|scope| {
            let left = scope.spawn(|| {
                WarmLeftOutcome::Split(Err((
                    RamPortError::Shape.into(),
                    ReadPortScratch::default(),
                )))
            });
            let right = scope.spawn(move || {
                fault_flag.store(fault_wd.wait_fault_latched(), Ordering::Release);
                Err(RamPortError::Shape.into())
            });
            let mut left_guard = ReadPrecomputeGuard::new(Some(left), true);
            let mut right_guard = ReadPrecomputeGuard::new(Some(right), true);
            collect_two_core_warm(&mut left_guard, &mut right_guard)
        });
        assert!(fault_saw.load(Ordering::Acquire));
        assert!(watchdog.is_fault_latched());
    }

    // keep: (b) concurrent planner release must not disarm the right join after a left miss.
    #[test]
    fn warm_two_core_right_join_survives_concurrent_planner_release() {
        let watchdog = Arc::new(LatchWatchdog::default());
        let fault = Arc::new(WarmRequestFault::default());
        let _scope = WarmFaultScope::enter_with_watchdog(
            Arc::clone(&fault),
            Arc::clone(&watchdog) as Arc<dyn WarmTeardownWatchdog>,
        );
        let planner_latch = latch_warm_teardown_join();
        assert_eq!(watchdog.join_count(), 1);
        let (consumer_armed_tx, consumer_armed_rx) = channel();
        let (planner_released_tx, planner_released_rx) = channel();
        let saw_both = Arc::new(AtomicBool::new(false));
        let still_armed = Arc::new(AtomicBool::new(false));
        let right_wd = Arc::clone(&watchdog);
        let right_both = Arc::clone(&saw_both);
        let right_still = Arc::clone(&still_armed);
        let outcome = thread::scope(|scope| {
            let releaser = scope.spawn(move || {
                let _ = consumer_armed_rx.recv();
                if let Some(latch) = planner_latch {
                    latch.release();
                }
                let _ = planner_released_tx.send(());
            });
            let left = scope.spawn(|| {
                WarmLeftOutcome::Split(Err((
                    RamPortError::Shape.into(),
                    ReadPortScratch::default(),
                )))
            });
            let right = scope.spawn(move || {
                right_both.store(right_wd.wait_joins(2), Ordering::Release);
                let _ = consumer_armed_tx.send(());
                let _ = planner_released_rx.recv();
                right_still.store(
                    right_wd.join_count() == 1 && right_wd.is_latched(),
                    Ordering::Release,
                );
                Err(RamPortError::Shape.into())
            });
            let mut left_guard = ReadPrecomputeGuard::new(Some(left), true);
            let mut right_guard = ReadPrecomputeGuard::new(Some(right), true);
            let collected = collect_two_core_warm(&mut left_guard, &mut right_guard);
            let _ = releaser.join();
            collected
        });
        assert!(matches!(outcome, Some(Err(_))));
        assert!(saw_both.load(Ordering::Acquire));
        assert!(still_armed.load(Ordering::Acquire));
        assert_eq!(watchdog.join_count(), 0);
        assert!(!watchdog.is_latched());
        assert!(!fault.is_faulted());
    }
}
