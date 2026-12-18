use std::ffi::c_void;
use std::mem::size_of;
use std::ops::Range;
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::ptr;

use binary_jolt_integer::Modulus;
use binary_jolt_transcript::schedule::{EndState, Failure, Op, Run, Schedule, ValueRange, Values};
#[cfg(test)]
use binary_jolt_verifier::whir::error::WhirError;
use jolt_field::F128;
use tracing::Level;

use super::compile::{Span, Step, FIELDS};
use super::{Dense, PreparedSchedule, ScheduleError, SchedulePlan, TailMode};
use crate::device::budget::Manifest;
use crate::device::context::lock;
#[cfg(all(feature = "test-utils", feature = "cuda"))]
use crate::device::ffi::vram;
use crate::device::ffi::{
    bjg_schedule, bjg_schedule_grind, bjg_schedule_grind_bounded, bjg_schedule_round,
    cuda_graph_destroy, cuda_graph_exec_destroy, cuda_graph_instantiate, cuda_graph_launch,
    cuda_graph_launch_timed, cuda_stream_begin_capture, cuda_stream_end_capture, Handle, Status,
    SUCCESS,
};
use crate::device::plan::{SCRATCH_PARTIALS, SPONGE_OFFSET};
use crate::device::{telemetry, DeviceTable, GpuError, ProofContext, Scalar};

mod timing;
#[cfg(any(test, feature = "test-utils"))]
pub use self::timing::receipts;
use self::timing::{EventPair, RouterTimings};

const TAIL_MAX_PAIRS: usize = 1 << 16;
const TAIL_PERSISTENT_MAX_PAIRS: usize = 4_096;

// A certificate worker may grind between the next trace's NTT basis upload
// and its transform. Keep both 16-byte GrindMinimum slots (schedule.cuh) in
// the padding after the reduction counter, outside the entire partials bank.
const MINIMA_BYTES: usize = 2 * size_of::<[u64; 2]>();
const MINIMA_OFFSET: usize = SPONGE_OFFSET as usize - MINIMA_BYTES;
const _: () = assert!(
    MINIMA_OFFSET >= SCRATCH_PARTIALS as usize * size_of::<F128>() + size_of::<u32>()
        && MINIMA_OFFSET.is_multiple_of(16)
);

struct ScheduleScratch {
    sponge: Handle,
    minima: Handle,
}

impl ScheduleScratch {
    fn new(base: Handle) -> Self {
        Self {
            sponge: base.wrapping_byte_add(SPONGE_OFFSET as usize),
            minima: base.wrapping_byte_add(MINIMA_OFFSET),
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct DenseTail {
    left: *const c_void,
    right: *const c_void,
    halves: [Handle; 4],
    n: u64,
    challenge: *const c_void,
}

impl DenseTail {
    fn key(&self) -> (u64, [usize; 7]) {
        let [a, b, c, d] = self.halves;
        (
            self.n,
            [self.left, self.right, a, b, c, d, self.challenge].map(|p| p.addr()),
        )
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
enum GraphKey {
    Tail(usize, Option<(u64, [usize; 7])>),
    #[cfg_attr(
        any(not(test), feature = "cuda", not(feature = "test-utils")),
        expect(dead_code, reason = "consumed by T2 keyed graph capture")
    )]
    Manifest {
        manifest: Box<Manifest>,
        grind_bits: Vec<u32>,
        commands_addr: usize,
    },
}

pub(super) struct Captured {
    key: GraphKey,
    exec: usize,
}

impl Drop for PreparedSchedule<'_> {
    fn drop(&mut self) {
        if let Some(graph) = lock(&self.graph).take() {
            self.commands
                .ctx
                .destroy_graph(ptr::with_exposed_provenance_mut(graph.exec));
        }
    }
}

/// Enqueues work for the scheduled round and computed field producers.
pub trait Producer {
    /// All extra tables used by the enqueued work, including its scratch outputs.
    fn inputs(&self) -> &[&DeviceTable<F128>] {
        &[]
    }

    /// Use the built-in dense producer for all rounds, including a fused tail.
    fn fused_dense(&self) -> Option<Dense<'_>> {
        None
    }

    /// Refuses a schedule this producer cannot run. [`PreparedSchedule::run`]
    /// calls it before it enqueues anything.
    fn check_schedule(&self, _: &Schedule) -> Result<(), ScheduleError> {
        Ok(())
    }

    /// Enqueue this step's kernels, in order, on the supplied stream; stream
    /// order makes each launch see its predecessors' writes. Return the first
    /// failing CUDA status, or success, and the unpadded compressed width for a
    /// round (zero for computed fields). A round writes its omitted coefficient
    /// after its compressed coefficients. Use the supplied leases and stream.
    /// Do not submit through the context or synchronize.
    fn enqueue(&self, _: ProducerStep<'_>) -> Result<(i32, u8), Failure> {
        Err(Failure::UnsetValue)
    }
}

impl Producer for () {}

/// Leased device arguments for a single producer op. Pointers are valid only
/// for kernels enqueued on this step's stream during the callback.
pub struct ProducerStep<'a> {
    index: usize,
    op: Op,
    stream: Handle,
    out: Handle,
    data: &'a DeviceTable<F128>,
    value_slots: u32,
    challenges: &'a [u32],
    modulus: Option<&'a Modulus>,
    inputs: &'a [&'a DeviceTable<F128>],
    dense: &'a mut Option<DenseTail>,
}

impl<'a> ProducerStep<'a> {
    pub fn index(&self) -> usize {
        self.index
    }

    pub fn op(&self) -> Op {
        self.op
    }

    /// Returns a prior draw in schedule order. Fq plans expose Montgomery
    /// residues on device and canonical residues in the host receipt.
    pub fn challenge(&self, draw: usize) -> Option<Scalar<'a>> {
        self.challenges
            .get(draw)
            .map(|&slot| Scalar::Device(self.data, slot as usize))
    }

    /// Addresses the live field slots, in schedule order. The producer's
    /// plan must establish that the earlier operations initialized them.
    pub(super) fn value_slots(&self, range: ValueRange) -> Result<*const c_void, Failure> {
        if range.len == 0
            || range
                .start
                .checked_add(range.len)
                .is_none_or(|end| end > self.value_slots)
        {
            return Err(Failure::ValueRange(range));
        }
        let offset = (FIELDS + range.start) as usize * size_of::<F128>();
        Ok(self.data.device().wrapping_byte_add(offset))
    }

    /// Runtime modulus for the round producer and its device challenges.
    pub fn modulus(&self) -> Option<&'a Modulus> {
        self.modulus
    }

    /// The schedule's status field, field 0 of its data table. A kernel that
    /// finds this op's inputs inconsistent writes `(index + 1, kind)` there
    /// while it is still zero. The interpreter then stops before the next op,
    /// and the receipt at the batch boundary reports the failure at this op.
    pub(crate) fn status(&self) -> *mut c_void {
        self.data.device().cast_mut()
    }

    /// Output address and compute stream. A round may write 256 fields including its linear term.
    pub fn destination(&self) -> (*mut c_void, *mut c_void) {
        (self.out, self.stream)
    }

    pub fn input(&self, table: &DeviceTable<F128>) -> Result<*const c_void, Failure> {
        self.inputs
            .iter()
            .any(|input| ptr::eq(*input, table))
            .then(|| table.device())
            .ok_or(Failure::Sink)
    }

    pub fn scalar(&self, scalar: Scalar<'_>) -> Result<(*const c_void, u64, u64), Failure> {
        if let Scalar::Device(table, index) = scalar {
            if ptr::eq(table, self.data) {
                if !u32::try_from(index)
                    .is_ok_and(|slot| self.challenges.binary_search(&slot).is_ok())
                {
                    return Err(Failure::UnsetValue);
                }
            } else {
                let _ = self.input(table)?;
            }
        }
        scalar.prepare().map_err(|_| Failure::Sink)
    }
}

impl Producer for Dense<'_> {
    fn fused_dense(&self) -> Option<Dense<'_>> {
        Some(*self)
    }

    fn enqueue(&self, step: ProducerStep<'_>) -> Result<(i32, u8), Failure> {
        if !matches!(step.op, Op::AbsorbRound { .. }) {
            return Err(Failure::UnsetValue);
        }
        let dense = step.dense.as_mut().ok_or(Failure::Sink)?;
        // SAFETY: the dense leases hold each successively smaller pair, and
        // staging holds the two compressed terms and linear coefficient.
        let status = unsafe {
            bjg_schedule_round(
                dense,
                step.data.ctx.scratch(),
                SCRATCH_PARTIALS,
                step.out,
                step.stream,
            )
        };
        Ok((status, 2))
    }
}

#[derive(Clone, Copy)]
struct Dispatch {
    cut: usize,
    tail: TailMode,
}

impl SchedulePlan {
    /// Accounts for one BitZ launcher in the active stream capture or submission.
    pub(crate) fn bitz_launch(symbol: &'static str, submit: impl FnOnce() -> i32) -> i32 {
        telemetry::called(symbol);
        submit()
    }

    fn external(&self, cut: usize, dense: bool) -> bool {
        self.last_computed.is_some_and(|span| span >= cut)
            || (!dense && self.rounds.last().is_some_and(|&span| span >= cut))
    }

    fn tail_mode(&self, mode: TailMode, cut: usize, pairs: Option<usize>) -> TailMode {
        if matches!(mode, TailMode::Graph)
            || (matches!(mode, TailMode::Auto)
                && pairs.is_some_and(|n| n >= TAIL_PERSISTENT_MAX_PAIRS))
            || self.external(cut, pairs.is_some())
            || self.last_grind.is_some_and(|span| span >= cut)
        {
            TailMode::Graph
        } else {
            TailMode::Persistent
        }
    }
}

type Finalize<'a> = dyn Fn(&DeviceTable<F128>, &[u32], Handle) -> Status + 'a;

/// An enqueued device schedule whose receipt has not yet been read back.
///
/// Dropping an unfinished handle drains the context so caller-held device
/// tables stay valid until the card finishes reading them.
pub(super) struct PendingSchedule<'a> {
    plan: &'a SchedulePlan,
    data: Option<DeviceTable<F128>>,
    _halves: Option<[DeviceTable<F128>; 4]>,
    timings: Option<RouterTimings>,
    graph_launch_ns: u64,
    first_record: Option<EventPair>,
    whir: bool,
}

impl Drop for PendingSchedule<'_> {
    fn drop(&mut self) {
        if let Some(data) = self.data.take() {
            let _ = data.ctx.sync();
        }
    }
}

impl PendingSchedule<'_> {
    pub(super) fn finish(self) -> Result<Run, ScheduleError> {
        self.readback(None).map(|(run, _)| run)
    }

    fn readback(
        mut self,
        overflow: Option<(u64, &mut [F128])>,
    ) -> Result<(Run, DeviceTable<F128>), ScheduleError> {
        let Some(data) = self.data.as_ref() else {
            return Err(ScheduleError::at(0, Failure::Sink));
        };
        let ctx = &data.ctx;
        let plan = self.plan;
        let receipt = if let Some(timings) = self.timings.take() {
            ctx.sync()?;
            let graph_sync_ns = diagnostic_now_ns();
            let bytes =
                tracing::info_span!("cuda.router_cycles.d2h").in_scope(|| data.to_host())?;
            timings.emit(self.graph_launch_ns, graph_sync_ns)?;
            tracing::info_span!("cuda.router_cycles.receipt").in_scope(|| plan.receipt(&bytes))
        } else if self.whir {
            // The leased data table was ordered by ctx.launch. Queue the receipt
            // on that stream before the one compute fence for this window.
            let mut values = vec![F128::default(); data.len()];
            let offset = ctx.device().plan.tables[plan.data_id.index].offset;
            let receipt = (offset, values.as_mut_slice());
            if let Some(overflow) = overflow {
                ctx.whir_download(&mut [receipt, overflow])?;
            } else {
                ctx.whir_download(&mut [receipt])?;
            }
            if let Some(events) = self.first_record.take() {
                #[cfg(all(feature = "test-utils", feature = "cuda"))]
                vram::mark("whir_complete", ctx.device().compute.addr(), 0, 0);
                let device_ms = events.elapsed_ms()?;
                if ctx.is_strict_teardown() {
                    let span =
                        tracing::info_span!("cuda.whir.open.first_record", device_ms).entered();
                    drop(span);
                    if let Err(error) = events.close() {
                        ctx.record_worker_fault(&error);
                        return Err(error.into());
                    }
                } else {
                    let _span =
                        tracing::info_span!("cuda.whir.open.first_record", device_ms).entered();
                }
            }
            plan.receipt(&values)
        } else {
            plan.receipt(&data.to_host()?)
        }?;
        let Some(data) = self.data.take() else {
            return Err(ScheduleError::at(0, Failure::Sink));
        };
        Ok((receipt, data))
    }
}

struct WhirTail<'a> {
    finalize: &'a Finalize<'a>,
    overflow: Option<(u64, &'a mut [F128])>,
}

impl PreparedSchedule<'_> {
    fn partition(
        &self,
        dense: Option<Dense<'_>>,
        mode: TailMode,
    ) -> Result<Dispatch, ScheduleError> {
        let plan = self.plan;
        if dense.is_some() && plan.fq.is_some() {
            return Err(ScheduleError::Unsupported {
                op_index: 0,
                op: "Dense F128 producer in Fq",
            });
        }
        let mut pairs = None;
        if let (Some(job), Some(&first)) = (dense, plan.rounds.first()) {
            let ctx = &self.commands.ctx;
            if job.left.is_empty()
                || job.left.len() != job.right.len()
                || !ctx.same_context(&job.left.ctx)
                || !ctx.same_context(&job.right.ctx)
            {
                return Err(ScheduleError::at(
                    plan.spans[first].ops.start as usize,
                    Failure::Sink,
                ));
            }
            pairs = Some(job.left.len().div_ceil(2));
        }
        let mut large = 0;
        while let Some(n) = pairs.filter(|&n| n >= TAIL_MAX_PAIRS && large < plan.rounds.len()) {
            pairs = Some(n.div_ceil(2));
            large += 1;
        }
        if matches!(mode, TailMode::PerRound) || (large != 0 && large == plan.rounds.len()) {
            return Ok(Dispatch {
                cut: plan.spans.len(),
                tail: TailMode::PerRound,
            });
        }
        let cut = if large == 0 { 0 } else { plan.rounds[large] };
        Ok(Dispatch {
            cut,
            tail: plan.tail_mode(mode, cut, pairs),
        })
    }

    /// Compute launches submitted by the host, counting a captured tail once.
    pub fn launches(
        &self,
        producer: &impl Producer,
        mode: TailMode,
    ) -> Result<usize, ScheduleError> {
        let route = self.partition(producer.fused_dense(), mode)?;
        Ok(route.cut + usize::from(!matches!(route.tail, TailMode::PerRound)))
    }

    #[cfg_attr(
        any(not(test), feature = "cuda", not(feature = "test-utils")),
        expect(dead_code, reason = "consumed by T2/C2 grind hooks")
    )]
    pub(crate) fn context(&self) -> &ProofContext {
        &self.commands.ctx
    }

    /// Enqueues a bounded cooperative least-nonce search on `stream` without
    /// host synchronization, writing `{nonce, 1}` to `out_nonce` or setting
    /// `failure_bit` in `failure_latch` on exhaustion. Zero difficulty (`bits == 0`)
    /// is pruned without launching a kernel or advancing the sponge.
    #[cfg_attr(
        any(not(test), feature = "cuda", not(feature = "test-utils")),
        expect(dead_code, reason = "consumed by T2/C2 grind hooks")
    )]
    pub(crate) fn submit_bounded_grind(
        &self,
        bits: u32,
        out_nonce: Handle,
        failure_latch: Handle,
        failure_bit: u32,
        stream: Handle,
    ) -> Result<Status, ScheduleError> {
        if bits == 0 {
            return Ok(SUCCESS);
        }
        if out_nonce.is_null() || failure_latch.is_null() || failure_bit == 0 {
            return Err(ScheduleError::at(0, Failure::Nonce));
        }
        let limit = SchedulePlan::grind_limit(bits).ok_or(ScheduleError::at(0, Failure::Nonce))?;
        let ctx = &self.commands.ctx;
        let ScheduleScratch { sponge, minima } = ScheduleScratch::new(ctx.scratch());
        // SAFETY: `sponge` and `minima` belong to `ctx`'s arena scratch and `out_nonce` /
        // `failure_latch` are caller-validated device handles ordered on `stream`.
        let status = unsafe {
            bjg_schedule_grind_bounded(
                sponge,
                bits,
                limit,
                minima,
                out_nonce,
                failure_latch,
                failure_bit,
                ctx.device().multiprocessors,
                stream,
            )
        };
        Ok(status)
    }

    #[cfg_attr(
        any(not(test), feature = "cuda", not(feature = "test-utils")),
        expect(dead_code, reason = "consumed by T2 keyed graph capture")
    )]
    pub(crate) fn manifest_graph_key(
        &self,
        manifest: &Manifest,
        extra_grind_bits: &[u32],
    ) -> (Manifest, Vec<u32>, usize) {
        let mut grind_bits = self.plan.grind_bits();
        grind_bits.extend(extra_grind_bits.iter().copied().filter(|&b| b != 0));
        (manifest.clone(), grind_bits, self.commands.device().addr())
    }

    /// Submits a keyed graph capture on `stream`, reusing the cached executable
    /// graph only when the complete [`Manifest`] (including schedule topology,
    /// tick masks, degrees, operation order, and lease bindings, excluding proof
    /// generation) and every active grind difficulty match identically.
    #[cfg_attr(
        any(not(test), feature = "cuda", not(feature = "test-utils")),
        expect(dead_code, reason = "consumed by T2 keyed graph capture")
    )]
    pub(crate) fn submit_keyed_graph(
        &self,
        manifest: &Manifest,
        extra_grind_bits: &[u32],
        stream: Handle,
        enqueue: impl FnOnce() -> Result<Status, ScheduleError>,
    ) -> Result<Status, ScheduleError> {
        let (manifest, grind_bits, commands_addr) =
            self.manifest_graph_key(manifest, extra_grind_bits);
        let graph_key = GraphKey::Manifest {
            manifest: Box::new(manifest),
            grind_bits,
            commands_addr,
        };
        launch_graph(
            &mut lock(&self.graph),
            Some(graph_key),
            stream,
            None,
            enqueue,
        )
    }

    /// Runs the commands on the compute stream. Only the batch boundary reads back.
    /// Fq receipts carry canonical residue bits. Use [`SchedulePlan::replay_fq`]
    /// before accepting those transcript effects.
    pub fn run(
        &self,
        start: &EndState,
        values: &Values,
        producer: &impl Producer,
        mode: TailMode,
    ) -> Result<Run, ScheduleError> {
        let _fq_span = self
            .plan
            .fq
            .map(|_| tracing::info_span!("cuda.bitz.fq_schedule").entered());
        self.submit_async(start, values, producer, mode)?.finish()
    }

    /// Retain the contiguous squeeze slots of a draw-only schedule for the next producer.
    #[cfg(feature = "cuda")]
    pub(crate) fn draws(
        &self,
        start: &EndState,
        count: u32,
    ) -> Result<(Run, DeviceTable<F128>, usize), ScheduleError> {
        let expected = Op::Squeeze {
            into: ValueRange {
                start: 0,
                len: count,
            },
        };
        if self.plan.schedule.ops().last() != Some(&expected)
            || self.plan.schedule.slot_counts().0 != count
        {
            return Err(ScheduleError::at(0, Failure::TableShape));
        }
        let inputs = Values::new(vec![None; count as usize], Vec::new());
        let (run, data) = self.execute(start, &inputs, &(), TailMode::Auto, None, false)?;
        Ok((run, data.into_read_only(), FIELDS as usize))
    }

    pub(in crate::device) fn run_whir(
        &self,
        start: &EndState,
        values: &Values,
        producer: &impl Producer,
        finalize: &Finalize<'_>,
        overflow: Option<(u64, &mut [F128])>,
    ) -> Result<Run, ScheduleError> {
        if !self.plan.is_whir(&self.commands.ctx) {
            return Err(ScheduleError::ForeignSchedule);
        }
        let window = WhirTail { finalize, overflow };
        self.execute(
            start,
            values,
            producer,
            TailMode::Graph,
            Some(window),
            false,
        )
        .map(|(run, _)| run)
    }

    pub(super) fn submit_router_cycles<'a>(
        &'a self,
        start: &EndState,
        values: &Values,
        producer: &'a impl Producer,
        mode: TailMode,
    ) -> Result<PendingSchedule<'a>, ScheduleError> {
        #[cfg(any(test, feature = "test-utils"))]
        let timing = telemetry::diagnostic_enabled();
        #[cfg(not(any(test, feature = "test-utils")))]
        let timing = false;
        self.submit_async_inner(start, values, producer, mode, None, timing)
    }

    fn execute(
        &self,
        start: &EndState,
        values: &Values,
        producer: &impl Producer,
        mode: TailMode,
        window: Option<WhirTail<'_>>,
        timing: bool,
    ) -> Result<(Run, DeviceTable<F128>), ScheduleError> {
        let finalize = window.as_ref().map(|tail| tail.finalize);
        self.submit_async_inner(start, values, producer, mode, finalize, timing)?
            .readback(window.and_then(|tail| tail.overflow))
    }

    pub(super) fn submit_async<'a>(
        &'a self,
        start: &EndState,
        values: &Values,
        producer: &'a impl Producer,
        mode: TailMode,
    ) -> Result<PendingSchedule<'a>, ScheduleError> {
        self.submit_async_inner(start, values, producer, mode, None, false)
    }

    fn submit_async_inner<'a>(
        &'a self,
        start: &EndState,
        values: &Values,
        producer: &'a impl Producer,
        mode: TailMode,
        finalize: Option<&Finalize<'_>>,
        timing: bool,
    ) -> Result<PendingSchedule<'a>, ScheduleError> {
        let ctx = &self.commands.ctx;
        let plan = self.plan;
        producer.check_schedule(&plan.schedule)?;
        let job = producer.fused_dense();
        let dispatch = self.partition(job, mode)?;
        let timing = timing && dispatch.cut == 0 && matches!(dispatch.tail, TailMode::Graph);
        let upload =
            timing.then(|| tracing::info_span!("cuda.router_cycles.schedule_upload").entered());
        let input = plan.input(start, values)?;
        let halves = job
            .map(|d| {
                let [a, b, c, e] = d.halves;
                let half = d.left.len().div_ceil(2);
                let quarter = half.div_ceil(2);
                Ok::<_, GpuError>([
                    ctx.reserve(a, half)?,
                    ctx.reserve(b, half)?,
                    ctx.reserve(c, quarter)?,
                    ctx.reserve(e, quarter)?,
                ])
            })
            .transpose()?;
        let data = plan.upload(ctx, plan.data_id, &input)?;
        drop(upload);
        let mut dense = job.zip(halves.as_ref()).map(|(d, halves)| DenseTail {
            left: d.left.device(),
            right: d.right.device(),
            halves: halves.each_ref().map(DeviceTable::device_mut),
            n: d.left.len() as u64,
            challenge: ptr::null(),
        });
        let inputs = producer.inputs();
        let leases = [&self.commands.lease, &data.lease]
            .into_iter()
            .chain(
                job.into_iter()
                    .flat_map(|d| [&d.left.lease, &d.right.lease]),
            )
            .chain(halves.iter().flatten().map(|table| &table.lease))
            .chain(inputs.iter().map(|table| &table.lease));
        let mut outcome = Ok(SUCCESS);
        let mut timings = None;
        let mut graph_launch_ns = 0u64;
        let whir = plan.is_whir(ctx);
        // The fused window includes the first reduction. Measure it inside the
        // graph without splitting the launch or adding a host wait.
        let mut first_record = None;
        #[cfg(all(feature = "test-utils", feature = "cuda"))]
        vram::mark(
            if whir { "whir_submit" } else { "submit" },
            ctx.device().compute.addr(),
            0,
            0,
        );
        let strict_teardown = ctx.is_strict_teardown();
        ctx.launch_leases("CUDA schedule", leases, |stream| {
            if timing {
                match RouterTimings::new(&plan.spans, strict_teardown) {
                    Ok(record) => {
                        record.emit_plan();
                        timings = Some(record);
                    }
                    Err(status) => return status,
                }
            }
            if whir && tracing::enabled!(Level::INFO) {
                match EventPair::new(strict_teardown) {
                    Ok(events) => first_record = Some(events),
                    Err(status) => return status,
                }
            }
            let ops = self.commands.device().cast();
            let state = data.device_mut();
            let at = |slot| state.wrapping_add(slot as usize * size_of::<F128>());
            let ScheduleScratch { sponge, minima } = ScheduleScratch::new(ctx.scratch());
            let staging = at(plan.round_at);
            let launch_schedule = |span: Range<u32>, width: u8, job: Option<&DenseTail>| {
                // SAFETY: lowering bounds offsets and producers on this stream
                // write the staged messages before consumption.
                unsafe {
                    bjg_schedule(
                        ops,
                        span.start,
                        span.end,
                        state,
                        sponge,
                        staging,
                        u32::from(width),
                        job.map_or(ptr::null(), ptr::from_ref),
                        stream,
                    )
                }
            };
            let enqueue = |dense: &mut Option<DenseTail>, spans: &[Span], offset: usize| {
                let mut width = 0;
                for (i, span) in spans.iter().enumerate() {
                    let event = timings
                        .as_ref()
                        .and_then(|record| record.step(i + offset))
                        .or_else(|| first_record.as_ref().filter(|_| i + offset == 0));
                    if let Some(event) = event {
                        let status = event.begin(stream);
                        if status != SUCCESS {
                            return Ok(status);
                        }
                    }
                    let status = match span.step {
                        Step::Interpret(binding) => {
                            if let (Some(current), Some(slot)) = (dense.as_mut(), binding) {
                                current.challenge =
                                    Scalar::Device(&data, slot as usize).prepare()?.0;
                            }
                            launch_schedule(span.ops.clone(), width, None)
                        }
                        Step::Grind(bits) => {
                            // SAFETY: the compute stream orders all uses of the two
                            // minima and sponge. The prefix reads the staged message
                            // as an interpreter launch would.
                            unsafe {
                                bjg_schedule_grind(
                                    ops,
                                    span.ops.start,
                                    span.ops.end - 1,
                                    state,
                                    sponge,
                                    staging,
                                    u32::from(width),
                                    minima,
                                    ctx.device().multiprocessors,
                                    bits,
                                    stream,
                                )
                            }
                        }
                        Step::Produce { op, draws } => {
                            let index = span.ops.start as usize;
                            let round = matches!(op, Op::AbsorbRound { .. });
                            let step = ProducerStep {
                                index,
                                op,
                                stream,
                                out: if round {
                                    staging
                                } else {
                                    at(plan.commands[index].out)
                                },
                                data: &data,
                                value_slots: plan.schedule.slot_counts().0,
                                challenges: &plan.challenges[..draws],
                                modulus: plan.fq.as_ref(),
                                inputs,
                                dense,
                            };
                            let (status, native_width) =
                                catch_unwind(AssertUnwindSafe(|| match job.filter(|_| round) {
                                    Some(job) => job.enqueue(step),
                                    None => producer.enqueue(step),
                                }))
                                .unwrap_or(Err(Failure::Sink))
                                .map_err(|kind| ScheduleError::at(index, kind))?;
                            width = native_width;
                            status
                        }
                    };
                    if status != SUCCESS {
                        return Ok(status);
                    }
                    if let Some(event) = event {
                        let status = event.end(stream);
                        if status != SUCCESS {
                            return Ok(status);
                        }
                    }
                }
                Ok(SUCCESS)
            };
            let (prefix, tail) = plan.spans.split_at(dispatch.cut);
            outcome = enqueue(&mut dense, prefix, 0).and_then(|status| {
                if status != SUCCESS {
                    return Ok(status);
                }
                match dispatch.tail {
                    TailMode::PerRound => Ok(SUCCESS),
                    TailMode::Graph => {
                        let key = (!timing
                            && finalize.is_none()
                            && !plan.external(dispatch.cut, job.is_some()))
                        .then(|| GraphKey::Tail(dispatch.cut, dense.as_ref().map(DenseTail::key)));
                        let _submit = timing.then(|| {
                            tracing::info_span!("cuda.router_cycles.graph_submit").entered()
                        });
                        launch_graph(
                            &mut lock(&self.graph),
                            key,
                            stream,
                            timing.then_some(&mut graph_launch_ns),
                            || {
                                if let Some(record) = &timings {
                                    let status = record.graph.begin(stream);
                                    if status != SUCCESS {
                                        return Ok(status);
                                    }
                                    let status = enqueue(&mut dense, tail, dispatch.cut)?;
                                    return Ok(if status == SUCCESS {
                                        record.graph.end(stream)
                                    } else {
                                        status
                                    });
                                }
                                let status = enqueue(&mut dense, tail, dispatch.cut)?;
                                Ok(match finalize {
                                    Some(finalize) if status == SUCCESS => {
                                        finalize(&data, &plan.challenges, stream)
                                    }
                                    _ => status,
                                })
                            },
                        )
                    }
                    TailMode::Persistent | TailMode::Auto => {
                        let begin = tail.first().map_or(0, |span| span.ops.start);
                        Ok(launch_schedule(
                            begin..plan.commands.len() as u32,
                            2,
                            dense.as_ref(),
                        ))
                    }
                }
            });
            outcome.as_ref().copied().unwrap_or(SUCCESS)
        })?;
        let _ = outcome?;
        Ok(PendingSchedule {
            plan,
            data: Some(data),
            _halves: halves,
            timings,
            graph_launch_ns,
            first_record,
            whir,
        })
    }
}

fn diagnostic_now_ns() -> u64 {
    #[cfg(any(test, feature = "test-utils"))]
    {
        telemetry::monotonic_ns()
    }
    #[cfg(not(any(test, feature = "test-utils")))]
    {
        0
    }
}

fn launch_graph(
    cached: &mut Option<Captured>,
    key: Option<GraphKey>,
    stream: Handle,
    launched_ns: Option<&mut u64>,
    enqueue: impl FnOnce() -> Result<Status, ScheduleError>,
) -> Result<Status, ScheduleError> {
    const THREAD_LOCAL: i32 = 1;
    let mut graph = ptr::null_mut();
    let mut exec = ptr::null_mut();
    // SAFETY: the context locks submission and selects this stream's device.
    unsafe {
        if let Some(old) = cached.take() {
            let handle = ptr::with_exposed_provenance_mut(old.exec);
            if Some(&old.key) == key.as_ref() {
                #[cfg(all(feature = "test-utils", feature = "cuda"))]
                vram::mark("reuse", stream.addr(), old.exec, 0);
                *cached = Some(old);
                return Ok(cuda_graph_launch(handle, stream));
            }
            let status = cuda_graph_exec_destroy(handle);
            if status != SUCCESS {
                return Ok(status);
            }
        }
        #[cfg(all(feature = "test-utils", feature = "cuda"))]
        let capture = vram::capture(stream);
        let status = cuda_stream_begin_capture(stream, THREAD_LOCAL);
        if status != SUCCESS {
            return Ok(status);
        }
        let queued = telemetry::capturing(enqueue);
        let ended = cuda_stream_end_capture(stream, &raw mut graph);
        #[cfg(all(feature = "test-utils", feature = "cuda"))]
        drop(capture);
        let mut status = queued.as_ref().copied().unwrap_or(SUCCESS);
        if status == SUCCESS {
            status = ended;
        }
        if status == SUCCESS && queued.is_ok() {
            status = cuda_graph_instantiate(&raw mut exec, graph, 0);
        }
        let close = |handle: Handle, destroy: unsafe extern "C" fn(Handle) -> Status, status| {
            if handle.is_null() {
                return status;
            }
            let cleanup = destroy(handle);
            if status == SUCCESS {
                cleanup
            } else {
                status
            }
        };
        status = close(graph, cuda_graph_destroy, status);
        if status == SUCCESS && !exec.is_null() {
            status = cuda_graph_launch_timed(exec, stream, launched_ns);
        }
        if let Some(key) = key.filter(|_| status == SUCCESS && !exec.is_null()) {
            *cached = Some(Captured {
                key,
                exec: exec.expose_provenance(),
            });
        } else {
            status = close(exec, cuda_graph_exec_destroy, status);
        }
        if status == SUCCESS {
            queued
        } else {
            Ok(status)
        }
    }
}

pub(crate) fn submit_graph(stream: Handle, enqueue: impl FnOnce() -> Status) -> Status {
    launch_graph(&mut None, None, stream, None, || Ok(enqueue())).unwrap_or(1) // cudaErrorInvalidValue
}

// keep: (b) a certificate grind between upload and encode must preserve the first WHIR twiddle.
#[cfg(test)]
#[test]
fn certificate_grind_preserves_trace_basis() -> Result<(), WhirError> {
    use binary_jolt_pcs::ntt::Encoder;
    use binary_jolt_verifier::whir::code::DomainTable;
    use jolt_field::{One, Zero};

    let table = DomainTable::<F128>::new(1, 2)?;
    let encoder = Encoder::new(&table, 1, 2, 1)?;
    let code = encoder.encode_extension(&[F128::zero(), F128::one()])?;
    let mut arena = vec![0_u128; SPONGE_OFFSET as usize / size_of::<u128>()];
    let base = arena.as_mut_ptr().cast();
    let scratch = ScheduleScratch::new(base);
    let basis = encoder.layer_bases()?[0][0].to_raw();
    let mut after_grind = |minima: Handle| {
        arena[0] = basis;
        let first = (minima.addr() - base.addr()) / size_of::<u128>();
        arena[first..first + 2].fill(u128::from(u64::MAX));
        F128::from_raw(arena[0])
    };
    assert_ne!(after_grind(base), code[2]);
    assert_eq!(after_grind(scratch.minima), code[2]);
    Ok(())
}

// keep: (a) auto routing uses a strict pair cutoff and captures positive grinds
#[cfg(test)]
#[test]
#[expect(clippy::unwrap_used, reason = "fixed test schedule")]
fn tail_policy() {
    use crate::device::Shape;

    let mut builder = Schedule::builder(0, 0, 1);
    builder.push(Op::Grind { bits: 1, nonce: 0 }).unwrap();
    builder.push(Op::Grind { bits: 0, nonce: 0 }).unwrap();
    let plan = SchedulePlan::new(
        &mut Shape::new(0, 1, Vec::new()),
        builder.build(None).unwrap(),
    )
    .unwrap();
    assert_eq!(plan.spans.len(), 2);
    assert!(matches!(plan.spans[0].step, Step::Grind(1)));
    assert_eq!(plan.spans[0].ops, 0..1);
    assert_eq!(plan.spans[1].ops, 1..3);
    for (mode, start, pairs, graph) in [
        (TailMode::Auto, 0, 0, true),
        (TailMode::Persistent, 0, 1_024, true),
        (TailMode::Auto, 1, 4_095, false),
        (TailMode::Auto, 1, 4_096, true),
        (TailMode::Persistent, 1, 4_096, false),
    ] {
        assert_eq!(
            matches!(plan.tail_mode(mode, start, Some(pairs)), TailMode::Graph),
            graph
        );
    }
}
