//! Real resident CUDA dispatch for `cuda/bitz/tree/ticks_device.cuh`, Keccak
//! `BoundPlan::record_next` / `tick_result` / `Submission`, BitZ's `TreeLayout`
//! tables, and observed `DeviceTelemetry` transfer accounting.

use std::mem::size_of;

#[cfg(feature = "cuda")]
use std::ffi::c_void;
#[cfg(feature = "cuda")]
use std::fmt::{Debug, Formatter, Result as FmtResult};
#[cfg(feature = "cuda")]
use std::ptr;

#[cfg(feature = "cuda")]
use crate::backend::bitz::BitzError;
#[cfg(feature = "cuda")]
use crate::bitz::tree::folded;
#[cfg(any(feature = "cuda", all(test, feature = "test-utils")))]
use crate::bitz::tree::launch::{TreeArgs, TreeStep};
#[cfg(feature = "cuda")]
use crate::device::telemetry::{called, capturing, copied, DeviceTelemetry, MEMCPY_DEVICE_TO_HOST};
#[cfg(any(feature = "cuda", all(test, feature = "test-utils")))]
use crate::device::{DeviceTable, ProofContext, TableId};
#[cfg(feature = "cuda")]
use crate::keccak_gkr::resident::graph::Submission;
#[cfg(feature = "cuda")]
use crate::keccak_gkr::resident::{BoundPlan, Phase, ResidentPlan};
#[cfg(feature = "cuda")]
use crate::keccak_gkr::KeccakGkrError;

#[cfg(feature = "cuda")]
use super::super::batch;
#[cfg(any(feature = "cuda", all(test, feature = "test-utils")))]
use super::super::batch::{BatchPhase, BatchRound, GLOBAL_STATE_FIELDS};
#[cfg(feature = "cuda")]
use super::super::clear_on;
#[cfg(any(feature = "cuda", all(test, feature = "test-utils")))]
use super::super::ticks::Writer;
#[cfg(feature = "cuda")]
use super::abi::{
    DeviceCursorCounts, OP_BETA, OP_BIND_INPUT, OP_CHECK, OP_COLUMNS, OP_KECCAK_HEAD,
    OP_KECCAK_LAYER, OP_KECCAK_TAIL, OP_LEAVES, OP_PROLOGUE, OP_ROOTS, OP_SELECTOR, OP_SLOTS,
    OP_TERMINALS,
};
#[cfg(any(feature = "cuda", all(test, feature = "test-utils")))]
use super::abi::{
    DeviceHeader, JointCaptureKey, JointError, JointInvocation, LeaseRange, TransferCounters,
    ABSENT_LAYER, CONTROL_CHALLENGES_OFFSET, CONTROL_CONTEXT_OFFSET, CONTROL_CURSORS_OFFSET,
    CONTROL_GRIND_OFFSET, CONTROL_STATE_OFFSET, CONTROL_STATUS_OFFSET, DRAIN_REGION_BYTES,
    OP_BEGIN_LAYER, OP_CHILDREN, OP_ROUND, PLAN_REGION_BYTES,
};
#[cfg(feature = "cuda")]
use super::drain::ResidentDrain;
#[cfg(any(feature = "cuda", all(test, feature = "test-utils")))]
use super::plan::{GraphCache, JointPlan};

/// Matches `bjc_ticks::TickContext` in `cuda/bitz/tree/ticks.cuh` (80 bytes).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct DeviceTickContext {
    pub commands: u64,
    pub header: u64,
    pub state: u64,
    pub cursors: u64,
    pub bitz_point: u64,
    pub bitz_global: u64,
    pub grind_minima: u64,
    pub bitz_point_len: u32,
    pub k_y_vars: u32,
    pub k_rounds: u32,
    pub active_bitz_layer: u32,
    pub active_keccak_layer: u32,
    pub reserved: u32,
}

const _: () = assert!(size_of::<DeviceTickContext>() == 80);

/// Owned CUDA executable graph, Keccak [`Submission`] ticket, and original Keccak
/// allocation generation retained in [`GraphCache`] across warm replays.
#[cfg(feature = "cuda")]
pub(crate) struct CapturedGraph {
    raw: *mut c_void,
    submission: Submission,
    allocation_generation: u64,
}

#[cfg(feature = "cuda")]
impl Debug for CapturedGraph {
    fn fmt(&self, f: &mut Formatter<'_>) -> FmtResult {
        f.debug_struct("CapturedGraph")
            .field("raw", &self.raw)
            .finish_non_exhaustive()
    }
}

#[cfg(feature = "cuda")]
impl CapturedGraph {
    pub(crate) fn raw(&self) -> *mut c_void {
        self.raw
    }
}

#[cfg(feature = "cuda")]
impl Drop for CapturedGraph {
    #[expect(unsafe_code, reason = "destroys uniquely owned cudaGraphExec_t handle")]
    fn drop(&mut self) {
        if !self.raw.is_null() {
            // SAFETY: `self.raw` was instantiated by `binary_jolt_bitz_ticks_graph_end`
            // and is uniquely owned by this handle.
            unsafe {
                binary_jolt_bitz_ticks_graph_destroy(self.raw);
            }
            self.raw = ptr::null_mut();
        }
    }
}

#[cfg(feature = "cuda")]
#[expect(
    unsafe_code,
    reason = "C-ABI device launchers defined in cuda/bitz/tree/ticks_device.cuh"
)]
unsafe extern "C" {
    fn binary_jolt_preload_bitz_ticks() -> i32;
    fn binary_jolt_bitz_ticks_init_invocation(
        stream: *mut c_void,
        ctx: *const DeviceTickContext,
        header: *const DeviceHeader,
        status_addr: u64,
        bitz_field_addr: u64,
        bitz_nonce_addr: u64,
        shared_field_addr: u64,
        shared_nonce_addr: u64,
        challenge_addr: u64,
        ledger_addr: u64,
        context_addr: u64,
        common_addr: u64,
    ) -> i32;
    fn binary_jolt_bitz_ticks_begin_layer(
        stream: *mut c_void,
        ctx: *const DeviceTickContext,
        bitz_layer: u32,
        keccak_layer: u32,
        bitz_claim_addr: u64,
        k_product_addr: u64,
        alpha0_addr: u64,
        alpha1_addr: u64,
    ) -> i32;
    fn binary_jolt_bitz_ticks_load_terminals(
        stream: *mut c_void,
        ctx: *const DeviceTickContext,
        children_addr: u64,
        t0_addr: u64,
        t1_addr: u64,
        t2_addr: u64,
        k_old_eq_addr: u64,
        k_weight_addr: u64,
        k_kappa_addr: u64,
    ) -> i32;
    fn binary_jolt_bitz_ticks_suffix_step(
        stream: *mut c_void,
        ctx: *const DeviceTickContext,
        duplex_addr: u64,
        round: u32,
    ) -> i32;
    fn binary_jolt_bitz_ticks_boundary_check(
        stream: *mut c_void,
        ctx: *const DeviceTickContext,
        shared: u32,
    ) -> i32;
    fn binary_jolt_bitz_ticks_publish_fields(
        stream: *mut c_void,
        ctx: *const DeviceTickContext,
        duplex_addr: u64,
        cmd_index: u32,
        src_addr: u64,
    ) -> i32;
    fn binary_jolt_bitz_ticks_draw_bitz(
        stream: *mut c_void,
        ctx: *const DeviceTickContext,
        duplex_addr: u64,
        cmd_index: u32,
        bitz_claim_out_addr: u64,
    ) -> i32;
    fn binary_jolt_bitz_ticks_standalone_round(
        stream: *mut c_void,
        ctx: *const DeviceTickContext,
        duplex_addr: u64,
        cmd_index: u32,
        round: u32,
    ) -> i32;
    fn binary_jolt_bitz_ticks_record_receipt(
        stream: *mut c_void,
        ctx: *const DeviceTickContext,
        cmd_index: u32,
        op: u32,
        layer: u32,
        round: u32,
    ) -> i32;
    fn binary_jolt_bitz_ticks_merge_status(
        stream: *mut c_void,
        ctx: *const DeviceTickContext,
        peer_status_addr: u64,
    ) -> i32;
    fn binary_jolt_bitz_ticks_graph_begin(stream: *mut c_void) -> i32;
    fn binary_jolt_bitz_ticks_graph_end(stream: *mut c_void, exec_out: *mut *mut c_void) -> i32;
    fn binary_jolt_bitz_ticks_graph_launch(stream: *mut c_void, exec: *mut c_void) -> i32;
    fn binary_jolt_bitz_ticks_graph_destroy(exec: *mut c_void);
    fn binary_jolt_bitz_ticks_copy_drain(
        stream: *mut c_void,
        status_addr: u64,
        cursors_addr: u64,
        bitz_wire_addr: u64,
        bitz_wire_bytes: u64,
        shared_wire_addr: u64,
        shared_wire_bytes: u64,
        ledger_addr: u64,
        ledger_bytes: u64,
        status_out: *mut u32,
        cursors_out: *mut DeviceCursorCounts,
        bitz_wire_out: *mut u8,
        shared_wire_out: *mut u8,
        ledger_out: *mut u8,
    ) -> i32;
}

/// Resident Keccak binding, plan, and device buffer addresses passed into a joint CUDA run.
#[cfg(feature = "cuda")]
pub(crate) struct ResidentKeccakBinding<'a> {
    pub plan: &'a ResidentPlan,
    pub bound: Option<BoundPlan<'a>>,
    pub common_addr: u64,
    pub duplex_addr: u64,
    pub k_status_addr: u64,
    pub k_old_eq_addr: u64,
    pub k_weight_addr: u64,
    pub k_kappa_addr: u64,
}

/// Bundled resident BitZ/Keccak geometry for constructing [`DeviceTickContext`].
#[cfg(any(feature = "cuda", all(test, feature = "test-utils")))]
#[derive(Clone, Copy, Debug)]
pub(crate) struct TickContextBinding {
    pub bitz_point_addr: u64,
    pub bitz_global_addr: u64,
    pub bitz_point_len: u32,
    pub k_y_vars: u32,
    pub k_rounds: u32,
    pub active_bitz_layer: u32,
    pub active_keccak_layer: u32,
}

/// Checked device addresses inside T's 256-byte-aligned schedule arena.
#[cfg(any(feature = "cuda", all(test, feature = "test-utils")))]
#[derive(Clone, Copy, Debug)]
pub(crate) struct TickArenaAddresses {
    pub status: u64,
    pub context: u64,
    pub cursors: u64,
    pub challenges: u64,
    pub ledger: u64,
    pub ledger_bytes: u64,
    pub bitz_fields: u64,
    pub bitz_nonces: u64,
    pub bitz_wire_bytes: u64,
    pub shared_fields: u64,
    pub shared_nonces: u64,
    pub shared_wire_bytes: u64,
}

#[cfg(feature = "cuda")]
impl TickArenaAddresses {
    pub(crate) fn receipt_drain_bytes(&self) -> u64 {
        4u64 + size_of::<DeviceCursorCounts>() as u64 + self.ledger_bytes
    }
}

/// One folded-batch round or finish job executed on device before `ticks.cuh`
/// reads `global[0..6]` (claim + raw quartic) or `slots[0..4]` (children).
#[cfg(any(feature = "cuda", all(test, feature = "test-utils")))]
#[derive(Clone, Debug)]
pub(crate) struct ResidentBitzBatchStep {
    pub native: Vec<(TreeStep, Option<u32>)>,
    pub challenge_offset: Option<u32>,
    pub replies_slot: usize,
    pub batch_args: BatchRound,
}

/// Prepared resident folded-batch schedule for one BitZ layer, matching
/// `folded_batch.cuh::binary_jolt_bitz_tree_batch` and `folded::enqueue*`.
#[cfg(any(feature = "cuda", all(test, feature = "test-utils")))]
#[derive(Clone, Debug)]
pub(crate) struct ResidentBitzBatchLayer {
    pub setup: Vec<TreeArgs>,
    pub rounds: Vec<ResidentBitzBatchStep>,
    pub finish: ResidentBitzBatchStep,
    pub replies: [u64; 2],
    pub replies_len: u32,
}

/// Resolved folded-batch device launch ready for `folded::enqueue` and `batch::launch`.
#[cfg(any(feature = "cuda", all(test, feature = "test-utils")))]
#[derive(Clone, Debug)]
pub(crate) struct ResolvedBitzBatchStep {
    pub native: Vec<TreeStep>,
    pub replies_addr: u64,
    pub clear_addr: u64,
    pub replies_len: u32,
    pub batch_args: BatchRound,
}

/// Resident BitZ folded-batch producer layers and table addresses bound into
/// a joint capture.
#[cfg(any(feature = "cuda", all(test, feature = "test-utils")))]
#[derive(Clone, Debug)]
pub(crate) struct ResidentBitzBatch {
    pub layers: Vec<ResidentBitzBatchLayer>,
    pub metadata_addr: u64,
    pub matrices_addr: u64,
    pub states_addr: u64,
    pub replies_addrs: [u64; 2],
}

#[cfg(any(feature = "cuda", all(test, feature = "test-utils")))]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum BitzBatchStepKind {
    Round(usize),
    Finish,
}

/// Checked layer, step kind, challenge cursor base, and output addresses for one
/// folded-batch round or terminal finish dispatch.
#[cfg(any(feature = "cuda", all(test, feature = "test-utils")))]
#[derive(Clone, Copy, Debug)]
pub(crate) struct BitzBatchStepBinding {
    pub layer_idx: usize,
    pub kind: BitzBatchStepKind,
    pub challenges_base: u64,
    pub base_challenge_index: u32,
    pub global_addr: u64,
    pub children_addr: u64,
}

#[cfg(all(test, feature = "test-utils"))]
#[derive(Clone, Debug)]
pub(crate) struct PlannedBitzBatchStep {
    pub cmd_index: u32,
    pub layer_idx: usize,
    pub setup_jobs: usize,
    pub kind: Option<BitzBatchStepKind>,
    pub resolved: Option<ResolvedBitzBatchStep>,
}

#[cfg(any(feature = "cuda", all(test, feature = "test-utils")))]
impl ResidentBitzBatch {
    /// Validate and bind device challenge and reply pointers for one folded-batch
    /// round or terminal finish step before launching `folded::enqueue` + `batch::launch`.
    pub(crate) fn resolve_step(
        &self,
        binding: BitzBatchStepBinding,
    ) -> Result<ResolvedBitzBatchStep, JointError> {
        let layer = self
            .layers
            .get(binding.layer_idx)
            .ok_or(JointError::Geometry)?;
        let step = match binding.kind {
            BitzBatchStepKind::Round(round) => layer.rounds.get(round).ok_or(JointError::Order)?,
            BitzBatchStepKind::Finish => &layer.finish,
        };
        if step.replies_slot >= 2
            || self.metadata_addr == 0
            || self.matrices_addr == 0
            || self.states_addr == 0
            || self.replies_addrs != layer.replies
            || layer.replies[0] == 0
            || layer.replies[1] == 0
            || layer.replies_len == 0
            || binding.challenges_base == 0
            || binding.global_addr == 0
            || binding.children_addr == 0
        {
            return Err(JointError::Lease);
        }
        let challenge_addr = |offset: Option<u32>| -> Result<u64, JointError> {
            offset
                .map(|off| {
                    let idx = binding
                        .base_challenge_index
                        .checked_add(off)
                        .ok_or(JointError::Overflow)?;
                    binding
                        .challenges_base
                        .checked_add(u64::from(idx) * 16)
                        .ok_or(JointError::Overflow)
                })
                .transpose()
                .map(|addr| addr.unwrap_or(0))
        };
        let mut native = Vec::with_capacity(step.native.len());
        for &(mut tree_step, draw_offset) in &step.native {
            tree_step.rho_slot = challenge_addr(draw_offset)?;
            native.push(tree_step);
        }
        let mut batch_args = step.batch_args;
        batch_args.replies = layer.replies[step.replies_slot];
        batch_args.challenge = challenge_addr(step.challenge_offset)?;
        let expected_finish = matches!(binding.kind, BitzBatchStepKind::Finish);
        if batch_args.global != binding.global_addr
            || batch_args.slots != binding.children_addr
            || (batch_args.phase == BatchPhase::Finish) != expected_finish
            || (expected_finish && batch_args.output != binding.children_addr)
        {
            return Err(JointError::Order);
        }
        // `binary_jolt_bitz_tree_batch` writes 4 fields (`q1..q4`) at `output`
        // when `output != 0` on non-Finish rounds, while `global[0..6]` holds
        // `[claim, q0, q1, q2, q3, q4]`. Any overlap other than `global + 32`
        // (self-copy onto `q1..q4`) destructively shifts `global[0..6]`.
        if !expected_finish && batch_args.output != 0 {
            const GLOBAL_STATE_BYTES: u64 = (GLOBAL_STATE_FIELDS as u64) * 16;
            const ROUND_OUTPUT_BYTES: u64 = 4 * 16;
            let out_end = batch_args
                .output
                .checked_add(ROUND_OUTPUT_BYTES)
                .ok_or(JointError::Overflow)?;
            let global_end = binding
                .global_addr
                .checked_add(GLOBAL_STATE_BYTES)
                .ok_or(JointError::Overflow)?;
            let overlaps_global = batch_args.output < global_end && out_end > binding.global_addr;
            if overlaps_global && batch_args.output != binding.global_addr + 32 {
                return Err(JointError::Lease);
            }
        }
        Ok(ResolvedBitzBatchStep {
            native,
            replies_addr: layer.replies[step.replies_slot],
            clear_addr: layer.replies[1 - step.replies_slot],
            replies_len: layer.replies_len,
            batch_args,
        })
    }

    #[cfg(all(test, feature = "test-utils"))]
    /// Dry-run the exact folded-batch dispatch sequence `record_joint_capture`
    /// issues across `plan` so host tests qualify every layer setup, active
    /// round, suffix/standalone round, and `BatchPhase::Finish` child write.
    pub(crate) fn plan_command_sequence(
        &self,
        plan: &JointPlan,
        challenges_base: u64,
        global_addr: u64,
        children_addr: u64,
    ) -> Result<Vec<PlannedBitzBatchStep>, JointError> {
        let mut out = Vec::new();
        let mut layer_challenge_base: Option<u32> = None;
        for (index, cmd) in plan.device_commands().iter().enumerate() {
            let cmd_index = u32::try_from(index).map_err(|_| JointError::Overflow)?;
            match cmd.op {
                OP_BEGIN_LAYER if cmd.bitz_layer != ABSENT_LAYER => {
                    let layer_idx = usize::from(cmd.bitz_layer);
                    let layer = self.layers.get(layer_idx).ok_or(JointError::Geometry)?;
                    layer_challenge_base = None;
                    out.push(PlannedBitzBatchStep {
                        cmd_index,
                        layer_idx,
                        setup_jobs: layer.setup.len(),
                        kind: None,
                        resolved: None,
                    });
                }
                OP_ROUND if cmd.bitz_layer != ABSENT_LAYER => {
                    let layer_idx = usize::from(cmd.bitz_layer);
                    let base_ch = *layer_challenge_base.get_or_insert(cmd.challenges_start);
                    let bitz_step = cmd.step_bits & 0x0f;
                    let keccak_step = (cmd.step_bits >> 4) & 0x0f;
                    if bitz_step < 2 {
                        if keccak_step < 2 && cmd.arg0 > 0 {
                            return Err(JointError::Order);
                        }
                        let kind = BitzBatchStepKind::Round(cmd.arg0 as usize);
                        let resolved = self.resolve_step(BitzBatchStepBinding {
                            layer_idx,
                            kind,
                            challenges_base,
                            base_challenge_index: base_ch,
                            global_addr,
                            children_addr,
                        })?;
                        out.push(PlannedBitzBatchStep {
                            cmd_index,
                            layer_idx,
                            setup_jobs: 0,
                            kind: Some(kind),
                            resolved: Some(resolved),
                        });
                    }
                }
                OP_CHILDREN if cmd.bitz_layer != ABSENT_LAYER => {
                    let layer_idx = usize::from(cmd.bitz_layer);
                    let resolved = self.resolve_step(BitzBatchStepBinding {
                        layer_idx,
                        kind: BitzBatchStepKind::Finish,
                        challenges_base,
                        base_challenge_index: layer_challenge_base.unwrap_or(0),
                        global_addr,
                        children_addr,
                    })?;
                    out.push(PlannedBitzBatchStep {
                        cmd_index,
                        layer_idx,
                        setup_jobs: 0,
                        kind: Some(BitzBatchStepKind::Finish),
                        resolved: Some(resolved),
                    });
                }
                _ => {}
            }
        }
        Ok(out)
    }

    #[cfg(feature = "cuda")]
    #[expect(
        unsafe_code,
        reason = "enqueues checked folded forest setup kernels into the active CUDA capture stream"
    )]
    pub(crate) unsafe fn enqueue_setup(
        &self,
        stream: *mut c_void,
        layer_idx: usize,
    ) -> Result<(), JointError> {
        let layer = self.layers.get(layer_idx).ok_or(JointError::Geometry)?;
        if layer.setup.is_empty() {
            return Ok(());
        }
        let code = folded::enqueue_setup(stream, layer.setup.iter());
        if code != 0 {
            return Err(JointError::DeviceLatch(code as u32));
        }
        Ok(())
    }

    #[cfg(feature = "cuda")]
    #[expect(
        unsafe_code,
        reason = "enqueues checked folded::enqueue and binary_jolt_launch_bitz_tree_batch on stream"
    )]
    pub(crate) unsafe fn enqueue_step(
        &self,
        stream: *mut c_void,
        binding: BitzBatchStepBinding,
    ) -> Result<(), JointError> {
        let resolved = self.resolve_step(binding)?;
        if !resolved.native.is_empty() {
            let bytes = (resolved.replies_len as usize)
                .checked_mul(16)
                .ok_or(JointError::Overflow)?;
            // SAFETY: `replies_addr` references a leased reply table spanning `bytes` on `stream`.
            let clear_code = unsafe {
                clear_on(
                    resolved.replies_addr as usize as *mut c_void,
                    0,
                    bytes,
                    stream,
                )
            };
            if clear_code != 0 {
                return Err(JointError::DeviceLatch(clear_code as u32));
            }
            let fold_code = folded::enqueue(
                stream,
                &resolved.native,
                resolved.replies_addr,
                resolved.clear_addr,
                resolved.replies_len,
            );
            if fold_code != 0 {
                return Err(JointError::DeviceLatch(fold_code as u32));
            }
        }
        // SAFETY: `resolved.batch_args` references checked device leases retained through drain.
        let batch_code = unsafe { batch::launch(stream, &resolved.batch_args) };
        if batch_code != 0 {
            return Err(JointError::DeviceLatch(batch_code as u32));
        }
        Ok(())
    }
}

/// Bundled device targets for recording and executing a joint BitZ + Keccak CUDA graph.
#[cfg(feature = "cuda")]
pub(crate) struct JointCaptureTargets<'a, 'b> {
    pub plan: &'a JointPlan,
    pub ctx: &'a DeviceTickContext,
    pub challenges_addr: u64,
    pub bitz_roots_addr: u64,
    pub bitz_leaves_addr: u64,
    pub bitz_claim_addr: u64,
    pub children_addr: u64,
    pub bitz_batch: &'a ResidentBitzBatch,
    pub keccak: &'a mut ResidentKeccakBinding<'b>,
}

#[cfg(feature = "cuda")]
type RawDrainTuple = (u32, DeviceCursorCounts, Vec<u8>, Vec<u8>, Vec<u8>);

/// Device-resident dispatch for the persistent joint command image, ephemeral scratch
/// arena, `ticks_device.cuh` kernels, and Keccak `BoundPlan::record_next` / `Submission`
/// lifecycle.
#[cfg(any(feature = "cuda", all(test, feature = "test-utils")))]
pub(crate) struct ResidentJointDispatch;

#[cfg(any(feature = "cuda", all(test, feature = "test-utils")))]
impl ResidentJointDispatch {
    /// Stage the immutable lowered command image into persistent `plan_id`
    /// (`0..=u32::MAX`) on cache misses and reserve it read-only with 0 H2D bytes
    /// on warm reuse, alongside the ephemeral `BITZ_FRONT` scratch `arena_id`.
    #[expect(
        clippy::too_many_arguments,
        reason = "binds context, persistent plan table, ephemeral arena table, cache, and plan"
    )]
    pub(crate) fn stage_arena(
        ctx: &ProofContext,
        plan_id: TableId<u8>,
        arena_id: TableId<u8>,
        cache: &mut GraphCache,
        key: JointCaptureKey,
        plan: &JointPlan,
        invocation: JointInvocation,
        leases: &[LeaseRange],
    ) -> Result<(DeviceTable<u8>, DeviceTable<u8>, bool, TransferCounters), JointError> {
        let mut staged: Option<(DeviceTable<u8>, DeviceTable<u8>)> = None;
        let plan_bytes = plan.cold_plan_bytes() as usize;
        let total_bytes = plan.arena().total_bytes as usize;
        let (reused, transfers) =
            cache.prepare_with_upload(key, plan, invocation, leases, |is_warm, image| {
                let arena_table = ctx
                    .reserve(arena_id, total_bytes)
                    .map_err(|e| JointError::Producer(format!("reserve tick arena: {e}")))?;
                if is_warm {
                    let plan_table = ctx
                        .reserve(plan_id, plan_bytes)
                        .map_err(|e| JointError::Producer(format!("reserve tick plan: {e}")))?
                        .into_read_only();
                    staged = Some((plan_table, arena_table));
                    Ok(0)
                } else {
                    if image.len() != plan_bytes || plan_bytes as u64 > PLAN_REGION_BYTES {
                        return Err(JointError::Capacity);
                    }
                    let plan_table = DeviceTable::from_host(ctx, plan_id, image)
                        .map_err(|e| JointError::Producer(format!("upload tick plan: {e}")))?
                        .into_read_only();
                    staged = Some((plan_table, arena_table));
                    Ok(image.len() as u64)
                }
            })?;
        let (plan_table, arena_table) = staged.ok_or(JointError::Order)?;
        Ok((plan_table, arena_table, reused, transfers))
    }

    /// Build a [`DeviceTickContext`] reading immutable commands from persistent
    /// `plan_table` (`0..=u32::MAX`) and binding per-invocation header/control/
    /// ledger/drain slots inside ephemeral `arena_table`.
    pub(crate) fn bind_arena(
        plan_table: &DeviceTable<u8>,
        arena_table: &DeviceTable<u8>,
        plan: &JointPlan,
        binding: TickContextBinding,
    ) -> Result<(DeviceTickContext, TickArenaAddresses), JointError> {
        let plan_base = plan_table.lease.address() as u64;
        let base = arena_table.lease.address() as u64;
        let layout = plan.arena();
        let header_addr = base + layout.plan.offset;
        let commands_addr = plan_base + size_of::<DeviceHeader>() as u64;
        let control_base = base + layout.control.offset;
        let cursors_addr = control_base + CONTROL_CURSORS_OFFSET;
        let drain_base = base + layout.drain.offset;
        let bf_bytes = u64::from(plan.field_count(Writer::Bitz)) * 16;
        let bn_bytes = u64::from(plan.nonce_count(Writer::Bitz)) * 4;
        let bitz_wire_bytes = bf_bytes.checked_add(bn_bytes).ok_or(JointError::Overflow)?;
        let shared_offset = bitz_wire_bytes
            .checked_add(15)
            .ok_or(JointError::Overflow)?
            & !15;
        let sf_bytes = u64::from(plan.field_count(Writer::Shared)) * 16;
        let sn_bytes = u64::from(plan.nonce_count(Writer::Shared)) * 4;
        let shared_wire_bytes = sf_bytes.checked_add(sn_bytes).ok_or(JointError::Overflow)?;
        let drain_end = shared_offset
            .checked_add(shared_wire_bytes)
            .ok_or(JointError::Overflow)?;
        if drain_end > DRAIN_REGION_BYTES {
            return Err(JointError::Capacity);
        }
        let ledger_bytes = (plan.device_commands().len() as u64) * 32;
        if ledger_bytes > layout.ledger.bytes {
            return Err(JointError::Capacity);
        }
        let ctx = DeviceTickContext {
            commands: commands_addr,
            header: header_addr,
            state: control_base + CONTROL_STATE_OFFSET,
            cursors: cursors_addr,
            bitz_point: binding.bitz_point_addr,
            bitz_global: binding.bitz_global_addr,
            grind_minima: control_base + CONTROL_GRIND_OFFSET,
            bitz_point_len: binding.bitz_point_len,
            k_y_vars: binding.k_y_vars,
            k_rounds: binding.k_rounds,
            active_bitz_layer: binding.active_bitz_layer,
            active_keccak_layer: binding.active_keccak_layer,
            reserved: 0,
        };
        let addrs = TickArenaAddresses {
            status: control_base + CONTROL_STATUS_OFFSET,
            context: control_base + CONTROL_CONTEXT_OFFSET,
            cursors: cursors_addr,
            challenges: control_base + CONTROL_CHALLENGES_OFFSET,
            ledger: base + layout.ledger.offset,
            ledger_bytes,
            bitz_fields: drain_base,
            bitz_nonces: drain_base + bf_bytes,
            bitz_wire_bytes,
            shared_fields: drain_base + shared_offset,
            shared_nonces: drain_base + shared_offset + sf_bytes,
            shared_wire_bytes,
        };
        Ok((ctx, addrs))
    }
}

#[cfg(feature = "cuda")]
mod dispatch;
#[cfg(all(test, feature = "test-utils"))]
pub(crate) mod host_ffi;
