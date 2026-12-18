//! Device-resident checkpoint validation, outgoing snapshot packing,
//! scheduled identity graph transfer, and two-copy worker certificate wire
//! assembly.

use std::ffi::c_void;
use std::mem::size_of;

use binary_jolt_prover::continuation::worker_authorization_digest as prover_worker_authorization_digest;
use binary_jolt_verifier::advice::{AdviceError, AdviceIdentity, AdviceRegion};
use binary_jolt_verifier::continuation::Role;
use binary_jolt_verifier::snapshot::{
    SnapshotContext, SnapshotError, SnapshotIdentity, SnapshotRequest,
};
use binary_jolt_verifier::whir::params::Schedule;
use binary_jolt_verifier::whir::wire::WhirCommitment;
use jolt_field::F128;
use thiserror::Error;

use crate::device::budget::{MAX_CHECKPOINTS_PER_CUT, WORKER_AUTH_BYTES};
use crate::device::ffi::{bjg_c2_pack_advice, bjg_c2_pack_snapshot, bjg_c2_validate_checkpoints};
use crate::device::schedule::joint_abi::{PlanBinding, ProofGeneration, ResidentWriter};
use crate::device::{DeviceTable, GpuError, ProofContext};

#[cfg_attr(
    any(not(test), not(feature = "test-utils")),
    expect(
        dead_code,
        reason = "consumed by C2/I3 validation and two-copy worker path"
    )
)]
pub const C2_VALIDATE_FAILURE_BIT: u32 = 1 << 4;
pub const C2_PACK_FAILURE_BIT: u32 = 1 << 5;
pub const C2_ADVICE_PACK_FAILURE_BIT: u32 = 1 << 6;
pub const PRODUCTION_MAX_SEGMENT_ROWS: u64 = 1_024;
pub const MAX_IDENTITY_COPY_NODES: usize = 2;

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SourceCheckpoint {
    /// `x1..x31` at `[0..31)`, `x32` at `[31]`.
    pub registers: [u64; 32],
    pub pc: u64,
    pub row: u64,
    pub tape_cursor: u64,
    pub word_zero: u64,
    pub port_cursor: u64,
    pub post_cursor: u64,
    pub output_len: u64,
    pub flags: u64,
}
const _: () = assert!(size_of::<SourceCheckpoint>() == 320);

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct CoreCheckpoint {
    /// `x0 = 0` at `[0]`, `x1..x31` at `[1..32)`.
    pub registers: [u64; 32],
    pub word_zero: u64,
    pub tape_offset: u64,
}
const _: () = assert!(size_of::<CoreCheckpoint>() == 272);

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ValidationSummary {
    pub x32: u64,
    pub abs_row: u64,
    pub rebased_port: u64,
    pub rebased_post: u64,
}
const _: () = assert!(size_of::<ValidationSummary>() == 32);

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct ValidateArgs {
    pub source: *const SourceCheckpoint,
    pub replacements: *const SourceCheckpoint,
    pub cores: *mut CoreCheckpoint,
    pub summaries: *mut ValidationSummary,
    pub failure_latch: *mut u32,
    pub checkpoint_count: u64,
    pub interior_count: u64,
    pub cut_row_origin: u64,
    pub cut_tape_origin: u64,
    pub cut_port_origin: u64,
    pub cut_post_origin: u64,
    pub cut_rows_end: u64,
    pub cut_tape_end: u64,
    pub cut_port_end: u64,
    pub cut_post_end: u64,
    pub expected_entry_x32: u64,
    pub expected_exit_x32: u64,
    pub max_segment_rows: u64,
    pub replacement_index: [u32; 2],
    pub replacement_count: u32,
    pub failure_bit: u32,
}
const _: () = assert!(size_of::<ValidateArgs>() == 160);

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct PackSnapshotArgs {
    pub final_ram: *const u64,
    pub packed_rows: *mut u64,
    pub out_used_words: *mut u64,
    pub failure_latch: *mut u32,
    pub ram_words: u64,
    pub snapshot_words: u64,
    pub expected_exponent: u32,
    pub failure_bit: u32,
}
const _: () = assert!(size_of::<PackSnapshotArgs>() == 56);

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct AdvicePackArgs {
    pub framed_bytes: *const u8,
    pub packed_rows: *mut u64,
    pub failure_latch: *mut u32,
    pub byte_length: u64,
    pub padded_words: u64,
    pub failure_bit: u32,
    pub pad: u32,
}
const _: () = assert!(size_of::<AdvicePackArgs>() == 48);

#[cfg(all(test, feature = "test-utils"))]
extern "C" {
    fn bjg_c2_validate_checkpoints_host(args: *const ValidateArgs);
    fn bjg_c2_pack_snapshot_host(args: *const PackSnapshotArgs);
    fn bjg_c2_pack_advice_host(args: *const AdvicePackArgs);
}

/// Logical validation traffic `B = 592t + S_write + S_read + B_other`.
#[cfg_attr(
    any(not(test), not(feature = "test-utils")),
    expect(dead_code, reason = "consumed by C2/I1b validation traffic accounting")
)]
pub const fn validation_traffic_bytes(
    checkpoints: u64,
    summary_stride_bytes: u64,
    other_bytes: u64,
) -> Option<u64> {
    let Some(core_io) = checkpoints.checked_mul(592) else {
        return None;
    };
    let Some(summary_io) = checkpoints.checked_mul(summary_stride_bytes) else {
        return None;
    };
    let Some(summary_rw) = summary_io.checked_mul(2) else {
        return None;
    };
    let Some(total) = core_io.checked_add(summary_rw) else {
        return None;
    };
    total.checked_add(other_bytes)
}

#[derive(Debug, Error)]
pub enum C2Error {
    #[error("C2 checkpoint validation rejected: {reason}")]
    Validation { reason: &'static str },
    #[error("C2 identity transfer invalid: {reason}")]
    Identity { reason: &'static str },
    #[error("C2 Stage B binding mismatch: {reason}")]
    Binding { reason: &'static str },
    #[error("C2 worker authorization digest or adjacency mismatch")]
    Authorization,
    #[error(transparent)]
    Advice(#[from] AdviceError),
    #[error(transparent)]
    Snapshot(#[from] SnapshotError),
    #[error(transparent)]
    Gpu(#[from] GpuError),
}

/// Safe cut bounds and splice parameters for `cuda.c.validate`.
#[derive(Clone, Copy, Debug)]
pub struct ValidateCutSpec {
    pub checkpoint_count: u64,
    pub interior_count: u64,
    pub cut_row_origin: u64,
    pub cut_tape_origin: u64,
    pub cut_port_origin: u64,
    pub cut_post_origin: u64,
    pub cut_rows_end: u64,
    pub cut_tape_end: u64,
    pub cut_port_end: u64,
    pub cut_post_end: u64,
    pub expected_entry_x32: u64,
    pub expected_exit_x32: u64,
    pub max_segment_rows: u64,
    pub replacement_index: [u32; 2],
    pub replacement_count: u32,
    pub failure_bit: u32,
}

/// Checked device table leases passed to `cuda.c.validate`.
pub struct ValidateCheckpointBuffers<'a> {
    pub source: Option<&'a DeviceTable<u64>>,
    pub replacements: Option<&'a DeviceTable<u64>>,
    pub cores: &'a DeviceTable<u64>,
    pub summaries: Option<&'a DeviceTable<u64>>,
    pub failure_latch: &'a DeviceTable<u32>,
}

fn check_table_bytes(
    ctx: &ProofContext,
    table: &DeviceTable<u64>,
    needed_bytes: u64,
    writable: bool,
    reason: &'static str,
) -> Result<(), C2Error> {
    if !ctx.same_context(&table.ctx) || (writable && table.is_read_only()) {
        return Err(C2Error::Validation { reason });
    }
    let capacity = (table.len() as u64)
        .checked_mul(8)
        .ok_or(C2Error::Validation { reason })?;
    if capacity < needed_bytes {
        return Err(C2Error::Validation { reason });
    }
    if cfg!(feature = "cuda") && table.device().is_null() {
        return Err(C2Error::Validation { reason });
    }
    Ok(())
}

/// Submits device checkpoint validation and core conversion (`cuda.c.validate`)
/// after checking spec invariants, active writer failure-latch binding,
/// non-zero failure mask, lease ownership, writability, non-null device
/// pointers, and exact buffer extents.
pub fn submit_validate_checkpoints(
    ctx: &ProofContext,
    writer: ResidentWriter,
    spec: &ValidateCutSpec,
    buffers: &ValidateCheckpointBuffers<'_>,
) -> Result<(), C2Error> {
    if !writer.active {
        return Err(C2Error::Validation {
            reason: "resident writer is inactive",
        });
    }
    if spec.failure_bit == 0 {
        return Err(C2Error::Validation {
            reason: "failure latch mask must be non-zero",
        });
    }
    if spec.checkpoint_count == 0
        || spec.checkpoint_count as usize > MAX_CHECKPOINTS_PER_CUT
        || spec.max_segment_rows == 0
        || spec.max_segment_rows > PRODUCTION_MAX_SEGMENT_ROWS
        || spec.replacement_count > 2
        || spec
            .interior_count
            .checked_add(u64::from(spec.replacement_count))
            != Some(spec.checkpoint_count)
        || spec.cut_rows_end < spec.cut_row_origin
        || spec.cut_tape_end < spec.cut_tape_origin
        || spec.cut_port_end < spec.cut_port_origin
        || spec.cut_post_end < spec.cut_post_origin
    {
        return Err(C2Error::Validation {
            reason: "checkpoint spec bounds or splice counts invalid",
        });
    }
    for k in 0..spec.replacement_count as usize {
        if u64::from(spec.replacement_index[k]) >= spec.checkpoint_count {
            return Err(C2Error::Validation {
                reason: "replacement index out of checkpoint range",
            });
        }
    }
    if spec.replacement_count == 2 && spec.replacement_index[0] >= spec.replacement_index[1] {
        return Err(C2Error::Validation {
            reason: "replacement indices must be strictly ascending",
        });
    }
    if !ctx.same_context(&buffers.failure_latch.ctx)
        || buffers.failure_latch.is_read_only()
        || buffers.failure_latch.is_empty()
        || (cfg!(feature = "cuda") && buffers.failure_latch.device().is_null())
    {
        return Err(C2Error::Validation {
            reason: "failure latch lease missing, foreign, read-only, or null",
        });
    }
    let latch_offset = buffers
        .failure_latch
        .lease
        .address()
        .checked_sub(ctx.device().arena.addr())
        .ok_or(C2Error::Validation {
            reason: "failure latch lease outside proof arena",
        })? as u64;
    let latch_bytes = (buffers.failure_latch.len() as u64)
        .checked_mul(size_of::<u32>() as u64)
        .ok_or(C2Error::Validation {
            reason: "failure latch byte length overflow",
        })?;
    let latch_end = latch_offset
        .checked_add(latch_bytes)
        .ok_or(C2Error::Validation {
            reason: "failure latch address overflow",
        })?;
    if latch_offset < writer.failure_latch.offset
        || writer.failure_latch.end().is_none_or(|end| latch_end > end)
    {
        return Err(C2Error::Validation {
            reason: "failure latch lease does not match active writer binding",
        });
    }
    let cores_bytes = spec
        .checkpoint_count
        .checked_mul(size_of::<CoreCheckpoint>() as u64)
        .ok_or(C2Error::Validation {
            reason: "core buffer size overflow",
        })?;
    check_table_bytes(
        ctx,
        buffers.cores,
        cores_bytes,
        true,
        "core checkpoint output lease invalid or undersized",
    )?;
    let source_ptr = if spec.interior_count > 0 {
        let source = buffers.source.ok_or(C2Error::Validation {
            reason: "missing interior source checkpoint lease",
        })?;
        let needed = spec
            .interior_count
            .checked_mul(size_of::<SourceCheckpoint>() as u64)
            .ok_or(C2Error::Validation {
                reason: "source buffer size overflow",
            })?;
        check_table_bytes(
            ctx,
            source,
            needed,
            false,
            "source checkpoint lease invalid or undersized",
        )?;
        source.device().cast::<SourceCheckpoint>()
    } else {
        std::ptr::null()
    };
    let replacements_ptr = if spec.replacement_count > 0 {
        let repl = buffers.replacements.ok_or(C2Error::Validation {
            reason: "missing boundary replacement checkpoint lease",
        })?;
        let needed = u64::from(spec.replacement_count)
            .checked_mul(size_of::<SourceCheckpoint>() as u64)
            .ok_or(C2Error::Validation {
                reason: "replacement buffer size overflow",
            })?;
        check_table_bytes(
            ctx,
            repl,
            needed,
            false,
            "replacement checkpoint lease invalid or undersized",
        )?;
        repl.device().cast::<SourceCheckpoint>()
    } else {
        std::ptr::null()
    };
    let summaries_ptr = if let Some(summaries) = buffers.summaries {
        let needed = spec
            .checkpoint_count
            .checked_mul(size_of::<ValidationSummary>() as u64)
            .ok_or(C2Error::Validation {
                reason: "summary buffer size overflow",
            })?;
        check_table_bytes(
            ctx,
            summaries,
            needed,
            true,
            "summary output lease invalid or undersized",
        )?;
        summaries.device_mut().cast::<ValidationSummary>()
    } else {
        std::ptr::null_mut()
    };

    let args = ValidateArgs {
        source: source_ptr,
        replacements: replacements_ptr,
        cores: buffers.cores.device_mut().cast::<CoreCheckpoint>(),
        summaries: summaries_ptr,
        failure_latch: buffers.failure_latch.device_mut().cast::<u32>(),
        checkpoint_count: spec.checkpoint_count,
        interior_count: spec.interior_count,
        cut_row_origin: spec.cut_row_origin,
        cut_tape_origin: spec.cut_tape_origin,
        cut_port_origin: spec.cut_port_origin,
        cut_post_origin: spec.cut_post_origin,
        cut_rows_end: spec.cut_rows_end,
        cut_tape_end: spec.cut_tape_end,
        cut_port_end: spec.cut_port_end,
        cut_post_end: spec.cut_post_end,
        expected_entry_x32: spec.expected_entry_x32,
        expected_exit_x32: spec.expected_exit_x32,
        max_segment_rows: spec.max_segment_rows,
        replacement_index: spec.replacement_index,
        replacement_count: spec.replacement_count,
        failure_bit: spec.failure_bit,
    };

    let mut ordered = Vec::with_capacity(5);
    if let Some(source) = buffers.source {
        if spec.interior_count > 0 {
            ordered.push(source.ordered_fields());
        }
    }
    if let Some(repl) = buffers.replacements {
        if spec.replacement_count > 0 {
            ordered.push(repl.ordered_fields());
        }
    }
    ordered.push(buffers.cores.ordered_fields());
    if let Some(summaries) = buffers.summaries {
        ordered.push(summaries.ordered_fields());
    }
    ordered.push(buffers.failure_latch.ordered_fields());

    let _span = tracing::info_span!("cuda.c.validate").entered();
    ctx.launch("cuda.c.validate", ordered.iter(), |stream| {
        // SAFETY: every non-null device pointer in `args` comes from a checked
        // lease belonging to `ctx` with verified extent and tracked in `ordered`.
        unsafe { bjg_c2_validate_checkpoints((&raw const args).cast::<c_void>(), stream) }
    })?;
    Ok(())
}

/// Submits device outgoing snapshot packing and extent reduction (`cuda.c.pack`).
pub fn submit_pack_snapshot<'a>(
    ctx: &ProofContext,
    args: &PackSnapshotArgs,
    tables: impl Iterator<Item = &'a DeviceTable<F128>> + Clone,
) -> Result<(), C2Error> {
    if args.failure_bit == 0
        || !(5..=31).contains(&args.expected_exponent)
        || args.snapshot_words != 1_u64 << args.expected_exponent
        || (cfg!(feature = "cuda")
            && (args.packed_rows.is_null()
                || args.out_used_words.is_null()
                || args.failure_latch.is_null()
                || (args.ram_words > 0 && args.final_ram.is_null())))
    {
        return Err(C2Error::Validation {
            reason: "snapshot pack exponent, word count, failure mask, or device pointer invalid",
        });
    }
    let _span = tracing::info_span!("cuda.c.pack").entered();
    ctx.launch("cuda.c.pack", tables, |stream| {
        // SAFETY: caller bound `final_ram`, `packed_rows`, `out_used_words`, and `failure_latch`.
        unsafe { bjg_c2_pack_snapshot((&raw const *args).cast::<c_void>(), stream) }
    })?;
    Ok(())
}

/// Submits device genesis advice packing (`cuda.c.advice_pack`).
pub fn submit_pack_advice<'a>(
    ctx: &ProofContext,
    args: &AdvicePackArgs,
    tables: impl Iterator<Item = &'a DeviceTable<F128>> + Clone,
) -> Result<(), C2Error> {
    if args.failure_bit == 0
        || args.byte_length == 0
        || !args.padded_words.is_power_of_two()
        || args.padded_words < 32
        || args.byte_length.div_ceil(8) > args.padded_words
        || (cfg!(feature = "cuda")
            && (args.framed_bytes.is_null()
                || args.packed_rows.is_null()
                || args.failure_latch.is_null()))
    {
        return Err(C2Error::Validation {
            reason: "advice pack byte length, padded word count, failure mask, or device pointer invalid",
        });
    }
    let _span = tracing::info_span!("cuda.c.advice_pack").entered();
    ctx.launch("cuda.c.advice_pack", tables, |stream| {
        // SAFETY: caller bound `framed_bytes`, `packed_rows`, and `failure_latch` to `ctx`.
        unsafe { bjg_c2_pack_advice((&raw const *args).cast::<c_void>(), stream) }
    })?;
    Ok(())
}

#[cfg(all(test, feature = "test-utils"))]
pub fn run_validate_checkpoints_host(
    args: &ValidateArgs,
    production_bound: bool,
) -> Result<(), C2Error> {
    if production_bound
        && (args.checkpoint_count == 0
            || args.checkpoint_count as usize > MAX_CHECKPOINTS_PER_CUT
            || args.max_segment_rows == 0
            || args.max_segment_rows > PRODUCTION_MAX_SEGMENT_ROWS)
    {
        return Err(C2Error::Validation {
            reason: "checkpoint count or max segment rows exceeds production bound",
        });
    }
    // SAFETY: host test supplies valid slices covering all extents in `args`.
    unsafe { bjg_c2_validate_checkpoints_host(args) };
    Ok(())
}

#[cfg(all(test, feature = "test-utils"))]
pub fn run_pack_snapshot_host(args: &PackSnapshotArgs) {
    // SAFETY: host test supplies valid slices covering all extents in `args`.
    unsafe { bjg_c2_pack_snapshot_host(args) };
}

#[cfg(all(test, feature = "test-utils"))]
pub fn run_pack_advice_host(args: &AdvicePackArgs) {
    // SAFETY: host test supplies valid slices covering all extents in `args`.
    unsafe { bjg_c2_pack_advice_host(args) };
}

/// Accounting for identities read back during the first-pass WHIR commit
/// (`device/whir.rs` root download at `tree.end() - 32` and, for Johnson
/// schedules, commit-sample download at `answers`) with zero duplicate Stage B
/// readback.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct IdentityTransferResult {
    pub advice: Option<AdviceIdentity>,
    pub outgoing_snapshot: Option<SnapshotIdentity>,
    pub transferred_bytes: usize,
    pub oracles: usize,
    pub nodes: usize,
    pub waits: usize,
}

impl IdentityTransferResult {
    #[cfg_attr(
        not(test),
        expect(dead_code, reason = "constructed by C2/I3 Stage B completion")
    )]
    pub fn from_committed(
        role: Role,
        advice: Option<AdviceIdentity>,
        outgoing_snapshot: Option<SnapshotIdentity>,
    ) -> Result<Self, C2Error> {
        if role.has_input() && advice.is_some() {
            return Err(C2Error::Identity {
                reason: "imported role cannot commit genesis advice",
            });
        }
        if role.has_output() != outgoing_snapshot.is_some() {
            return Err(C2Error::Identity {
                reason: "outgoing snapshot presence disagrees with cut role",
            });
        }
        let mut transferred_bytes = 0usize;
        let mut oracles = 0usize;
        let mut nodes = 0usize;
        if let Some(id) = &advice {
            let schedule = id.region().schedule()?;
            let samples = schedule.commit_samples();
            if id.commitment().samples.len() != samples {
                return Err(C2Error::Identity {
                    reason: "advice identity sample count disagrees with schedule",
                });
            }
            transferred_bytes += WhirCommitment::canonical_length(&schedule);
            oracles += 1;
            nodes += 1 + usize::from(samples > 0);
        }
        if let Some(id) = outgoing_snapshot {
            let schedule =
                Schedule::snapshot(id.geometry()?.log_rows).map_err(|_| C2Error::Identity {
                    reason: "invalid snapshot schedule",
                })?;
            let samples = schedule.commit_samples();
            let actual = id.samples().map_or(0, |s| s.len());
            if actual != samples {
                return Err(C2Error::Identity {
                    reason: "snapshot identity sample count disagrees with schedule",
                });
            }
            transferred_bytes += WhirCommitment::canonical_length(&schedule);
            oracles += 1;
            nodes += 1 + usize::from(samples > 0);
        }
        Ok(Self {
            advice,
            outgoing_snapshot,
            transferred_bytes,
            oracles,
            nodes,
            waits: nodes,
        })
    }
}

/// Stage B binding reservation verified before emitting any commitment preamble.
/// Binds source generation and complete resident identities (region/n, root,
/// and commit samples) alongside plan and proof generation so stale sources or
/// mismatched roots/samples are rejected.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct StageBBinding {
    pub plan: PlanBinding,
    pub proof_generation: ProofGeneration,
    pub source_generation: u64,
    pub expected_advice: Option<AdviceIdentity>,
    pub expected_outgoing_snapshot: Option<SnapshotIdentity>,
}

impl StageBBinding {
    pub fn verify_completion(
        &self,
        observed_plan: PlanBinding,
        observed_advice_region: Option<AdviceRegion>,
        observed_proof_gen: ProofGeneration,
        observed_source_gen: u64,
        identities: &IdentityTransferResult,
    ) -> Result<(), C2Error> {
        if observed_plan != self.plan
            || observed_proof_gen != self.proof_generation
            || observed_source_gen != self.source_generation
        {
            return Err(C2Error::Binding {
                reason: "plan, proof generation, or source generation changed after Stage A",
            });
        }
        if self.plan.role.has_input() && self.expected_advice.is_some() {
            return Err(C2Error::Binding {
                reason: "imported role cannot bind genesis advice identity",
            });
        }
        if self.expected_advice.as_ref().map(AdviceIdentity::region) != observed_advice_region {
            return Err(C2Error::Binding {
                reason: "advice identity region disagrees with admitted lease",
            });
        }
        if self.plan.role.has_output() != self.expected_outgoing_snapshot.is_some() {
            return Err(C2Error::Binding {
                reason: "outgoing snapshot binding disagrees with cut role",
            });
        }
        if self.plan.role.has_output() != self.plan.snapshot_out_log_words.is_some()
            || self.expected_outgoing_snapshot.map(|id| id.n()) != self.plan.snapshot_out_log_words
        {
            return Err(C2Error::Binding {
                reason: "outgoing snapshot exponent disagrees with admitted plan",
            });
        }
        let valid_waits = if identities.nodes == 0 {
            identities.waits == 0
        } else {
            identities.waits >= 1 && identities.waits <= identities.nodes
        };
        if identities.oracles > MAX_IDENTITY_COPY_NODES
            || identities.nodes > 2 * MAX_IDENTITY_COPY_NODES
            || !valid_waits
        {
            return Err(C2Error::Binding {
                reason: "identity transfer exceeded oracle, span, or completion-wait bounds",
            });
        }
        if self.plan.role == Role::Last
            && (identities.transferred_bytes != 0
                || identities.oracles != 0
                || identities.nodes != 0
                || identities.waits != 0)
        {
            return Err(C2Error::Binding {
                reason: "Role::Last must perform zero identity transfer and zero waits",
            });
        }
        if identities.advice.as_ref() != self.expected_advice.as_ref() {
            return Err(C2Error::Binding {
                reason: "completed advice identity (region, root, or samples) disagrees with Stage B binding",
            });
        }
        if identities.outgoing_snapshot != self.expected_outgoing_snapshot {
            return Err(C2Error::Binding {
                reason: "completed outgoing snapshot identity (n, root, or samples) disagrees with Stage B binding",
            });
        }
        Ok(())
    }
}

/// Computes the 32-byte domain-separated, length-framed SHA3-256 worker
/// authorization digest by calling the single prover owner.
pub fn worker_authorization_digest(
    context: &SnapshotContext,
    generation: u64,
    out: &SnapshotRequest,
    input: &SnapshotRequest,
    seals: &[[u8; 32]; 2],
) -> Result<[u8; 32], C2Error> {
    let digest = prover_worker_authorization_digest(context, generation, out, input, seals)
        .map_err(|_| C2Error::Authorization)?;
    debug_assert_eq!(digest.len() as u64, WORKER_AUTH_BYTES);
    Ok(digest)
}
