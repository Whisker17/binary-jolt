//! Sparse-to-compact Xbigint `router.cycles` producer and parallel `z_link` evaluation.
//!
//! All placed Xbigint classes (`0..C`) and actual class links (`0..K`, `K <= C`) share
//! one [`BigintCyclesLayout`] and one [`BigintCyclesGroup`]. Rounds `0..min(log_t, 4)`
//! scan Z2's cycle-sorted `headers` directly on device; at round `DENSE_ROUND = 4`
//! (`log_t > 4`), the combined 6-source weights scatter into Bank A and one streaming
//! pass over `0..prefix` materializes the 6 shared trace sources (`Inc`, `Rs1`, `Rs2`,
//! `RdPre`, `Advice`, `Imm`, reading `Advice`, pre-lifted `Imm`, and the `r_bit` byte
//! table from native `RouterCycles::image`). Rounds `5..log_t - 1` ping-pong 12 columns
//! between Bank A and Bank B, and terminals reuse native `bjg_router_cycles_endpoint`'s
//! 6 source openings and split `eq(r_3)` table.

use std::ffi::{c_int, c_void};
use std::mem::size_of;
use std::ptr;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};

use binary_jolt_transcript::schedule::Failure;
use binary_jolt_verifier::proof::RouterCycleValues;
use jolt_field::{Zero, F128};

use super::view::ResidentBigintPortView;
use super::{dispatch_kernel, BigintScheduleError, MAX_RECORD_BITS};
use crate::backend::{ResidentCycleAttachment, ResidentCycleKind, ResidentCycleProducer};
use crate::device::ffi::{Handle, Status, SUCCESS};
use crate::device::schedule::ram::ports::history::HistoryIdentity;
use crate::device::schedule::router_cycles::RouterCyclesResident;
use crate::device::schedule::{ProducerStep, ScheduleError};
use crate::device::{DeviceTable, ProofContext, Shape, TableId};
use binary_jolt_prover::stages::hosted::device::{DeviceCompletion, DeviceMemberTerminal};

#[cfg(all(not(feature = "cuda"), not(feature = "test-utils")))]
use crate::device::ffi::ERROR_NO_DEVICE;

pub const DENSE_ROUND: usize = 4;
pub const NUM_SOURCES: usize = 6;
pub const MAX_BIGINT_CLASSES: usize = 32;
const ROUND_THREADS: usize = 128;
pub(crate) const MAX_ROUND_BLOCKS: usize = 4096;
const TERM_BLOCKS: usize = 128;
const CONFIG_HEADER_FIELDS: usize = 16;
const CLASS_DESC_FIELDS: usize = 10;

pub(crate) fn split_eq_fields(bits: usize) -> usize {
    let lo = bits / 2;
    let hi = bits - lo;
    (1usize << lo) + (1usize << hi)
}

fn grid_128(work: usize, cap: usize) -> u32 {
    work.div_ceil(ROUND_THREADS).clamp(1, cap) as u32
}

fn materialize_blocks(stride: usize) -> u32 {
    let pairs = stride >> 1;
    // 4 warps per 128-thread block, 1 warp per pair-block.
    pairs.div_ceil(4).clamp(1, MAX_ROUND_BLOCKS) as u32
}

#[repr(C)]
pub(crate) struct BigintZLinkArgs {
    pub headers: *const u32,
    pub r_bit: *const c_void,
    pub r_link: *const c_void,
    pub reg_alphas: *const c_void,
    pub split_eq: *mut c_void,
    pub partials: *mut c_void,
    pub fault: *mut u32,
    pub out: *mut c_void,
    pub lowest_address: u64,
    pub live: u32,
    pub ports: u32,
    pub words: u32,
    pub record_bits: u32,
    pub log_t: u32,
    pub address_bits: u32,
    pub expected_flavour: u32,
    pub blocks: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct BigintCyclesTraceArgs {
    words: [u64; 4],
    index: u64,
    image: u64,
    image_bytes: u64,
    image_endpoints: u64,
    row_count: u64,
    cycles: u64,
    prefix: u64,
    log_t: u32,
    pad: u32,
}

#[repr(C)]
struct BigintCyclesSetupArgs {
    config: u64,
    split_eq: u64,
    partials: u64,
    fault: u64,
    cyc_coeff_draw: u64,
    link_coeff_draws: [u64; MAX_BIGINT_CLASSES],
    num_classes: u32,
    total_live: u32,
}

#[repr(C)]
struct BigintCyclesValidateArgs {
    config: u64,
    fault: u64,
    num_classes: u32,
    total_live: u32,
    log_t: u32,
    address_bits: u32,
}

#[repr(C)]
struct BigintCyclesSparseArgs {
    trace: BigintCyclesTraceArgs,
    config: u64,
    split_eq: u64,
    partials: u64,
    fault: u64,
    draws: [u64; DENSE_ROUND],
    round: u32,
    num_classes: u32,
    total_live: u32,
    blocks: u32,
}

#[repr(C)]
struct BigintCyclesFinishArgs {
    partials: u64,
    fault: u64,
    out: u64,
    blocks: u32,
    pad: u32,
}

#[repr(C)]
struct BigintCyclesZeroArgs {
    bank: u64,
    stride: u64,
}

#[repr(C)]
struct BigintCyclesScatterArgs {
    config: u64,
    split_eq: u64,
    partials: u64,
    bank: u64,
    fault: u64,
    draws: [u64; DENSE_ROUND],
    stride: u64,
    num_classes: u32,
    total_live: u32,
    log_t: u32,
    pad: u32,
}

#[repr(C)]
struct BigintCyclesMaterializeArgs {
    trace: BigintCyclesTraceArgs,
    bank: u64,
    partials: u64,
    fault: u64,
    draws: [u64; DENSE_ROUND],
    stride: u64,
    blocks: u32,
    pad: u32,
}

#[repr(C)]
struct BigintCyclesDenseArgs {
    read_bank: u64,
    write_bank: u64,
    partials: u64,
    fault: u64,
    challenge: u64,
    read_stride: u64,
    write_stride: u64,
    pairs: u64,
    blocks: u32,
    pad: u32,
}

#[repr(C)]
struct BigintCyclesTerminalArgs {
    config: u64,
    split_eq: u64,
    endpoint: u64,
    partials: u64,
    fault: u64,
    num_classes: u32,
    total_live: u32,
    log_t: u32,
    blocks: u32,
}

#[repr(C)]
struct BigintCyclesCopyArgs {
    config: u64,
    endpoint: u64,
    partials: u64,
    fault: u64,
    out: u64,
    role: u32,
    class_idx: u32,
    first: u32,
    len: u32,
    offset: u32,
    num_classes: u32,
}

const _: () = {
    assert!(size_of::<BigintZLinkArgs>() == 104);
    assert!(size_of::<BigintCyclesTraceArgs>() == 96);
    assert!(size_of::<BigintCyclesSetupArgs>() == 304);
    assert!(size_of::<BigintCyclesValidateArgs>() == 32);
    assert!(size_of::<BigintCyclesSparseArgs>() == 176);
    assert!(size_of::<BigintCyclesFinishArgs>() == 32);
    assert!(size_of::<BigintCyclesZeroArgs>() == 16);
    assert!(size_of::<BigintCyclesScatterArgs>() == 96);
    assert!(size_of::<BigintCyclesMaterializeArgs>() == 168);
    assert!(size_of::<BigintCyclesDenseArgs>() == 72);
    assert!(size_of::<BigintCyclesTerminalArgs>() == 56);
    assert!(size_of::<BigintCyclesCopyArgs>() == 64);
};

fn draw_addr(step: &ProducerStep<'_>, index: usize) -> Result<u64, Failure> {
    let scalar = step.challenge(index).ok_or(Failure::UnsetValue)?;
    let (address, _, _) = step.scalar(scalar)?;
    Ok(address.addr() as u64)
}

#[cfg(feature = "cuda")]
mod raw {
    use super::*;
    extern "C" {
        pub(super) fn bjg_bigint_z_link(args: *const BigintZLinkArgs, stream: Handle) -> Status;
        pub(super) fn bjg_bigint_cycles_setup(
            args: *const BigintCyclesSetupArgs,
            stream: Handle,
        ) -> Status;
        pub(super) fn bjg_bigint_cycles_validate(
            args: *const BigintCyclesValidateArgs,
            stream: Handle,
        ) -> Status;
        pub(super) fn bjg_bigint_cycles_sparse_round(
            args: *const BigintCyclesSparseArgs,
            stream: Handle,
        ) -> Status;
        pub(super) fn bjg_bigint_cycles_finish(
            args: *const BigintCyclesFinishArgs,
            stream: Handle,
        ) -> Status;
        pub(super) fn bjg_bigint_cycles_zero_weights(
            args: *const BigintCyclesZeroArgs,
            stream: Handle,
        ) -> Status;
        pub(super) fn bjg_bigint_cycles_scatter_weights(
            args: *const BigintCyclesScatterArgs,
            stream: Handle,
        ) -> Status;
        pub(super) fn bjg_bigint_cycles_materialize_round(
            args: *const BigintCyclesMaterializeArgs,
            stream: Handle,
        ) -> Status;
        pub(super) fn bjg_bigint_cycles_dense_round(
            args: *const BigintCyclesDenseArgs,
            stream: Handle,
        ) -> Status;
        pub(super) fn bjg_bigint_cycles_terminal_sparse(
            args: *const BigintCyclesTerminalArgs,
            stream: Handle,
        ) -> Status;
        pub(super) fn bjg_bigint_cycles_terminal_copy(
            args: *const BigintCyclesCopyArgs,
            stream: Handle,
        ) -> Status;
    }
}

#[cfg(all(not(feature = "cuda"), feature = "test-utils"))]
mod host_raw {
    use super::*;
    extern "C" {
        pub(super) fn bjc_bigint_z_link_host(args: *const BigintZLinkArgs) -> Status;
        pub(super) fn bjc_bigint_cycles_setup_host(args: *const BigintCyclesSetupArgs) -> Status;
        pub(super) fn bjc_bigint_cycles_validate_host(
            args: *const BigintCyclesValidateArgs,
        ) -> Status;
        pub(super) fn bjc_bigint_cycles_sparse_round_host(
            args: *const BigintCyclesSparseArgs,
        ) -> Status;
        pub(super) fn bjc_bigint_cycles_finish_host(args: *const BigintCyclesFinishArgs) -> Status;
        pub(super) fn bjc_bigint_cycles_zero_weights_host(
            args: *const BigintCyclesZeroArgs,
        ) -> Status;
        pub(super) fn bjc_bigint_cycles_scatter_weights_host(
            args: *const BigintCyclesScatterArgs,
        ) -> Status;
        pub(super) fn bjc_bigint_cycles_materialize_round_host(
            args: *const BigintCyclesMaterializeArgs,
        ) -> Status;
        pub(super) fn bjc_bigint_cycles_dense_round_host(
            args: *const BigintCyclesDenseArgs,
        ) -> Status;
        pub(super) fn bjc_bigint_cycles_terminal_sparse_host(
            args: *const BigintCyclesTerminalArgs,
        ) -> Status;
        pub(super) fn bjc_bigint_cycles_terminal_copy_host(
            args: *const BigintCyclesCopyArgs,
        ) -> Status;
    }
}

macro_rules! define_cycle_launcher {
    ($fn_name:ident, $args:ty, $cuda_sym:ident, $host_sym:ident, $label:literal) => {
        /// # Safety
        /// Every address in `args` must reference live device (or host-backed test) memory of the
        /// validated lengths for the duration of the launch.
        unsafe fn $fn_name(args: &$args, stream: Handle) -> Status {
            #[cfg(feature = "cuda")]
            {
                crate::device::telemetry::called($label);
                // SAFETY: forwarded from caller's contract.
                unsafe { raw::$cuda_sym(args, stream) }
            }
            #[cfg(all(not(feature = "cuda"), feature = "test-utils"))]
            {
                let _ = stream;
                crate::device::telemetry::called($label);
                // SAFETY: forwarded from caller's contract on host-backed test arena.
                unsafe { host_raw::$host_sym(args) }
            }
            #[cfg(all(not(feature = "cuda"), not(feature = "test-utils")))]
            {
                let _ = (args, stream);
                ERROR_NO_DEVICE
            }
        }
    };
}

define_cycle_launcher!(
    launch_z_link,
    BigintZLinkArgs,
    bjg_bigint_z_link,
    bjc_bigint_z_link_host,
    "bjg_bigint_z_link"
);
define_cycle_launcher!(
    launch_setup,
    BigintCyclesSetupArgs,
    bjg_bigint_cycles_setup,
    bjc_bigint_cycles_setup_host,
    "bjg_bigint_cycles_setup"
);
define_cycle_launcher!(
    launch_validate,
    BigintCyclesValidateArgs,
    bjg_bigint_cycles_validate,
    bjc_bigint_cycles_validate_host,
    "bjg_bigint_cycles_validate"
);
define_cycle_launcher!(
    launch_sparse_round,
    BigintCyclesSparseArgs,
    bjg_bigint_cycles_sparse_round,
    bjc_bigint_cycles_sparse_round_host,
    "bjg_bigint_cycles_sparse_round"
);
define_cycle_launcher!(
    launch_finish,
    BigintCyclesFinishArgs,
    bjg_bigint_cycles_finish,
    bjc_bigint_cycles_finish_host,
    "bjg_bigint_cycles_finish"
);
define_cycle_launcher!(
    launch_zero_weights,
    BigintCyclesZeroArgs,
    bjg_bigint_cycles_zero_weights,
    bjc_bigint_cycles_zero_weights_host,
    "bjg_bigint_cycles_zero_weights"
);
define_cycle_launcher!(
    launch_scatter_weights,
    BigintCyclesScatterArgs,
    bjg_bigint_cycles_scatter_weights,
    bjc_bigint_cycles_scatter_weights_host,
    "bjg_bigint_cycles_scatter_weights"
);
define_cycle_launcher!(
    launch_materialize_round,
    BigintCyclesMaterializeArgs,
    bjg_bigint_cycles_materialize_round,
    bjc_bigint_cycles_materialize_round_host,
    "bjg_bigint_cycles_materialize_round"
);
define_cycle_launcher!(
    launch_dense_round,
    BigintCyclesDenseArgs,
    bjg_bigint_cycles_dense_round,
    bjc_bigint_cycles_dense_round_host,
    "bjg_bigint_cycles_dense_round"
);
define_cycle_launcher!(
    launch_terminal_sparse,
    BigintCyclesTerminalArgs,
    bjg_bigint_cycles_terminal_sparse,
    bjc_bigint_cycles_terminal_sparse_host,
    "bjg_bigint_cycles_terminal_sparse"
);
define_cycle_launcher!(
    launch_terminal_copy,
    BigintCyclesCopyArgs,
    bjg_bigint_cycles_terminal_copy,
    bjc_bigint_cycles_terminal_copy_host,
    "bjg_bigint_cycles_terminal_copy"
);

/// Shared compact device layout for all resident Xbigint members in `router.cycles`.
#[derive(Clone, Copy, Debug)]
pub struct BigintCyclesLayout {
    pub banks: [TableId<F128>; 2],
    pub split_eq: TableId<F128>,
    pub partials: TableId<F128>,
    pub config: TableId<F128>,
    pub fault: TableId<u32>,
    pub log_t: usize,
    pub num_classes: usize,
    pub bank_a_stride: usize,
    pub bank_b_stride: usize,
    pub split_eq_fields: usize,
    pub partials_fields: usize,
    pub config_fields: usize,
}

impl BigintCyclesLayout {
    pub(crate) fn partials_fields(num_classes: usize) -> usize {
        MAX_ROUND_BLOCKS * 3 + TERM_BLOCKS * 3 * num_classes + 3 * num_classes + 6 * num_classes
    }

    /// Declares one shared 12-column dense bank at `DENSE_ROUND = 4` plus compact
    /// split-eq, partials, config, and fault tables for `class_specs`
    /// (`(record_bits, has_link)` per placed class).
    pub fn declare(
        shape: &mut Shape,
        log_t: usize,
        class_specs: &[(usize, bool)],
        stage: u32,
    ) -> Result<Self, ScheduleError> {
        let num_classes = class_specs.len();
        if log_t == 0
            || log_t > MAX_RECORD_BITS
            || num_classes == 0
            || num_classes > MAX_BIGINT_CLASSES
        {
            return Err(ScheduleError::at(0, Failure::TableShape));
        }
        let bank_a_stride = 1usize
            .checked_shl(
                u32::try_from(log_t.saturating_sub(DENSE_ROUND))
                    .map_err(|_| ScheduleError::at(0, Failure::TableShape))?,
            )
            .ok_or_else(|| ScheduleError::at(0, Failure::TableShape))?;
        let bank_b_stride = (bank_a_stride / 2).max(1);
        let bank_a_fields = (2 * NUM_SOURCES)
            .checked_mul(bank_a_stride)
            .ok_or_else(|| ScheduleError::at(0, Failure::TableShape))?;
        let bank_b_fields = (2 * NUM_SOURCES)
            .checked_mul(bank_b_stride)
            .ok_or_else(|| ScheduleError::at(0, Failure::TableShape))?;

        let mut split_eq_len = 0usize;
        let mut point_fields = 0usize;
        for &(record_bits, has_link) in class_specs {
            if record_bits > MAX_RECORD_BITS {
                return Err(ScheduleError::at(0, Failure::TableShape));
            }
            let mult = 1 + usize::from(has_link);
            split_eq_len = split_eq_len
                .checked_add(mult * split_eq_fields(record_bits))
                .ok_or_else(|| ScheduleError::at(0, Failure::TableShape))?;
            point_fields = point_fields
                .checked_add(mult * record_bits.max(1))
                .ok_or_else(|| ScheduleError::at(0, Failure::TableShape))?;
        }
        let split_eq_len = split_eq_len.max(1);
        let partials_len = Self::partials_fields(num_classes);
        let config_len = CONFIG_HEADER_FIELDS + CLASS_DESC_FIELDS * num_classes + point_fields;

        let range = stage..=stage;
        Ok(Self {
            banks: [
                shape.table::<F128>(bank_a_fields, range.clone())?,
                shape.table::<F128>(bank_b_fields, range.clone())?,
            ],
            split_eq: shape.table::<F128>(split_eq_len, range.clone())?,
            partials: shape.table::<F128>(partials_len, range.clone())?,
            config: shape.table::<F128>(config_len, range.clone())?,
            fault: shape.table::<u32>(2, range)?,
            log_t,
            num_classes,
            bank_a_stride,
            bank_b_stride,
            split_eq_fields: split_eq_len,
            partials_fields: partials_len,
            config_fields: config_len,
        })
    }

    /// Total declared bytes for this shared Xbigint cycle layout.
    pub fn total_bytes(&self) -> usize {
        let f128_fields = 2 * NUM_SOURCES * (self.bank_a_stride + self.bank_b_stride)
            + self.split_eq_fields
            + self.partials_fields
            + self.config_fields;
        f128_fields * size_of::<F128>() + 2 * size_of::<u32>()
    }
}

/// Host metadata for one placed Xbigint class staged into [`BigintCyclesGroup`].
#[derive(Clone, Debug)]
pub(crate) struct StagedClassSpec {
    pub view: ResidentBigintPortView,
    pub family_id: usize,
    pub tau: Vec<F128>,
    pub s_adv: F128,
    pub s_imm: F128,
    pub link: Option<StagedClassLinkSpec>,
}

#[derive(Clone, Debug)]
pub(crate) struct StagedClassLinkSpec {
    pub r_link: Vec<F128>,
    pub alpha_inc: F128,
    pub reg_alphas: Vec<F128>,
    /// Bit 0 = Rs1, Bit 1 = Rs2, Bit 2 = RdPre.
    pub reg_mask: u8,
    pub wire_fields: usize,
}

#[derive(Clone, Debug)]
struct ClassLinkHostMeta {
    alpha_inc: F128,
    reg_alphas: Vec<F128>,
}

#[derive(Clone, Copy, Debug)]
struct BoundDraws {
    cyc_draw: Option<usize>,
    link_draws: [Option<usize>; MAX_BIGINT_CLASSES],
}

/// Shared coordinator for all resident Xbigint members in one `router.cycles` batch.
pub(crate) struct BigintCyclesGroup {
    log_t: usize,
    num_classes: usize,
    total_live: usize,
    address_bits: u32,
    bank_a_stride: usize,
    banks: [DeviceTable<F128>; 2],
    split_eq: DeviceTable<F128>,
    partials: DeviceTable<F128>,
    config: DeviceTable<F128>,
    fault: DeviceTable<u32>,
    fault_ordered: DeviceTable<F128>,
    header_tables: Vec<DeviceTable<F128>>,
    alpha_adv: F128,
    alpha_imm: F128,
    class_links: Vec<Option<ClassLinkHostMeta>>,
    has_cycle_join: bool,
    bound_draws: Mutex<BoundDraws>,
    terminal_done: AtomicBool,
}

impl BigintCyclesGroup {
    pub(crate) fn stage(
        ctx: &ProofContext,
        layout: &BigintCyclesLayout,
        classes: &[StagedClassSpec],
        alpha_adv: F128,
        alpha_imm: F128,
        has_cycle_join: bool,
        admitted: &[(ResidentCycleKind, usize)],
    ) -> Result<Vec<ResidentCycleAttachment>, BigintScheduleError> {
        let (group, roles) = Self::stage_group(
            ctx,
            layout,
            classes,
            alpha_adv,
            alpha_imm,
            has_cycle_join,
            admitted,
        )?;
        let last_idx = admitted.len().saturating_sub(1);
        Ok(admitted
            .iter()
            .zip(roles)
            .enumerate()
            .map(|(idx, (&(kind, _), role))| ResidentCycleAttachment {
                kind,
                producer: Arc::new(ResidentBigintCycleMember {
                    group: Arc::clone(&group),
                    role,
                    is_leader: idx == last_idx,
                }),
            })
            .collect())
    }

    fn stage_group(
        ctx: &ProofContext,
        layout: &BigintCyclesLayout,
        classes: &[StagedClassSpec],
        alpha_adv: F128,
        alpha_imm: F128,
        has_cycle_join: bool,
        admitted: &[(ResidentCycleKind, usize)],
    ) -> Result<(Arc<Self>, Vec<ResidentCycleRole>), BigintScheduleError> {
        let num_classes = classes.len();
        if num_classes == 0 || num_classes != layout.num_classes || num_classes > MAX_BIGINT_CLASSES
        {
            return Err(BigintScheduleError::Shape(
                "bigint cycles class count disagrees with layout",
            ));
        }
        let log_t = layout.log_t;
        let address_bits = classes[0].view.identity().address_bits;

        let mut total_live = 0usize;
        let mut eq_cursor = 0usize;
        let mut pt_cursor = CONFIG_HEADER_FIELDS + CLASS_DESC_FIELDS * num_classes;
        let mut config_host = vec![F128::zero(); layout.config_fields];
        config_host[0] = alpha_adv;
        config_host[1] = alpha_imm;

        let mut header_tables = Vec::new();
        let mut class_links = Vec::with_capacity(num_classes);

        for (c, spec) in classes.iter().enumerate() {
            let live = spec.view.live();
            let record_bits = spec.view.record_log();
            let has_link = spec.link.is_some();
            if spec.view.identity().log_t != log_t as u32
                || spec.view.identity().address_bits != address_bits
                || record_bits > MAX_RECORD_BITS
            {
                return Err(BigintScheduleError::Shape(
                    "bigint class identity or record_log disagrees with cycles layout",
                ));
            }
            if spec.tau.len() != record_bits {
                return Err(BigintScheduleError::Shape(
                    "tau length disagrees with record_log",
                ));
            }
            if let Some(link) = &spec.link {
                if link.r_link.len() != record_bits {
                    return Err(BigintScheduleError::Shape(
                        "r_link length disagrees with record_log",
                    ));
                }
            }
            if live > 0 {
                header_tables.push(spec.view.headers().ordered_fields());
            }

            let tau_off = pt_cursor;
            for (i, &val) in spec.tau.iter().enumerate() {
                if tau_off + i >= config_host.len() {
                    return Err(BigintScheduleError::Shape("config buffer overflow"));
                }
                config_host[tau_off + i] = val;
            }
            pt_cursor += record_bits.max(1);

            let eq_tau_off = eq_cursor;
            eq_cursor += split_eq_fields(record_bits);

            let (r_link_off, eq_link_off, reg_mask, a_inc, a_rs1, a_rs2, a_rd) =
                if let Some(link) = &spec.link {
                    let off = pt_cursor;
                    for (i, &val) in link.r_link.iter().enumerate() {
                        if off + i >= config_host.len() {
                            return Err(BigintScheduleError::Shape("config buffer overflow"));
                        }
                        config_host[off + i] = val;
                    }
                    pt_cursor += record_bits.max(1);
                    let eq_off = eq_cursor;
                    eq_cursor += split_eq_fields(record_bits);

                    let mut regs_iter = link.reg_alphas.iter().copied();
                    let a_rs1 = if link.reg_mask & 1 != 0 {
                        regs_iter.next().unwrap_or_else(F128::zero)
                    } else {
                        F128::zero()
                    };
                    let a_rs2 = if link.reg_mask & 2 != 0 {
                        regs_iter.next().unwrap_or_else(F128::zero)
                    } else {
                        F128::zero()
                    };
                    let a_rd = if link.reg_mask & 4 != 0 {
                        regs_iter.next().unwrap_or_else(F128::zero)
                    } else {
                        F128::zero()
                    };
                    class_links.push(Some(ClassLinkHostMeta {
                        alpha_inc: link.alpha_inc,
                        reg_alphas: link.reg_alphas.clone(),
                    }));
                    (
                        off,
                        eq_off,
                        link.reg_mask,
                        link.alpha_inc,
                        a_rs1,
                        a_rs2,
                        a_rd,
                    )
                } else {
                    class_links.push(None);
                    (
                        0,
                        0,
                        0,
                        F128::zero(),
                        F128::zero(),
                        F128::zero(),
                        F128::zero(),
                    )
                };

            let desc = CONFIG_HEADER_FIELDS + c * CLASS_DESC_FIELDS;
            let headers_ptr = if live > 0 {
                spec.view.headers().device().addr() as u64
            } else {
                0
            };
            config_host[desc] = pack_u64(headers_ptr, (live as u64) | ((record_bits as u64) << 32));
            let f1_lo = (spec.view.port_count() as u64)
                | ((spec.view.words() as u64) << 16)
                | (u64::from(spec.view.flavour().index()) << 32)
                | (u64::from(reg_mask) << 40)
                | (u64::from(u8::from(has_link)) << 48);
            config_host[desc + 1] = pack_u64(f1_lo, total_live as u64);
            config_host[desc + 2] = pack_u64(
                (r_link_off as u64) | ((tau_off as u64) << 32),
                (eq_link_off as u64) | ((eq_tau_off as u64) << 32),
            );
            config_host[desc + 3] = a_inc;
            config_host[desc + 4] = a_rs1;
            config_host[desc + 5] = a_rs2;
            config_host[desc + 6] = a_rd;
            config_host[desc + 7] = spec.s_adv;
            config_host[desc + 8] = spec.s_imm;
            config_host[desc + 9] = F128::zero();

            total_live = total_live
                .checked_add(live)
                .ok_or(BigintScheduleError::Shape("total_live overflow"))?;
        }
        if eq_cursor > layout.split_eq_fields || pt_cursor > layout.config_fields {
            return Err(BigintScheduleError::Shape(
                "bigint cycles staging exceeds declared layout capacity",
            ));
        }
        config_host[2] = pack_u64(
            (num_classes as u64) | ((total_live as u64) << 32),
            (log_t as u64) | (u64::from(address_bits) << 32),
        );

        let bank_a = ctx.reserve(layout.banks[0], 2 * NUM_SOURCES * layout.bank_a_stride)?;
        let bank_b = ctx.reserve(layout.banks[1], 2 * NUM_SOURCES * layout.bank_b_stride)?;
        let split_eq = ctx.reserve(layout.split_eq, layout.split_eq_fields)?;
        let partials = ctx.reserve(layout.partials, layout.partials_fields)?;
        let config = DeviceTable::from_host(ctx, layout.config, &config_host)?.into_read_only();
        let fault = DeviceTable::from_host(ctx, layout.fault, &[0u32, 0u32])?;
        let fault_ordered = fault.ordered_fields();

        let group = Arc::new(Self {
            log_t,
            num_classes,
            total_live,
            address_bits,
            bank_a_stride: layout.bank_a_stride,
            banks: [bank_a, bank_b],
            split_eq,
            partials,
            config,
            fault,
            fault_ordered,
            header_tables,
            alpha_adv,
            alpha_imm,
            class_links,
            has_cycle_join,
            bound_draws: Mutex::new(BoundDraws {
                cyc_draw: None,
                link_draws: [None; MAX_BIGINT_CLASSES],
            }),
            terminal_done: AtomicBool::new(false),
        });

        let mut roles = Vec::with_capacity(admitted.len());
        for &(kind, wire_fields) in admitted {
            let role = match kind {
                ResidentCycleKind::PortLink { family_id, .. } => {
                    let class_idx = classes
                        .iter()
                        .position(|c| c.family_id == family_id && c.link.is_some())
                        .ok_or(BigintScheduleError::Shape(
                            "port link family missing from staged bigint classes",
                        ))?;
                    let expected_wire = classes[class_idx]
                        .link
                        .as_ref()
                        .map_or(0, |l| l.wire_fields);
                    if wire_fields != expected_wire {
                        return Err(BigintScheduleError::Shape(
                            "port link wire fields disagree with staged class",
                        ));
                    }
                    ResidentCycleRole::ClassLink {
                        class_idx,
                        wire_fields,
                    }
                }
                ResidentCycleKind::BigintCycle {
                    ported_classes,
                    sends_scalar_cells,
                    ..
                } => {
                    if sends_scalar_cells
                        || ported_classes != num_classes
                        || wire_fields != 3 * num_classes + 1
                    {
                        return Err(BigintScheduleError::Shape(
                            "bigint cycle attachment shape mismatch",
                        ));
                    }
                    ResidentCycleRole::BigintCycle { wire_fields }
                }
            };
            roles.push(role);
        }
        Ok((group, roles))
    }

    /// Binds one member's schedule coefficient draw slot from `RouterCyclesPlan::coefficient_draw`.
    fn bind_draw(&self, role: ResidentCycleRole, draw_slot: usize) -> Result<(), Failure> {
        let mut guard = self.bound_draws.lock().map_err(|_| Failure::TableShape)?;
        match role {
            ResidentCycleRole::ClassLink { class_idx, .. } => {
                if class_idx >= self.num_classes {
                    return Err(Failure::TableShape);
                }
                guard.link_draws[class_idx] = Some(draw_slot);
            }
            ResidentCycleRole::BigintCycle { .. } => {
                guard.cyc_draw = Some(draw_slot);
            }
        }
        Ok(())
    }

    fn reset_run_state(&self) {
        self.terminal_done.store(false, Ordering::Release);
    }

    /// Reads the 4-byte device fault latch (via `ProofContext::host_copy` on an already-drained
    /// stream immediately after `run_hosted`, before `receipt` writes proof bytes).
    pub(crate) fn check_fault(&self) -> Result<(), ScheduleError> {
        let values = self.fault.to_host()?;
        if values.first().copied().unwrap_or(1) != 0 {
            return Err(ScheduleError::at(0, Failure::TableShape));
        }
        Ok(())
    }

    fn trace_args(&self, resident: RouterCyclesResident) -> Result<BigintCyclesTraceArgs, Failure> {
        // TraceLayout order: Rs1=0, Rs2=1, RdPre=2, Inc=5.
        if resident.word_count <= 5
            || resident.image == 0
            || resident.cycles != (1usize << self.log_t)
            || resident.prefix == 0
            || !resident.prefix.is_power_of_two()
            || resident.prefix > resident.cycles
        {
            return Err(Failure::TableShape);
        }
        Ok(BigintCyclesTraceArgs {
            words: [
                resident.words[5], // Inc
                resident.words[0], // Rs1
                resident.words[1], // Rs2
                resident.words[2], // RdPre
            ],
            index: resident.index,
            image: resident.image,
            image_bytes: resident.image_bytes,
            image_endpoints: resident.image_endpoints,
            row_count: resident.row_count,
            cycles: resident.cycles as u64,
            prefix: resident.prefix as u64,
            log_t: self.log_t as u32,
            pad: 0,
        })
    }

    fn enqueue_group_round(
        &self,
        step: &ProducerStep<'_>,
        resident: RouterCyclesResident,
        round: usize,
        first_round_draw: usize,
    ) -> Result<c_int, Failure> {
        let (out, stream) = step.destination();
        self.enqueue_group_round_with(
            out,
            stream,
            |table| Ok(step.input(table)?.addr() as u64),
            |index| draw_addr(step, index),
            resident,
            round,
            first_round_draw,
        )
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "shared round dispatch over device tables, draws, trace view, and round index"
    )]
    fn enqueue_group_round_with(
        &self,
        out: Handle,
        stream: Handle,
        table_addr: impl Fn(&DeviceTable<F128>) -> Result<u64, Failure>,
        draw_ptr: impl Fn(usize) -> Result<u64, Failure>,
        resident: RouterCyclesResident,
        round: usize,
        first_round_draw: usize,
    ) -> Result<c_int, Failure> {
        let config_addr = table_addr(&self.config)?;
        let split_eq_addr = table_addr(&self.split_eq)?;
        let partials_addr = table_addr(&self.partials)?;
        let fault_addr = table_addr(&self.fault_ordered)?;

        if round == 0 {
            self.reset_run_state();
            let bound = *self.bound_draws.lock().map_err(|_| Failure::TableShape)?;
            let mut link_coeff_draws = [0u64; MAX_BIGINT_CLASSES];
            for (c, meta) in self.class_links.iter().enumerate() {
                if meta.is_some() {
                    let slot = bound.link_draws[c].ok_or(Failure::ClaimShape)?;
                    link_coeff_draws[c] = draw_ptr(slot)?;
                }
            }
            let cyc_coeff_draw = if self.has_cycle_join {
                let slot = bound.cyc_draw.ok_or(Failure::ClaimShape)?;
                draw_ptr(slot)?
            } else {
                0
            };
            let setup_args = BigintCyclesSetupArgs {
                config: config_addr,
                split_eq: split_eq_addr,
                partials: partials_addr,
                fault: fault_addr,
                cyc_coeff_draw,
                link_coeff_draws,
                num_classes: self.num_classes as u32,
                total_live: self.total_live as u32,
            };
            // SAFETY: all tables are registered in `step` and live for the batch.
            let status = unsafe { launch_setup(&setup_args, stream) };
            if status != SUCCESS {
                return Ok(status);
            }
            if self.total_live > 0 {
                let val_args = BigintCyclesValidateArgs {
                    config: config_addr,
                    fault: fault_addr,
                    num_classes: self.num_classes as u32,
                    total_live: self.total_live as u32,
                    log_t: self.log_t as u32,
                    address_bits: self.address_bits,
                };
                // SAFETY: all headers and tables remain leased for the batch.
                let status = unsafe { launch_validate(&val_args, stream) };
                if status != SUCCESS {
                    return Ok(status);
                }
            }
        }

        if self.total_live == 0 {
            return Ok(SUCCESS);
        }

        if round < DENSE_ROUND {
            let mut draws = [0u64; DENSE_ROUND];
            for (i, dst) in draws.iter_mut().take(round).enumerate() {
                *dst = draw_ptr(first_round_draw + i)?;
            }
            let blocks = grid_128(self.total_live, MAX_ROUND_BLOCKS);
            let sparse_args = BigintCyclesSparseArgs {
                trace: self.trace_args(resident)?,
                config: config_addr,
                split_eq: split_eq_addr,
                partials: partials_addr,
                fault: fault_addr,
                draws,
                round: round as u32,
                num_classes: self.num_classes as u32,
                total_live: self.total_live as u32,
                blocks,
            };
            // SAFETY: trace and group tables are leased on `stream`.
            let status = unsafe { launch_sparse_round(&sparse_args, stream) };
            if status != SUCCESS {
                return Ok(status);
            }
            let finish_args = BigintCyclesFinishArgs {
                partials: partials_addr,
                fault: fault_addr,
                out: out.addr() as u64,
                blocks,
                pad: 0,
            };
            // SAFETY: partials and out remain leased on `stream`.
            return Ok(unsafe { launch_finish(&finish_args, stream) });
        }

        let bank_a_addr = table_addr(&self.banks[0])?;
        if round == DENSE_ROUND {
            let stride = self.bank_a_stride as u64;
            let zero_args = BigintCyclesZeroArgs {
                bank: bank_a_addr,
                stride,
            };
            // SAFETY: ordered on `stream` before scatter_weights.
            let status = unsafe { launch_zero_weights(&zero_args, stream) };
            if status != SUCCESS {
                return Ok(status);
            }
            let mut draws = [0u64; DENSE_ROUND];
            for (i, dst) in draws.iter_mut().enumerate() {
                *dst = draw_ptr(first_round_draw + i)?;
            }
            if self.total_live > 0 {
                let scatter_args = BigintCyclesScatterArgs {
                    config: config_addr,
                    split_eq: split_eq_addr,
                    partials: partials_addr,
                    bank: bank_a_addr,
                    fault: fault_addr,
                    draws,
                    stride,
                    num_classes: self.num_classes as u32,
                    total_live: self.total_live as u32,
                    log_t: self.log_t as u32,
                    pad: 0,
                };
                // SAFETY: ordered on `stream` after zero_weights and before materialize_round.
                let status = unsafe { launch_scatter_weights(&scatter_args, stream) };
                if status != SUCCESS {
                    return Ok(status);
                }
            }
            let blocks = materialize_blocks(self.bank_a_stride);
            let mat_args = BigintCyclesMaterializeArgs {
                trace: self.trace_args(resident)?,
                bank: bank_a_addr,
                partials: partials_addr,
                fault: fault_addr,
                draws,
                stride,
                blocks,
                pad: 0,
            };
            // SAFETY: ordered on `stream` after scatter_weights.
            let status = unsafe { launch_materialize_round(&mat_args, stream) };
            if status != SUCCESS {
                return Ok(status);
            }
            let finish_args = BigintCyclesFinishArgs {
                partials: partials_addr,
                fault: fault_addr,
                out: out.addr() as u64,
                blocks,
                pad: 0,
            };
            // SAFETY: partials and out remain leased on `stream`.
            return Ok(unsafe { launch_finish(&finish_args, stream) });
        }

        let read_idx = (round - DENSE_ROUND - 1) % 2;
        let write_idx = (round - DENSE_ROUND) % 2;
        let read_bank = table_addr(&self.banks[read_idx])?;
        let write_bank = table_addr(&self.banks[write_idx])?;
        let read_stride = 1usize << (self.log_t - (round - 1));
        let write_stride = read_stride >> 1;
        let pairs = write_stride >> 1;
        let blocks = grid_128(pairs, MAX_ROUND_BLOCKS);
        let challenge = draw_ptr(first_round_draw + round - 1)?;
        let dense_args = BigintCyclesDenseArgs {
            read_bank,
            write_bank,
            partials: partials_addr,
            fault: fault_addr,
            challenge,
            read_stride: read_stride as u64,
            write_stride: write_stride as u64,
            pairs: pairs as u64,
            blocks,
            pad: 0,
        };
        // SAFETY: banks, partials, and challenge remain leased on `stream`.
        let status = unsafe { launch_dense_round(&dense_args, stream) };
        if status != SUCCESS {
            return Ok(status);
        }
        let finish_args = BigintCyclesFinishArgs {
            partials: partials_addr,
            fault: fault_addr,
            out: out.addr() as u64,
            blocks,
            pad: 0,
        };
        // SAFETY: partials and out remain leased on `stream`.
        Ok(unsafe { launch_finish(&finish_args, stream) })
    }

    fn enqueue_member_terminal(
        &self,
        role: ResidentCycleRole,
        step: &ProducerStep<'_>,
        resident: RouterCyclesResident,
        first: usize,
        len: usize,
        offset: usize,
    ) -> Result<c_int, Failure> {
        let (out, stream) = step.destination();
        self.enqueue_member_terminal_with(
            role,
            out,
            stream,
            |table| Ok(step.input(table)?.addr() as u64),
            resident,
            first,
            len,
            offset,
        )
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "shared terminal dispatch over device tables, trace endpoint, and output slice"
    )]
    fn enqueue_member_terminal_with(
        &self,
        role: ResidentCycleRole,
        out: Handle,
        stream: Handle,
        table_addr: impl Fn(&DeviceTable<F128>) -> Result<u64, Failure>,
        resident: RouterCyclesResident,
        first: usize,
        len: usize,
        offset: usize,
    ) -> Result<c_int, Failure> {
        if resident.endpoint == 0 {
            return Err(Failure::TableShape);
        }
        let config_addr = table_addr(&self.config)?;
        let split_eq_addr = table_addr(&self.split_eq)?;
        let partials_addr = table_addr(&self.partials)?;
        let fault_addr = table_addr(&self.fault_ordered)?;

        if !self.terminal_done.swap(true, Ordering::AcqRel) && self.total_live > 0 {
            let term_args = BigintCyclesTerminalArgs {
                config: config_addr,
                split_eq: split_eq_addr,
                endpoint: resident.endpoint,
                partials: partials_addr,
                fault: fault_addr,
                num_classes: self.num_classes as u32,
                total_live: self.total_live as u32,
                log_t: self.log_t as u32,
                blocks: grid_128(self.total_live, TERM_BLOCKS),
            };
            // SAFETY: native endpoint already populated `endpoint[SCANNED_FIELDS..]`.
            let status = unsafe { launch_terminal_sparse(&term_args, stream) };
            if status != SUCCESS {
                return Ok(status);
            }
        }

        let (role_code, class_idx) = match role {
            ResidentCycleRole::ClassLink { class_idx, .. } => (0u32, class_idx as u32),
            ResidentCycleRole::BigintCycle { .. } => (1u32, 0u32),
        };
        let copy_args = BigintCyclesCopyArgs {
            config: config_addr,
            endpoint: resident.endpoint,
            partials: partials_addr,
            fault: fault_addr,
            out: out.addr() as u64,
            role: role_code,
            class_idx,
            first: first as u32,
            len: len as u32,
            offset: offset as u32,
            num_classes: self.num_classes as u32,
        };
        // SAFETY: terminal_cache and endpoint remain leased on `stream`.
        Ok(unsafe { launch_terminal_copy(&copy_args, stream) })
    }
}

#[derive(Clone, Copy, Debug)]
enum ResidentCycleRole {
    ClassLink {
        class_idx: usize,
        wire_fields: usize,
    },
    BigintCycle {
        wire_fields: usize,
    },
}

struct ResidentBigintCycleMember {
    group: Arc<BigintCyclesGroup>,
    role: ResidentCycleRole,
    is_leader: bool,
}

impl ResidentCycleProducer for ResidentBigintCycleMember {
    fn wire_fields(&self) -> usize {
        match self.role {
            ResidentCycleRole::ClassLink { wire_fields, .. }
            | ResidentCycleRole::BigintCycle { wire_fields } => wire_fields,
        }
    }

    fn bind_coefficient_draw(&self, draw_slot: usize) -> Result<(), Failure> {
        self.group.bind_draw(self.role, draw_slot)
    }

    fn check_fault(&self) -> Result<(), ScheduleError> {
        if self.is_leader {
            self.group.check_fault()
        } else {
            Ok(())
        }
    }

    fn collect_inputs<'a>(&'a self, inputs: &mut Vec<&'a DeviceTable<F128>>) {
        if self.is_leader {
            inputs.push(&self.group.banks[0]);
            inputs.push(&self.group.banks[1]);
            inputs.push(&self.group.split_eq);
            inputs.push(&self.group.partials);
            inputs.push(&self.group.config);
            inputs.push(&self.group.fault_ordered);
            inputs.extend(self.group.header_tables.iter());
        }
    }

    fn enqueue_round(
        &self,
        step: &ProducerStep<'_>,
        resident: RouterCyclesResident,
        round: usize,
        first_round_draw: usize,
        coefficient_draw: usize,
        _degree: u8,
    ) -> Result<c_int, Failure> {
        // Ensure draw binding is recorded even in standalone producer tests that skip pre-binding.
        if round == 0 {
            self.group.bind_draw(self.role, coefficient_draw)?;
        }
        if !self.is_leader {
            return Ok(SUCCESS);
        }
        self.group
            .enqueue_group_round(step, resident, round, first_round_draw)
    }

    fn enqueue_terminal(
        &self,
        step: &ProducerStep<'_>,
        resident: RouterCyclesResident,
        _first_round_draw: usize,
        first: usize,
        len: usize,
        offset: usize,
    ) -> Result<c_int, Failure> {
        self.group
            .enqueue_member_terminal(self.role, step, resident, first, len, offset)
    }

    fn terminal(
        &self,
        coefficient: F128,
        wire: &[F128],
        native_wire: Option<&RouterCycleValues>,
    ) -> Result<DeviceMemberTerminal, ScheduleError> {
        if wire.len() != self.wire_fields() {
            return Err(ScheduleError::at(0, Failure::TableShape));
        }
        let final_claim = match self.role {
            ResidentCycleRole::ClassLink { class_idx, .. } => {
                let meta = self.group.class_links[class_idx]
                    .as_ref()
                    .ok_or_else(|| ScheduleError::at(0, Failure::TableShape))?;
                let w_c = wire[0];
                let inc = wire[1];
                let mut rhs = meta.alpha_inc * inc;
                for (&alpha, &reg_val) in meta.reg_alphas.iter().zip(&wire[2..]) {
                    rhs += alpha * reg_val;
                }
                w_c * rhs
            }
            ResidentCycleRole::BigintCycle { .. } => {
                let native =
                    native_wire.ok_or_else(|| ScheduleError::at(0, Failure::TableShape))?;
                let c = self.group.num_classes;
                let mut p_adv = F128::zero();
                let mut p_imm = F128::zero();
                for i in 0..c {
                    p_adv += wire[i];
                    p_imm += wire[c + i];
                }
                let advice = native.advice.unwrap_or_else(F128::zero);
                let imm = native.imm;
                self.group.alpha_adv * p_adv * advice + self.group.alpha_imm * p_imm * imm
            }
        };
        Ok(DeviceMemberTerminal {
            coefficient,
            final_claim,
            output_claims: wire.to_vec(),
            completion: DeviceCompletion::Wire,
        })
    }
}

/// Evaluates one class's `LinkAddr` input claim `z_{link,c}` on device using the parallel
/// split-eq reduction (`bjg_bigint_z_link`), without dummy `r_3` evaluation.
#[expect(
    clippy::too_many_arguments,
    reason = "device context, active binding, Z2 view, challenges, and scratch table IDs"
)]
pub fn eval_class_link_target(
    ctx: &ProofContext,
    expected_identity: HistoryIdentity,
    expected_invocation: u64,
    view: &ResidentBigintPortView,
    r_bit: &DeviceTable<F128>,
    r_link: Option<&DeviceTable<F128>>,
    reg_alphas: &DeviceTable<F128>,
    split_eq_id: TableId<F128>,
    partials_id: TableId<F128>,
    out_id: TableId<F128>,
) -> Result<F128, BigintScheduleError> {
    let _span = tracing::info_span!("cuda.bigint_cycles.z_link", live = view.live()).entered();
    view.verify_binding(expected_identity, expected_invocation)?;
    let identity = view.identity();
    if r_bit.len() != 6
        || reg_alphas.len() != view.port_count()
        || (view.record_log() != 0 && r_link.is_none_or(|t| t.len() != view.record_log()))
        || !ctx.same_context(&view.headers().ctx)
        || !ctx.same_context(&r_bit.ctx)
        || !ctx.same_context(&reg_alphas.ctx)
        || r_link.is_some_and(|t| !ctx.same_context(&t.ctx))
    {
        return Err(BigintScheduleError::Shape(
            "class link target inputs have mismatched lengths or context",
        ));
    }
    if view.live() == 0 {
        return Ok(F128::zero());
    }
    let eq_len = split_eq_fields(view.record_log());
    let blocks = grid_128(view.live(), MAX_ROUND_BLOCKS);
    let split_eq = ctx.reserve(split_eq_id, eq_len)?;
    let partials = ctx.reserve(partials_id, blocks as usize)?;
    let out = ctx.reserve(out_id, 1)?;
    let args = BigintZLinkArgs {
        headers: view.headers().device().cast(),
        r_bit: r_bit.device().cast(),
        r_link: r_link.map_or(ptr::null(), |t| t.device().cast()),
        reg_alphas: reg_alphas.device().cast(),
        split_eq: split_eq.device_mut().cast(),
        partials: partials.device_mut().cast(),
        fault: view.fault().device().cast_mut().cast(),
        out: out.device_mut().cast(),
        lowest_address: identity.lowest_address,
        live: view.live() as u32,
        ports: view.port_count() as u32,
        words: view.words() as u32,
        record_bits: view.record_log() as u32,
        log_t: identity.log_t,
        address_bits: identity.address_bits,
        expected_flavour: u32::from(view.flavour().index()),
        blocks,
    };
    let mut tables = vec![
        view.headers().ordered_fields(),
        r_bit.clone(),
        reg_alphas.clone(),
        split_eq,
        partials,
        out.clone(),
        view.fault().ordered_fields(),
    ];
    if let Some(r_link) = r_link {
        tables.push(r_link.clone());
    }
    dispatch_kernel(ctx, "bjg_bigint_z_link", tables.iter(), |stream| {
        // SAFETY: all tables belong to `ctx`, match validated lengths, and are ordered on `stream`.
        unsafe { launch_z_link(&args, stream) }
    })?;
    view.verify_binding(expected_identity, expected_invocation)?;
    let values = out.to_host()?;
    Ok(values[0])
}

fn pack_u64(lo: u64, hi: u64) -> F128 {
    F128::from_raw(u128::from(lo) | (u128::from(hi) << 64))
}

#[cfg(all(test, feature = "test-utils"))]
mod tests;
