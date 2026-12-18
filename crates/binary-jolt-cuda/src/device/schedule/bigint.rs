//! Resident Xbigint registration, Z2 port views, bridge, and Bytecode projections.
//!
//! Operates exclusively on `ProofContext`, `DeviceTable<T>`, Z2's `FamilyHistory::Bigint`
//! / `IndexedProjection`, and verifier-owned claim types with zero host-witness fallback
//! and zero legacy context dependency.

pub mod bridge;
pub mod bytecode;
pub mod cycles;
pub mod registration;
pub mod view;

#[cfg(all(test, feature = "test-utils"))]
#[expect(clippy::expect_used, reason = "test fixture setup fails the test")]
mod tests;

use std::ffi::c_void;
use std::mem::size_of;

use binary_jolt_arith::MAX_CHUNKS;
use binary_jolt_transcript::schedule::Failure;
use binary_jolt_verifier::bitz::bridge::slots::GATHER_DEGREES;
use binary_jolt_verifier::error::BinaryJoltVerifierError;
use thiserror::Error;

#[cfg(all(not(feature = "cuda"), not(feature = "test-utils")))]
use crate::device::ffi::ERROR_NO_DEVICE;
#[cfg(all(not(feature = "cuda"), feature = "test-utils"))]
use crate::device::ffi::SUCCESS;
use crate::device::ffi::{Handle, Status};
use crate::device::schedule::ScheduleError;
#[cfg(all(not(feature = "cuda"), feature = "test-utils"))]
use crate::device::OpError;
use crate::device::{DeviceTable, GpuError, ProofContext};
use jolt_field::F128;

pub use bridge::{
    stage_resident_bigint_cycles, stage_resident_bigint_slots, BigintPortLayout,
    BigintPrefixOutputs, BigintRamClaimOutputs, ClassLinkScratchLayout, MixedSlotMember,
    ResidentArithmetic, ResidentBigintSession, ResidentBridge, ResidentBridgeRun,
    StagedBigintViewSlots,
};
pub use bytecode::{BigintBytecodePlans, BigintRecordProjectionPlan};
pub use cycles::{eval_class_link_target, BigintCyclesLayout};
pub(crate) use registration::expected_draw_ranges;
pub use registration::{
    BigintRegistrationReceipt, ClassDrawRange, CursorToken, KeccakCursorAdvance,
    KeccakSplitReceipt, RegistrationGate, RegistrationPhase, RegistrationRoute,
};
pub use view::{PortScheduleHandles, PortScheduleHandlesInput, ResidentBigintPortView};

/// Widest port product: cycle (`<= MAX_CHUNKS`) + base (`<= MAX_CHUNKS`) + live + word/pushed.
pub(crate) const MAX_SUMCHECK_FACTORS: usize = 2 * MAX_CHUNKS + 2;
pub(crate) const MAX_SUMCHECK_DEGREE: usize = MAX_SUMCHECK_FACTORS;
pub(crate) const MAX_RECORD_BITS: usize = 26;
/// Output bit-sum count of `bjg_bigint_prefix_bit_sums`, one per bit of a `u64` port word.
pub(crate) const PREFIX_BIT_SUMS_LEN: usize = u64::BITS as usize;
pub(crate) const PREFIX_BIT_SUMS_MAX_BATCH: usize = 128;
pub(crate) const PREFIX_BIT_SUMS_DELTA_FLAG: u32 = 1u32 << 31;

#[derive(Debug, Error)]
pub enum BigintScheduleError {
    #[error("invalid registration transition from {from:?} to {to:?}")]
    InvalidTransition {
        from: RegistrationPhase,
        to: RegistrationPhase,
    },
    #[error("stale transcript duplex cursor at {site}")]
    StaleCursor { site: &'static str },
    #[error("duplicate or replayed registration token {token_id}")]
    DuplicateToken { token_id: u64 },
    #[error("registration token generation or scope mismatch")]
    GenerationMismatch,
    #[error("missing required Keccak split receipt before K7 handoff")]
    MissingKeccakSplit,
    #[error("poisoned or mismatched arithmetic endpoint: {reason}")]
    PoisonedEndpoint { reason: &'static str },
    #[error("configured empty Xbigint placement must not synthesize registration")]
    EmptyPlacementRegistration,
    #[error("nonempty Xbigint placement cannot skip registration")]
    NonEmptyPlacementSkip,
    #[error("resident device fault latch set")]
    DeviceFault,
    #[error("invalid bigint port view shape: {0}")]
    Shape(&'static str),
    #[error(transparent)]
    Verifier(#[from] BinaryJoltVerifierError),
    #[error(transparent)]
    Schedule(#[from] ScheduleError),
    #[error(transparent)]
    Gpu(#[from] GpuError),
}

impl From<BigintScheduleError> for ScheduleError {
    fn from(error: BigintScheduleError) -> Self {
        match error {
            BigintScheduleError::Schedule(inner) => inner,
            BigintScheduleError::Gpu(inner) => Self::Gpu(inner),
            _ => Self::at(0, Failure::TableShape),
        }
    }
}

#[repr(C)]
pub(crate) struct BigintPrefixArgs {
    pub headers: *const u32,
    pub old_words: *const u64,
    pub deltas: *const u64,
    pub prefix: *const c_void,
    pub r_bit: *const c_void,
    pub fault: *mut u32,
    pub out: *mut c_void,
    pub prefix_fields: u64,
    pub live: u32,
    pub slot: u32,
    pub ports: u32,
    pub words: u32,
    pub writer: u32,
    pub record_bits: u32,
    pub log_t: u32,
    pub address_bits: u32,
    pub expected_flavour: u32,
    pub reserved: u32,
}

#[repr(C)]
pub(crate) struct BigintRamClaimsArgs {
    pub headers: *const u32,
    pub deltas: *const u64,
    pub prefix: *const c_void,
    pub r_bit: *const c_void,
    pub a_ram: *const c_void,
    pub r_4: *const c_void,
    pub r_5: *const c_void,
    pub fault: *mut u32,
    pub out: *mut c_void,
    pub prefix_fields: u64,
    pub live: u32,
    pub slot: u32,
    pub ports: u32,
    pub words: u32,
    pub writer: u32,
    pub record_bits: u32,
    pub log_t: u32,
    pub address_bits: u32,
    pub expected_flavour: u32,
    pub reserved: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct BigintBlockDesc {
    pub rect_row: u64,
    pub rect_col: u32,
    pub rect_log_cols: u32,
    pub first_indicator: u32,
    pub log_width: u32,
    pub first_rank: u32,
    pub rank_end: u32,
}

#[repr(C)]
pub(crate) struct BigintCommittedIndicatorArgs {
    pub committed_words: *const u64,
    pub blocks: *const BigintBlockDesc,
    pub out: *mut c_void,
    pub committed_rows: u64,
    pub block_count: u32,
    pub records: u32,
    pub indicator_count: u32,
    pub record_bits: u32,
    pub point: [*const c_void; MAX_RECORD_BITS],
}

#[repr(C)]
pub(crate) struct BigintProjectIndicatorArgs {
    pub committed_words: *const u64,
    pub blocks: *const BigintBlockDesc,
    pub read_cols: *const u32,
    pub read_weights: *const c_void,
    pub dest: *mut c_void,
    pub committed_rows: u64,
    pub constant: [u64; 2],
    pub block_count: u32,
    pub read_len: u32,
    pub records: u32,
    pub reserved: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct BigintProductTerm {
    pub coeff: [u64; 2],
    pub num_factors: u32,
    pub reserved: u32,
    pub factors: [u32; MAX_SUMCHECK_FACTORS],
}

#[repr(C)]
pub(crate) struct BigintSumcheckBindArgs {
    pub src: *const c_void,
    pub dst: *mut c_void,
    pub challenge: *const c_void,
    pub num_cols: u32,
    pub src_stride: u32,
    pub dst_stride: u32,
    pub pairs: u32,
}

#[repr(C)]
pub(crate) struct BigintSumcheckRoundArgs {
    pub bank: *const c_void,
    pub terms: *const BigintProductTerm,
    pub coefficient: *const c_void,
    pub out: *mut c_void,
    pub col_stride: u32,
    pub pairs: u32,
    pub num_terms: u32,
    pub degree: u32,
    pub accumulate: u32,
    pub reserved: u32,
}

#[repr(C)]
pub(crate) struct BigintSumcheckOutputsArgs {
    pub certificate: *const BigintProductTerm,
    pub certificate_len: u64,
    pub bank: *const c_void,
    pub col_indices: *const u32,
    pub constants: *const c_void,
    pub out: *mut c_void,
    pub col_stride: u32,
    pub count: u32,
}

#[repr(C)]
pub(crate) struct BigintPayloadCopyArgs {
    pub src: *const c_void,
    pub dst: *mut c_void,
    pub len: u64,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub(crate) struct BigintPrefixBitSumsJob {
    pub word_offset: u32,
    pub out_offset: u32,
}

#[repr(C)]
pub(crate) struct BigintPrefixBitSumsArgs {
    pub old_words: *const u64,
    pub delta_words: *const u64,
    pub record_weights: *const c_void,
    pub fault: *mut u32,
    pub out: *mut c_void,
    pub live: u32,
    pub old_stride: u32,
    pub delta_stride: u32,
    pub job_count: u32,
    pub jobs: [BigintPrefixBitSumsJob; PREFIX_BIT_SUMS_MAX_BATCH],
}

const _: () = assert!(size_of::<BigintPrefixArgs>() == 104);
const _: () = assert!(size_of::<BigintRamClaimsArgs>() == 120);
const _: () = assert!(size_of::<BigintBlockDesc>() == 32);
const _: () = assert!(size_of::<BigintCommittedIndicatorArgs>() == 256);
const _: () = assert!(size_of::<BigintProjectIndicatorArgs>() == 80);
const _: () = assert!(size_of::<BigintProductTerm>() == 128);
const _: () = assert!(size_of::<BigintSumcheckBindArgs>() == 40);
const _: () = assert!(size_of::<BigintSumcheckRoundArgs>() == 56);
const _: () = assert!(size_of::<BigintSumcheckOutputsArgs>() == 56);
const _: () = assert!(size_of::<BigintPayloadCopyArgs>() == 24);
const _: () = assert!(size_of::<BigintPrefixBitSumsJob>() == 8);
const _: () = assert!(size_of::<BigintPrefixBitSumsArgs>() == 56 + PREFIX_BIT_SUMS_MAX_BATCH * 8);
const _: () = assert!(PREFIX_BIT_SUMS_LEN == 1 << GATHER_DEGREES.len());

#[cfg(feature = "cuda")]
mod raw {
    use super::*;
    extern "C" {
        pub(super) fn bjg_bigint_prefix_sums(
            args: *const BigintPrefixArgs,
            stream: Handle,
        ) -> Status;
        pub(super) fn bjg_bigint_ram_claims(
            args: *const BigintRamClaimsArgs,
            stream: Handle,
        ) -> Status;
        pub(super) fn bjg_bigint_committed_indicators(
            args: *const BigintCommittedIndicatorArgs,
            stream: Handle,
        ) -> Status;
        pub(super) fn bjg_bigint_project_indicator(
            args: *const BigintProjectIndicatorArgs,
            stream: Handle,
        ) -> Status;
        pub(super) fn bjg_bigint_sumcheck_bind(
            args: *const BigintSumcheckBindArgs,
            stream: Handle,
        ) -> Status;
        pub(super) fn bjg_bigint_sumcheck_round(
            args: *const BigintSumcheckRoundArgs,
            stream: Handle,
        ) -> Status;
        pub(super) fn bjg_bigint_sumcheck_outputs(
            args: *const BigintSumcheckOutputsArgs,
            stream: Handle,
        ) -> Status;
        pub(super) fn bjg_bigint_scatter_payload(
            args: *const BigintPayloadCopyArgs,
            stream: Handle,
        ) -> Status;
        pub(super) fn bjg_bigint_prefix_bit_sums(
            args: *const BigintPrefixBitSumsArgs,
            stream: Handle,
        ) -> Status;
    }
}

#[cfg(all(not(feature = "cuda"), feature = "test-utils"))]
mod host_raw {
    use super::*;
    extern "C" {
        pub(super) fn bjc_bigint_prefix_sums_host(args: *const BigintPrefixArgs) -> Status;
        pub(super) fn bjc_bigint_ram_claims_host(args: *const BigintRamClaimsArgs) -> Status;
        pub(super) fn bjc_bigint_committed_indicators_host(
            args: *const BigintCommittedIndicatorArgs,
        ) -> Status;
        pub(super) fn bjc_bigint_project_indicator_host(
            args: *const BigintProjectIndicatorArgs,
        ) -> Status;
        pub(super) fn bjc_bigint_sumcheck_bind_host(args: *const BigintSumcheckBindArgs) -> Status;
        pub(super) fn bjc_bigint_sumcheck_round_host(
            args: *const BigintSumcheckRoundArgs,
        ) -> Status;
        pub(super) fn bjc_bigint_sumcheck_outputs_host(
            args: *const BigintSumcheckOutputsArgs,
        ) -> Status;
        pub(super) fn bjc_bigint_scatter_payload_host(args: *const BigintPayloadCopyArgs)
            -> Status;
        pub(super) fn bjc_bigint_prefix_bit_sums_host(
            args: *const BigintPrefixBitSumsArgs,
        ) -> Status;
    }
}

pub(crate) fn dispatch_kernel<'a>(
    ctx: &ProofContext,
    call: &'static str,
    tables: impl Iterator<Item = &'a DeviceTable<F128>> + Clone,
    kernel: impl FnOnce(Handle) -> Status,
) -> Result<(), GpuError> {
    #[cfg(all(not(feature = "cuda"), feature = "test-utils"))]
    {
        for table in tables {
            if !ctx.same_context(&table.ctx) {
                return Err(OpError::ForeignTable.into());
            }
        }
        let status = kernel(std::ptr::null_mut());
        if status == SUCCESS {
            Ok(())
        } else {
            Err(GpuError::from_status(call, status))
        }
    }
    #[cfg(any(feature = "cuda", not(feature = "test-utils")))]
    {
        ctx.launch(call, tables, kernel)
    }
}

macro_rules! define_launcher {
    ($fn_name:ident, $args:ty, $cuda_sym:ident, $host_sym:ident, $label:literal) => {
        /// # Safety
        /// Every pointer in `args` must address live device (or host-backed test) memory of the
        /// validated lengths for the duration of the launch.
        pub(crate) unsafe fn $fn_name(args: &$args, stream: Handle) -> Status {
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

define_launcher!(
    launch_prefix_sums,
    BigintPrefixArgs,
    bjg_bigint_prefix_sums,
    bjc_bigint_prefix_sums_host,
    "bjg_bigint_prefix_sums"
);
define_launcher!(
    launch_ram_claims,
    BigintRamClaimsArgs,
    bjg_bigint_ram_claims,
    bjc_bigint_ram_claims_host,
    "bjg_bigint_ram_claims"
);
define_launcher!(
    launch_committed_indicators,
    BigintCommittedIndicatorArgs,
    bjg_bigint_committed_indicators,
    bjc_bigint_committed_indicators_host,
    "bjg_bigint_committed_indicators"
);
define_launcher!(
    launch_project_indicator,
    BigintProjectIndicatorArgs,
    bjg_bigint_project_indicator,
    bjc_bigint_project_indicator_host,
    "bjg_bigint_project_indicator"
);
define_launcher!(
    launch_sumcheck_bind,
    BigintSumcheckBindArgs,
    bjg_bigint_sumcheck_bind,
    bjc_bigint_sumcheck_bind_host,
    "bjg_bigint_sumcheck_bind"
);
define_launcher!(
    launch_sumcheck_round,
    BigintSumcheckRoundArgs,
    bjg_bigint_sumcheck_round,
    bjc_bigint_sumcheck_round_host,
    "bjg_bigint_sumcheck_round"
);
define_launcher!(
    launch_sumcheck_outputs,
    BigintSumcheckOutputsArgs,
    bjg_bigint_sumcheck_outputs,
    bjc_bigint_sumcheck_outputs_host,
    "bjg_bigint_sumcheck_outputs"
);
define_launcher!(
    launch_payload_copy,
    BigintPayloadCopyArgs,
    bjg_bigint_scatter_payload,
    bjc_bigint_scatter_payload_host,
    "bjg_bigint_scatter_payload"
);
define_launcher!(
    launch_prefix_bit_sums,
    BigintPrefixBitSumsArgs,
    bjg_bigint_prefix_bit_sums,
    bjc_bigint_prefix_bit_sums_host,
    "bjg_bigint_prefix_bit_sums"
);
