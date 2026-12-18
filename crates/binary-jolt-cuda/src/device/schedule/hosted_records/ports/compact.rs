//! ABI structs, bytecode ISA constants, CUDA launchers, and C++17 host mirror
//! bindings for the compact port kernels in
//! `cuda/device/hosted_records/compact_ports.{cu,cuh}`.

use std::ffi::c_void;
use std::mem::size_of;

#[cfg(not(feature = "cuda"))]
use crate::device::ffi::ERROR_NO_DEVICE;
use crate::device::ffi::{Handle, Status};
#[cfg(feature = "cuda")]
use crate::device::telemetry;

include!(concat!(env!("OUT_DIR"), "/port_limits.rs"));

/// Maximum lane bits `nu` (`2^5 = 32` lanes).
pub const COMPACT_MAX_LANE_BITS: usize = 5;
/// Maximum lane count (`1 << COMPACT_MAX_LANE_BITS`).
pub const COMPACT_MAX_LANES: usize = 32;
/// Maximum record cube bits `m` (`T <= 2^26`).
pub const COMPACT_MAX_RECORD_BITS: usize = 26;
/// Maximum RAM ports per call family (`0..3`).
pub const COMPACT_MAX_PORTS: usize = 3;
/// Maximum active pointer chunks in `MultiPtr`.
pub const COMPACT_MAX_CHUNKS: usize = 12;
/// Sentinel for absent optional offset or column index.
pub const COMPACT_NONE: u32 = u32::MAX;
/// Low 9-bit mask for active column count in `CompactFamilyRoundArgs::max_active_cols`.
pub const COMPACT_ACTIVE_COLS_MASK: u32 = 0x1ff;
/// Bit shift for encoded varying column count (`vary + 1`) in `max_active_cols`.
pub const COMPACT_VARY_COLS_SHIFT: u32 = 9;
/// Bit shift for encoded lane-dependent column count (`lane_dep + 1`) in `max_active_cols`.
pub const COMPACT_LANE_DEP_COLS_SHIFT: u32 = 18;
/// High-bit flag in `max_active_cols` enabling `s = 1` sample elimination (`p(1) = claim ^ p(0)`).
pub const COMPACT_FLAG_SKIP_SAMPLE_ONE: u32 = 1u32 << 31;

/// Number of evaluated sample points for `width` when `skip_one` omits `x = 1`.
pub const fn compact_eval_width(width: u32, skip_one: bool) -> u32 {
    if skip_one && width >= 2 {
        width - 1
    } else {
        width
    }
}

/// `fold_state` F128 offset of `eq_lane[32]`.
pub const COMPACT_STATE_EQ_LANE_OFFSET: u32 = 0;
/// `fold_state` F128 offset of bound `lane_challenges[5]`.
pub const COMPACT_STATE_CHALLENGES_OFFSET: u32 = 32;
/// `fold_state` F128 offset of `Tile` boundary scalar `b_k`.
pub const COMPACT_STATE_TILE_B_OFFSET: u32 = 37;
/// `fold_state` F128 offset of packed `{ lo: tile_L, hi: bound_rounds }`.
pub const COMPACT_STATE_TILE_META_OFFSET: u32 = 38;
/// `fold_state` F128 offset of `split_eq_prefix[0..num_split_eq]`.
pub const COMPACT_STATE_SPLIT_EQ_OFFSET: u32 = 39;

/// Length of a packed metadata item in the kernel's u32 address space.
pub(super) const fn meta_words<T>() -> usize {
    size_of::<T>() / size_of::<u32>()
}

/// Column-major `F128` bank layout shared by planner declarations and compact kernel launchers.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CompactBankLayout {
    pub witness_stride: usize,
    pub pushed_base: usize,
    pub pushed_stride: usize,
    pub fields: usize,
}

impl CompactBankLayout {
    /// Layout for `Bank A` (materialized after `min(record_bits, 2)` record binds).
    pub fn bank_a(
        record_bits: usize,
        capacity: usize,
        num_witness_cols: usize,
        num_pushed_cols: usize,
    ) -> Option<Self> {
        Self::for_bound_rounds(record_bits, capacity, num_witness_cols, num_pushed_cols, 2)
    }

    /// Layout for `Bank B` (materialized after `min(record_bits, 3)` record binds).
    pub fn bank_b(
        record_bits: usize,
        capacity: usize,
        num_witness_cols: usize,
        num_pushed_cols: usize,
    ) -> Option<Self> {
        Self::for_bound_rounds(record_bits, capacity, num_witness_cols, num_pushed_cols, 3)
    }

    fn for_bound_rounds(
        record_bits: usize,
        capacity: usize,
        num_witness_cols: usize,
        num_pushed_cols: usize,
        bound_rounds: usize,
    ) -> Option<Self> {
        let (witness_stride, pushed_stride) = if record_bits >= bound_rounds {
            let divisor = 1usize.checked_shl(bound_rounds as u32)?;
            let ps = 1usize.checked_shl((record_bits - bound_rounds) as u32)?;
            (capacity.div_ceil(divisor).max(1), ps)
        } else {
            (1, 1)
        };
        let pushed_base = num_witness_cols.checked_mul(witness_stride)?;
        let pushed_fields = num_pushed_cols.checked_mul(pushed_stride)?;
        let fields = pushed_base.checked_add(pushed_fields)?.max(1);
        Some(Self {
            witness_stride,
            pushed_base,
            pushed_stride,
            fields,
        })
    }
}

/// `F128` length of the block-partials buffer for `num_members` fused members and `blocks` blocks.
pub fn compact_partials_fields(num_members: usize, blocks: usize) -> usize {
    num_members * blocks * COMPACT_PORT_STRIDE
}

/// Record header encoding shared with `PortHeaderKind` in `compact_ports.cuh`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u32)]
pub enum PortHeaderKind {
    /// Four `u32` words per record (`cycle | (raw_flavour << 26)`, `base0..base2`).
    Call4 = 0,
    /// One `u64` key per record (`cycle | (base0 << 32) | (raw_flavour << 57)`).
    Key64 = 1,
}

/// Factor class discriminant shared with `CompactFactorClass` in `compact_ports.cuh`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u32)]
pub enum CompactFactorClass {
    ConstOne = 0,
    ConstLane = 1,
    SplitEq = 2,
    Tile = 3,
    Pushed = 4,
    DictPtr = 5,
    MultiPtr = 6,
    Flag = 7,
    Word = 8,
    RankWeight = 9,
}

/// Word witness sub-kind shared with `CompactWordKind` in `compact_ports.cuh`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u32)]
pub enum CompactWordKind {
    Increment = 0,
    Delta = 1,
}

/// Post-order DAG bytecode opcode shared with `CompactOpcode` in `compact_ports.cuh`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u32)]
pub enum CompactOpcode {
    LoadCol = 0,
    LoadConst = 1,
    Add = 2,
    Mul = 3,
    AddCol = 4,
    MulCol = 5,
    MulConst = 6,
    FmaConst = 7,
    GroupFlagsPrefix = 8,
    LoadOne = 9,
    SkipIfColZero = 10,
}

/// Parameterized record decoder descriptor matching `PortSourceDesc` in `compact_ports.cuh`.
#[derive(Clone, Copy, Debug)]
#[repr(C)]
pub struct PortSourceDesc {
    pub headers_or_keys: *const c_void,
    pub words: *const u64,
    pub prefix: *const c_void,
    pub prefix_fields: u64,
    pub header_kind: u32,
    pub live: u32,
    pub capacity: u32,
    pub lane_bits: u32,
    pub record_bits: u32,
    pub log_t: u32,
    pub address_bits: u32,
    pub ports: u32,
    pub flavour_base: u32,
    pub flavour_count: u32,
    pub prefix_slot: u32,
    pub word_stride: u32,
    pub word_offset: u32,
    pub word_count: u32,
    pub port_words: [u16; COMPACT_MAX_PORTS],
    pub reserved: u16,
}

/// Logical family column descriptor (`8 × u32`) matching `CompactColDesc` in `compact_ports.cuh`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(C)]
pub struct CompactColDesc {
    pub kind: u32,
    pub lane_window: u32,
    pub bank_col: u32,
    pub data_offset: u32,
    pub aux1: u32,
    pub aux2: u32,
    pub aux3: u32,
    pub reserved: u32,
}

impl CompactColDesc {
    /// Packs `lane_start`, `lane_end`, and a 16-bit class-specific auxiliary word.
    pub const fn pack_lane_window(lane_start: u8, lane_end: u8, aux0: u16) -> u32 {
        (lane_start as u32) | ((lane_end as u32) << 8) | ((aux0 as u32) << 16)
    }

    /// Serializes this descriptor into eight `u32` metadata words.
    pub const fn to_words(self) -> [u32; 8] {
        [
            self.kind,
            self.lane_window,
            self.bank_col,
            self.data_offset,
            self.aux1,
            self.aux2,
            self.aux3,
            self.reserved,
        ]
    }
}

/// One chunk of a `MultiPtr` column matching `CompactMultiChunk` in `compact_ports.cuh`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(C)]
pub struct CompactMultiChunk {
    pub shift_mask: u32,
    pub dict_offset: u32,
}

impl CompactMultiChunk {
    pub const fn new(shift: u8, mask: u8, in_state: bool, dict_offset: u32) -> Self {
        Self {
            shift_mask: (shift as u32) | ((mask as u32) << 8) | ((in_state as u32) << 16),
            dict_offset,
        }
    }

    pub const fn to_words(self) -> [u32; 2] {
        [self.shift_mask, self.dict_offset]
    }
}

/// One foldable lane table job matching `CompactFoldJob` in `compact_ports.cuh`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(C)]
pub struct CompactFoldJob {
    pub state_offset: u32,
    pub radix: u32,
    pub lane_start: u32,
    pub lane_end: u32,
}

impl CompactFoldJob {
    pub const fn to_words(self) -> [u32; 4] {
        [
            self.state_offset,
            self.radix,
            self.lane_start,
            self.lane_end,
        ]
    }
}

/// One distinct `SplitEq` record point matching `CompactSplitEqDesc` in `compact_ports.cuh`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(C)]
pub struct CompactSplitEqDesc {
    pub u_point_offset: u32,
    pub reserved: u32,
}

impl CompactSplitEqDesc {
    pub const fn to_words(self) -> [u32; 2] {
        [self.u_point_offset, self.reserved]
    }
}

/// One 8-byte post-order bytecode instruction matching `CompactOp` in `compact_ports.cuh`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(C)]
pub struct CompactOp {
    pub word0: u32,
    pub word1: u32,
}

impl CompactOp {
    pub const fn encode(op: CompactOpcode, dst: u8, src_a: u8, src_b: u8, imm32: u32) -> Self {
        Self {
            word0: (op as u32)
                | ((dst as u32) << 8)
                | ((src_a as u32) << 16)
                | ((src_b as u32) << 24),
            word1: imm32,
        }
    }

    pub const fn skip_if_col_zero(skip_ops: u16, col_idx: u32) -> Self {
        Self {
            word0: (CompactOpcode::SkipIfColZero as u32) | ((skip_ops as u32) << 16),
            word1: col_idx,
        }
    }

    pub const fn to_words(self) -> [u32; 2] {
        [self.word0, self.word1]
    }
}

/// One active member program header matching `CompactMemberProg` in `compact_ports.cuh`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(C)]
pub struct CompactMemberProg {
    pub ops_at: u32,
    pub num_ops: u32,
    pub result_slot: u32,
    pub width: u32,
}

impl CompactMemberProg {
    pub const fn to_words(self) -> [u32; 4] {
        [self.ops_at, self.num_ops, self.result_slot, self.width]
    }
}

/// One sender endpoint field descriptor matching `CompactEndpointField` in `compact_ports.cuh`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(C)]
pub struct CompactEndpointField {
    pub col_idx: u32,
    pub const_offset: u32,
}

impl CompactEndpointField {
    pub const fn to_words(self) -> [u32; 2] {
        [self.col_idx, self.const_offset]
    }
}

/// `CompactDictFoldArgs` in `cuda/device/hosted_records/compact_ports.cuh`.
#[derive(Clone, Copy, Debug)]
#[repr(C)]
pub struct CompactDictFoldArgs {
    pub pub_tables: *const c_void,
    pub meta: *const c_void,
    pub fold_state: *mut c_void,
    pub challenge: *const c_void,
    pub fault: *mut u32,
    pub round: u32,
    pub lane_bits: u32,
    pub record_bits: u32,
    pub fold_jobs_at: u32,
    pub fold_job_count: u32,
    pub split_eq_at: u32,
    pub split_eq_count: u32,
    pub has_tile: u32,
}

/// `CompactFamilyRoundArgs` in `cuda/device/hosted_records/compact_ports.cuh`.
#[derive(Clone, Copy, Debug)]
#[repr(C)]
pub struct CompactFamilyRoundArgs {
    pub source: PortSourceDesc,
    pub pub_tables: *const c_void,
    pub meta: *const c_void,
    pub fold_state: *const c_void,
    pub active_bank: *const c_void,
    pub record_c0: *const c_void,
    pub partials: *mut c_void,
    pub fault: *mut u32,
    pub pairs: u64,
    pub bank_witness_stride: u64,
    pub bank_pushed_base: u64,
    pub bank_pushed_stride: u64,
    pub round: u32,
    pub cols_at: u32,
    pub num_cols: u32,
    pub members_at: u32,
    pub num_members: u32,
    pub max_width: u32,
    pub blocks: u32,
    pub word_lut_offset: u32,
    pub max_slots: u32,
    pub max_active_cols: u32,
}

/// `CompactMaterializeFold2Args` in `cuda/device/hosted_records/compact_ports.cuh`.
#[derive(Clone, Copy, Debug)]
#[repr(C)]
pub struct CompactMaterializeFold2Args {
    pub source: PortSourceDesc,
    pub pub_tables: *const c_void,
    pub meta: *const c_void,
    pub fold_state: *mut c_void,
    pub dst_bank: *mut c_void,
    pub c0: *const c_void,
    pub c1: *const c_void,
    pub src_pushed_bank: *const c_void,
    pub fault: *mut u32,
    pub dst_witness_stride: u64,
    pub dst_pushed_base: u64,
    pub dst_pushed_stride: u64,
    pub src_pushed_stride: u64,
    pub fold_steps: u32,
    pub cols_at: u32,
    pub num_cols: u32,
    pub witness_cols_at: u32,
    pub num_witness_cols: u32,
    pub pushed_cols_at: u32,
    pub num_pushed_cols: u32,
    pub split_eq_at: u32,
    pub split_eq_count: u32,
    pub has_tile: u32,
    pub word_lut_offset: u32,
    pub src_pushed_steps: u32,
}

/// `CompactPushedPrebankArgs` in `cuda/device/hosted_records/compact_ports.cuh`.
#[derive(Clone, Copy, Debug)]
#[repr(C)]
pub struct CompactPushedPrebankArgs {
    pub source: PortSourceDesc,
    pub meta: *const c_void,
    pub fold_state: *const c_void,
    pub src_bank: *const c_void,
    pub dst_bank: *mut c_void,
    pub challenge: *const c_void,
    pub fault: *mut u32,
    pub src_stride: u64,
    pub dst_stride: u64,
    pub cols_at: u32,
    pub num_cols: u32,
    pub pushed_cols_at: u32,
    pub num_pushed_cols: u32,
    pub round: u32,
    pub is_fold: u32,
}

/// `CompactPingPongBindArgs` in `cuda/device/hosted_records/compact_ports.cuh`.
#[derive(Clone, Copy, Debug)]
#[repr(C)]
pub struct CompactPingPongBindArgs {
    pub pub_tables: *const c_void,
    pub meta: *const c_void,
    pub fold_state: *mut c_void,
    pub src_bank: *const c_void,
    pub dst_bank: *mut c_void,
    pub challenge: *const c_void,
    pub fault: *mut u32,
    pub src_witness_stride: u64,
    pub dst_witness_stride: u64,
    pub src_pushed_base: u64,
    pub src_pushed_stride: u64,
    pub dst_pushed_base: u64,
    pub dst_pushed_stride: u64,
    pub record_round: u32,
    pub record_bits: u32,
    pub live: u32,
    pub cols_at: u32,
    pub num_cols: u32,
    pub witness_cols_at: u32,
    pub num_witness_cols: u32,
    pub num_pushed_cols: u32,
    pub split_eq_at: u32,
    pub split_eq_count: u32,
    pub has_tile: u32,
    pub reserved: u32,
}

/// `CompactSenderEndpointArgs` in `cuda/device/hosted_records/compact_ports.cuh`.
#[derive(Clone, Copy, Debug)]
#[repr(C)]
pub struct CompactSenderEndpointArgs {
    pub pub_tables: *const c_void,
    pub meta: *const c_void,
    pub fold_state: *const c_void,
    pub final_bank: *const c_void,
    pub out: *mut c_void,
    pub fault: *mut u32,
    pub bank_witness_stride: u64,
    pub bank_pushed_base: u64,
    pub bank_pushed_stride: u64,
    pub lane_bits: u32,
    pub live: u32,
    pub cols_at: u32,
    pub num_cols: u32,
    pub fields_at: u32,
    pub num_fields: u32,
}

const _: () = assert!(size_of::<PortSourceDesc>() == 96);
const _: () = assert!(size_of::<CompactColDesc>() == 32);
const _: () = assert!(size_of::<CompactMultiChunk>() == 8);
const _: () = assert!(size_of::<CompactFoldJob>() == 16);
const _: () = assert!(size_of::<CompactSplitEqDesc>() == 8);
const _: () = assert!(size_of::<CompactOp>() == 8);
const _: () = assert!(size_of::<CompactMemberProg>() == 16);
const _: () = assert!(size_of::<CompactEndpointField>() == 8);
const _: () = assert!(size_of::<CompactDictFoldArgs>() == 72);
const _: () = assert!(size_of::<CompactFamilyRoundArgs>() == 224);
const _: () = assert!(size_of::<CompactMaterializeFold2Args>() == 240);
const _: () = assert!(size_of::<CompactPushedPrebankArgs>() == 184);
const _: () = assert!(size_of::<CompactPingPongBindArgs>() == 152);
const _: () = assert!(size_of::<CompactSenderEndpointArgs>() == 96);

#[cfg(feature = "cuda")]
mod raw {
    use super::{
        CompactDictFoldArgs, CompactFamilyRoundArgs, CompactMaterializeFold2Args,
        CompactPingPongBindArgs, CompactPushedPrebankArgs, CompactSenderEndpointArgs, Handle,
        Status,
    };

    extern "C" {
        pub(super) fn bjg_compact_port_dict_fold(
            args: *const CompactDictFoldArgs,
            stream: Handle,
        ) -> Status;
        pub(super) fn bjg_compact_port_family_round(
            args: *const CompactFamilyRoundArgs,
            stream: Handle,
        ) -> Status;
        pub(super) fn bjg_compact_port_materialize_fold2(
            args: *const CompactMaterializeFold2Args,
            stream: Handle,
        ) -> Status;
        pub(super) fn bjg_compact_port_pingpong_bind(
            args: *const CompactPingPongBindArgs,
            stream: Handle,
        ) -> Status;
        pub(super) fn bjg_compact_port_sender_endpoint(
            args: *const CompactSenderEndpointArgs,
            stream: Handle,
        ) -> Status;
        pub(super) fn bjg_compact_port_pushed_prebank(
            args: *const CompactPushedPrebankArgs,
            stream: Handle,
        ) -> Status;
    }
}

#[cfg(feature = "test-utils")]
mod raw_host {
    use super::{
        CompactDictFoldArgs, CompactFamilyRoundArgs, CompactMaterializeFold2Args,
        CompactPingPongBindArgs, CompactPushedPrebankArgs, CompactSenderEndpointArgs, Status,
    };

    extern "C" {
        pub(super) fn bjc_compact_port_dict_fold_host(args: *const CompactDictFoldArgs) -> Status;
        pub(super) fn bjc_compact_port_family_round_host(
            args: *const CompactFamilyRoundArgs,
        ) -> Status;
        pub(super) fn bjc_compact_port_materialize_fold2_host(
            args: *const CompactMaterializeFold2Args,
        ) -> Status;
        pub(super) fn bjc_compact_port_pingpong_bind_host(
            args: *const CompactPingPongBindArgs,
        ) -> Status;
        pub(super) fn bjc_compact_port_sender_endpoint_host(
            args: *const CompactSenderEndpointArgs,
        ) -> Status;
        pub(super) fn bjc_compact_port_pushed_prebank_host(
            args: *const CompactPushedPrebankArgs,
        ) -> Status;
    }
}

/// Launches `port_dict_fold` on `stream`.
///
/// # Safety
/// Every device pointer in `args` must remain valid for the duration of the launch on `stream`.
#[cfg(feature = "cuda")]
pub unsafe fn launch_compact_port_dict_fold(args: &CompactDictFoldArgs, stream: Handle) -> Status {
    telemetry::called("bjg_compact_port_dict_fold");
    // SAFETY: forwarded from caller contract; launcher copies `args` by value.
    unsafe { raw::bjg_compact_port_dict_fold(args, stream) }
}

/// Without CUDA returns `ERROR_NO_DEVICE`.
///
/// # Safety
/// Same signature as the CUDA launcher.
#[cfg(not(feature = "cuda"))]
pub unsafe fn launch_compact_port_dict_fold(_: &CompactDictFoldArgs, _: Handle) -> Status {
    ERROR_NO_DEVICE
}

/// Launches `port_family_round` on `stream`.
///
/// # Safety
/// Every device pointer in `args` must remain valid for the duration of the launch on `stream`.
#[cfg(feature = "cuda")]
pub unsafe fn launch_compact_port_family_round(
    args: &CompactFamilyRoundArgs,
    stream: Handle,
) -> Status {
    telemetry::called("bjg_compact_port_family_round");
    // SAFETY: forwarded from caller contract; launcher copies `args` by value.
    unsafe { raw::bjg_compact_port_family_round(args, stream) }
}

/// Without CUDA returns `ERROR_NO_DEVICE`.
///
/// # Safety
/// Same signature as the CUDA launcher.
#[cfg(not(feature = "cuda"))]
pub unsafe fn launch_compact_port_family_round(_: &CompactFamilyRoundArgs, _: Handle) -> Status {
    ERROR_NO_DEVICE
}

/// Launches `port_materialize_fold2` on `stream`.
///
/// # Safety
/// Every device pointer in `args` must remain valid for the duration of the launch on `stream`.
#[cfg(feature = "cuda")]
pub unsafe fn launch_compact_port_materialize_fold2(
    args: &CompactMaterializeFold2Args,
    stream: Handle,
) -> Status {
    telemetry::called("bjg_compact_port_materialize_fold2");
    // SAFETY: forwarded from caller contract; launcher copies `args` by value.
    unsafe { raw::bjg_compact_port_materialize_fold2(args, stream) }
}

/// Without CUDA returns `ERROR_NO_DEVICE`.
///
/// # Safety
/// Same signature as the CUDA launcher.
#[cfg(not(feature = "cuda"))]
pub unsafe fn launch_compact_port_materialize_fold2(
    _: &CompactMaterializeFold2Args,
    _: Handle,
) -> Status {
    ERROR_NO_DEVICE
}

/// Launches `port_pingpong_bind` on `stream`.
///
/// # Safety
/// Every device pointer in `args` must remain valid for the duration of the launch on `stream`.
#[cfg(feature = "cuda")]
pub unsafe fn launch_compact_port_pingpong_bind(
    args: &CompactPingPongBindArgs,
    stream: Handle,
) -> Status {
    telemetry::called("bjg_compact_port_pingpong_bind");
    // SAFETY: forwarded from caller contract; launcher copies `args` by value.
    unsafe { raw::bjg_compact_port_pingpong_bind(args, stream) }
}

/// Without CUDA returns `ERROR_NO_DEVICE`.
///
/// # Safety
/// Same signature as the CUDA launcher.
#[cfg(not(feature = "cuda"))]
pub unsafe fn launch_compact_port_pingpong_bind(_: &CompactPingPongBindArgs, _: Handle) -> Status {
    ERROR_NO_DEVICE
}

/// Launches `port_sender_endpoint` on `stream`.
///
/// # Safety
/// Every device pointer in `args` must remain valid for the duration of the launch on `stream`.
#[cfg(feature = "cuda")]
pub unsafe fn launch_compact_port_sender_endpoint(
    args: &CompactSenderEndpointArgs,
    stream: Handle,
) -> Status {
    telemetry::called("bjg_compact_port_sender_endpoint");
    // SAFETY: forwarded from caller contract; launcher copies `args` by value.
    unsafe { raw::bjg_compact_port_sender_endpoint(args, stream) }
}

/// Without CUDA returns `ERROR_NO_DEVICE`.
///
/// # Safety
/// Same signature as the CUDA launcher.
#[cfg(not(feature = "cuda"))]
pub unsafe fn launch_compact_port_sender_endpoint(
    _: &CompactSenderEndpointArgs,
    _: Handle,
) -> Status {
    ERROR_NO_DEVICE
}

/// Launches `port_pushed_prebank` on `stream`.
///
/// # Safety
/// Every device pointer in `args` must remain valid for the duration of the launch on `stream`.
#[cfg(feature = "cuda")]
pub unsafe fn launch_compact_port_pushed_prebank(
    args: &CompactPushedPrebankArgs,
    stream: Handle,
) -> Status {
    telemetry::called("bjg_compact_port_pushed_prebank");
    // SAFETY: forwarded from caller contract; launcher copies `args` by value.
    unsafe { raw::bjg_compact_port_pushed_prebank(args, stream) }
}

/// Without CUDA returns `ERROR_NO_DEVICE`.
///
/// # Safety
/// Same signature as the CUDA launcher.
#[cfg(not(feature = "cuda"))]
pub unsafe fn launch_compact_port_pushed_prebank(
    _: &CompactPushedPrebankArgs,
    _: Handle,
) -> Status {
    ERROR_NO_DEVICE
}

/// Runs the C++17 host mirror of `port_dict_fold`.
///
/// # Safety
/// Every host pointer in `args` must be valid for the ranges described by `args`.
#[cfg(feature = "test-utils")]
pub unsafe fn compact_port_dict_fold_host(args: &CompactDictFoldArgs) -> Status {
    // SAFETY: forwarded from caller contract.
    unsafe { raw_host::bjc_compact_port_dict_fold_host(args) }
}

/// Runs the C++17 host mirror of `port_family_round`.
///
/// # Safety
/// Every host pointer in `args` must be valid for the ranges described by `args`.
#[cfg(feature = "test-utils")]
pub unsafe fn compact_port_family_round_host(args: &CompactFamilyRoundArgs) -> Status {
    // SAFETY: forwarded from caller contract.
    unsafe { raw_host::bjc_compact_port_family_round_host(args) }
}

/// Runs the C++17 host mirror of `port_materialize_fold2`.
///
/// # Safety
/// Every host pointer in `args` must be valid for the ranges described by `args`.
#[cfg(feature = "test-utils")]
pub unsafe fn compact_port_materialize_fold2_host(args: &CompactMaterializeFold2Args) -> Status {
    // SAFETY: forwarded from caller contract.
    unsafe { raw_host::bjc_compact_port_materialize_fold2_host(args) }
}

/// Runs the C++17 host mirror of `port_pingpong_bind`.
///
/// # Safety
/// Every host pointer in `args` must be valid for the ranges described by `args`.
#[cfg(feature = "test-utils")]
pub unsafe fn compact_port_pingpong_bind_host(args: &CompactPingPongBindArgs) -> Status {
    // SAFETY: forwarded from caller contract.
    unsafe { raw_host::bjc_compact_port_pingpong_bind_host(args) }
}

/// Runs the C++17 host mirror of `port_sender_endpoint`.
///
/// # Safety
/// Every host pointer in `args` must be valid for the ranges described by `args`.
#[cfg(feature = "test-utils")]
pub unsafe fn compact_port_sender_endpoint_host(args: &CompactSenderEndpointArgs) -> Status {
    // SAFETY: forwarded from caller contract.
    unsafe { raw_host::bjc_compact_port_sender_endpoint_host(args) }
}

/// Runs the C++17 host mirror of `port_pushed_prebank`.
///
/// # Safety
/// Every host pointer in `args` must be valid for the ranges described by `args`.
#[cfg(feature = "test-utils")]
pub unsafe fn compact_port_pushed_prebank_host(args: &CompactPushedPrebankArgs) -> Status {
    // SAFETY: forwarded from caller contract.
    unsafe { raw_host::bjc_compact_port_pushed_prebank_host(args) }
}

#[cfg(all(test, feature = "test-utils"))]
#[expect(clippy::expect_used, reason = "test fixture setup fails the test")]
pub(super) mod tests;
