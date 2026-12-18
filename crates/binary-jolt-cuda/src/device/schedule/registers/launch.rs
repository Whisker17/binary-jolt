//! The launch arguments of `cuda/device/registers.cu`, each `#[repr(C)]` as its C
//! struct, and the launchers behind them.

use std::ffi::c_void;

#[cfg(not(feature = "cuda"))]
use crate::device::ffi::ERROR_NO_DEVICE;
use crate::device::ffi::{Handle, Status, SUCCESS};
#[cfg(feature = "cuda")]
use crate::device::telemetry;

/// Address coordinates a launch reads: six for a 64-register file.
pub(crate) const MAX_ADDRESS_BITS: usize = 6;
/// Cycle coordinates the terminal equality reads.
pub(crate) const MAX_CYCLE_BITS: usize = 32;

type In = *const c_void;
type Out = *mut c_void;

#[repr(C)]
pub(crate) struct DeltasArgs {
    pub(crate) operands: In,
    pub(crate) inc: In,
    pub(crate) initial: In,
    pub(crate) checkpoints: Out,
    pub(crate) chunks: u64,
    pub(crate) chunk_len: u64,
    pub(crate) bits: u32,
    pub(crate) reserved: u32,
}

#[repr(C)]
pub(crate) struct PrefixArgs {
    pub(crate) checkpoints: Out,
    pub(crate) chunks: u64,
    pub(crate) bits: u32,
    pub(crate) reserved: u32,
}

#[repr(C)]
pub(crate) struct ScanArgs {
    pub(crate) operands: In,
    pub(crate) inc: In,
    pub(crate) checkpoints: In,
    pub(crate) eq: In,
    pub(crate) coefficients: In,
    pub(crate) partials: Out,
    pub(crate) eq_c: Out,
    pub(crate) bound: [In; MAX_ADDRESS_BITS],
    pub(crate) chunks: u64,
    pub(crate) chunk_len: u64,
    pub(crate) hi_offset: u64,
    pub(crate) lo_bits: u32,
    pub(crate) bit: u32,
    pub(crate) bits: u32,
    pub(crate) mode: u32,
}

#[repr(C)]
pub(crate) struct AddressMessageArgs {
    pub(crate) partials: In,
    pub(crate) coefficient: In,
    pub(crate) out: Out,
    pub(crate) blocks: u64,
}

#[repr(C)]
pub(crate) struct PackedAddressMessageArgs {
    pub(crate) partials: In,
    pub(crate) state: Out,
    pub(crate) previous: In,
    pub(crate) coefficient: In,
    pub(crate) out: Out,
    pub(crate) blocks: u64,
    pub(crate) mode: u32,
    pub(crate) reserved: u32,
}

#[repr(C)]
pub(crate) struct DecodeArgs {
    pub(crate) operands: In,
    pub(crate) inc: In,
    pub(crate) checkpoints: In,
    pub(crate) coefficients: In,
    pub(crate) eq: In,
    pub(crate) partials: Out,
    pub(crate) out: [Out; 2],
    pub(crate) address: [In; MAX_ADDRESS_BITS],
    pub(crate) challenge: In,
    pub(crate) chunks: u64,
    pub(crate) chunk_len: u64,
    pub(crate) lo_offset: u64,
    pub(crate) hi_offset: u64,
    pub(crate) lo_bits: u32,
    pub(crate) cycle: u32,
    pub(crate) bits: u32,
    pub(crate) reserved: u32,
}

#[repr(C)]
pub(crate) struct RoundArgs {
    pub(crate) from: [In; 2],
    pub(crate) to: [Out; 2],
    pub(crate) eq: In,
    pub(crate) partials: Out,
    pub(crate) challenge: In,
    pub(crate) pairs: u64,
    pub(crate) lo_offset: u64,
    pub(crate) hi_offset: u64,
    pub(crate) lo_bits: u32,
    pub(crate) blocks: u32,
}

#[repr(C)]
pub(crate) struct CycleMessageArgs {
    pub(crate) partials: In,
    pub(crate) coefficient: In,
    pub(crate) tau: In,
    pub(crate) scalar: Out,
    pub(crate) out: Out,
    pub(crate) bound: In,
    pub(crate) blocks: u64,
    pub(crate) coordinate: u32,
    pub(crate) reset: u32,
}

#[repr(C)]
pub(crate) struct PointArgs {
    pub(crate) bound: [In; MAX_CYCLE_BITS],
    pub(crate) out: Out,
    pub(crate) hi_offset: u64,
    pub(crate) lo_bits: u32,
    pub(crate) hi_bits: u32,
}

#[repr(C)]
pub(crate) struct ClaimsArgs {
    pub(crate) operands: In,
    pub(crate) eq: In,
    pub(crate) partials: Out,
    pub(crate) address: [In; MAX_ADDRESS_BITS],
    pub(crate) cycles: u64,
    pub(crate) hi_offset: u64,
    pub(crate) lo_bits: u32,
    pub(crate) bits: u32,
    pub(crate) reserved: u32,
    pub(crate) blocks: u32,
}

/// The point lease after Claims, now storing all four register openings.
#[repr(transparent)]
#[derive(Clone, Copy)]
pub(crate) struct TerminalPacket(pub(crate) Out);

#[repr(C)]
pub(crate) struct FinishArgs {
    pub(crate) partials: In,
    pub(crate) value: In,
    pub(crate) out: Out,
    pub(crate) challenge: In,
    pub(crate) blocks: u64,
    pub(crate) packet: TerminalPacket,
    pub(crate) len: u32,
    pub(crate) reserved: u32,
}

#[repr(C)]
pub(crate) struct CopyArgs {
    pub(crate) packet: TerminalPacket,
    pub(crate) out: Out,
    pub(crate) first: u32,
    pub(crate) len: u32,
}

#[repr(C)]
pub(crate) struct ValueDecodeArgs {
    pub(crate) operands: In,
    pub(crate) inc: In,
    pub(crate) constants: In,
    pub(crate) lt: In,
    pub(crate) partials: Out,
    pub(crate) out: [Out; 3],
    pub(crate) bound: [In; 2],
    pub(crate) pairs: u64,
    pub(crate) lo_offset: u64,
    pub(crate) hi_offset: u64,
    pub(crate) lo_bits: u32,
    pub(crate) cycle: u32,
    pub(crate) bits: u32,
    pub(crate) blocks: u32,
}

#[repr(C)]
pub(crate) struct ValueRoundArgs {
    pub(crate) from: [In; 3],
    pub(crate) to: [Out; 3],
    pub(crate) constants: In,
    pub(crate) lt: In,
    pub(crate) partials: Out,
    pub(crate) challenge: In,
    pub(crate) pairs: u64,
    pub(crate) lo_offset: u64,
    pub(crate) hi_offset: u64,
    pub(crate) lo_bits: u32,
    pub(crate) blocks: u32,
}

#[repr(C)]
pub(crate) struct ValueMessageArgs {
    pub(crate) partials: In,
    pub(crate) coefficient: In,
    pub(crate) constants: In,
    pub(crate) point: In,
    pub(crate) less: Out,
    pub(crate) out: Out,
    pub(crate) bound: In,
    pub(crate) blocks: u64,
    pub(crate) coordinate: u32,
    pub(crate) reset: u32,
}

#[repr(C)]
pub(crate) struct ValueTerminalArgs {
    pub(crate) tables: [In; 3],
    pub(crate) out: Out,
    pub(crate) challenge: In,
    pub(crate) first: u32,
    pub(crate) len: u32,
}

#[repr(C)]
pub(crate) struct PairedDeltasArgs {
    pub(crate) operands: In,
    pub(crate) inc: In,
    pub(crate) directory: In,
    pub(crate) inc_hi: In,
    pub(crate) inc_map: In,
    pub(crate) initial: In,
    pub(crate) checkpoints: Out,
    pub(crate) chunks: u64,
    pub(crate) chunk_len: u64,
    pub(crate) bits: u32,
    pub(crate) live_gf: u32,
}

#[repr(C)]
pub(crate) struct PairedScanArgs {
    pub(crate) operands: In,
    pub(crate) inc: In,
    pub(crate) directory: In,
    pub(crate) inc_hi: In,
    pub(crate) inc_map: In,
    pub(crate) checkpoints: In,
    pub(crate) eq: In,
    pub(crate) coefficients: In,
    pub(crate) partials: Out,
    pub(crate) bound: [In; MAX_ADDRESS_BITS],
    pub(crate) chunks: u64,
    pub(crate) chunk_len: u64,
    pub(crate) hi_offset: u64,
    pub(crate) lo_bits: u32,
    pub(crate) bit: u32,
    pub(crate) bits: u32,
    pub(crate) live_gf: u32,
}

#[repr(C)]
pub(crate) struct PairedDecodeArgs {
    pub(crate) operands: In,
    pub(crate) inc: In,
    pub(crate) directory: In,
    pub(crate) inc_hi: In,
    pub(crate) inc_map: In,
    pub(crate) checkpoints: In,
    pub(crate) coefficients: In,
    pub(crate) eq: In,
    pub(crate) partials: Out,
    pub(crate) out: [Out; 4],
    pub(crate) address: [In; MAX_ADDRESS_BITS],
    pub(crate) bound: [In; 2],
    pub(crate) chunks: u64,
    pub(crate) chunk_len: u64,
    pub(crate) lo_offset: u64,
    pub(crate) hi_offset: u64,
    pub(crate) lo_bits: u32,
    pub(crate) cycle: u32,
    pub(crate) bits: u32,
    pub(crate) live_gf: u32,
}

#[repr(C)]
pub(crate) struct PairedRoundArgs {
    pub(crate) from: [In; 4],
    pub(crate) to: [Out; 4],
    pub(crate) eq: In,
    pub(crate) partials: Out,
    pub(crate) challenge: In,
    pub(crate) pairs: u64,
    pub(crate) lo_offset: u64,
    pub(crate) hi_offset: u64,
    pub(crate) lo_bits: u32,
    pub(crate) blocks: u32,
}

#[repr(C)]
pub(crate) struct PairedValueDecodeArgs {
    pub(crate) operands: In,
    pub(crate) inc: In,
    pub(crate) directory: In,
    pub(crate) inc_hi: In,
    pub(crate) inc_map: In,
    pub(crate) constants: In,
    pub(crate) lt: In,
    pub(crate) partials: Out,
    pub(crate) out: [Out; 5],
    pub(crate) bound: [In; 3],
    pub(crate) pairs: u64,
    pub(crate) lo_offset: u64,
    pub(crate) hi_offset: u64,
    pub(crate) lo_bits: u32,
    pub(crate) cycle: u32,
    pub(crate) bits: u32,
    pub(crate) blocks: u32,
    pub(crate) live_gf: u32,
    pub(crate) reserved: u32,
}

#[repr(C)]
pub(crate) struct PairedValueRoundArgs {
    pub(crate) from: [In; 5],
    pub(crate) to: [Out; 5],
    pub(crate) constants: In,
    pub(crate) lt: In,
    pub(crate) partials: Out,
    pub(crate) challenge: In,
    pub(crate) pairs: u64,
    pub(crate) lo_offset: u64,
    pub(crate) hi_offset: u64,
    pub(crate) lo_bits: u32,
    pub(crate) blocks: u32,
}

#[repr(C)]
pub(crate) struct PairedValueTerminalArgs {
    pub(crate) tables: [In; 5],
    pub(crate) packet: Out,
    pub(crate) out: Out,
    pub(crate) challenge: In,
    pub(crate) first: u32,
    pub(crate) len: u32,
}

const _: () = assert!(size_of::<DeltasArgs>() == 56);
const _: () = assert!(size_of::<PrefixArgs>() == 24);
const _: () = assert!(size_of::<ScanArgs>() == 144);
const _: () = assert!(size_of::<AddressMessageArgs>() == 32);
const _: () = assert!(size_of::<PackedAddressMessageArgs>() == 56);
const _: () = assert!(size_of::<DecodeArgs>() == 168);
const _: () = assert!(size_of::<RoundArgs>() == 88);
const _: () = assert!(size_of::<CycleMessageArgs>() == 64);
const _: () = assert!(size_of::<PointArgs>() == 280);
const _: () = assert!(size_of::<ClaimsArgs>() == 104);
const _: () = {
    assert!(size_of::<FinishArgs>() == 56);
    assert!(std::mem::offset_of!(FinishArgs, packet) == 40);
    assert!(std::mem::offset_of!(FinishArgs, len) == 48);
    assert!(size_of::<CopyArgs>() == 24);
    assert!(std::mem::offset_of!(CopyArgs, first) == 16);
};
const _: () = assert!(size_of::<ValueDecodeArgs>() == 120);
const _: () = assert!(size_of::<ValueRoundArgs>() == 112);
const _: () = assert!(size_of::<ValueMessageArgs>() == 72);
const _: () = assert!(size_of::<ValueTerminalArgs>() == 48);
const _: () = assert!(size_of::<PairedDeltasArgs>() == 80);
const _: () = assert!(size_of::<PairedScanArgs>() == 160);
const _: () = assert!(size_of::<PairedDecodeArgs>() == 216);
const _: () = assert!(size_of::<PairedRoundArgs>() == 120);
const _: () = assert!(size_of::<PairedValueDecodeArgs>() == 176);
const _: () = assert!(size_of::<PairedValueRoundArgs>() == 144);
const _: () = assert!(size_of::<PairedValueTerminalArgs>() == 72);

/// One kernel launch of a register step.
#[derive(Clone, Copy)]
pub(crate) enum Launch<'a> {
    Deltas(&'a DeltasArgs),
    Prefix(&'a PrefixArgs),
    Scan(&'a ScanArgs),
    AddressMessage(&'a AddressMessageArgs),
    PackedAddressMessage(&'a PackedAddressMessageArgs),
    Decode(&'a DecodeArgs),
    Round(&'a RoundArgs),
    CycleMessage(&'a CycleMessageArgs),
    Point(&'a PointArgs),
    Claims(&'a ClaimsArgs),
    Finish(&'a FinishArgs),
    Copy(&'a CopyArgs),
    ValueDecode(&'a ValueDecodeArgs),
    ValueRound(&'a ValueRoundArgs),
    ValueMessage(&'a ValueMessageArgs),
    ValueTerminal(&'a ValueTerminalArgs),
    PairedDeltas(&'a PairedDeltasArgs),
    PairedScan(&'a PairedScanArgs),
    PairedScanPacked(&'a PairedScanArgs),
    PairedDecode(&'a PairedDecodeArgs),
    PairedRound(&'a PairedRoundArgs),
    PairedCycleMessage(&'a CycleMessageArgs),
    PairedClaims(&'a ClaimsArgs),
    PairedFinish(&'a FinishArgs),
    PairedCopy(&'a CopyArgs),
    PairedValueDecode(&'a PairedValueDecodeArgs),
    PairedValueRound(&'a PairedValueRoundArgs),
    PairedValueTerminal(&'a PairedValueTerminalArgs),
}

/// The only device calls a register step makes: kernel launches. None waits.
pub(crate) trait Kernels {
    /// Enqueues `launch` on `stream` and returns its launch status.
    ///
    /// # Safety
    /// Every address in the arguments is live device memory of the length the
    /// kernel reads or writes, and stays so until the kernel completes.
    unsafe fn launch(&self, launch: Launch<'_>, stream: Handle) -> Status;
}

macro_rules! launchers {
    ($($name:ident($args:ty);)*) => {
        #[cfg(feature = "cuda")]
        mod raw {
            use super::*;
            extern "C" {
                $(pub(super) fn $name(args: *const $args, stream: Handle) -> Status;)*
            }
        }
        $(
            #[cfg(feature = "cuda")]
            unsafe fn $name(args: &$args, stream: Handle) -> Status {
                telemetry::called(stringify!($name));
                // SAFETY: forwarded from the caller; the launcher copies `args` by value.
                unsafe { raw::$name(args, stream) }
            }
            #[cfg(not(feature = "cuda"))]
            unsafe fn $name(_: &$args, _: Handle) -> Status {
                ERROR_NO_DEVICE
            }
        )*
    };
}

launchers! {
    bjg_registers_deltas(DeltasArgs);
    bjg_registers_prefix(PrefixArgs);
    bjg_registers_scan(ScanArgs);
    bjg_registers_address_message(AddressMessageArgs);
    bjg_registers_packed_address_message(PackedAddressMessageArgs);
    bjg_registers_decode(DecodeArgs);
    bjg_registers_round(RoundArgs);
    bjg_registers_cycle_message(CycleMessageArgs);
    bjg_registers_point(PointArgs);
    bjg_registers_claims(ClaimsArgs);
    bjg_registers_finish(FinishArgs);
    bjg_registers_copy(CopyArgs);
    bjg_registers_value_decode(ValueDecodeArgs);
    bjg_registers_value_round(ValueRoundArgs);
    bjg_registers_value_message(ValueMessageArgs);
    bjg_registers_value_terminal(ValueTerminalArgs);
    bjg_registers_paired_deltas(PairedDeltasArgs);
    bjg_registers_paired_scan(PairedScanArgs);
    bjg_registers_paired_scan_packed(PairedScanArgs);
    bjg_registers_paired_decode(PairedDecodeArgs);
    bjg_registers_paired_round(PairedRoundArgs);
    bjg_registers_paired_cycle_message(CycleMessageArgs);
    bjg_registers_paired_claims(ClaimsArgs);
    bjg_registers_paired_finish(FinishArgs);
    bjg_registers_paired_copy(CopyArgs);
    bjg_registers_paired_value_decode(PairedValueDecodeArgs);
    bjg_registers_paired_value_round(PairedValueRoundArgs);
    bjg_registers_paired_value_terminal(PairedValueTerminalArgs);
}

/// The CUDA launchers of `cuda/device/registers.cu`.
pub(crate) struct Cuda;

impl Kernels for Cuda {
    unsafe fn launch(&self, launch: Launch<'_>, stream: Handle) -> Status {
        // SAFETY: forwarded from this function's contract.
        unsafe {
            match launch {
                Launch::Deltas(args) => bjg_registers_deltas(args, stream),
                Launch::Prefix(args) => bjg_registers_prefix(args, stream),
                Launch::Scan(args) => bjg_registers_scan(args, stream),
                Launch::AddressMessage(args) => bjg_registers_address_message(args, stream),
                Launch::PackedAddressMessage(args) => {
                    bjg_registers_packed_address_message(args, stream)
                }
                Launch::Decode(args) => bjg_registers_decode(args, stream),
                Launch::Round(args) => bjg_registers_round(args, stream),
                Launch::CycleMessage(args) => bjg_registers_cycle_message(args, stream),
                Launch::Point(args) => bjg_registers_point(args, stream),
                Launch::Claims(args) => bjg_registers_claims(args, stream),
                Launch::Finish(args) => bjg_registers_finish(args, stream),
                Launch::Copy(args) => bjg_registers_copy(args, stream),
                Launch::ValueDecode(args) => bjg_registers_value_decode(args, stream),
                Launch::ValueRound(args) => bjg_registers_value_round(args, stream),
                Launch::ValueMessage(args) => bjg_registers_value_message(args, stream),
                Launch::ValueTerminal(args) => bjg_registers_value_terminal(args, stream),
                Launch::PairedDeltas(args) => bjg_registers_paired_deltas(args, stream),
                Launch::PairedScan(args) => bjg_registers_paired_scan(args, stream),
                Launch::PairedScanPacked(args) => bjg_registers_paired_scan_packed(args, stream),
                Launch::PairedDecode(args) => bjg_registers_paired_decode(args, stream),
                Launch::PairedRound(args) => bjg_registers_paired_round(args, stream),
                Launch::PairedCycleMessage(args) => {
                    bjg_registers_paired_cycle_message(args, stream)
                }
                Launch::PairedClaims(args) => bjg_registers_paired_claims(args, stream),
                Launch::PairedFinish(args) => bjg_registers_paired_finish(args, stream),
                Launch::PairedCopy(args) => bjg_registers_paired_copy(args, stream),
                Launch::PairedValueDecode(args) => bjg_registers_paired_value_decode(args, stream),
                Launch::PairedValueRound(args) => bjg_registers_paired_value_round(args, stream),
                Launch::PairedValueTerminal(args) => {
                    bjg_registers_paired_value_terminal(args, stream)
                }
            }
        }
    }
}

/// Enqueues `launches` in order and returns the first failing status.
///
/// # Safety
/// As for [`Kernels::launch`], for every launch.
pub(crate) unsafe fn launch_all(
    kernels: &impl Kernels,
    stream: Handle,
    launches: &[Launch<'_>],
) -> Status {
    for &launch in launches {
        // SAFETY: forwarded from this function's contract.
        let status = unsafe { kernels.launch(launch, stream) };
        if status != SUCCESS {
            return status;
        }
    }
    SUCCESS
}
