use std::ffi::c_void;
use std::mem::size_of;

use super::compact::compact_partials_fields;
use super::COMPACT_PORT_MAX_BLOCKS;
#[cfg(not(feature = "cuda"))]
use crate::device::ffi::ERROR_NO_DEVICE;
use crate::device::ffi::{Handle, Status};
#[cfg(feature = "cuda")]
use crate::device::telemetry;

// Size the grid before the live clamp. Extra physical warps share a block's partial row.
pub(super) fn round_blocks(
    pairs: u64,
    num_members: usize,
    partials_cap: usize,
    multiprocessors: u32,
) -> Option<usize> {
    let capacity = partials_cap.checked_div(compact_partials_fields(num_members, 1))?;
    let mut cap = capacity.min(COMPACT_PORT_MAX_BLOCKS);
    if multiprocessors != 0 {
        cap = cap.min(4 * multiprocessors as usize);
    }
    (cap != 0).then(|| {
        usize::try_from(pairs.div_ceil(2))
            .unwrap_or(cap)
            .clamp(1, cap)
    })
}

/// `HostedPortReplyArgs` in `cuda/device/hosted_records.cu`.
#[derive(Clone, Copy, Debug)]
#[repr(C)]
pub struct PortReplyArgs {
    pub partials: *const c_void,
    pub interpolation: *const c_void,
    pub coefficient: *const c_void,
    pub out: *const c_void,
    pub claim_poly: *mut c_void,
    pub prev_challenge: *const c_void,
    pub blocks: u32,
    pub width: u32,
    pub degree: u32,
    pub prev_width: u32,
    pub skip_sample_one: u32,
    pub reserved: u32,
}

const _: () = assert!(size_of::<PortReplyArgs>() == 72);

#[cfg(feature = "cuda")]
mod raw {
    use super::{Handle, PortReplyArgs, Status};

    extern "C" {
        pub(super) fn bjg_hosted_ports_reply(args: *const PortReplyArgs, stream: Handle) -> Status;
    }
}

/// Launches the stride-32 port reply/interpolation kernel.
///
/// # Safety
/// Every device pointer in `args` must stay live for the extent the kernel reads or writes.
#[cfg(feature = "cuda")]
pub unsafe fn launch_port_reply(args: &PortReplyArgs, stream: Handle) -> Status {
    telemetry::called("bjg_hosted_ports_reply");
    // SAFETY: forwarded from caller contract; launcher copies `args` by value.
    unsafe { raw::bjg_hosted_ports_reply(args, stream) }
}

/// Without CUDA returns `ERROR_NO_DEVICE`.
///
/// # Safety
/// Same signature as the CUDA launcher.
#[cfg(not(feature = "cuda"))]
pub unsafe fn launch_port_reply(_: &PortReplyArgs, _: Handle) -> Status {
    ERROR_NO_DEVICE
}
