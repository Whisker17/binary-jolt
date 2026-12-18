//! The launcher of `cuda/device/reduce_family.cu`. With feature `cuda` it links
//! the kernel (`build.rs`); without it, it returns `cudaErrorNoDevice` as the
//! other launchers in `crate::device::ffi` do.

use super::FamilyArgs;
#[cfg(not(feature = "cuda"))]
use crate::device::ffi::ERROR_NO_DEVICE;
use crate::device::ffi::{Handle, Status};

#[cfg(feature = "cuda")]
mod raw {
    use super::*;

    extern "C" {
        #[link_name = "bjg_reduce_family"]
        pub(super) fn bjg_reduce_family(
            args: *const FamilyArgs,
            kernel: u32,
            stream: Handle,
        ) -> Status;
    }
}

/// Enqueues launch `kernel` (bind, rows, tables or finish) of one family round.
///
/// # Safety
/// `args` points to arguments whose addresses are live device memory of the
/// lengths the job program reads and writes.
#[cfg(feature = "cuda")]
pub(super) unsafe fn bjg_reduce_family(
    args: *const FamilyArgs,
    kernel: u32,
    stream: Handle,
) -> Status {
    crate::device::telemetry::called("bjg_reduce_family");
    // SAFETY: forwarded from the caller; the launcher copies the arguments.
    unsafe { raw::bjg_reduce_family(args, kernel, stream) }
}

/// Without a device every launch fails as the runtime does on a machine without a GPU.
///
/// # Safety
/// None; the signature matches the device build.
#[cfg(not(feature = "cuda"))]
pub(super) unsafe fn bjg_reduce_family(_: *const FamilyArgs, _: u32, _: Handle) -> Status {
    ERROR_NO_DEVICE
}
