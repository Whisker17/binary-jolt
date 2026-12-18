//! Typed errors: device faults, which poison the proof context, and caller
//! errors in op or plan geometry, which never reach the device.

use thiserror::Error;

use crate::device::budget::Refusal;
use crate::device::ffi::{self, Status, ERROR_INSUFFICIENT_DRIVER, ERROR_NO_DEVICE};

/// A CUDA runtime call that returned an error status.
#[derive(Clone, Debug, PartialEq, Eq, Error)]
#[error("{call} returned {name} ({code})")]
pub struct CudaFault {
    pub call: &'static str,
    pub code: i32,
    pub name: String,
}

impl CudaFault {
    pub(crate) fn new(call: &'static str, status: Status) -> Self {
        Self {
            call,
            code: status,
            name: ffi::error_name(status),
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Error)]
pub enum GpuError {
    /// The build has no `cuda` feature, or the runtime finds no usable device.
    #[error("no CUDA device: {0}")]
    NoDevice(CudaFault),
    /// The first device fault of the proof context. Every later sync and op of
    /// that context returns it.
    #[error("device fault: {0}")]
    Device(CudaFault),
    /// The device's compute capability has no kernel image in this build.
    #[error("compute capability {major}.{minor}; device code targets sm_89, sm_100, and sm_120")]
    Capability { major: u32, minor: u32 },
    /// Another proof context holds this device's arena.
    #[error("device {ordinal} already has a live proof context")]
    Busy { ordinal: usize },
    #[error(transparent)]
    Refused(#[from] Refusal),
    #[error(transparent)]
    Op(#[from] OpError),
}

/// Caller geometry an op, table or upload rejects before any device work.
#[derive(Clone, Debug, PartialEq, Eq, Error)]
pub enum OpError {
    #[error("tables have lengths {left} and {right}; they must be equal")]
    LengthMismatch { left: usize, right: usize },
    #[error("CUDA device ordinal {ordinal} does not fit in an int")]
    Ordinal { ordinal: usize },
    #[error("the requested table or arena address overflows the address space")]
    Address,
    #[error("output table holds {capacity} entries; the op writes {needed}")]
    Capacity { needed: usize, capacity: usize },
    #[error("WHIR query readbacks need {needed} pinned bytes but admission reserved {capacity}")]
    WhirReadbackCapacity { needed: usize, capacity: usize },
    #[error("a point of {vars} variables exceeds the {max}-variable limit")]
    PointTooLong { vars: usize, max: usize },
    #[error("an eq table of {vars} variables has {len} entries at most 2^{vars}")]
    PrefixTooLong { len: usize, vars: usize },
    #[error("the split eq of an empty point is undefined")]
    EmptyPoint,
    #[error("scalar entry {index} is outside a table of length {len}")]
    ScalarIndex { index: usize, len: usize },
    #[error("a table or upload belongs to another proof context or plan")]
    ForeignTable,
    #[error("the shape plans another arena than the one the device allocated")]
    ForeignPlan,
    #[error("planned table {index} is already held by a live handle")]
    Taken { index: usize },
    #[error("planned table {index} shares memory with live table {live}")]
    Overlap { index: usize, live: usize },
    #[error("no unleased adoption region holds {len} elements of {element} bytes")]
    AdoptionUnavailable { len: usize, element: usize },
    #[error("the device already has a staged upload awaiting submission")]
    UploadBusy,
    #[error("the proof's stream submission counter is exhausted")]
    Sequence,
    #[error("{len} elements of {element} bytes overflow the address space")]
    Bytes { len: usize, element: usize },
}

impl GpuError {
    /// The error for a failed runtime call: no usable device, or a device fault.
    pub(crate) fn from_status(call: &'static str, status: Status) -> Self {
        let fault = CudaFault::new(call, status);
        if matches!(status, ERROR_NO_DEVICE | ERROR_INSUFFICIENT_DRIVER) {
            Self::NoDevice(fault)
        } else {
            Self::Device(fault)
        }
    }
}
