//! Device-wide arena, streams and transfer resources.

pub(crate) mod advice;
mod budget;
mod context;
pub(crate) mod encoding;
mod error;
mod expand;
mod ffi;
pub(crate) mod image;
pub(crate) mod keccak;
pub(crate) mod launch;
pub mod ops;
mod plan;
pub mod replay;
pub mod schedule;
mod table;
pub mod telemetry;
#[cfg(all(test, not(feature = "cuda")))]
pub(crate) use ffi::emulation;
#[cfg(not(feature = "cuda"))]
pub(crate) use ffi::unlinked as resident_unlinked;
#[cfg(feature = "cuda")]
pub(crate) use telemetry::called as count_launch;
#[cfg(feature = "cuda")]
pub(crate) use telemetry::called as resident_launch_called;
mod upload;
pub mod whir;

#[cfg(all(test, not(feature = "cuda")))]
pub(crate) use budget::placed_reduce_program;
pub use budget::{
    advice_identity_bytes, advice_slot_bytes, check_rule49_fit, fits, fits_rule49,
    role_external_ingress_bound, scheduled_identity_bytes, snapshot_identity_bytes,
    snapshot_slot_bytes, ContinuationCapacity, ContinuationCut, ContinuationPlanError,
    ExpandRefusal, Refusal, Rule49Bounds, Rule49Fit, Rv64iPlanError, Shape, StreamFitReceipt,
    StrictReleaseCapacities, ADVICE_SLOT_BYTES, ARENA_RESERVE_BYTES, DEVICE_BYTES,
    FORECAST_PROXY_BYTES, MAX_CHECKPOINTS_PER_CUT, MAX_SOURCE_COPY_NODES,
    RAM25_SNAPSHOT_SLOT_BYTES, SOURCE_EXTENSION_BYTES, WARM_CONTROL_CAP_BYTES, WORKER_AUTH_BYTES,
    X_WARM_CONTROL_SHARE_BYTES,
};
pub(crate) use budget::{family_prefix_shares, fits_regenerating, mixed, BITZ_FRONT};
pub(crate) use budget::{
    MEMORY_BYTECODE, MEMORY_READ, MEMORY_VALUE, OUTER, ROUTER_CYCLES, ROUTER_SLOTS,
};
#[cfg(all(test, feature = "cuda"))]
pub(crate) use budget::{OPEN, REDUCE_CYCLES};
pub use context::ProofContext;
pub(crate) use context::RegionLease;
pub use error::{CudaFault, GpuError, OpError};
#[cfg(feature = "test-utils")]
pub use expand::expansion_prebuild_pool_threads;
#[cfg(all(test, feature = "cuda"))]
pub(crate) use expand::CpuWords;
pub(crate) use expand::{
    expand, ConstantSuffix, EarlyPrebuildSlot, ExpandSource, HostScratch, PendingPrebuild,
    Prebuilt, ProgramStatics, RamDigest, ReadPortScratch, StreamInputs,
};
pub use expand::{prime_expansion_prebuild_pool, ExpandCapacity, ExpandedTrace};
pub use ffi::prefer_eager_module_loading;
pub(crate) use ffi::{Handle, Status};
pub use ops::{add, bind, bind_round, eq, mul, round, split_eq, sum, Scalar};
pub use plan::{ArenaPlan, PlanError, Region, TableId};
pub(crate) use plan::{StaticInput, SCRATCH_PARTIALS};
#[cfg(any(test, feature = "test-utils"))]
use schedule::receipts::VramSummary;
#[cfg(test)]
pub(crate) use table::bytes_of;
pub use table::{DeviceCopy, DeviceTable};
pub use telemetry::DeviceTelemetry;
pub use upload::{PinnedUpload, StagedUpload};
pub use whir::prime_staging_pack_pool;

/// Running device memory peaks captured when the isolated VRAM audit is active.
#[cfg(any(test, feature = "test-utils"))]
pub fn vram_summary() -> Option<VramSummary> {
    #[cfg(all(feature = "cuda", feature = "test-utils"))]
    {
        ffi::vram::summary()
    }
    #[cfg(not(all(feature = "cuda", feature = "test-utils")))]
    {
        None
    }
}

use binary_jolt_prover::prover::record_warm_teardown_fault;
use rayon::prelude::{ParallelIterator, ParallelSliceMut};
#[cfg(all(test, feature = "test-utils", not(feature = "cuda")))]
use std::cell::{Cell, UnsafeCell};
use std::ffi::c_int;
use std::mem;
use std::ptr;
use std::slice;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, PoisonError};

#[cfg(feature = "cuda")]
use ffi::cuda_stream_synchronize;
use ffi::{
    cuda_device_get_attribute, cuda_device_get_stream_priority_range, cuda_event_create_with_flags,
    cuda_event_destroy, cuda_free, cuda_free_host, cuda_get_last_error, cuda_host_alloc,
    cuda_malloc, cuda_set_device, cuda_stream_create_with_priority, cuda_stream_destroy,
    DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR, DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR,
    DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT, ERROR_MEMORY_ALLOCATION, EVENT_DISABLE_TIMING,
    HOST_ALLOC_DEFAULT, STREAM_NON_BLOCKING, SUCCESS,
};
use whir::{AUX_CODEWORD, CODEWORD};

#[cfg(all(test, feature = "test-utils", not(feature = "cuda")))]
thread_local! {
    pub(crate) static HOST_ARENA_ALLOCATIONS: Cell<usize> = const { Cell::new(0) };
}

/// Pre-initialized CUDA context, streams, events, and pinned upload slabs for
/// one proving request. Drops every handle when the request finishes so no
/// block-derived or device state survives across requests.
#[derive(Clone, Debug)]
pub struct WarmPool {
    inner: Arc<WarmPoolInner>,
}

#[derive(Debug)]
struct WarmPoolInner {
    ordinal: c_int,
    multiprocessors: u32,
    handles: Mutex<Option<WarmHandles>>,
    strict_teardown: bool,
    faulted: AtomicBool,
}

#[derive(Debug)]
struct WarmHandles {
    ordinal: c_int,
    compute: Handle,
    copy: Handle,
    before_copy: Handle,
    uploads: [UploadSlot; 2],
    upload_bytes: [usize; 2],
    #[cfg(feature = "cuda")]
    staging: IngressStaging,
    strict_teardown: bool,
}

// SAFETY: CUDA owns the objects behind these handles and allows transferring
// them across host threads once bound to `ordinal`.
unsafe impl Send for WarmHandles {}

impl WarmHandles {
    fn has_handles(&self) -> bool {
        #[cfg(feature = "cuda")]
        if self.staging.has_handles() {
            return true;
        }
        !self.compute.is_null()
            || !self.copy.is_null()
            || !self.before_copy.is_null()
            || self
                .uploads
                .iter()
                .any(|slot| !slot.done.is_null() || !slot.host.is_null())
    }

    fn release_checked(&mut self) -> Result<(), GpuError> {
        if !self.has_handles() {
            return Ok(());
        }
        let mut first_error = None;
        // SAFETY: every non-null handle was created on `self.ordinal` and is
        // no longer owned by any live `DeviceInner`.
        unsafe {
            let selected = cuda_set_device(self.ordinal);
            if selected != SUCCESS {
                let _ = first_error
                    .get_or_insert_with(|| GpuError::from_status("cudaSetDevice", selected));
            }
            #[cfg(feature = "cuda")]
            {
                let (_, error) = self.staging.destroy_checked(None);
                if let Some(error) = error {
                    let _ = first_error.get_or_insert(error);
                }
            }
            for slot in &mut self.uploads {
                if !slot.done.is_null() {
                    let status = cuda_event_destroy(slot.done);
                    slot.done = ptr::null_mut();
                    if status != SUCCESS {
                        let _ = first_error.get_or_insert_with(|| {
                            GpuError::from_status("cudaEventDestroy", status)
                        });
                    }
                }
                if !slot.host.is_null() {
                    let status = cuda_free_host(slot.host);
                    slot.host = ptr::null_mut();
                    if status != SUCCESS {
                        let _ = first_error
                            .get_or_insert_with(|| GpuError::from_status("cudaFreeHost", status));
                    }
                }
            }
            if !self.before_copy.is_null() {
                let status = cuda_event_destroy(self.before_copy);
                self.before_copy = ptr::null_mut();
                if status != SUCCESS {
                    let _ = first_error
                        .get_or_insert_with(|| GpuError::from_status("cudaEventDestroy", status));
                }
            }
            if !self.copy.is_null() {
                let status = cuda_stream_destroy(self.copy);
                self.copy = ptr::null_mut();
                if status != SUCCESS {
                    let _ = first_error
                        .get_or_insert_with(|| GpuError::from_status("cudaStreamDestroy", status));
                }
            }
            if !self.compute.is_null() {
                let status = cuda_stream_destroy(self.compute);
                self.compute = ptr::null_mut();
                if status != SUCCESS {
                    let _ = first_error
                        .get_or_insert_with(|| GpuError::from_status("cudaStreamDestroy", status));
                }
            }
        }
        match first_error {
            None => Ok(()),
            Some(error) => Err(error),
        }
    }
}

impl Drop for WarmHandles {
    fn drop(&mut self) {
        if self.strict_teardown {
            if let Err(error) = self.release_checked() {
                record_warm_teardown_fault(|| format!("warm handle teardown failed: {error}"));
            }
            return;
        }
        // SAFETY: every non-null handle was created on `self.ordinal` and is
        // no longer owned by any live `DeviceInner`.
        unsafe {
            let _ = cuda_set_device(self.ordinal);
            #[cfg(feature = "cuda")]
            self.staging.destroy(false);
            for slot in &mut self.uploads {
                if !slot.done.is_null() {
                    let _ = cuda_event_destroy(slot.done);
                    slot.done = ptr::null_mut();
                }
                if !slot.host.is_null() {
                    let _ = cuda_free_host(slot.host);
                    slot.host = ptr::null_mut();
                }
            }
            if !self.before_copy.is_null() {
                let _ = cuda_event_destroy(self.before_copy);
                self.before_copy = ptr::null_mut();
            }
            if !self.copy.is_null() {
                let _ = cuda_stream_destroy(self.copy);
                self.copy = ptr::null_mut();
            }
            if !self.compute.is_null() {
                let _ = cuda_stream_destroy(self.compute);
                self.compute = ptr::null_mut();
            }
        }
    }
}

/// Maximum bytes per pinned copy-stream upload slot (two slots of 16 MiB each).
pub(crate) const UPLOAD_SLOT_CAP_BYTES: usize = 16 << 20;
/// Maximum bytes for the compute-stream WHIR staging sub-slab in slot 0.
const WHIR_TRANSFER_CAP_BYTES: usize = 16 << 20;
/// Pinned slab size pre-allocated per slot in [`WarmPool`] (64 MiB total).
const WARM_UPLOAD_SLAB_BYTES: usize = 32 << 20;

/// Pinned upload slot hint for a `2^log_t`-cycle trace so background warmup
/// avoids reallocation when the cut plan arrives.
pub fn warm_upload_hint(_log_t: u8) -> (usize, usize) {
    (WARM_UPLOAD_SLAB_BYTES, WARM_UPLOAD_SLAB_BYTES)
}

impl WarmPool {
    /// Initializes device `ordinal`, checks its compute capability, and
    /// pre-allocates streams, events, and optional zeroed pinned upload slabs.
    pub fn new(ordinal: usize, upload_hint: Option<(usize, usize)>) -> Result<Self, GpuError> {
        Self::create(ordinal, upload_hint, false)
    }

    fn create(
        ordinal: usize,
        upload_hint: Option<(usize, usize)>,
        strict_teardown: bool,
    ) -> Result<Self, GpuError> {
        let ordinal = if cfg!(feature = "cuda") {
            c_int::try_from(ordinal).map_err(|_| OpError::Ordinal { ordinal })?
        } else {
            0
        };
        let module_loading = ffi::module_loading_mode();
        let context = tracing::info_span!(
            "continuation.block.pre.context",
            module_loading = module_loading.as_deref().unwrap_or("unset")
        )
        .entered();
        // SAFETY: select the device on the calling thread before creating resources.
        setup("cudaSetDevice", unsafe { cuda_set_device(ordinal) })?;
        let (major, minor) = compute_capability(ordinal)?;
        check_capability(major, minor)?;
        let multiprocessors = device_attribute(ordinal, DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT)?;
        drop(context);

        let mut handles = WarmHandles {
            ordinal,
            compute: ptr::null_mut(),
            copy: ptr::null_mut(),
            before_copy: ptr::null_mut(),
            uploads: [UploadSlot::default(), UploadSlot::default()],
            upload_bytes: [0, 0],
            #[cfg(feature = "cuda")]
            staging: IngressStaging::default(),
            strict_teardown,
        };
        // SAFETY: all out parameters are writable; `WarmHandles::drop` frees
        // any partial allocations if a subsequent setup call fails.
        unsafe {
            let _span = tracing::info_span!("continuation.block.pre.streams").entered();
            let (least_priority, greatest_priority) = stream_priorities()?;
            #[cfg(not(feature = "cuda"))]
            let _ = least_priority;
            setup(
                "cudaStreamCreateWithPriority",
                cuda_stream_create_with_priority(
                    &raw mut handles.compute,
                    STREAM_NON_BLOCKING,
                    greatest_priority,
                ),
            )?;
            setup(
                "cudaStreamCreateWithPriority",
                cuda_stream_create_with_priority(
                    &raw mut handles.copy,
                    STREAM_NON_BLOCKING,
                    greatest_priority,
                ),
            )?;
            setup(
                "cudaEventCreateWithFlags",
                cuda_event_create_with_flags(&raw mut handles.before_copy, EVENT_DISABLE_TIMING),
            )?;
            let hints = upload_hint.map_or([0, 0], |(s0, s1)| [s0, s1]);
            for (index, slot) in handles.uploads.iter_mut().enumerate() {
                let _slot =
                    tracing::info_span!("continuation.block.pre.upload_slot", index).entered();
                setup(
                    "cudaEventCreateWithFlags",
                    cuda_event_create_with_flags(&raw mut slot.done, EVENT_DISABLE_TIMING),
                )?;
                let bytes = hints[index];
                if bytes != 0 {
                    let mut host = ptr::null_mut();
                    setup(
                        "cudaHostAlloc",
                        cuda_host_alloc(&raw mut host, bytes, HOST_ALLOC_DEFAULT),
                    )?;
                    if !host.is_null() {
                        // SAFETY: the allocation above succeeded and nothing else can reach it yet.
                        ptr::write_bytes(host.cast::<u8>(), 0, bytes);
                    }
                    slot.host = host;
                    handles.upload_bytes[index] = bytes;
                }
            }
            #[cfg(feature = "cuda")]
            if upload_hint.is_some() {
                setup(
                    "cudaStreamCreateWithPriority",
                    cuda_stream_create_with_priority(
                        &raw mut handles.staging.stream,
                        STREAM_NON_BLOCKING,
                        least_priority,
                    ),
                )?;
                setup(
                    "cudaEventCreateWithFlags",
                    cuda_event_create_with_flags(
                        &raw mut handles.staging.done,
                        EVENT_DISABLE_TIMING,
                    ),
                )?;
                setup(
                    "cudaEventCreateWithFlags",
                    cuda_event_create_with_flags(
                        &raw mut handles.staging.after_reduce,
                        EVENT_DISABLE_TIMING,
                    ),
                )?;
                setup(
                    "cudaEventCreateWithFlags",
                    cuda_event_create_with_flags(
                        &raw mut handles.staging.after_expand,
                        EVENT_DISABLE_TIMING,
                    ),
                )?;
                for slot in &mut handles.staging.slots {
                    setup(
                        "cudaEventCreateWithFlags",
                        cuda_event_create_with_flags(&raw mut slot.done, EVENT_DISABLE_TIMING),
                    )?;
                    let mut host = ptr::null_mut();
                    setup(
                        "cudaHostAlloc",
                        cuda_host_alloc(
                            &raw mut host,
                            INGRESS_STAGING_SLOT_BYTES,
                            HOST_ALLOC_DEFAULT,
                        ),
                    )?;
                    if host.is_null() {
                        return Err(GpuError::from_status(
                            "cudaHostAlloc",
                            ERROR_MEMORY_ALLOCATION,
                        ));
                    }
                    ptr::write_bytes(host.cast::<u8>(), 0, INGRESS_STAGING_SLOT_BYTES);
                    slot.host = host;
                }
                handles.staging.slot_bytes = INGRESS_STAGING_SLOT_BYTES;
            }
        }
        Ok(Self {
            inner: Arc::new(WarmPoolInner {
                ordinal,
                multiprocessors,
                handles: Mutex::new(Some(handles)),
                strict_teardown,
                faulted: AtomicBool::new(false),
            }),
        })
    }

    // A working arena holds a pool reference until its final context has drained.
    pub(crate) fn require_idle(&mut self) -> Result<(), GpuError> {
        let ordinal = self.inner.ordinal as usize;
        let inner = Arc::get_mut(&mut self.inner).ok_or(GpuError::Busy { ordinal })?;
        if inner.strict_teardown && inner.faulted.load(Ordering::Acquire) {
            return Err(GpuError::Busy { ordinal });
        }
        let handles = inner
            .handles
            .get_mut()
            .map_err(|_| GpuError::Busy { ordinal })?;
        if handles.is_none() {
            if inner.strict_teardown {
                return Err(GpuError::Busy { ordinal });
            }
            // A failed fence prevents the last device from returning its handles.
            *self = Self::new(ordinal, None)?;
        }
        Ok(())
    }

    /// Warms device `ordinal` with upload slot sizes matching `log_t`.
    pub fn for_log_t(ordinal: usize, log_t: u8) -> Result<Self, GpuError> {
        Self::new(ordinal, Some(warm_upload_hint(log_t)))
    }

    /// Warms device `ordinal` for a persistent warm runner with fail-closed
    /// teardown and recycling checks.
    pub fn for_warm_runner(ordinal: usize, log_t: u8) -> Result<Self, GpuError> {
        Self::create(ordinal, Some(warm_upload_hint(log_t)), true)
    }

    /// Verifies that no live device holds a pool reference and that the last
    /// device drained cleanly, restores both pinned upload slabs to the
    /// program-only `warm_upload_hint(log_t)` sizes, and zeroes every byte so
    /// no data from a preceding block survives.
    pub fn scrub_for_reuse(&mut self, log_t: u8) -> Result<(), GpuError> {
        let ordinal = self.inner.ordinal as usize;
        let inner = Arc::get_mut(&mut self.inner).ok_or(GpuError::Busy { ordinal })?;
        if inner.faulted.load(Ordering::Acquire) {
            return Err(GpuError::Busy { ordinal });
        }
        let handles = inner
            .handles
            .get_mut()
            .map_err(|_| GpuError::Busy { ordinal })?
            .as_mut()
            .ok_or(GpuError::Busy { ordinal })?;
        let (slot0, slot1) = warm_upload_hint(log_t);
        let hints = [slot0, slot1];
        // SAFETY: bind the warmed device before freeing or reallocating any slab.
        if let Err(error) = setup("cudaSetDevice", unsafe { cuda_set_device(handles.ordinal) }) {
            inner.faulted.store(true, Ordering::Release);
            record_warm_teardown_fault(|| format!("warm pool scrub failed: {error}"));
            return Err(error);
        }
        for ((slot, capacity), target) in handles
            .uploads
            .iter_mut()
            .zip(handles.upload_bytes.iter_mut())
            .zip(hints)
        {
            if !slot.host.is_null() && *capacity == target {
                if target != 0 {
                    // SAFETY: `Arc::get_mut` guarantees exclusive ownership of
                    // `WarmHandles`, and the previous device fenced both streams
                    // before returning its slabs to the pool.
                    let bytes =
                        unsafe { slice::from_raw_parts_mut(slot.host.cast::<u8>(), target) };
                    bytes
                        .par_chunks_mut(16 << 20)
                        .for_each(|chunk| chunk.fill(0));
                }
                continue;
            }
            if !slot.host.is_null() {
                // SAFETY: `slot.host` came from `cudaHostAlloc` on `handles.ordinal`
                // and no device context can reach it while `Arc::get_mut` holds.
                let status = unsafe { cuda_free_host(slot.host) };
                slot.host = ptr::null_mut();
                *capacity = 0;
                if let Err(error) = setup("cudaFreeHost", status) {
                    inner.faulted.store(true, Ordering::Release);
                    record_warm_teardown_fault(|| format!("warm pool scrub free failed: {error}"));
                    return Err(error);
                }
            }
            if target != 0 {
                let mut host = ptr::null_mut();
                // SAFETY: `host` is writable and owned by `handles` on success.
                unsafe {
                    setup(
                        "cudaHostAlloc",
                        cuda_host_alloc(&raw mut host, target, HOST_ALLOC_DEFAULT),
                    )?;
                    if !host.is_null() {
                        ptr::write_bytes(host.cast::<u8>(), 0, target);
                    }
                }
                slot.host = host;
                *capacity = target;
            }
        }
        #[cfg(feature = "cuda")]
        if handles.staging.slot_bytes != 0 {
            let slot_bytes = handles.staging.slot_bytes;
            for slot in &mut handles.staging.slots {
                if !slot.host.is_null() {
                    // SAFETY: `Arc::get_mut` guarantees exclusive ownership of
                    // `WarmHandles`, and the previous device fenced its staging
                    // stream before returning its slabs to the pool.
                    let bytes =
                        unsafe { slice::from_raw_parts_mut(slot.host.cast::<u8>(), slot_bytes) };
                    bytes
                        .par_chunks_mut(16 << 20)
                        .for_each(|chunk| chunk.fill(0));
                }
            }
        }
        Ok(())
    }

    /// Releases all warmed CUDA handles and returns the first teardown failure
    /// so runner retirement and final destruction fail closed.
    pub fn finish(mut self) -> Result<(), GpuError> {
        let ordinal = self.inner.ordinal as usize;
        let inner = Arc::get_mut(&mut self.inner).ok_or(GpuError::Busy { ordinal })?;
        let faulted = inner.faulted.load(Ordering::Acquire);
        let handles = inner
            .handles
            .get_mut()
            .unwrap_or_else(PoisonError::into_inner)
            .take();
        let released = match handles {
            Some(mut handles) => handles.release_checked(),
            None => Ok(()),
        };
        if let Err(error) = released {
            inner.faulted.store(true, Ordering::Release);
            if inner.strict_teardown {
                record_warm_teardown_fault(|| format!("warm pool teardown failed: {error}"));
            }
            return Err(error);
        }
        if faulted {
            return Err(GpuError::Busy { ordinal });
        }
        Ok(())
    }

    /// Returns true iff this pool is exclusively owned, holds idle handles whose
    /// pinned upload slab capacities match `warm_upload_hint(log_t)`, and every
    /// byte in both slabs is zero.
    #[cfg(feature = "test-utils")]
    pub fn upload_slabs_clean_for_log_t(&self, log_t: u8) -> bool {
        if Arc::strong_count(&self.inner) != 1 {
            return false;
        }
        let Ok(guard) = self.inner.handles.lock() else {
            return false;
        };
        let Some(handles) = guard.as_ref() else {
            return false;
        };
        let (slot0, slot1) = warm_upload_hint(log_t);
        let hints = [slot0, slot1];
        for ((slot, &capacity), target) in
            handles.uploads.iter().zip(&handles.upload_bytes).zip(hints)
        {
            if capacity != target {
                return false;
            }
            if target != 0 {
                if slot.host.is_null() {
                    return false;
                }
                // SAFETY: `Arc::strong_count == 1` and holding `handles.lock()`
                // guarantees exclusive host access to the idle pinned slab.
                let bytes = unsafe { slice::from_raw_parts(slot.host.cast::<u8>(), target) };
                if bytes.iter().any(|&byte| byte != 0) {
                    return false;
                }
            }
        }
        #[cfg(feature = "cuda")]
        if handles.staging.slot_bytes != 0 {
            let slot_bytes = handles.staging.slot_bytes;
            for slot in &handles.staging.slots {
                if slot.host.is_null() {
                    return false;
                }
                // SAFETY: `Arc::strong_count == 1` and holding `handles.lock()`
                // guarantees exclusive host access to the idle pinned staging slab.
                let bytes = unsafe { slice::from_raw_parts(slot.host.cast::<u8>(), slot_bytes) };
                if bytes.iter().any(|&byte| byte != 0) {
                    return false;
                }
            }
        }
        true
    }
}

/// One runtime for a GPU, with resources shared by its host submission threads.
#[derive(Debug)]
pub struct Device {
    inner: Arc<DeviceInner>,
}

#[derive(Debug)]
pub(crate) struct DeviceInner {
    pub ordinal: c_int,
    pub multiprocessors: u32,
    pub plan: ArenaPlan,
    pub arena: Handle,
    arena_capacity: usize,
    #[cfg(feature = "cuda")]
    arena_generation: u64,
    #[cfg(all(test, not(feature = "cuda")))]
    host_arena: Vec<UnsafeCell<u64>>,
    pub compute: Handle,
    pub copy: Handle,
    pub before_copy: Handle,
    pub active: AtomicBool,
    pub strict_teardown: bool,
    pub teardown_faulted: AtomicBool,
    released: bool,
    pub upload_next: Mutex<usize>,
    pub uploads: [UploadSlot; 2],
    upload_capacities: [usize; 2],
    #[cfg(feature = "cuda")]
    pub staging: IngressStaging,
    pool: Option<Arc<WarmPoolInner>>,
    pub whir_transfer_bytes: usize,
}

#[derive(Debug, Default)]
pub(crate) struct UploadSlot {
    pub host: Handle,
    pub done: Handle,
}

#[cfg(feature = "cuda")]
pub(crate) const INGRESS_STAGING_SLOT_BYTES: usize = 16 << 20;

/// Dedicated stream, events, and pinned double buffer for pipelined
/// cross-chunk compact ingress into the dead arena tail.
#[cfg(feature = "cuda")]
#[derive(Debug, Default)]
pub(crate) struct IngressStaging {
    pub stream: Handle,
    pub done: Handle,
    pub after_reduce: Handle,
    pub after_expand: Handle,
    pub slots: [UploadSlot; 2],
    pub slot_bytes: usize,
}

#[cfg(feature = "cuda")]
impl IngressStaging {
    pub(crate) fn is_ready(&self) -> bool {
        !self.stream.is_null()
            && !self.done.is_null()
            && !self.after_reduce.is_null()
            && !self.after_expand.is_null()
            && self.slot_bytes != 0
            && self
                .slots
                .iter()
                .all(|slot| !slot.host.is_null() && !slot.done.is_null())
    }

    fn has_handles(&self) -> bool {
        !self.stream.is_null()
            || !self.done.is_null()
            || !self.after_reduce.is_null()
            || !self.after_expand.is_null()
            || self
                .slots
                .iter()
                .any(|slot| !slot.done.is_null() || !slot.host.is_null())
    }

    fn take(&mut self) -> Self {
        Self {
            stream: mem::replace(&mut self.stream, ptr::null_mut()),
            done: mem::replace(&mut self.done, ptr::null_mut()),
            after_reduce: mem::replace(&mut self.after_reduce, ptr::null_mut()),
            after_expand: mem::replace(&mut self.after_expand, ptr::null_mut()),
            slots: [
                UploadSlot {
                    host: mem::replace(&mut self.slots[0].host, ptr::null_mut()),
                    done: mem::replace(&mut self.slots[0].done, ptr::null_mut()),
                },
                UploadSlot {
                    host: mem::replace(&mut self.slots[1].host, ptr::null_mut()),
                    done: mem::replace(&mut self.slots[1].done, ptr::null_mut()),
                },
            ],
            slot_bytes: mem::replace(&mut self.slot_bytes, 0),
        }
    }

    /// Destroys every allocated staging handle. Caller must have selected the
    /// owning device on the current thread.
    unsafe fn destroy(&mut self, active: bool) {
        if !self.stream.is_null() && !active {
            // SAFETY: caller selected the owning device and no live context uses this stream.
            let _ = unsafe { cuda_stream_synchronize(self.stream) };
        }
        for slot in &mut self.slots {
            if !slot.done.is_null() {
                // SAFETY: handle was allocated on the selected device.
                let _ = unsafe { cuda_event_destroy(slot.done) };
                slot.done = ptr::null_mut();
            }
            if !(slot.host.is_null() || active) {
                // SAFETY: staging stream is drained when `!active`.
                let _ = unsafe { cuda_free_host(slot.host) };
                slot.host = ptr::null_mut();
            }
        }
        if !self.after_expand.is_null() {
            // SAFETY: handle was allocated on the selected device.
            let _ = unsafe { cuda_event_destroy(self.after_expand) };
            self.after_expand = ptr::null_mut();
        }
        if !self.after_reduce.is_null() {
            // SAFETY: handle was allocated on the selected device.
            let _ = unsafe { cuda_event_destroy(self.after_reduce) };
            self.after_reduce = ptr::null_mut();
        }
        if !self.done.is_null() {
            // SAFETY: handle was allocated on the selected device.
            let _ = unsafe { cuda_event_destroy(self.done) };
            self.done = ptr::null_mut();
        }
        if !self.stream.is_null() {
            // SAFETY: handle was allocated on the selected device.
            let _ = unsafe { cuda_stream_destroy(self.stream) };
            self.stream = ptr::null_mut();
        }
        self.slot_bytes = 0;
    }

    /// Destroys every allocated staging handle, returning `(drained, first_error)`.
    /// Always checks any non-null staging stream unless `pre_synced` already ran
    /// that fence, independently of `active`, and withholds pinned staging slabs
    /// whenever staging synchronization fails.
    /// Caller must have selected the owning device on the current thread.
    unsafe fn destroy_checked(&mut self, pre_synced: Option<bool>) -> (bool, Option<GpuError>) {
        let mut first_error = None;
        let mut drained = pre_synced.unwrap_or(true);
        if pre_synced.is_none() && !self.stream.is_null() {
            // SAFETY: caller selected the owning device; synchronize the staging stream
            // independently of `active` before freeing staging slabs or the arena.
            let status = unsafe { cuda_stream_synchronize(self.stream) };
            if status != SUCCESS {
                drained = false;
                let _ = first_error
                    .get_or_insert_with(|| GpuError::from_status("cudaStreamSynchronize", status));
            }
        }
        for slot in &mut self.slots {
            if !slot.done.is_null() {
                // SAFETY: handle was allocated on the selected device.
                let status = unsafe { cuda_event_destroy(slot.done) };
                slot.done = ptr::null_mut();
                if status != SUCCESS {
                    let _ = first_error
                        .get_or_insert_with(|| GpuError::from_status("cudaEventDestroy", status));
                }
            }
            if !slot.host.is_null() {
                if drained {
                    // SAFETY: staging stream is drained when `drained` is true.
                    let status = unsafe { cuda_free_host(slot.host) };
                    slot.host = ptr::null_mut();
                    if status != SUCCESS {
                        let _ = first_error
                            .get_or_insert_with(|| GpuError::from_status("cudaFreeHost", status));
                    }
                } else {
                    slot.host = ptr::null_mut();
                }
            }
        }
        for event in [
            &mut self.after_expand,
            &mut self.after_reduce,
            &mut self.done,
        ] {
            if !event.is_null() {
                // SAFETY: handle was allocated on the selected device.
                let status = unsafe { cuda_event_destroy(*event) };
                *event = ptr::null_mut();
                if status != SUCCESS {
                    let _ = first_error
                        .get_or_insert_with(|| GpuError::from_status("cudaEventDestroy", status));
                }
            }
        }
        if !self.stream.is_null() {
            // SAFETY: handle was allocated on the selected device.
            let status = unsafe { cuda_stream_destroy(self.stream) };
            self.stream = ptr::null_mut();
            if status != SUCCESS {
                let _ = first_error
                    .get_or_insert_with(|| GpuError::from_status("cudaStreamDestroy", status));
            }
        }
        self.slot_bytes = 0;
        (drained, first_error)
    }
}

// SAFETY: CUDA owns the objects behind these handles and allows their use on
// any thread that selects this device. The last context drains its streams
// before the device can drop.
unsafe impl Send for DeviceInner {}
// SAFETY: the active context serializes submissions and upload_next grants
// exclusive CPU access to pinned memory after its preceding DMA completes.
unsafe impl Sync for DeviceInner {}

impl Device {
    /// Plans the shape and allocates the arena and transfer resources once.
    /// Refuses a device whose compute capability has no kernel image in this
    /// build before allocating anything.
    ///
    /// `cudaHostAlloc` does not initialize memory, so this zeroes every pinned
    /// upload slot over its whole length before the device exists. Later writes
    /// store only [`DeviceCopy`] values, which have no padding, so staging may
    /// borrow any part of a slot as an initialized slice.
    pub fn new(ordinal: usize, shape: &Shape) -> Result<Self, GpuError> {
        Self::new_with_policy(ordinal, shape, false)
    }

    pub(crate) fn new_strict(ordinal: usize, shape: &Shape) -> Result<Self, GpuError> {
        Self::new_with_policy(ordinal, shape, true)
    }

    fn new_with_policy(
        ordinal: usize,
        shape: &Shape,
        strict_teardown: bool,
    ) -> Result<Self, GpuError> {
        let plan = || {
            tracing::info_span!("continuation.block.pre.arena_fit")
                .in_scope(|| fits(shape).map_err(GpuError::from))
        };
        match Self::allocate(ordinal, plan, strict_teardown) {
            Err(GpuError::Device(fault))
                if fault.call == "cudaMalloc" && fault.code == ERROR_MEMORY_ALLOCATION =>
            {
                let retry = tracing::info_span!("continuation.block.pre.arena_refit")
                    .in_scope(|| (fits(shape), fits_regenerating(shape)));
                let plan = match retry {
                    (Ok(preferred), Ok(plan)) if plan.bytes() < preferred.bytes() => plan,
                    _ => return Err(GpuError::Device(fault)),
                };
                // SAFETY: clear this thread's failed allocation status before another
                // attempt so the successful device's first launcher cannot report it.
                let _ = unsafe { cuda_get_last_error() };
                if strict_teardown {
                    Self::allocate(ordinal, || Ok(plan), true)
                } else {
                    Self::with_plan(ordinal, plan)
                }
            }
            result => result,
        }
    }

    /// Plans `shape` and allocates its arena while reusing the context, streams,
    /// events, and zeroed pinned upload slabs from `warm`.
    pub fn new_from_warm(warm: &WarmPool, shape: &Shape) -> Result<Self, GpuError> {
        let plan = || {
            tracing::info_span!("continuation.block.pre.arena_fit")
                .in_scope(|| fits(shape).map_err(GpuError::from))
        };
        match Self::allocate_from_warm(warm, plan) {
            Err(GpuError::Device(fault))
                if fault.call == "cudaMalloc" && fault.code == ERROR_MEMORY_ALLOCATION =>
            {
                let retry = tracing::info_span!("continuation.block.pre.arena_refit")
                    .in_scope(|| (fits(shape), fits_regenerating(shape)));
                let plan = match retry {
                    (Ok(preferred), Ok(plan)) if plan.bytes() < preferred.bytes() => plan,
                    _ => return Err(GpuError::Device(fault)),
                };
                // SAFETY: clear this thread's failed allocation status before another
                // attempt so the successful device's first launcher cannot report it.
                let _ = unsafe { cuda_get_last_error() };
                Self::allocate_from_warm(warm, || Ok(plan))
            }
            result => result,
        }
    }

    /// Consumes this device and verifies that no `ProofContext` or table still
    /// holds a live reference, that the last context drained cleanly, and that
    /// every CUDA release call succeeded.
    pub(crate) fn finish_idle(self) -> Result<(), GpuError> {
        let ordinal = self.inner.ordinal as usize;
        let mut inner = Arc::try_unwrap(self.inner).map_err(|_| GpuError::Busy { ordinal })?;
        inner.release_resources()
    }

    fn with_plan(ordinal: usize, plan: ArenaPlan) -> Result<Self, GpuError> {
        Self::allocate(ordinal, || Ok(plan), false)
    }

    fn allocate_from_warm(
        warm: &WarmPool,
        plan: impl FnOnce() -> Result<ArenaPlan, GpuError>,
    ) -> Result<Self, GpuError> {
        let ordinal = warm.inner.ordinal;
        // SAFETY: bind the warmed device on the calling thread before allocation.
        setup("cudaSetDevice", unsafe { cuda_set_device(ordinal) })?;
        let plan = plan()?;
        let bytes = usize::try_from(plan.bytes()).map_err(|_| OpError::Address)?;
        let mut device = DeviceInner::empty(ordinal, warm.inner.multiprocessors, plan);
        device.strict_teardown = warm.inner.strict_teardown;
        let needed_uploads = upload_slab_bytes(&device.plan, device.whir_transfer_bytes)?;
        let allocation = tracing::info_span!("continuation.block.pre.arena_alloc", bytes).entered();
        // SAFETY: `device.arena` is writable on `ordinal`.
        setup("cudaMalloc", unsafe {
            cuda_malloc(&raw mut device.arena, bytes)
        })?;
        device.arena_capacity = bytes;
        #[cfg(feature = "cuda")]
        {
            device.arena_generation = 1;
        }
        drop(allocation);

        let pooled = warm
            .inner
            .handles
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .take();
        if let Some(mut handles) = pooled {
            let transfer = (|| -> Result<(), GpuError> {
                device.compute = mem::replace(&mut handles.compute, ptr::null_mut());
                device.copy = mem::replace(&mut handles.copy, ptr::null_mut());
                device.before_copy = mem::replace(&mut handles.before_copy, ptr::null_mut());
                #[cfg(feature = "cuda")]
                {
                    device.staging = handles.staging.take();
                }
                for (index, slot) in device.uploads.iter_mut().enumerate() {
                    slot.done = mem::replace(&mut handles.uploads[index].done, ptr::null_mut());
                    let needed = needed_uploads[index];
                    if !handles.uploads[index].host.is_null()
                        && handles.upload_bytes[index] >= needed
                    {
                        slot.host = mem::replace(&mut handles.uploads[index].host, ptr::null_mut());
                        device.upload_capacities[index] = handles.upload_bytes[index];
                    } else {
                        if warm.inner.strict_teardown && !handles.uploads[index].host.is_null() {
                            // SAFETY: `handles` was exclusively removed from the idle pool.
                            let status = unsafe { cuda_free_host(handles.uploads[index].host) };
                            handles.uploads[index].host = ptr::null_mut();
                            handles.upload_bytes[index] = 0;
                            if status != SUCCESS {
                                let error = GpuError::from_status("cudaFreeHost", status);
                                record_warm_teardown_fault(|| {
                                    format!("displaced warm slab free failed: {error}")
                                });
                                return Err(error);
                            }
                        }
                        let _slot =
                            tracing::info_span!("continuation.block.pre.upload_slot", index)
                                .entered();
                        let mut host = ptr::null_mut();
                        // SAFETY: `host` is writable and owned by `device` on success.
                        unsafe {
                            setup(
                                "cudaHostAlloc",
                                cuda_host_alloc(&raw mut host, needed, HOST_ALLOC_DEFAULT),
                            )?;
                            if !host.is_null() {
                                ptr::write_bytes(host.cast::<u8>(), 0, needed);
                            }
                        }
                        slot.host = host;
                        device.upload_capacities[index] = needed;
                    }
                }
                Ok(())
            })();
            if let Err(error) = transfer {
                if warm.inner.strict_teardown {
                    warm.inner.faulted.store(true, Ordering::Release);
                    device.teardown_faulted.store(true, Ordering::Release);
                }
                return Err(error);
            }
            device.pool = Some(Arc::clone(&warm.inner));
            return Ok(Self {
                inner: Arc::new(device),
            });
        }

        // SAFETY: all out parameters are writable. `DeviceInner::drop` frees
        // any partial allocations if a subsequent setup call fails.
        unsafe {
            let _span = tracing::info_span!("continuation.block.pre.streams").entered();
            let (_, greatest_priority) = stream_priorities()?;
            setup(
                "cudaStreamCreateWithPriority",
                cuda_stream_create_with_priority(
                    &raw mut device.compute,
                    STREAM_NON_BLOCKING,
                    greatest_priority,
                ),
            )?;
            setup(
                "cudaStreamCreateWithPriority",
                cuda_stream_create_with_priority(
                    &raw mut device.copy,
                    STREAM_NON_BLOCKING,
                    greatest_priority,
                ),
            )?;
            setup(
                "cudaEventCreateWithFlags",
                cuda_event_create_with_flags(&raw mut device.before_copy, EVENT_DISABLE_TIMING),
            )?;
            for (index, slot) in device.uploads.iter_mut().enumerate() {
                let _slot =
                    tracing::info_span!("continuation.block.pre.upload_slot", index).entered();
                setup(
                    "cudaEventCreateWithFlags",
                    cuda_event_create_with_flags(&raw mut slot.done, EVENT_DISABLE_TIMING),
                )?;
                let mut host = ptr::null_mut();
                let needed = needed_uploads[index];
                setup(
                    "cudaHostAlloc",
                    cuda_host_alloc(&raw mut host, needed, HOST_ALLOC_DEFAULT),
                )?;
                if !host.is_null() {
                    // SAFETY: the allocation above succeeded and nothing else can reach it yet.
                    ptr::write_bytes(host.cast::<u8>(), 0, needed);
                }
                slot.host = host;
                device.upload_capacities[index] = needed;
            }
        }
        Ok(Self {
            inner: Arc::new(device),
        })
    }

    fn allocate(
        ordinal: usize,
        plan: impl FnOnce() -> Result<ArenaPlan, GpuError>,
        strict_teardown: bool,
    ) -> Result<Self, GpuError> {
        let ordinal = if cfg!(feature = "cuda") {
            c_int::try_from(ordinal).map_err(|_| OpError::Ordinal { ordinal })?
        } else {
            0
        };
        let module_loading = ffi::module_loading_mode();
        let context = tracing::info_span!(
            "continuation.block.pre.context",
            module_loading = module_loading.as_deref().unwrap_or("unset")
        )
        .entered();
        // SAFETY: select the device on the calling thread before creating resources.
        setup("cudaSetDevice", unsafe { cuda_set_device(ordinal) })?;
        let (major, minor) = compute_capability(ordinal)?;
        check_capability(major, minor)?;
        let multiprocessors = device_attribute(ordinal, DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT)?;
        drop(context);
        let plan = plan()?;
        let bytes = usize::try_from(plan.bytes()).map_err(|_| OpError::Address)?;
        let mut device = DeviceInner::empty(ordinal, multiprocessors, plan);
        device.strict_teardown = strict_teardown;
        let needed_uploads = upload_slab_bytes(&device.plan, device.whir_transfer_bytes)?;
        let allocation = tracing::info_span!("continuation.block.pre.arena_alloc", bytes).entered();
        // SAFETY: all out parameters are writable. The selected device owns
        // every successful allocation, including on partial setup failure.
        unsafe {
            setup("cudaMalloc", cuda_malloc(&raw mut device.arena, bytes))?;
            device.arena_capacity = bytes;
            #[cfg(feature = "cuda")]
            {
                device.arena_generation = 1;
            }
            drop(allocation);
            let _span = tracing::info_span!("continuation.block.pre.streams").entered();
            let (_, greatest_priority) = stream_priorities()?;
            setup(
                "cudaStreamCreateWithPriority",
                cuda_stream_create_with_priority(
                    &raw mut device.compute,
                    STREAM_NON_BLOCKING,
                    greatest_priority,
                ),
            )?;
            setup(
                "cudaStreamCreateWithPriority",
                cuda_stream_create_with_priority(
                    &raw mut device.copy,
                    STREAM_NON_BLOCKING,
                    greatest_priority,
                ),
            )?;
            setup(
                "cudaEventCreateWithFlags",
                cuda_event_create_with_flags(&raw mut device.before_copy, EVENT_DISABLE_TIMING),
            )?;
            for (index, slot) in device.uploads.iter_mut().enumerate() {
                let _slot =
                    tracing::info_span!("continuation.block.pre.upload_slot", index).entered();
                setup(
                    "cudaEventCreateWithFlags",
                    cuda_event_create_with_flags(&raw mut slot.done, EVENT_DISABLE_TIMING),
                )?;
                let mut host = ptr::null_mut();
                let bytes = needed_uploads[index];
                setup(
                    "cudaHostAlloc",
                    cuda_host_alloc(&raw mut host, bytes, HOST_ALLOC_DEFAULT),
                )?;
                // SAFETY: the allocation above succeeded and nothing else can reach it yet.
                ptr::write_bytes(host.cast::<u8>(), 0, bytes);
                slot.host = host;
                device.upload_capacities[index] = bytes;
            }
        }
        Ok(Self {
            inner: Arc::new(device),
        })
    }

    /// Rebinds this idle device to `shape`, keeping the existing CUDA streams,
    /// events, VRAM arena, and pinned upload buffers whenever `shape` fits in
    /// the already-allocated capacities. Grows a buffer by freeing the smaller
    /// allocation first so peak memory never holds both.
    pub fn replan(mut self, shape: &Shape) -> Result<Self, GpuError> {
        let ordinal = self.inner.ordinal;
        if self.inner.active.load(Ordering::Acquire) {
            return Err(GpuError::Busy {
                ordinal: ordinal as usize,
            });
        }
        let Some(inner) = Arc::get_mut(&mut self.inner) else {
            return Err(GpuError::Busy {
                ordinal: ordinal as usize,
            });
        };
        let plan = tracing::info_span!("continuation.block.pre.arena_fit")
            .in_scope(|| fits(shape).map_err(GpuError::from))?;
        match Self::replan_with(inner, plan) {
            Err(GpuError::Device(fault))
                if fault.call == "cudaMalloc" && fault.code == ERROR_MEMORY_ALLOCATION =>
            {
                let retry = tracing::info_span!("continuation.block.pre.arena_refit")
                    .in_scope(|| (fits(shape), fits_regenerating(shape)));
                let plan = match retry {
                    (Ok(preferred), Ok(plan)) if plan.bytes() < preferred.bytes() => plan,
                    _ => return Err(GpuError::Device(fault)),
                };
                // SAFETY: clear this thread's failed allocation status before retrying.
                let _ = unsafe { cuda_get_last_error() };
                Self::replan_with(inner, plan)?;
            }
            Err(error) => return Err(error),
            Ok(()) => {}
        }
        Ok(self)
    }

    fn replan_with(inner: &mut DeviceInner, plan: ArenaPlan) -> Result<(), GpuError> {
        let needed_arena = usize::try_from(plan.bytes()).map_err(|_| OpError::Address)?;
        let whir_transfer = whir_transfer_bytes(&plan);
        let needed_uploads = upload_slab_bytes(&plan, whir_transfer)?;
        // SAFETY: select this device on the calling thread before touching allocations.
        setup("cudaSetDevice", unsafe { cuda_set_device(inner.ordinal) })?;
        if needed_arena > inner.arena_capacity {
            let _span =
                tracing::info_span!("continuation.block.pre.arena_alloc", bytes = needed_arena)
                    .entered();
            if !inner.arena.is_null() {
                #[cfg(feature = "cuda")]
                if !inner.staging.stream.is_null() {
                    // SAFETY: drain any staging copy before freeing the arena.
                    let status = unsafe { cuda_stream_synchronize(inner.staging.stream) };
                    if inner.strict_teardown && status != SUCCESS {
                        inner.teardown_faulted.store(true, Ordering::Release);
                        if let Some(pool) = &inner.pool {
                            pool.faulted.store(true, Ordering::Release);
                        }
                        let error = GpuError::from_status("cudaStreamSynchronize", status);
                        record_warm_teardown_fault(|| {
                            format!("warm replan staging sync failed: {error}")
                        });
                        return Err(error);
                    }
                }
                // SAFETY: `inner` is uniquely owned and idle; free before growing.
                let status = unsafe { cuda_free(inner.arena) };
                inner.arena = ptr::null_mut();
                inner.arena_capacity = 0;
                if inner.strict_teardown && status != SUCCESS {
                    inner.teardown_faulted.store(true, Ordering::Release);
                    if let Some(pool) = &inner.pool {
                        pool.faulted.store(true, Ordering::Release);
                    }
                    let error = GpuError::from_status("cudaFree", status);
                    record_warm_teardown_fault(|| format!("warm replan free failed: {error}"));
                }
                setup("cudaFree", status)?;
            }
            // SAFETY: out pointer is writable on the selected device.
            setup("cudaMalloc", unsafe {
                cuda_malloc(&raw mut inner.arena, needed_arena)
            })?;
            inner.arena_capacity = needed_arena;
            #[cfg(feature = "cuda")]
            {
                inner.arena_generation = inner.arena_generation.wrapping_add(1);
            }
        }
        for (index, (slot, needed)) in inner.uploads.iter_mut().zip(needed_uploads).enumerate() {
            if needed > inner.upload_capacities[index] {
                let _slot =
                    tracing::info_span!("continuation.block.pre.upload_slot", index).entered();
                if !slot.host.is_null() {
                    // SAFETY: `inner` is uniquely owned and idle; no DMA touches this buffer.
                    let status = unsafe { cuda_free_host(slot.host) };
                    slot.host = ptr::null_mut();
                    inner.upload_capacities[index] = 0;
                    if inner.strict_teardown && status != SUCCESS {
                        inner.teardown_faulted.store(true, Ordering::Release);
                        if let Some(pool) = &inner.pool {
                            pool.faulted.store(true, Ordering::Release);
                        }
                        let error = GpuError::from_status("cudaFreeHost", status);
                        record_warm_teardown_fault(|| {
                            format!("warm replan host free failed: {error}")
                        });
                    }
                    setup("cudaFreeHost", status)?;
                }
                let mut host = ptr::null_mut();
                // SAFETY: `host` is writable and zeroed before any caller borrows the slot.
                unsafe {
                    setup(
                        "cudaHostAlloc",
                        cuda_host_alloc(&raw mut host, needed, HOST_ALLOC_DEFAULT),
                    )?;
                    if host.is_null() {
                        return Err(GpuError::from_status(
                            "cudaHostAlloc",
                            ERROR_MEMORY_ALLOCATION,
                        ));
                    }
                    ptr::write_bytes(host.cast::<u8>(), 0, needed);
                }
                slot.host = host;
                inner.upload_capacities[index] = needed;
            }
        }
        inner.plan = plan;
        inner.whir_transfer_bytes = whir_transfer;
        *inner
            .upload_next
            .get_mut()
            .unwrap_or_else(PoisonError::into_inner) = 0;
        Ok(())
    }

    pub fn plan(&self) -> &ArenaPlan {
        &self.inner.plan
    }

    /// Uses the same plan that sized the allocated arena.
    pub fn begin(&self) -> Result<ProofContext, GpuError> {
        ProofContext::new(Arc::clone(&self.inner))
    }
}

fn upload_slot_bytes(plan: &ArenaPlan) -> usize {
    plan.upload_bytes().min(UPLOAD_SLOT_CAP_BYTES)
}

fn upload_slab_bytes(plan: &ArenaPlan, whir_transfer: usize) -> Result<[usize; 2], OpError> {
    let slot = upload_slot_bytes(plan);
    let readback = plan.whir_readback_bytes();
    Ok([
        slot.checked_add(whir_transfer).ok_or(OpError::Address)?,
        slot.checked_add(readback).ok_or(OpError::Address)?,
    ])
}

fn whir_transfer_bytes(plan: &ArenaPlan) -> usize {
    // Standalone advice and snapshots store codewords in typed slot tables.
    if plan.whir_schedule.is_some()
        || plan
            .regions()
            .iter()
            .any(|(region, _)| matches!(region.name, CODEWORD | AUX_CODEWORD) && region.bytes != 0)
    {
        upload_slot_bytes(plan).clamp(256 << 10, WHIR_TRANSFER_CAP_BYTES)
    } else {
        0
    }
}

impl DeviceInner {
    /// The device record before setup allocates anything. Every handle is
    /// null, so dropping it releases nothing.
    fn empty(ordinal: c_int, multiprocessors: u32, plan: ArenaPlan) -> Self {
        let whir_transfer_bytes = whir_transfer_bytes(&plan);
        Self {
            ordinal,
            multiprocessors,
            plan,
            arena: ptr::null_mut(),
            arena_capacity: 0,
            #[cfg(feature = "cuda")]
            arena_generation: 0,
            #[cfg(all(test, not(feature = "cuda")))]
            host_arena: Vec::new(),
            compute: ptr::null_mut(),
            copy: ptr::null_mut(),
            before_copy: ptr::null_mut(),
            active: AtomicBool::new(false),
            strict_teardown: false,
            teardown_faulted: AtomicBool::new(false),
            released: false,
            upload_next: Mutex::new(0),
            uploads: [UploadSlot::default(), UploadSlot::default()],
            upload_capacities: [0, 0],
            #[cfg(feature = "cuda")]
            staging: IngressStaging::default(),
            pool: None,
            whir_transfer_bytes,
        }
    }

    #[cfg(feature = "cuda")]
    pub(crate) fn arena_capacity(&self) -> usize {
        self.arena_capacity
    }

    #[cfg(feature = "cuda")]
    pub(crate) fn arena_generation(&self) -> u64 {
        self.arena_generation
    }

    pub(crate) fn upload_slot_bytes(&self) -> usize {
        upload_slot_bytes(&self.plan)
    }

    fn whir_transfer(&self) -> Handle {
        self.uploads[0]
            .host
            .wrapping_byte_add(self.upload_slot_bytes())
    }

    fn whir_readback(&self) -> Handle {
        self.uploads[1]
            .host
            .wrapping_byte_add(self.upload_slot_bytes())
    }
}

#[cfg(test)]
impl Device {
    /// A device that holds `shape`'s plan but no CUDA resources, for tests of
    /// code that names a device and never submits work to it.
    pub(crate) fn unallocated(shape: &Shape) -> Result<Self, Refusal> {
        let inner = Arc::new(DeviceInner::empty(0, 0, fits(shape)?));
        Ok(Self { inner })
    }
}

#[cfg(all(test, not(feature = "cuda")))]
impl Device {
    /// A device for host tests of sessions: this thread's runtime calls succeed
    /// ([`ffi::emulation`]), and the upload slots are leaked host memory. The
    /// arena starts at address zero and holds nothing.
    pub(crate) fn emulated(shape: &Shape) -> Result<Self, Refusal> {
        ffi::emulation::enable();
        let mut inner = DeviceInner::empty(0, 0, fits(shape)?);
        let needed_uploads = upload_slab_bytes(&inner.plan, inner.whir_transfer_bytes);
        let needed_uploads = needed_uploads.map_err(|_| Refusal::Overflow)?;
        inner.arena_capacity =
            usize::try_from(inner.plan.bytes()).map_err(|_| Refusal::Overflow)?;
        for (index, slot) in inner.uploads.iter_mut().enumerate() {
            let bytes = needed_uploads[index];
            let words = bytes.div_ceil(8);
            slot.host = vec![0_u64; words].leak().as_mut_ptr().cast();
            inner.upload_capacities[index] = bytes;
        }
        Ok(Self {
            inner: Arc::new(inner),
        })
    }

    pub(crate) fn emulated_strict(shape: &Shape) -> Result<Self, Refusal> {
        let mut device = Self::emulated(shape)?;
        let inner = Arc::get_mut(&mut device.inner).ok_or(Refusal::Overflow)?;
        inner.strict_teardown = true;
        Ok(device)
    }

    pub(crate) fn backed(shape: &Shape) -> Result<Self, Refusal> {
        ffi::emulation::enable();
        let mut device = Self::unallocated(shape)?;
        let inner = Arc::get_mut(&mut device.inner).ok_or(Refusal::Overflow)?;
        let bytes = usize::try_from(inner.plan.bytes()).map_err(|_| Refusal::Overflow)?;
        let words = bytes.div_ceil(8) + 32;
        inner
            .host_arena
            .try_reserve_exact(words)
            .map_err(|_| Refusal::Overflow)?;
        inner
            .host_arena
            .resize_with(words, || UnsafeCell::new(u64::MAX));
        HOST_ARENA_ALLOCATIONS.update(|n| n + 1);
        let base = inner.host_arena.as_mut_ptr();
        inner.arena = base.wrapping_add(base.align_offset(256)).cast();
        inner.arena_capacity = bytes;
        Ok(device)
    }
}

/// Decides whether strict teardown may free ordinary pinned upload slabs and
/// the device arena after checking device selection, compute/copy `active`,
/// and staging stream synchronization.
const fn strict_release_free_policy(
    active: bool,
    selected_ok: bool,
    staging_drained: bool,
) -> (bool, bool) {
    let free_uploads = !active && selected_ok;
    let free_arena = !active && selected_ok && staging_drained;
    (free_uploads, free_arena)
}

impl DeviceInner {
    pub(crate) fn release_resources(&mut self) -> Result<(), GpuError> {
        #[cfg(all(test, not(feature = "cuda")))]
        if !self.host_arena.is_empty() {
            self.released = true;
            return Ok(());
        }
        if self.released {
            return Ok(());
        }
        self.released = true;
        let mut first_error = None;
        let active = self.active.load(Ordering::Acquire);
        let faulted = self.teardown_faulted.load(Ordering::Acquire);
        #[cfg(feature = "cuda")]
        let mut staging_synced: Option<bool> = None;
        if let Some(pool) = self.pool.take() {
            if !active
                && !faulted
                && !self.compute.is_null()
                && !self.copy.is_null()
                && !self.before_copy.is_null()
                && !self.uploads[0].done.is_null()
                && !self.uploads[1].done.is_null()
            {
                // SAFETY: `self.arena` was allocated on `self.ordinal`, and
                // `!self.active` guarantees streams are drained with no live context.
                unsafe {
                    let selected = cuda_set_device(self.ordinal);
                    if selected != SUCCESS {
                        let _ = first_error.get_or_insert_with(|| {
                            GpuError::from_status("cudaSetDevice", selected)
                        });
                    }
                    #[cfg(feature = "cuda")]
                    if !self.staging.stream.is_null() {
                        let status = cuda_stream_synchronize(self.staging.stream);
                        staging_synced = Some(status == SUCCESS);
                        if status != SUCCESS {
                            let _ = first_error.get_or_insert_with(|| {
                                GpuError::from_status("cudaStreamSynchronize", status)
                            });
                        }
                    }
                    if first_error.is_none() && !self.arena.is_null() {
                        let freed = cuda_free(self.arena);
                        self.arena = ptr::null_mut();
                        if freed != SUCCESS {
                            let _ = first_error
                                .get_or_insert_with(|| GpuError::from_status("cudaFree", freed));
                        }
                    }
                }
                if first_error.is_none() {
                    let recycled = WarmHandles {
                        ordinal: self.ordinal,
                        compute: mem::replace(&mut self.compute, ptr::null_mut()),
                        copy: mem::replace(&mut self.copy, ptr::null_mut()),
                        before_copy: mem::replace(&mut self.before_copy, ptr::null_mut()),
                        uploads: [
                            UploadSlot {
                                host: mem::replace(&mut self.uploads[0].host, ptr::null_mut()),
                                done: mem::replace(&mut self.uploads[0].done, ptr::null_mut()),
                            },
                            UploadSlot {
                                host: mem::replace(&mut self.uploads[1].host, ptr::null_mut()),
                                done: mem::replace(&mut self.uploads[1].done, ptr::null_mut()),
                            },
                        ],
                        upload_bytes: self.upload_capacities,
                        #[cfg(feature = "cuda")]
                        staging: self.staging.take(),
                        strict_teardown: self.strict_teardown,
                    };
                    let mut slot = pool.handles.lock().unwrap_or_else(PoisonError::into_inner);
                    if slot.is_none() {
                        *slot = Some(recycled);
                    }
                    return Ok(());
                }
            }
            pool.faulted.store(true, Ordering::Release);
        }
        #[cfg(feature = "cuda")]
        let has_staging = self.staging.has_handles();
        #[cfg(not(feature = "cuda"))]
        let has_staging = false;
        let has_handles = has_staging
            || !self.arena.is_null()
            || !self.compute.is_null()
            || !self.copy.is_null()
            || !self.before_copy.is_null()
            || self
                .uploads
                .iter()
                .any(|slot| !slot.done.is_null() || !slot.host.is_null());
        if has_handles {
            // SAFETY: non-null handles came from CUDA on this device. No context
            // or staging token can still access the resources.
            unsafe {
                let selected = cuda_set_device(self.ordinal);
                if selected != SUCCESS {
                    let _ = first_error
                        .get_or_insert_with(|| GpuError::from_status("cudaSetDevice", selected));
                }
                #[cfg(feature = "cuda")]
                let staging_drained = {
                    let (drained, error) = self.staging.destroy_checked(staging_synced);
                    if let Some(error) = error {
                        let _ = first_error.get_or_insert(error);
                    }
                    drained
                };
                #[cfg(not(feature = "cuda"))]
                let staging_drained = true;
                let (free_uploads, free_arena) =
                    strict_release_free_policy(active, selected == SUCCESS, staging_drained);
                for slot in &mut self.uploads {
                    if !slot.done.is_null() {
                        let status = cuda_event_destroy(slot.done);
                        slot.done = ptr::null_mut();
                        if status != SUCCESS {
                            let _ = first_error.get_or_insert_with(|| {
                                GpuError::from_status("cudaEventDestroy", status)
                            });
                        }
                    }
                    // Unfenced compute/copy DMA or failed selection leaves pinned slabs in use.
                    if !slot.host.is_null() {
                        if free_uploads {
                            let status = cuda_free_host(slot.host);
                            slot.host = ptr::null_mut();
                            if status != SUCCESS {
                                let _ = first_error.get_or_insert_with(|| {
                                    GpuError::from_status("cudaFreeHost", status)
                                });
                            }
                        } else {
                            slot.host = ptr::null_mut();
                        }
                    }
                }
                if !self.before_copy.is_null() {
                    let status = cuda_event_destroy(self.before_copy);
                    self.before_copy = ptr::null_mut();
                    if status != SUCCESS {
                        let _ = first_error.get_or_insert_with(|| {
                            GpuError::from_status("cudaEventDestroy", status)
                        });
                    }
                }
                if !self.copy.is_null() {
                    let status = cuda_stream_destroy(self.copy);
                    self.copy = ptr::null_mut();
                    if status != SUCCESS {
                        let _ = first_error.get_or_insert_with(|| {
                            GpuError::from_status("cudaStreamDestroy", status)
                        });
                    }
                }
                if !self.compute.is_null() {
                    let status = cuda_stream_destroy(self.compute);
                    self.compute = ptr::null_mut();
                    if status != SUCCESS {
                        let _ = first_error.get_or_insert_with(|| {
                            GpuError::from_status("cudaStreamDestroy", status)
                        });
                    }
                }
                if !self.arena.is_null() {
                    if free_arena {
                        let status = cuda_free(self.arena);
                        self.arena = ptr::null_mut();
                        if status != SUCCESS {
                            let _ = first_error
                                .get_or_insert_with(|| GpuError::from_status("cudaFree", status));
                        }
                    } else {
                        self.arena = ptr::null_mut();
                    }
                }
            }
        }
        if let Some(error) = first_error {
            self.teardown_faulted.store(true, Ordering::Release);
            if self.strict_teardown {
                record_warm_teardown_fault(|| format!("warm device teardown failed: {error}"));
            }
            return Err(error);
        }
        if active || faulted {
            self.teardown_faulted.store(true, Ordering::Release);
            let error = GpuError::Busy {
                ordinal: self.ordinal as usize,
            };
            if self.strict_teardown {
                record_warm_teardown_fault(|| format!("warm device teardown unfenced: {error}"));
            }
            return Err(error);
        }
        Ok(())
    }

    fn release_cold(&mut self) {
        #[cfg(all(test, not(feature = "cuda")))]
        if !self.host_arena.is_empty() {
            return;
        }
        if let Some(pool) = self.pool.take() {
            if !self.active.load(Ordering::Acquire)
                && !self.compute.is_null()
                && !self.copy.is_null()
                && !self.before_copy.is_null()
                && !self.uploads[0].done.is_null()
                && !self.uploads[1].done.is_null()
            {
                // SAFETY: `self.arena` was allocated on `self.ordinal`, and
                // `!self.active` guarantees streams are drained with no live context.
                unsafe {
                    let _ = cuda_set_device(self.ordinal);
                    #[cfg(feature = "cuda")]
                    if !self.staging.stream.is_null() {
                        let _ = cuda_stream_synchronize(self.staging.stream);
                    }
                    if !self.arena.is_null() {
                        let _ = cuda_free(self.arena);
                        self.arena = ptr::null_mut();
                    }
                }
                let recycled = WarmHandles {
                    ordinal: self.ordinal,
                    compute: mem::replace(&mut self.compute, ptr::null_mut()),
                    copy: mem::replace(&mut self.copy, ptr::null_mut()),
                    before_copy: mem::replace(&mut self.before_copy, ptr::null_mut()),
                    uploads: [
                        UploadSlot {
                            host: mem::replace(&mut self.uploads[0].host, ptr::null_mut()),
                            done: mem::replace(&mut self.uploads[0].done, ptr::null_mut()),
                        },
                        UploadSlot {
                            host: mem::replace(&mut self.uploads[1].host, ptr::null_mut()),
                            done: mem::replace(&mut self.uploads[1].done, ptr::null_mut()),
                        },
                    ],
                    upload_bytes: self.upload_capacities,
                    #[cfg(feature = "cuda")]
                    staging: self.staging.take(),
                    strict_teardown: false,
                };
                let mut slot = pool.handles.lock().unwrap_or_else(PoisonError::into_inner);
                if slot.is_none() {
                    *slot = Some(recycled);
                }
                return;
            }
        }
        // SAFETY: non-null handles came from CUDA on this device. No context
        // or staging token can still access the resources.
        unsafe {
            let _ = cuda_set_device(self.ordinal);
            #[cfg(feature = "cuda")]
            self.staging.destroy(self.active.load(Ordering::Acquire));
            for slot in &self.uploads {
                if !slot.done.is_null() {
                    let _ = cuda_event_destroy(slot.done);
                }
                // A context that could not fence compute or copy DMA leaves pinned slabs in use.
                if !(slot.host.is_null() || self.active.load(Ordering::Acquire)) {
                    let _ = cuda_free_host(slot.host);
                }
            }
            if !self.before_copy.is_null() {
                let _ = cuda_event_destroy(self.before_copy);
            }
            if !self.copy.is_null() {
                let _ = cuda_stream_destroy(self.copy);
            }
            if !self.compute.is_null() {
                let _ = cuda_stream_destroy(self.compute);
            }
            if !self.arena.is_null() {
                let _ = cuda_free(self.arena);
            }
        }
    }
}

impl Drop for DeviceInner {
    fn drop(&mut self) {
        if self.strict_teardown {
            let _ = self.release_resources();
        } else {
            self.release_cold();
        }
    }
}

/// `build.rs` emits sm_89, sm_100, and sm_120 cubins plus compute_100 and
/// compute_120 PTX, so a device runs this build's kernels at 8.9, 10.x, or 12.x.
fn check_capability(major: u32, minor: u32) -> Result<(), GpuError> {
    if crate::capability::supports_compiled_target(major, minor) {
        Ok(())
    } else {
        Err(GpuError::Capability { major, minor })
    }
}

fn device_attribute(ordinal: c_int, attribute: c_int) -> Result<u32, GpuError> {
    let mut value = 0;
    // SAFETY: the attribute writes one int for this selected device.
    setup("cudaDeviceGetAttribute", unsafe {
        cuda_device_get_attribute(&raw mut value, attribute, ordinal)
    })
    .map(|()| value as u32)
}

pub(crate) fn compute_capability(ordinal: c_int) -> Result<(u32, u32), GpuError> {
    Ok((
        device_attribute(ordinal, DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR)?,
        device_attribute(ordinal, DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR)?,
    ))
}

fn stream_priorities() -> Result<(c_int, c_int), GpuError> {
    let mut least = 0;
    let mut greatest = 0;
    // SAFETY: both out pointers are writable on the selected device.
    setup("cudaDeviceGetStreamPriorityRange", unsafe {
        cuda_device_get_stream_priority_range(&raw mut least, &raw mut greatest)
    })?;
    Ok((least, greatest))
}

fn setup(call: &'static str, status: Status) -> Result<(), GpuError> {
    if status == SUCCESS {
        Ok(())
    } else {
        Err(GpuError::from_status(call, status))
    }
}

#[cfg(test)]
mod capability_tests {
    use super::{check_capability, GpuError};

    // keep: (a) only compute capabilities with a compiled kernel image pass setup
    #[test]
    fn capability_matches_compiled_targets() {
        for (major, minor) in [(8, 9), (10, 0), (10, 1), (12, 0), (12, 1)] {
            assert_eq!(check_capability(major, minor), Ok(()));
        }
        for (major, minor) in [(8, 6), (8, 7), (9, 0), (11, 0), (13, 0)] {
            let refusal = Err(GpuError::Capability { major, minor });
            assert_eq!(check_capability(major, minor), refusal);
        }
    }
}

#[cfg(all(test, not(feature = "cuda")))]
mod tests {
    use super::{
        fits, upload_slab_bytes, upload_slot_bytes, warm_upload_hint, whir_transfer_bytes, Device,
        GpuError, Shape, WarmPool,
    };

    // keep: (a) featureless builds expose the constructor and report no CUDA device
    #[test]
    fn stub_reports_no_device() {
        let shape = Shape::new(26, 1, Vec::new());
        for ordinal in [0, usize::MAX] {
            assert!(matches!(
                Device::new(ordinal, &shape),
                Err(GpuError::NoDevice(_))
            ));
            assert!(matches!(
                WarmPool::for_log_t(ordinal, 26),
                Err(GpuError::NoDevice(_))
            ));
        }
        let (slot0, slot1) = warm_upload_hint(26);
        assert_eq!(slot0, 32 << 20);
        assert_eq!(slot1, 32 << 20);
    }

    // keep: (c) T26 committed WHIR pinned slabs fit within the 64 MiB warm pool hint
    #[test]
    #[expect(clippy::unwrap_used, reason = "T26 committed shape must fit")]
    fn t26_pinned_slabs_fit_within_64_mib_warm_hint() {
        use binary_jolt_pcs::backend::CheckedCommitShape;
        use binary_jolt_verifier::commitment::BitsGeometry;
        use binary_jolt_verifier::whir::params::{ParameterSet, TraceOpening};

        let mut shape = Shape::new(26, 1, Vec::new());
        shape
            .commit(
                &CheckedCommitShape::trace(
                    BitsGeometry { log_rows: 26 },
                    ParameterSet::trace(5).unwrap(),
                    TraceOpening::Public,
                )
                .unwrap(),
            )
            .unwrap();
        let plan = fits(&shape).unwrap();
        let whir_transfer = whir_transfer_bytes(&plan);
        let [slot0, slot1] = upload_slab_bytes(&plan, whir_transfer).unwrap();
        let (hint0, hint1) = warm_upload_hint(26);
        assert_eq!(hint0 + hint1, 64 << 20);
        assert!(slot0 <= hint0);
        assert!(slot1 <= hint1);
        assert_eq!(upload_slot_bytes(&plan), 16 << 20);
    }

    // keep: (a) replanning an idle device to a fitting shape keeps allocations and swaps the plan
    #[test]
    #[expect(clippy::unwrap_used, reason = "emulated setup and replan must succeed")]
    fn replan_reuses_fitting_buffers_and_rejects_busy() {
        let large = Shape::new(10, 4, Vec::new());
        let small = Shape::new(8, 2, Vec::new());
        let device = Device::emulated(&large).unwrap();
        let ctx = device.begin().unwrap();
        let busy = device.replan(&small).unwrap_err();
        assert!(matches!(busy, GpuError::Busy { ordinal: 0 }));
        drop(ctx);

        let device = Device::emulated(&large).unwrap();
        let initial_cap = device.inner.arena_capacity;
        let initial_hosts = device.inner.uploads.each_ref().map(|slot| slot.host);
        let old_id = device.plan().id;
        let replanned = device.replan(&small).unwrap();
        assert_ne!(replanned.plan().id, old_id);
        assert_eq!(replanned.inner.arena_capacity, initial_cap);
        assert_eq!(
            replanned.inner.uploads.each_ref().map(|slot| slot.host),
            initial_hosts
        );
        assert!(replanned.plan().bytes() <= initial_cap as u64);
        let _ctx = replanned.begin().unwrap();
    }

    // keep: (b) cold devices keep base recycling on teardown errors while warm devices fail closed
    #[test]
    #[expect(clippy::unwrap_used, reason = "test shape plan must succeed")]
    fn cold_pool_keeps_base_recycling_while_warm_pool_fails_closed() {
        use super::{ffi, fits, DeviceInner, UploadSlot, WarmPoolInner};
        use std::ffi::c_void;
        use std::ptr::NonNull;
        use std::sync::atomic::{AtomicBool, Ordering};
        use std::sync::{Arc, Mutex};

        let shape = Shape::new(8, 2, Vec::new());
        let fake_handle = || NonNull::<c_void>::dangling().as_ptr();
        let make_device = |plan, pool, strict_teardown| {
            let mut device = DeviceInner::empty(0, 0, plan);
            device.strict_teardown = strict_teardown;
            device.arena = fake_handle();
            device.compute = fake_handle();
            device.copy = fake_handle();
            device.before_copy = fake_handle();
            device.uploads = [
                UploadSlot {
                    host: fake_handle(),
                    done: fake_handle(),
                },
                UploadSlot {
                    host: fake_handle(),
                    done: fake_handle(),
                },
            ];
            device.pool = Some(pool);
            device
        };

        // Emulation disabled: every CUDA teardown call returns ERROR_NO_DEVICE.
        ffi::emulation::disable();

        let cold_inner = Arc::new(WarmPoolInner {
            ordinal: 0,
            multiprocessors: 0,
            handles: Mutex::new(None),
            strict_teardown: false,
            faulted: AtomicBool::new(false),
        });
        let mut cold_pool = WarmPool {
            inner: Arc::clone(&cold_inner),
        };
        drop(make_device(fits(&shape).unwrap(), cold_inner, false));
        assert!(!cold_pool.inner.faulted.load(Ordering::Acquire));
        assert!(cold_pool.require_idle().is_ok());

        let warm_inner = Arc::new(WarmPoolInner {
            ordinal: 0,
            multiprocessors: 0,
            handles: Mutex::new(None),
            strict_teardown: true,
            faulted: AtomicBool::new(false),
        });
        let mut warm_pool = WarmPool {
            inner: Arc::clone(&warm_inner),
        };
        drop(make_device(fits(&shape).unwrap(), warm_inner, true));
        assert!(warm_pool.inner.faulted.load(Ordering::Acquire));
        assert!(matches!(
            warm_pool.require_idle(),
            Err(GpuError::Busy { ordinal: 0 })
        ));
    }

    // keep: (b) strict WarmHandles drop and WarmPool::finish report CUDA free failures to the request fault flag
    #[test]
    fn warm_handles_drop_and_finish_report_teardown_fault() {
        use super::{ffi, UploadSlot, WarmHandles, WarmPoolInner};
        use binary_jolt_prover::prover::{WarmFaultScope, WarmRequestFault};
        use std::ffi::c_void;
        use std::ptr::NonNull;
        use std::sync::atomic::AtomicBool;
        use std::sync::{Arc, Mutex};

        let fake_handle = || NonNull::<c_void>::dangling().as_ptr();
        let make_handles = || WarmHandles {
            ordinal: 0,
            compute: fake_handle(),
            copy: fake_handle(),
            before_copy: fake_handle(),
            uploads: [
                UploadSlot {
                    host: fake_handle(),
                    done: fake_handle(),
                },
                UploadSlot {
                    host: fake_handle(),
                    done: fake_handle(),
                },
            ],
            upload_bytes: [64, 64],
            strict_teardown: true,
        };

        ffi::emulation::disable();
        let fault = Arc::new(WarmRequestFault::default());
        let _scope = WarmFaultScope::enter(Arc::clone(&fault));
        drop(make_handles());
        assert!(fault.is_faulted());
        assert!(fault.take_error().is_some());

        let finish_fault = Arc::new(WarmRequestFault::default());
        let _finish_scope = WarmFaultScope::enter(Arc::clone(&finish_fault));
        let pool = WarmPool {
            inner: Arc::new(WarmPoolInner {
                ordinal: 0,
                multiprocessors: 0,
                handles: Mutex::new(Some(make_handles())),
                strict_teardown: true,
                faulted: AtomicBool::new(false),
            }),
        };
        assert!(pool.finish().is_err());
        assert!(finish_fault.is_faulted());
    }

    // keep: (b) strict release withholds arena and slabs when unfenced and retires pool with fault.
    #[test]
    #[expect(clippy::unwrap_used, reason = "test shape plan must succeed")]
    fn strict_release_withholds_arena_and_slabs_when_unfenced() {
        use super::{
            ffi, fits, strict_release_free_policy, DeviceInner, UploadSlot, WarmPoolInner,
        };
        use binary_jolt_prover::prover::{WarmFaultScope, WarmRequestFault};
        use std::ffi::c_void;
        use std::ptr::NonNull;
        use std::sync::atomic::{AtomicBool, Ordering};
        use std::sync::{Arc, Mutex};

        assert_eq!(strict_release_free_policy(false, true, true), (true, true));
        assert_eq!(
            strict_release_free_policy(false, true, false),
            (true, false)
        );
        assert_eq!(strict_release_free_policy(true, true, true), (false, false));
        assert_eq!(
            strict_release_free_policy(false, false, true),
            (false, false)
        );

        struct EmulationGuard;
        impl Drop for EmulationGuard {
            fn drop(&mut self) {
                ffi::emulation::disable();
            }
        }

        let _guard = EmulationGuard;
        let shape = Shape::new(8, 2, Vec::new());
        let fake = || NonNull::<c_void>::dangling().as_ptr();
        let pool = Arc::new(WarmPoolInner {
            ordinal: 0,
            multiprocessors: 0,
            handles: Mutex::new(None),
            strict_teardown: true,
            faulted: AtomicBool::new(false),
        });
        let mut device = DeviceInner::empty(0, 0, fits(&shape).unwrap());
        device.strict_teardown = true;
        device.active.store(true, Ordering::Release);
        device.arena = fake();
        device.compute = fake();
        device.copy = fake();
        device.before_copy = fake();
        device.uploads = [
            UploadSlot {
                host: fake(),
                done: fake(),
            },
            UploadSlot {
                host: fake(),
                done: fake(),
            },
        ];
        device.pool = Some(Arc::clone(&pool));

        let fault = Arc::new(WarmRequestFault::default());
        let _scope = WarmFaultScope::enter(Arc::clone(&fault));
        ffi::emulation::enable();
        let outcome = device.release_resources();
        // Only cudaSetDevice, 3x cudaEventDestroy, and 2x cudaStreamDestroy run;
        // both pinned upload slabs and the device arena are withheld.
        assert_eq!(ffi::emulation::calls(), Some(6));
        assert!(matches!(outcome, Err(GpuError::Busy { ordinal: 0 })));
        assert!(pool.faulted.load(Ordering::Acquire));
        assert!(device.teardown_faulted.load(Ordering::Acquire));
        assert!(fault.is_faulted());
    }
}
