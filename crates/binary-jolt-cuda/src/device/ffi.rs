//! The CUDA runtime calls and kernel launchers this crate uses.
//!
//! With feature `cuda` they link against the static runtime and `cuda/device/*.cu`
//! (`build.rs`). Without it, each function has the same signature and returns
//! `cudaErrorNoDevice`, which is what the runtime itself reports on a machine
//! without a GPU, so every caller compiles and behaves the same on both builds.
//! Only this crate's host tests can make these calls succeed instead (see
//! `emulation`).

use std::env;
#[cfg(feature = "cuda")]
use std::ffi::c_char;
use std::ffi::{c_int, c_uint, c_void, CStr, OsStr};
use std::mem::size_of;

use crate::device::schedule::outer::{DecodeArgs, MessageArgs, RoundArgs, RowArgs, TerminalArgs};
use crate::device::schedule::{Command, DenseTail};
use crate::device::telemetry;

pub(crate) type Status = c_int;
pub(crate) type Handle = *mut c_void;

pub(crate) const SUCCESS: Status = 0;
pub(crate) const ERROR_MEMORY_ALLOCATION: Status = 2;
pub(crate) const ERROR_NO_DEVICE: Status = 100;
pub(crate) const ERROR_INSUFFICIENT_DRIVER: Status = 35;
pub(crate) const STREAM_NON_BLOCKING: c_uint = 0x01;
pub(crate) const EVENT_DISABLE_TIMING: c_uint = 0x02;
pub(crate) const EVENT_RECORD_EXTERNAL: c_uint = 0x01;
pub(crate) const HOST_ALLOC_DEFAULT: c_uint = 0x00;
pub(crate) const MEMCPY_HOST_TO_DEVICE: c_int = 1;
pub(crate) const MEMCPY_DEVICE_TO_HOST: c_int = 2;
#[cfg(feature = "cuda")]
pub(crate) const MEMCPY_DEVICE_TO_DEVICE: c_int = 3;
pub(crate) const DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT: c_int = 16;
pub(crate) const DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR: c_int = 75;
pub(crate) const DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR: c_int = 76;

/// What a call returns in a build without the CUDA runtime.
#[cfg(not(feature = "cuda"))]
pub(crate) fn unlinked() -> Status {
    #[cfg(test)]
    if emulation::record_call() {
        return SUCCESS;
    }
    ERROR_NO_DEVICE
}

/// Lets a host test run a session's bookkeeping without a GPU: the enabling
/// thread's runtime calls succeed and move no data, so such a test must not
/// read device memory back.
#[cfg(all(test, not(feature = "cuda")))]
pub(crate) mod emulation {
    use std::cell::Cell;

    thread_local!(static CALLS: Cell<Option<usize>> = const { Cell::new(None) });

    pub(crate) fn enable() {
        CALLS.set(Some(0));
    }

    pub(crate) fn disable() {
        CALLS.set(None);
    }

    pub(super) fn record_call() -> bool {
        CALLS.update(|count| count.map(|n| n + 1));
        CALLS.get().is_some()
    }

    pub(crate) fn calls() -> Option<usize> {
        CALLS.get()
    }
}

#[cfg(all(feature = "test-utils", any(feature = "cuda", test)))]
pub(super) mod vram;
#[cfg(all(feature = "cuda", feature = "test-utils"))]
use vram::{Call, ENABLED as VRAM_ENABLED};

macro_rules! cuda_api {
    ($($(#[$meta:meta])* $symbol:literal => fn $name:ident($($arg:ident: $ty:ty),* $(,)?) $(=> $audit:expr)?;)*) => {
        // Signatures from `cuda_runtime_api.h` (CUDA 13.4) and `cuda/device/*.cu`. The
        // runtime never renames these unless per-thread default streams are
        // enabled, which this crate never does.
        #[cfg(feature = "cuda")]
        mod raw {
            use super::*;
            extern "C" {
                $(#[link_name = $symbol] pub(crate) fn $name($($arg: $ty),*) -> Status;)*
            }
        }
        // Each call is counted in `telemetry` before it reaches the runtime. A
        // launcher counts once, also when it enqueues two kernels.
        $(
            #[cfg(feature = "cuda")]
            $(#[$meta])*
            pub(crate) unsafe extern "C" fn $name($($arg: $ty),*) -> Status {
                telemetry::called($symbol);
                // SAFETY: forwarded from the caller, as for the runtime call.
                let call = || unsafe { raw::$name($($arg),*) };
                $(
                    #[cfg(feature = "test-utils")]
                    if VRAM_ENABLED {
                        // SAFETY: event arguments are from this call and outputs are read only on success.
                        return unsafe { vram::observe($audit, call) };
                    }
                )?
                call()
            }
        )*
        $(
            #[cfg(not(feature = "cuda"))]
            $(#[$meta])*
            pub(crate) unsafe extern "C" fn $name($(_: $ty),*) -> Status {
                unlinked()
            }
        )*
    };
}

cuda_api! {
    "cudaGetLastError" => fn cuda_get_last_error();
    "cudaSetDevice" => fn cuda_set_device(device: c_int) => Call::Select;
    "cudaDeviceGetAttribute" => fn cuda_device_get_attribute(value: *mut c_int, attr: c_int, device: c_int);
    "cudaDeviceGetStreamPriorityRange" => fn cuda_device_get_stream_priority_range(least: *mut c_int, greatest: *mut c_int);
    "cudaMalloc" => fn cuda_malloc(pointer: *mut Handle, bytes: usize) => Call::Allocate(pointer, bytes);
    "cudaFree" => fn cuda_free(pointer: Handle) => Call::Free(pointer);
    "cudaStreamCreateWithFlags" => fn cuda_stream_create_with_flags(stream: *mut Handle, flags: c_uint) => Call::Stream(stream);
    "cudaStreamCreateWithPriority" => fn cuda_stream_create_with_priority(stream: *mut Handle, flags: c_uint, priority: c_int) => Call::Stream(stream);
    "cudaStreamDestroy" => fn cuda_stream_destroy(stream: Handle);
    "cudaStreamSynchronize" => fn cuda_stream_synchronize(stream: Handle) => Call::Sync(stream);
    "cudaStreamWaitEvent" => fn cuda_stream_wait_event(stream: Handle, event: Handle, flags: c_uint) => Call::StreamWait(stream);
    "cudaEventCreateWithFlags" => fn cuda_event_create_with_flags(event: *mut Handle, flags: c_uint);
    "cudaEventDestroy" => fn cuda_event_destroy(event: Handle);
    "cudaEventRecord" => fn cuda_event_record(event: Handle, stream: Handle);
    "cudaEventRecordWithFlags" => fn cuda_event_record_with_flags(event: Handle, stream: Handle, flags: c_uint);
    "cudaEventSynchronize" => fn cuda_event_synchronize(event: Handle) => Call::Wait;
    "cudaEventElapsedTime" => fn cuda_event_elapsed_time(milliseconds: *mut f32, start: Handle, end: Handle);
    "cudaMemcpy" => fn raw_cuda_memcpy(destination: Handle, source: *const c_void, bytes: usize, kind: c_int) => Call::Transfer;
    "cudaMemcpyAsync" => fn raw_cuda_memcpy_async(destination: Handle, source: *const c_void, bytes: usize, kind: c_int, stream: Handle);
    "cudaMemsetAsync" => fn cuda_memset_async(destination: Handle, value: c_int, bytes: usize, stream: Handle);
    "cudaHostAlloc" => fn cuda_host_alloc(pointer: *mut Handle, bytes: usize, flags: c_uint);
    "cudaFreeHost" => fn cuda_free_host(pointer: Handle);
    "cudaStreamBeginCapture" => fn cuda_stream_begin_capture(stream: Handle, mode: c_int);
    "cudaStreamEndCapture" => fn cuda_stream_end_capture(stream: Handle, graph: *mut Handle);
    "cudaGraphInstantiateWithFlags" => fn cuda_graph_instantiate(exec: *mut Handle, graph: Handle, flags: u64) => Call::Instantiate(exec);
    "cudaGraphLaunch" => fn cuda_graph_launch(exec: Handle, stream: Handle) => Call::Launch(exec, stream);
    "cudaGraphExecDestroy" => fn cuda_graph_exec_destroy(exec: Handle) => Call::Destroy(exec);
    "cudaGraphDestroy" => fn cuda_graph_destroy(graph: Handle) => Call::GraphDrop(graph);
    "bjg_f128_mul" => fn bjg_f128_mul(a: *const c_void, b: *const c_void, out: Handle, n: u64, stream: Handle);
    "bjg_f128_add" => fn bjg_f128_add(a: *const c_void, b: *const c_void, out: Handle, n: u64, stream: Handle);
    "bjg_f128_sum" => fn bjg_f128_sum(input: *const c_void, n: u64, scratch: Handle, partials: u64, out: Handle, stream: Handle);
    "bjg_eq_tables" => fn bjg_eq_tables(jobs: *const EqJob, count: u32, stream: Handle);
    "bjg_bind" => fn bjg_bind(input: *const c_void, n: u64, challenge: *const c_void, challenge_lo: u64, challenge_hi: u64, boundary: *const c_void, boundary_lo: u64, boundary_hi: u64, out: Handle, stream: Handle);
    "bjg_round" => fn bjg_round(left: *const c_void, right: *const c_void, n: u64, bind: *const RoundBind, scratch: Handle, partials: u64, out: Handle, stream: Handle, compressed: bool, scale: *const c_void);
    "bjg_advice_round" => fn bjg_advice_round(args: *const AdviceRound, out: Handle, scratch: Handle, partials: u64, stream: Handle);
    "bjg_advice_first" => fn bjg_advice_first(first: *const c_void, out: Handle, stream: Handle);
    "bjg_advice_factors" => fn bjg_advice_factors(args: *const AdviceFactorArgs, stream: Handle);
    "bjg_c2_validate_checkpoints" => fn bjg_c2_validate_checkpoints(args: *const c_void, stream: Handle);
    "bjg_c2_pack_snapshot" => fn bjg_c2_pack_snapshot(args: *const c_void, stream: Handle);
    "bjg_c2_pack_advice" => fn bjg_c2_pack_advice(args: *const c_void, stream: Handle);
    "bjg_schedule_round" => fn bjg_schedule_round(dense: *mut DenseTail, scratch: Handle, partials: u64, out: Handle, stream: Handle);
    "bjg_schedule" => fn bjg_schedule(ops: *const Command, begin: u32, end: u32, data: Handle, sponge: Handle, round: Handle, native_width: u32, dense: *const DenseTail, stream: Handle);
    "bjg_schedule_grind" => fn bjg_schedule_grind(ops: *const Command, begin: u32, index: u32, data: Handle, sponge: Handle, round: Handle, native_width: u32, scratch: Handle, sms: u32, bits: u32, stream: Handle);
    #[cfg_attr(any(not(test), feature = "cuda", not(feature = "test-utils")), expect(dead_code, reason = "consumed by T2/C2 grind hooks"))]
    "bjg_schedule_grind_bounded" => fn bjg_schedule_grind_bounded(sponge: Handle, bits: u32, limit: u64, scratch: Handle, out_nonce: Handle, failure_latch: Handle, failure_bit: u32, sms: u32, stream: Handle);
    "bjg_ram_final_words" => fn bjg_ram_final_words(out: Handle, trace: *const u64, inc: *const u64, initial: *const c_void, cycles: u64, initial_count: u64, entries: u64, stream: Handle);
    "bjg_ram_compact_initial" => fn bjg_ram_compact_initial(src: *const u64, word_count: u64, expected_len: u64, dst: Handle, scratch: Handle, stream: Handle);
    "bjg_outer_round" => fn bjg_outer_round(args: *const RoundArgs, zero_high: bool, stream: Handle);
    "bjg_outer_terminal" => fn bjg_outer_terminal(args: *const TerminalArgs, stream: Handle);
    "bjg_outer_round_message" => fn bjg_outer_round_message(args: *const MessageArgs, stream: Handle);
    "bjg_outer_rows" => fn bjg_outer_rows(args: *const RowArgs, stream: Handle);
    "bjg_outer_decode" => fn bjg_outer_decode(args: *const DecodeArgs, stream: Handle);
    "binary_jolt_launch_image" => fn bjg_image(stream: Handle, args: *const ImageArgs);
    "binary_jolt_x_pack_replay_launch" => fn binary_jolt_x_pack_replay_launch(args: *const c_void, stream: Handle);
    "binary_jolt_x_ingress_launch" => fn binary_jolt_x_ingress_launch(args: *const c_void, stream: Handle);
    "binary_jolt_merge_words_launch" => fn binary_jolt_merge_words_launch(args: *const c_void, max_group_rows: u32, stream: Handle);
    "binary_jolt_device_trace_expand" => fn binary_jolt_device_trace_expand(ordinal: c_uint, stream: u64, args: *const c_void, padding: c_uint);
    "binary_jolt_z_replay_scatter" => fn binary_jolt_z_replay_scatter(args: *const c_void, ctrl: *const c_void, boundaries: *const c_void, stream: Handle);
}

#[repr(C)]
pub(crate) struct AdviceRound {
    pub packed: *const c_void,
    pub factors: *const c_void,
    pub source: *const c_void,
    pub target: Handle,
    pub challenge: *const c_void,
    pub first: Handle,
    pub words: u64,
    pub full_words: u64,
    pub mask: u64,
    pub split: u32,
    pub low_bits: u32,
}
const _: () = assert!(size_of::<AdviceRound>() == 80);

#[repr(C)]
pub(crate) struct AdviceFactorArgs {
    pub address: *const c_void,
    pub bit: *const c_void,
    pub out: Handle,
    pub start_word: u64,
    pub full_words: u64,
    pub address_bits: u32,
    pub low_bits: u32,
    pub split: u32,
    pub has_partial: u32,
}
const _: () = assert!(size_of::<AdviceFactorArgs>() == 56);

/// `cudaMemcpy`, counting the bytes of an accepted copy in `telemetry`.
///
/// # Safety
/// As for `cudaMemcpy`.
pub(crate) unsafe fn cuda_memcpy(
    destination: Handle,
    source: *const c_void,
    bytes: usize,
    kind: c_int,
) -> Status {
    // SAFETY: forwarded from the caller.
    let status = unsafe { raw_cuda_memcpy(destination, source, bytes, kind) };
    if status == SUCCESS {
        telemetry::copied(kind, bytes);
    }
    status
}

/// `cudaMemcpyAsync`, counting the bytes of an accepted copy in `telemetry`.
///
/// # Safety
/// As for `cudaMemcpyAsync`.
pub(crate) unsafe fn cuda_memcpy_async(
    destination: Handle,
    source: *const c_void,
    bytes: usize,
    kind: c_int,
    stream: Handle,
) -> Status {
    // SAFETY: forwarded from the caller.
    let status = unsafe { raw_cuda_memcpy_async(destination, source, bytes, kind, stream) };
    if status == SUCCESS {
        telemetry::copied(kind, bytes);
    }
    status
}

/// `cudaGraphLaunch`, recording `launched_ns` after any pre-launch VRAM sample.
///
/// # Safety
/// As for `cudaGraphLaunch`.
pub(crate) unsafe fn cuda_graph_launch_timed(
    exec: Handle,
    stream: Handle,
    launched_ns: Option<&mut u64>,
) -> Status {
    #[cfg(feature = "cuda")]
    {
        telemetry::called("cudaGraphLaunch");
        let call = || {
            if let Some(slot) = launched_ns {
                #[cfg(any(test, feature = "test-utils"))]
                {
                    *slot = telemetry::monotonic_ns();
                }
                #[cfg(not(any(test, feature = "test-utils")))]
                {
                    *slot = 0;
                }
            }
            // SAFETY: forwarded from the caller, as for `cudaGraphLaunch`.
            unsafe { raw::cuda_graph_launch(exec, stream) }
        };
        #[cfg(feature = "test-utils")]
        if VRAM_ENABLED {
            // SAFETY: `exec` and `stream` are the graph launch arguments.
            return unsafe { vram::observe(Call::Launch(exec, stream), call) };
        }
        call()
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = (exec, stream, launched_ns);
        unlinked()
    }
}

/// `EqJob` in `cuda/device/eq.cu`: `out[x] = scale * eq(point, x)` for `x < len`, with
/// point coordinate `i` paired with bit `i` of `x`. The field order and types
/// must match it.
#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct EqJob {
    pub point: *const c_void,
    pub vars: u32,
    pub len: u64,
    pub scale: *const c_void,
    pub scale_lo: u64,
    pub scale_hi: u64,
    pub out: Handle,
}

/// `ImageArgs` in `cuda/image/image.cu`: one descriptor for its prepare (kind 0),
/// packed-column (kind 3) and reduce (kind 4) kernels. Lengths count fields,
/// except `source_len`, which counts the source's 64-bit words. The field
/// order and types must match it.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct ImageArgs {
    pub source: u64,
    pub source_len: u64,
    pub factors: u64,
    pub factors_len: u64,
    pub h: u64,
    pub r: u64,
    pub bank_len: u64,
    pub next_h: u64,
    pub next_r: u64,
    pub next_len: u64,
    pub partials: u64,
    pub partials_len: u64,
    pub out: u64,
    pub out_len: u64,
    pub entries: u64,
    pub offset: u64,
    pub split: u32,
    pub blocks: u32,
    pub lanes: u32,
    pub bind: u32,
    pub kind: u32,
    pub reserved: u32,
    pub challenge: [u64; 2],
}

const _: () = assert!(size_of::<ImageArgs>() == 168);

/// `RoundBind` in `cuda/device/sumcheck.cu`: the challenge that binds both inputs before
/// the round and the tables that receive the bound halves.
#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct RoundBind {
    pub challenge: *const c_void,
    pub challenge_lo: u64,
    pub challenge_hi: u64,
    pub left: Handle,
    pub right: Handle,
}

#[cfg(feature = "cuda")]
extern "C" {
    fn cudaGetErrorName(error: Status) -> *const c_char;
}

/// The runtime's name for `status`, such as `cudaErrorNoDevice`.
pub(crate) fn error_name(status: Status) -> String {
    #[cfg(feature = "cuda")]
    // SAFETY: the runtime returns a pointer to a static NUL-terminated string for
    // every status, including unknown ones.
    let name = unsafe { CStr::from_ptr(cudaGetErrorName(status)) };
    #[cfg(not(feature = "cuda"))]
    let name: &CStr = if status == ERROR_NO_DEVICE {
        c"cudaErrorNoDevice"
    } else {
        c"cudaErrorUnknown"
    };
    name.to_string_lossy().into_owned()
}

const CUDA_MODULE_LOADING_ENV: &str = "CUDA_MODULE_LOADING";

#[cfg(any(all(feature = "cuda", target_os = "linux"), test))]
fn should_set_eager_module_loading(current: Option<&OsStr>) -> bool {
    current.is_none()
}

fn format_module_loading(value: Option<&OsStr>) -> Option<String> {
    value.map(|value| value.to_string_lossy().into_owned())
}

pub(super) fn module_loading_mode() -> Option<String> {
    format_module_loading(env::var_os(CUDA_MODULE_LOADING_ENV).as_deref())
}

/// Requests eager CUDA module loading by setting `CUDA_MODULE_LOADING=EAGER`
/// when the variable is unset, returning `true` if this call set it.
///
/// On builds without the `cuda` feature or off Linux, leaves the environment
/// untouched and returns `false`.
///
/// # Safety
///
/// Must be called while the process is single-threaded (before spawning any
/// thread, initializing a thread pool, or running any concurrent code that may
/// read or write the process environment) and before the first CUDA call.
pub unsafe fn prefer_eager_module_loading() -> bool {
    #[cfg(all(feature = "cuda", target_os = "linux"))]
    {
        if !should_set_eager_module_loading(env::var_os(CUDA_MODULE_LOADING_ENV).as_deref()) {
            return false;
        }
        // SAFETY: caller guarantees no other threads exist or access the
        // process environment, and both pointers are static NUL-terminated
        // C strings.
        unsafe { libc::setenv(c"CUDA_MODULE_LOADING".as_ptr(), c"EAGER".as_ptr(), 0) == 0 }
    }
    #[cfg(not(all(feature = "cuda", target_os = "linux")))]
    {
        false
    }
}

#[cfg(test)]
mod eager_loading_tests {
    use std::ffi::OsStr;

    use super::{format_module_loading, should_set_eager_module_loading};

    // keep: (a) eager loading sets only when unset and formats the active mode for telemetry
    #[test]
    fn eager_loading_decision_and_mode_format() {
        assert!(should_set_eager_module_loading(None));
        for existing in ["", "LAZY", "EAGER"] {
            assert!(!should_set_eager_module_loading(Some(OsStr::new(existing))));
        }
        assert_eq!(format_module_loading(None), None);
        assert_eq!(
            format_module_loading(Some(OsStr::new("EAGER"))).as_deref(),
            Some("EAGER")
        );
        assert_eq!(
            format_module_loading(Some(OsStr::new("LAZY"))).as_deref(),
            Some("LAZY")
        );
    }
}
