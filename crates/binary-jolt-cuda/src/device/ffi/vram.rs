//! Boundary samples for the isolated gpu_stage_audit launcher.
use std::collections::BTreeMap;

use crate::device::schedule::receipts::VramSummary;

#[derive(Default)]
struct Arenas(BTreeMap<(i32, usize), usize>);

impl Arenas {
    fn live(&self, device: i32) -> Option<usize> {
        self.0
            .range((device, 0)..=(device, usize::MAX))
            .try_fold(0_usize, |sum, (_, bytes)| sum.checked_add(*bytes))
    }
}

#[derive(Default)]
struct PeakTracker {
    baseline_used: Option<u64>,
    peak_live_arena: u64,
    max_used: u64,
    max_out_of_arena: u64,
    samples: u64,
}

impl PeakTracker {
    fn record(&mut self, total: u64, free: u64, live: u64) {
        let used = total.saturating_sub(free);
        let _ = self.baseline_used.get_or_insert(used);
        let out = used.saturating_sub(live);
        self.peak_live_arena = self.peak_live_arena.max(live);
        self.max_used = self.max_used.max(used);
        self.max_out_of_arena = self.max_out_of_arena.max(out);
        self.samples = self.samples.saturating_add(1);
    }

    fn summary(&self) -> Option<VramSummary> {
        Some(VramSummary {
            baseline_used_bytes: self.baseline_used?,
            peak_live_arena_bytes: self.peak_live_arena,
            max_used_bytes: self.max_used,
            max_out_of_arena_bytes: self.max_out_of_arena,
            vram_samples: self.samples,
        })
    }
}

// The recorder sums entries and times first entry through last exit. Split its
// active entries at the sample to read the entire path through tracing's public
// Dispatch API. Never split the proof root (it resets nested audit counters).
fn path() -> String {
    tracing::dispatcher::get_default(|dispatch| {
        let mut frames = Vec::new();
        let mut names = Vec::new();
        while let Some((id, metadata)) = dispatch.current_span().into_inner() {
            if frames.contains(&id) {
                names.push("invalid".to_owned());
                break;
            }
            let name = metadata.name();
            names.push(format!("{name}:{}", id.into_u64()));
            if matches!(name, "audit.prove" | "continuation.certificate.worker") {
                break;
            }
            dispatch.exit(&id);
            frames.push(id);
        }
        for id in frames.iter().rev() {
            dispatch.enter(id);
        }
        names.reverse();
        names.join(",")
    })
}

#[cfg(feature = "cuda")]
pub(crate) use native::*;
#[cfg(not(feature = "cuda"))]
pub(crate) use native::{oracle, OracleEvent, LAST_ORACLE};

mod native {
    #[cfg(feature = "cuda")]
    use super::VramSummary;
    use super::{path, Arenas, PeakTracker};
    use crate::device::ffi::{Handle, Status, SUCCESS};
    use crate::device::telemetry::DeviceTelemetry;
    use crate::device::CudaFault;
    use binary_jolt_prover::state::ProofScope;
    use libc::{clock_gettime, timespec, CLOCK_MONOTONIC};
    use std::cell::Cell;
    use std::env;
    use std::fs::File;
    use std::io::Write;
    use std::sync::{Mutex, MutexGuard, OnceLock, PoisonError};

    const SHA: Option<&str> = option_env!("BINARY_JOLT_VRAM_SHA");
    pub(crate) const ENABLED: bool = SHA.is_some();

    #[cfg(feature = "cuda")]
    extern "C" {
        fn cudaGetDevice(ordinal: *mut i32) -> Status;
        fn cudaMemGetInfo(free: *mut usize, total: *mut usize) -> Status;
        fn binary_jolt_preload_kernels() -> Status;
    }

    #[cfg(feature = "cuda")]
    fn selected_memory() -> Result<(u64, u64), CudaFault> {
        let mut free = 0;
        let mut total = 0;
        // SAFETY: CUDA writes one size_t to each local on the bound device.
        let status = unsafe { cudaMemGetInfo(&raw mut free, &raw mut total) };
        (status == SUCCESS)
            .then_some((free as u64, total as u64))
            .ok_or_else(|| CudaFault::new("cudaMemGetInfo", status))
    }

    #[cfg(feature = "cuda")]
    fn preload_selected() -> Result<(), CudaFault> {
        let _span = tracing::info_span!("continuation.block.pre.module_load").entered();
        // SAFETY: query kernel attributes on the bound device before allocation.
        let status = unsafe { binary_jolt_preload_kernels() };
        (status == SUCCESS)
            .then_some(())
            .ok_or_else(|| CudaFault::new("binary_jolt_preload_kernels", status))
    }

    #[cfg(feature = "cuda")]
    fn selected() -> Option<i32> {
        let mut ordinal = 0;
        // SAFETY: the driver writes one ordinal to this local.
        (unsafe { cudaGetDevice(&raw mut ordinal) } == SUCCESS).then_some(ordinal)
    }

    #[cfg(not(feature = "cuda"))]
    use fixture::{preload_selected, selected, selected_memory};

    #[cfg(not(feature = "cuda"))]
    mod fixture {
        use super::CudaFault;
        pub(super) fn selected() -> Option<i32> {
            Some(0)
        }
        pub(super) fn selected_memory() -> Result<(u64, u64), CudaFault> {
            Ok((0, 1024))
        }
        pub(super) fn preload_selected() -> Result<(), CudaFault> {
            Ok(())
        }
    }

    pub(crate) enum OracleEvent {
        Opening,
        Drop,
    }

    // One session owns the arena. A committed oracle may drop without
    // opening, but a different generation cannot retire an active opening.
    impl OracleEvent {
        fn record(self, opening: &mut Option<u64>, generation: u64) -> &'static str {
            match self {
                Self::Opening if opening.replace(generation).is_none() => "opening",
                Self::Opening => "invalid",
                Self::Drop => match opening.take() {
                    Some(active) if active == generation => "retire",
                    Some(_) => "invalid",
                    None => "cancel",
                },
            }
        }
    }

    #[cfg(not(feature = "cuda"))]
    thread_local! {
        static OPENING: Cell<Option<u64>> = const { Cell::new(None) };
        pub(crate) static LAST_ORACLE: Cell<Option<(&'static str, u64)>> = const { Cell::new(None) };
    }

    #[inline(always)]
    pub(crate) fn oracle(event: OracleEvent, generation: u64) {
        #[cfg(feature = "cuda")]
        if let Some(mut state) = audit() {
            let op = event.record(&mut state.opening, generation);
            state.sample(op, 0, 0, generation);
        }
        #[cfg(not(feature = "cuda"))]
        {
            let mut opening = OPENING.take();
            LAST_ORACLE.set(Some((event.record(&mut opening, generation), generation)));
            OPENING.set(opening);
        }
    }

    struct Audit {
        out: File,
        seq: u64,
        arenas: Arenas,
        peaks: PeakTracker,
        #[cfg(feature = "cuda")]
        opening: Option<u64>,
    }

    static AUDIT: OnceLock<Option<Mutex<Audit>>> = OnceLock::new();

    impl Audit {
        fn start() -> Option<Mutex<Self>> {
            let mut out = File::create_new(env::var_os("BINARY_JOLT_VRAM_FILE")?).ok()?;
            writeln!(out, "{}\t{}", SHA?, env::var("BINARY_JOLT_VRAM_RUN").ok()?).ok()?;
            Some(Mutex::new(Self {
                out,
                seq: 0,
                arenas: Arenas::default(),
                peaks: PeakTracker::default(),
                #[cfg(feature = "cuda")]
                opening: None,
            }))
        }

        fn sample(&mut self, op: &str, stream: usize, id: usize, value: u64) {
            let Some(device) = selected() else {
                return self.invalid();
            };
            let Ok((free, total)) = selected_memory() else {
                return self.invalid();
            };
            let mut stamp = timespec {
                tv_sec: 0,
                tv_nsec: 0,
            };
            // SAFETY: one writable timespec, on the launcher's monotonic clock.
            if unsafe { clock_gettime(CLOCK_MONOTONIC, &raw mut stamp) } != 0 {
                return self.invalid();
            }
            let ns = stamp.tv_sec * 1_000_000_000 + stamp.tv_nsec;
            let Some(live) = self.arenas.live(device) else {
                return self.invalid();
            };
            self.peaks.record(total, free, live as u64);
            let role = if std::thread::current().name() == Some("snapshot-certificate") {
                "worker"
            } else {
                "main"
            };
            let scope = ProofScope::opening_scope().map_or_else(String::new, |s| format!("{s:?}"));
            self.seq += 1;
            let stage = path();
            if writeln!(self.out, "{}\t{ns}\t{device}\t{total}\t{free}\t{live}\t{op}\t{stream}\t{id}\t{value}\t{role}\t{scope}\t{stage}", self.seq).is_err() {
                self.invalid();
            }
        }

        fn invalid(&mut self) {
            let _ = writeln!(self.out, "invalid");
        }
    }

    thread_local!(static CAPTURING: Cell<bool> = const { Cell::new(false) });

    #[inline(always)]
    fn audit() -> Option<MutexGuard<'static, Audit>> {
        if !ENABLED || CAPTURING.get() {
            return None;
        }
        Some(
            AUDIT
                .get_or_init(Audit::start)
                .as_ref()?
                .lock()
                .unwrap_or_else(PoisonError::into_inner),
        )
    }

    #[cfg(feature = "cuda")]
    pub(crate) fn summary() -> Option<VramSummary> {
        AUDIT
            .get()?
            .as_ref()?
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .peaks
            .summary()
    }

    #[inline(always)]
    pub(crate) fn mark(op: &str, stream: usize, id: usize, value: u64) {
        if let Some(mut state) = audit() {
            state.sample(op, stream, id, value);
        }
    }

    pub(crate) struct Capture;

    #[inline(always)]
    pub(crate) fn capture(stream: Handle) -> Option<Capture> {
        let mut state = audit()?;
        state.sample("capture", stream.addr(), 0, 0);
        CAPTURING.set(true);
        Some(Capture)
    }

    impl Drop for Capture {
        fn drop(&mut self) {
            CAPTURING.set(false);
        }
    }

    // NVCC-generated launch stubs also cover launchers outside ffi.rs. Only the
    // isolated audit executable links with --wrap. Keep CUDA's dim3 by-value ABI.
    #[cfg(feature = "cuda")]
    mod launches {
        use super::{mark, observe, Call, DeviceTelemetry, Handle, Status};
        use std::ffi::c_void;

        #[repr(C)]
        struct Dim3 {
            x: u32,
            y: u32,
            z: u32,
        }

        macro_rules! wrap {
            ($wrapper:ident, $real:ident, $kind:ident, $($arg:ident: $ty:ty),+) => {
                #[unsafe(no_mangle)]
                unsafe extern "C" fn $wrapper($($arg: $ty,)+ stream: Handle) -> Status {
                    extern "C" {
                        fn $real($($arg: $ty,)+ stream: Handle) -> Status;
                    }
                    // SAFETY: the linker redirects CUDA's call here with the identical
                    // signature. Forward its arguments unchanged and never read args.
                    unsafe {
                        observe(Call::$kind(stream), || $real($($arg,)+ stream))
                    }
                }
            };
        }

        wrap!(__wrap_cudaLaunchKernel, __real_cudaLaunchKernel, Kernel,
              function: *const c_void, grid: Dim3, block: Dim3, args: *mut Handle, shared: usize);
        wrap!(__wrap_cudaLaunchCooperativeKernel, __real_cudaLaunchCooperativeKernel, Kernel,
              function: *const c_void, grid: Dim3, block: Dim3, args: *mut Handle, shared: usize);
        wrap!(__wrap_cudaMemcpyAsync, __real_cudaMemcpyAsync, Copy,
              dst: Handle, src: *const c_void, bytes: usize, kind: i32);
        wrap!(__wrap_cudaMemsetAsync, __real_cudaMemsetAsync, Fill,
              dst: Handle, value: i32, bytes: usize);

        // Only this launcher consists entirely of a memset. Its marker must
        // be followed by the actual fill on this stream in the same span.
        #[unsafe(no_mangle)]
        unsafe extern "C" fn __wrap_bjg_ram_reset(args: *const c_void, stream: Handle) -> Status {
            extern "C" {
                fn __real_bjg_ram_reset(args: *const c_void, stream: Handle) -> Status;
            }
            mark(
                "ram_reset",
                stream.addr(),
                0,
                DeviceTelemetry::local().launches,
            );
            // SAFETY: forward the original opaque ResetArgs pointer and stream.
            unsafe { __real_bjg_ram_reset(args, stream) }
        }
    }

    #[derive(Clone, Copy)]
    pub(crate) enum Call {
        Allocate(*mut Handle, usize),
        Free(Handle),
        Stream(*mut Handle),
        Select,
        Sync(Handle),
        Wait,
        Kernel(Handle),
        StreamWait(Handle),
        Fill(Handle),
        Transfer,
        Copy(Handle),
        Instantiate(*mut Handle),
        Launch(Handle, Handle),
        Destroy(Handle),
        GraphDrop(Handle),
    }

    // Only allocation and release must exclude other samples across the call.
    // In particular a worker blocked on an event cannot hold the ledger lock.
    pub(crate) unsafe fn observe(event: Call, call: impl FnOnce() -> Status) -> Status {
        let Some(mut state) = audit() else {
            return call();
        };
        match event {
            Call::Allocate(out, bytes) => {
                if preload_selected().is_err() {
                    state.invalid();
                }
                state.sample("baseline", 0, 0, bytes as u64);
                let status = call();
                if status == SUCCESS {
                    // SAFETY: the successful cudaMalloc initialized its output.
                    let ptr = unsafe { *out }.addr();
                    if let Some(device) = selected() {
                        if state.arenas.0.insert((device, ptr), bytes).is_some() {
                            state.invalid();
                        }
                    } else {
                        state.invalid();
                    }
                    state.sample("alloc", 0, ptr, bytes as u64);
                } else {
                    // Device::new clears an OOM before retry. Do not issue another CUDA call here.
                    let _ = writeln!(state.out, "failed\t{status}\t{bytes}");
                }
                return status;
            }
            Call::Free(ptr) => {
                state.sample("free", 0, ptr.addr(), 0);
                let status = call();
                if status == SUCCESS
                    && selected()
                        .and_then(|d| state.arenas.0.remove(&(d, ptr.addr())))
                        .is_some()
                {
                    state.sample("release", 0, ptr.addr(), 0);
                } else {
                    state.invalid();
                }
                return status;
            }
            Call::Destroy(exec) => state.sample("destroy", 0, exec.addr(), 0),
            Call::GraphDrop(graph) => state.sample("graph_drop", 0, graph.addr(), 0),
            // Group a launcher's multiple kernels by the same thread-local counter
            // the timing recorder reads. A RAM reset submits only a memset.
            Call::Launch(exec, stream) => state.sample(
                "launch",
                stream.addr(),
                exec.addr(),
                DeviceTelemetry::local().launches,
            ),
            Call::Sync(stream) => state.sample("sync", stream.addr(), 0, 0),
            Call::Wait => state.sample("wait", 0, 0, 0),
            Call::Kernel(stream) => state.sample(
                "kernel",
                stream.addr(),
                0,
                DeviceTelemetry::local().launches,
            ),
            Call::StreamWait(stream) => state.sample("depend", stream.addr(), 0, 0),
            Call::Fill(stream) => state.sample("fill", stream.addr(), 0, 0),
            Call::Transfer => state.sample("transfer_begin", 0, 0, 0),
            Call::Copy(stream) => state.sample("copy_begin", stream.addr(), 0, 0),
            _ => {}
        }
        drop(state);
        let status = call();
        if let Some(mut state) = audit() {
            if status != SUCCESS {
                state.invalid();
            } else if !state.arenas.0.is_empty() {
                let (op, stream, id) = match event {
                    // SAFETY: these output handles are initialized on success.
                    Call::Stream(out) => ("stream", unsafe { *out }.addr(), 0),
                    // SAFETY: cudaGraphInstantiateWithFlags just initialized this handle.
                    Call::Instantiate(out) => ("instantiate", 0, unsafe { *out }.addr()),
                    Call::Select => ("select", 0, 0),
                    Call::Sync(stream) => ("complete", stream.addr(), 0),
                    Call::Wait => ("ready", 0, 0),
                    Call::Kernel(stream) => ("submitted", stream.addr(), 0),
                    Call::StreamWait(stream) => ("ordered", stream.addr(), 0),
                    Call::Fill(stream) => ("filled", stream.addr(), 0),
                    Call::Transfer => ("transfer", 0, 0),
                    Call::Copy(stream) => ("copy", stream.addr(), 0),
                    Call::Launch(exec, stream) => ("launched", stream.addr(), exec.addr()),
                    Call::Destroy(exec) => ("destroyed", 0, exec.addr()),
                    Call::GraphDrop(graph) => ("graph_dropped", 0, graph.addr()),
                    Call::Allocate(..) | Call::Free(_) => return status,
                };
                state.sample(op, stream, id, 0);
            }
        }
        status
    }

    // keep: (a) a disabled observer forwards every status without dereferencing outputs or sampling.
    #[cfg(not(feature = "cuda"))]
    #[test]
    fn disabled() {
        use std::ptr::null_mut;
        let p = null_mut();
        for event in [
            Call::Select,
            Call::Allocate(null_mut(), 32),
            Call::Free(p),
            Call::Stream(null_mut()),
            Call::Wait,
            Call::Kernel(p),
            Call::StreamWait(p),
            Call::Fill(p),
            Call::Sync(p),
            Call::Transfer,
            Call::Copy(p),
            Call::Instantiate(null_mut()),
            Call::Launch(p, p),
            Call::Destroy(p),
            Call::GraphDrop(p),
        ] {
            // SAFETY: a failing call has no initialized output.
            assert_eq!(unsafe { observe(event, || 77) }, 77);
        }
        mark("session", 0, 0, 0);
        assert!(capture(p).is_none());
    }
}

// keep: (c) co-live arenas include every successful lease on only the selected device.
#[test]
fn concurrent_arenas() {
    let mut arenas = Arenas(BTreeMap::from([((0, 1), 3), ((1, 1), 7), ((0, 2), 5)]));
    assert_eq!(arenas.live(0), Some(8));
    assert_eq!(arenas.0.remove(&(0, 1)), Some(3));
    assert_eq!(arenas.live(0), Some(5));
    assert_eq!(arenas.live(1), Some(7));
}

// keep: (c) running VRAM peak tracker matches baseline, peak arena, max used, and out-of-arena bounds.
#[test]
fn peak_tracker_matches_vram_summary() {
    let mut tracker = PeakTracker::default();
    assert_eq!(tracker.summary(), None);
    tracker.record(1000, 900, 0);
    tracker.record(1000, 300, 500);
    tracker.record(1000, 400, 500);
    assert_eq!(
        tracker.summary(),
        Some(VramSummary {
            baseline_used_bytes: 100,
            peak_live_arena_bytes: 500,
            max_used_bytes: 700,
            max_out_of_arena_bytes: 200,
            vram_samples: 3,
        })
    );
}

// keep: (c) reading nested stage IDs restores both the leaf and its parent.
#[test]
fn repeated_stage_paths() {
    use tracing::{info_span, subscriber, Span};
    subscriber::with_default(tracing_subscriber::registry(), || {
        let _root = info_span!("audit.prove").entered();
        let parent = info_span!("rv64i.commit").entered();
        let first = {
            let child = info_span!("cuda.whir.commit").entered();
            let first = path();
            assert_eq!(first, path());
            assert_eq!(Span::current().id(), child.id());
            first
        };
        assert!(first.starts_with(&format!("{},cuda.whir.commit:", path())));
        assert_eq!(Span::current().id(), parent.id());
    });
}
