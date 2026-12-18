//! Prove an advised continuation execution and verify its final recursion root.
#![expect(non_snake_case, reason = "dimension names follow the cycle layout")]

#[cfg(all(test, feature = "scoped-eth"))]
extern crate self as binary_jolt_recursion;

mod block_stream;
pub mod ethblock_memory;
pub mod guest;
mod node;
pub mod scoped_eth;
mod tree;

use keccak_rv_verifier_guest::{aggregator, continuation, envelope, memory, recursion_union};
pub mod node_guest;
pub mod node_rows;
pub mod provenance;
pub mod recursion_root;

use std::{error::Error, path::Path};

use binary_jolt_arith::family::capacity::RecordEntries;
use binary_jolt_verifier::{
    admission::{descriptor::RegistrationDescriptor, Admission},
    join::group::{AuthenticatedNode, VerifiedInterval},
};
use common::jolt_device::MemoryLayout;

#[cfg(feature = "cuda-plan")]
pub use block_stream::cuda::CudaChunkError;
#[cfg(all(feature = "cuda-plan", feature = "test-utils"))]
pub use block_stream::{
    arm_warm_teardown_watchdog, swallow_cleanup_panic, ReleaseStreamError, TeardownWatchdogGuard,
    WarmBlockInput, WarmProgramRunner, WARM_FAULT_TEARDOWN_TIMEOUT_MS, WARM_TEARDOWN_TIMEOUT_MS,
};
pub use block_stream::{
    AdmittedBlockProgram, BlockChunkTiming, BlockChunkWire, BlockGuestLayoutError, ChunkCut,
    ChunkProfile, CutRefusal, ProgramRequest, RamPlan,
};
#[cfg(feature = "test-utils")]
pub use block_stream::{
    BlockChunksRequest, ScoutRetention, ScoutRetentionOutcome, ScoutedBlock,
    DEFAULT_SCOUT_RETENTION_MAX_BYTES,
};
pub use ethblock_memory::ETHEREUM_BLOCK_MEMORY;
use guest::{ChunkRequest, GuestBuilder, PrebuiltGuest};
#[cfg(feature = "cuda-plan")]
pub use node::gpu::GpuNodeProver;
pub use node::{
    CpuNodeProver, HostNode, NodeImage, NodeProof, NodeProver, NodeResult, PreparedNode,
    SerializedNodeProof,
};
pub use recursion_root::{
    verify_root, RecursionPolicy, RootError, RootPin, RootVerification, VerifiedRoot,
};
pub use tree::{NodeAttempt, Tree};

pub type PipelineResult<T> = Result<T, Box<dyn Error>>;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum ChunkBackend {
    #[default]
    Cpu,
    #[cfg(feature = "cuda-plan")]
    Cuda { ordinal: usize, retain_scout: bool },
}

impl ChunkBackend {
    #[cfg(feature = "cuda-plan")]
    pub fn cuda(ordinal: usize) -> Self {
        Self::Cuda {
            ordinal,
            retain_scout: false,
        }
    }

    pub fn route(self) -> &'static str {
        match self {
            Self::Cpu => "cpu_stream",
            #[cfg(feature = "cuda-plan")]
            Self::Cuda { .. } => "strict_release_cuda",
        }
    }
}

pub enum ChunkSource<'a> {
    /// Prove an execution that takes 2 to 256 continuation chunks, within `chunk_cap`.
    Stream(ProgramRequest<'a>),
    /// Execute or replay cuts under the run profile and its declaration rule.
    Profiled(ProgramRequest<'a>, &'a ChunkProfile),
    /// An indexed export of 2 to 256 chunks, with a context and accepted request per chunk.
    Export(&'a Path),
}

pub enum NodeGuest<'a> {
    Build(&'a mut dyn GuestBuilder),
    Prepared {
        chunk_count: u32,
        node: PrebuiltGuest,
    },
}

/// Observations borrow the exact proof bytes used by the pipeline.
pub enum ProofEvent<'a> {
    Chunk {
        index: usize,
        route: &'static str,
        proof: &'a [u8],
        context: &'a [u8],
        request: &'a [u8],
        predecessor_certificate: Option<&'a [u8]>,
        cut: &'a ChunkCut,
        records: &'a RecordEntries,
        memory_layout: &'a MemoryLayout,
        native_key: [u8; 32],
        prove_seconds: f64,
        verify_seconds: f64,
    },
    /// The base proof stream has dropped its sealer and joined its worker.
    BaseStreamReleased,
    NodeAttempt(&'a NodeAttempt),
    RootVerified {
        verify_seconds: f64,
    },
    Node {
        interval: (usize, usize),
        frame: &'a [u8],
        expanded_rows: usize,
    },
}

pub struct ProgramProof {
    pub chunks: Vec<ChunkRequest>,
    pub root: NodeProof,
    pub interval: VerifiedInterval<AuthenticatedNode>,
    pub node_key: Vec<u8>,
    pub base_pin: RootPin,
}

/// Proves an execution that takes `2..=256` chunks and fits the request's `chunk_cap`.
pub fn prove_program(
    request: ProgramRequest<'_>,
    admission: &Admission,
    node_row: &RegistrationDescriptor,
    guest: NodeGuest<'_>,
) -> PipelineResult<ProgramProof> {
    prove_program_with_node_prover(
        ChunkSource::Stream(request),
        admission,
        node_row,
        guest,
        CpuNodeProver,
        |_| Ok(()),
    )
}

pub fn prove_program_with_node_prover(
    chunks: ChunkSource<'_>,
    admission: &Admission,
    node_row: &RegistrationDescriptor,
    guest: NodeGuest<'_>,
    prover: impl NodeProver,
    observe: impl FnMut(ProofEvent<'_>) -> PipelineResult<()>,
) -> PipelineResult<ProgramProof> {
    prove_program_with_backends(
        chunks,
        ChunkBackend::Cpu,
        admission,
        node_row,
        guest,
        prover,
        observe,
    )
}

pub fn prove_program_with_backends(
    chunks: ChunkSource<'_>,
    chunk_backend: ChunkBackend,
    admission: &Admission,
    node_row: &RegistrationDescriptor,
    guest: NodeGuest<'_>,
    prover: impl NodeProver,
    observe: impl FnMut(ProofEvent<'_>) -> PipelineResult<()>,
) -> PipelineResult<ProgramProof> {
    tree::prove(
        chunks,
        chunk_backend,
        admission,
        node_row,
        guest,
        prover,
        observe,
    )
}

/// Outcome of pinning glibc's heap thresholds at process start.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AllocatorPin {
    /// Target is not Linux with glibc; no allocator calls were made.
    Unsupported,
    /// Disabled by `BINARY_JOLT_PIN_ALLOCATOR=0`.
    Disabled,
    /// Pin attempted; each field is true when its `mallopt` call succeeded and
    /// false when skipped for a user override or rejected by glibc.
    Applied {
        mmap_threshold: bool,
        trim_threshold: bool,
        top_pad: bool,
    },
}

/// Pins glibc's heap thresholds once at process start before threads or large
/// allocations exist, unless `BINARY_JOLT_PIN_ALLOCATOR=0` is set.
///
/// Leaves any parameter untouched when the caller set its `MALLOC_*_`
/// variable or matching `GLIBC_TUNABLES` entry. No-op outside Linux with glibc.
///
/// # Safety
///
/// On Linux with glibc, `mallopt` is `MT-Unsafe init const:mallopt`. The first
/// call must execute while the process is single-threaded (no other thread
/// exists, including threads spawned by dynamic library constructors, and no
/// concurrent code is allocating or mutating the process environment).
/// Subsequent calls return the cached [`AllocatorPin`] without calling `mallopt`.
pub unsafe fn pin_host_allocator() -> AllocatorPin {
    #[cfg(all(target_os = "linux", target_env = "gnu"))]
    {
        // SAFETY: caller upholds the single-threaded precondition required by glibc `mallopt`.
        unsafe { allocator_pin::pin() }
    }
    #[cfg(not(all(target_os = "linux", target_env = "gnu")))]
    {
        AllocatorPin::Unsupported
    }
}

#[cfg(all(target_os = "linux", target_env = "gnu"))]
mod allocator_pin {
    use std::{
        env,
        ffi::{OsStr, OsString},
        sync::OnceLock,
    };

    use libc::{c_int, mallopt, M_MMAP_THRESHOLD, M_TOP_PAD, M_TRIM_THRESHOLD};

    use super::AllocatorPin;

    const PIN_ALLOCATOR_ENV: &str = "BINARY_JOLT_PIN_ALLOCATOR";
    pub(super) const MMAP_THRESHOLD_BYTES: c_int = 32 << 20;
    pub(super) const TRIM_THRESHOLD_DISABLE: c_int = -1;
    pub(super) const TOP_PAD_BYTES: c_int = 256 << 20;

    static STATE: OnceLock<AllocatorPin> = OnceLock::new();

    pub(super) unsafe fn pin() -> AllocatorPin {
        *STATE.get_or_init(|| {
            // SAFETY: caller guarantees the process is single-threaded on the first call.
            unsafe { apply() }
        })
    }

    unsafe fn apply() -> AllocatorPin {
        apply_with(env::var_os, |param, value| {
            // SAFETY: caller guarantees no other thread exists; `param` is a documented
            // glibc `M_*` constant and `mallopt` accepts any `c_int`, returning 0 on
            // rejection without corrupting state.
            unsafe { mallopt(param, value) != 0 }
        })
    }

    pub(super) fn apply_with(
        mut lookup: impl FnMut(&'static str) -> Option<OsString>,
        mut set_option: impl FnMut(c_int, c_int) -> bool,
    ) -> AllocatorPin {
        if lookup(PIN_ALLOCATOR_ENV).is_some_and(|value| value == "0") {
            return AllocatorPin::Disabled;
        }
        let mut maybe_set = |param: c_int, value: c_int, env_var: &'static str, tunable: &str| {
            if has_override(env_var, tunable, &mut lookup) {
                return false;
            }
            set_option(param, value)
        };
        AllocatorPin::Applied {
            mmap_threshold: maybe_set(
                M_MMAP_THRESHOLD,
                MMAP_THRESHOLD_BYTES,
                "MALLOC_MMAP_THRESHOLD_",
                "glibc.malloc.mmap_threshold",
            ),
            trim_threshold: maybe_set(
                M_TRIM_THRESHOLD,
                TRIM_THRESHOLD_DISABLE,
                "MALLOC_TRIM_THRESHOLD_",
                "glibc.malloc.trim_threshold",
            ),
            top_pad: maybe_set(
                M_TOP_PAD,
                TOP_PAD_BYTES,
                "MALLOC_TOP_PAD_",
                "glibc.malloc.top_pad",
            ),
        }
    }

    fn has_override(
        env_var: &'static str,
        tunable: &str,
        lookup: &mut impl FnMut(&'static str) -> Option<OsString>,
    ) -> bool {
        if lookup(env_var).is_some_and(|v| !v.is_empty()) {
            return true;
        }
        lookup("GLIBC_TUNABLES").is_some_and(|v| has_tunable(&v, tunable))
    }

    fn has_tunable(raw: &OsStr, tunable: &str) -> bool {
        let text = raw.to_string_lossy();
        text.split(':').any(|entry| {
            let Some((key, val)) = entry.split_once('=') else {
                return false;
            };
            key == tunable && !val.is_empty()
        })
    }
}

#[cfg(test)]
mod tests {
    use super::AllocatorPin;

    // keep: (a) allocator pin policy honors disable/override controls and caches idempotently without calling mallopt in the test harness
    #[cfg(all(target_os = "linux", target_env = "gnu"))]
    #[test]
    fn allocator_pin_policy_and_once_cache() {
        use std::{ffi::OsString, sync::OnceLock};

        use libc::{M_MMAP_THRESHOLD, M_TOP_PAD, M_TRIM_THRESHOLD};

        use super::allocator_pin::{
            apply_with, MMAP_THRESHOLD_BYTES, TOP_PAD_BYTES, TRIM_THRESHOLD_DISABLE,
        };

        let mut disabled_calls = 0_usize;
        let disabled = apply_with(
            |key| (key == "BINARY_JOLT_PIN_ALLOCATOR").then(|| OsString::from("0")),
            |_, _| {
                disabled_calls += 1;
                true
            },
        );
        assert_eq!(disabled, AllocatorPin::Disabled);
        assert_eq!(disabled_calls, 0);

        let mut recorded = Vec::new();
        let overridden = apply_with(
            |key| match key {
                "MALLOC_MMAP_THRESHOLD_" => Some(OsString::from("131072")),
                "GLIBC_TUNABLES" => Some(OsString::from("glibc.malloc.top_pad=65536")),
                _ => None,
            },
            |param, value| {
                recorded.push((param, value));
                true
            },
        );
        assert_eq!(
            overridden,
            AllocatorPin::Applied {
                mmap_threshold: false,
                trim_threshold: true,
                top_pad: false,
            }
        );
        assert_eq!(recorded, vec![(M_TRIM_THRESHOLD, TRIM_THRESHOLD_DISABLE)]);

        let cache = OnceLock::new();
        let mut init_calls = 0_usize;
        let mut all_recorded = Vec::new();
        let first = *cache.get_or_init(|| {
            init_calls += 1;
            apply_with(
                |_| None,
                |param, value| {
                    all_recorded.push((param, value));
                    true
                },
            )
        });
        let second = *cache.get_or_init(|| {
            init_calls += 1;
            AllocatorPin::Disabled
        });
        assert_eq!(first, second);
        assert_eq!(init_calls, 1);
        assert_eq!(
            all_recorded,
            vec![
                (M_MMAP_THRESHOLD, MMAP_THRESHOLD_BYTES),
                (M_TRIM_THRESHOLD, TRIM_THRESHOLD_DISABLE),
                (M_TOP_PAD, TOP_PAD_BYTES),
            ]
        );
    }

    // keep: (a) non-glibc targets report Unsupported without touching allocator state
    #[cfg(not(all(target_os = "linux", target_env = "gnu")))]
    #[test]
    fn pin_host_allocator_is_unsupported_off_linux_gnu() {
        use super::pin_host_allocator;

        // SAFETY: non-glibc targets perform no allocator FFI calls.
        let first = unsafe { pin_host_allocator() };
        // SAFETY: non-glibc targets perform no allocator FFI calls.
        let second = unsafe { pin_host_allocator() };
        assert_eq!(first, AllocatorPin::Unsupported);
        assert_eq!(first, second);
    }
}
