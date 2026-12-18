//! CUDA backend and resident device schedules for the binary-field prover.

#![deny(unsafe_code)]

mod backend;
mod bitz;
mod capability;
pub mod continuation_plan;
#[expect(unsafe_code, reason = "the CUDA device runtime and its FFI")]
pub mod device;
mod error;
#[cfg(any(feature = "cuda", feature = "test-utils"))]
mod keccak_gkr;
#[cfg(test)]
mod native_suite;
#[path = "prime/word.rs"]
mod prime_word;
#[cfg(test)]
#[path = "../examples/gpu_stage_audit/fixture.rs"]
mod stage_audit_fixture;

#[cfg(all(test, not(feature = "cuda")))]
use binary_jolt_trace as segment_replay;

pub use backend::{
    prime_sparse_round_matrices, CudaBackend, CudaOracle, CudaSession, DeviceWork, MemoryTelemetry,
    MemoryWork, OuterDecline, ResidentCycleAttachment, ResidentCycleKind, ResidentCycleProducer,
    StageTelemetry, StrictReleaseCompletions,
};
pub use capability::{
    device_configuration_capability, device_program_capability, is_qualified_blackwell,
    proof_capability, strict_release_configuration_capability, strict_release_proof_capability,
    virtual_operand_capability, RELEASE_CONFIGURATION, STRICT_RELEASE_LADDER,
};
#[cfg(feature = "test-utils")]
pub use device::expansion_prebuild_pool_threads;
pub use device::{
    add, bind, bind_round, eq, fits, mul, ops, prefer_eager_module_loading,
    prime_expansion_prebuild_pool, prime_staging_pack_pool, round, schedule, split_eq, sum,
    ArenaPlan, ContinuationCapacity, ContinuationCut, ContinuationPlanError, CudaFault, Device,
    DeviceCopy, DeviceTable, DeviceTelemetry, GpuError, OpError, PinnedUpload, PlanError,
    ProofContext, Refusal, Region, Rv64iPlanError, Scalar, Shape, StagedUpload,
    StrictReleaseCapacities, TableId, WarmPool, DEVICE_BYTES,
};
pub use error::{CapabilityMiss, CudaError};
#[cfg(any(feature = "cuda", feature = "test-utils"))]
pub use keccak_gkr::{KeccakGkrBackend, KeccakGkrError, KeccakGkrInputs};
