//! Helpers shared by `tests/e2e/memory.rs` and its crate-private fixtures.
use binary_jolt_prover::state::BinaryProofState;
use binary_jolt_prover::{backend::BinaryJoltBackend, plane::BinaryJoltPlane};
use jolt_field::F128;
use jolt_kernels::KernelContext;

pub(super) type Context<'a> =
    KernelContext<'a, F128, BinaryJoltBackend, BinaryJoltPlane, BinaryProofState>;
