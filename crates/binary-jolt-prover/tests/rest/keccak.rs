//! The Keccak fixtures that the grind audit and the wire suite read. `e2e::keccak` holds the tests.
#![cfg(feature = "test-utils")]
#![expect(
    clippy::unwrap_used,
    clippy::indexing_slicing,
    reason = "fixture failures fail the enclosing test"
)]

use binary_jolt_prover::test_programs::asm;

#[expect(dead_code, reason = "the shared fixture also serves the e2e suite")]
#[path = "../support/keccak.rs"]
pub(super) mod fixture;
#[path = "../support/keccak/mixed.rs"]
mod mixed;

pub(super) use mixed::{mixed_keccak_fixture, mixed_keccak_gate_fixture};
