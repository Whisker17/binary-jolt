//! Wire fixtures and the scoped readers that use the allocation counter.
#![expect(
    clippy::unwrap_used,
    clippy::indexing_slicing,
    reason = "fixtures and their wire offsets must be valid"
)]

mod benchmark;
#[path = "../e2e/advice/committed.rs"]
mod committed;
#[expect(
    dead_code,
    reason = "the manual benchmark uses the interpreter without block policy checks"
)]
#[path = "../e2e/advice/fixture.rs"]
mod fixture;
mod scoped;
#[expect(dead_code, reason = "the benchmark runs one interpreted program")]
#[path = "../support/mod.rs"]
mod support;

use binary_jolt_arith::TraceExponent;
use binary_jolt_prover::prover::ProverPreprocessing;
pub(super) use binary_jolt_prover::test_programs::asm;
use binary_jolt_verifier::{statement::Statement, whir::WhirBits};
pub(super) use committed::address;
use committed::{committed_m_advice_fixture, Fixture};

pub(super) fn wire_fixture() -> (ProverPreprocessing<WhirBits>, Statement, Vec<u8>) {
    let fixture = committed_m_advice_fixture(TraceExponent::literal::<7>());
    let proof = fixture.proof(&23_u64.to_le_bytes());
    (fixture.preprocessing, fixture.statement, proof)
}
