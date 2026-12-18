//! The chunked fixture that the grind audit replays. `e2e::continuations` holds the tests.
#![expect(
    non_snake_case,
    clippy::unwrap_used,
    reason = "fixtures use protocol dimension names and fail the enclosing test"
)]

pub(crate) use binary_jolt_prover::test_programs::asm;
#[path = "../support/certify.rs"]
mod certify;
pub(super) use certify::certify;
#[expect(dead_code, reason = "the e2e suite also reads the guest source")]
#[path = "../support/continuation.rs"]
mod fixture;
pub(super) use fixture::Fixture;
