//! Zicclsm on the production prover and verifier: fused one-cycle
//! straddles, their records and coverage, 32-register continuations and the
//! straddle high word in cut RAM sizing.
#![cfg(feature = "test-utils")]
#![expect(
    clippy::unwrap_used,
    reason = "fixture or verification failures fail the test"
)]

#[expect(
    dead_code,
    reason = "the shared ISA encoder includes unrelated instructions"
)]
#[path = "../../binary-jolt-arith/tests/suite/common/asm.rs"]
mod asm;

#[expect(
    dead_code,
    reason = "the independent interpreter also exports helpers for other ISA suites"
)]
#[path = "../../binary-jolt-arith/tests/suite/common/interp.rs"]
mod interp;

#[path = "zicclsm_switch/cuts.rs"]
mod cuts;
#[path = "zicclsm_switch/execution.rs"]
mod execution;
#[path = "support/forged.rs"]
mod forged;
#[path = "zicclsm_switch/keys.rs"]
mod keys;
#[path = "support/segment_columns.rs"]
mod segment_columns;
#[path = "support/segment_replay.rs"]
mod segment_replay;
