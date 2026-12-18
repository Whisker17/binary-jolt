//! The CPU fixture generator replays the same routes as the e2e audit.
#![expect(clippy::unwrap_used, reason = "fixture failures fail the audit")]

use crate::{
    bitz::fixture as binary_fixture, bitz::staged::default::default_gate_fixture,
    continuations::certify, integer_proof::wire, keccak::fixture as keccak_fixture,
};

#[path = "../e2e/grind_audit/replay.rs"]
mod replay;
pub(super) use replay::{
    every_route_phase_meets_the_loss_rule_or_is_listed, public_m_and_bigint_replay, routes,
};
