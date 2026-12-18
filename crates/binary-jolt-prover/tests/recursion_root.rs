//! Fresh proofs exercise native root framing and verification.
#![cfg(feature = "test-utils")]
#![expect(clippy::unwrap_used, reason = "invalid fixtures fail the test")]

use keccak_rv_verifier_guest::aggregator;
use keccak_rv_verifier_guest::continuation;
use keccak_rv_verifier_guest::continuation::group as continuation_group;
use keccak_rv_verifier_guest::envelope;
use keccak_rv_verifier_guest::recursion_union;

#[path = "support/forged.rs"]
mod forged;
#[expect(
    dead_code,
    reason = "the advised fixture supplies its own backend and inputs"
)]
#[path = "support/segment_replay.rs"]
mod segment_replay;

include!("recursion_root/sha3.rs");
