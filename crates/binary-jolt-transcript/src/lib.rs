//! Keccak overwrite duplex for Binary Jolt transcripts.

#![deny(missing_docs)]
#![deny(unsafe_code)]
#![deny(
    clippy::indexing_slicing,
    clippy::get_unwrap,
    clippy::string_slice,
    clippy::fallible_impl_from,
    clippy::mem_forget,
    clippy::exit,
    clippy::panic_in_result_fn,
    clippy::let_underscore_must_use,
    clippy::host_endian_bytes,
    clippy::wildcard_enum_match_arm
)]
#![warn(
    clippy::match_same_arms,
    clippy::fn_params_excessive_bools,
    clippy::struct_excessive_bools,
    clippy::unnecessary_wraps
)]

#[cfg(feature = "sumcheck")]
pub mod sumcheck;

mod lane;
#[cfg(feature = "lane-cursor")]
mod lane_cursor;
#[cfg(all(
    test,
    feature = "prover-grinding",
    feature = "test-utils",
    feature = "transcript-keccak"
))]
mod pow;
#[cfg(any(
    feature = "schedule",
    all(test, feature = "prover-grinding", feature = "test-codecs")
))]
pub mod schedule;
#[cfg(feature = "test-utils")]
mod scripted;
#[cfg(all(test, feature = "test-utils"))]
#[path = "work/tests.rs"]
mod work_tests;

#[cfg(all(feature = "test-utils", feature = "transcript-keccak"))]
pub use lane::StockKeccakInspection;
#[cfg(feature = "test-utils")]
pub use lane::{
    inspect_prover_lane, inspect_prover_lane_work, inspect_verifier_lane,
    inspect_verifier_lane_work, trace_permutations, LaneInspection, PermutationEvent,
    SuffixChecker, SuffixViolation, TraceError, TraceSummary,
};
#[cfg(feature = "prover-grinding")]
pub use lane::{prepare_public_grind, PreparedPow};
pub use lane::{LaneKeccak, LANE_RATE_BYTES};
#[cfg(feature = "lane-cursor")]
pub use lane_cursor::{LaneCursor, LaneTranscript};
#[cfg(all(feature = "test-utils", feature = "prover-grinding"))]
pub use scripted::RegrindingTranscript;
#[cfg(feature = "test-utils")]
pub use scripted::ScriptedLaneInspection;
