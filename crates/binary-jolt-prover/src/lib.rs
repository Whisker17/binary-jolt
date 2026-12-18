//! An experiment in RV64I hash-based Jolt over binary fields.
//! The plane owns packed witnesses. The stages select kernels and run the local reductions.
//! Commitment and prover modules orchestrate proving. Points and indices are
//! least-significant-bit first; sum-check binds low to high, with columns before
//! cycles in the Bits table.

#![cfg_attr(not(feature = "profiling"), forbid(unsafe_code))]
#![cfg_attr(feature = "profiling", deny(unsafe_code))]
#![expect(
    non_snake_case,
    reason = "protocol dimensions retain their mathematical names"
)]

pub mod backend;
pub mod bitz;
pub mod commitment;
pub mod continuation;
pub mod error;
pub mod family;
pub mod integer;
pub mod key;
pub mod optimized;
pub mod plane;
#[cfg(feature = "profiling")]
pub mod profiling;
pub mod prover;
pub mod public_tables;
pub mod recorder;
pub mod stages;
pub mod state;
#[cfg(feature = "test-programs")]
pub mod test_programs;

#[cfg(all(test, feature = "test-utils"))]
extern crate self as binary_jolt_prover;
#[cfg(all(test, feature = "test-utils"))]
#[path = "../tests/support/segment_replay.rs"]
mod segment_replay;
#[cfg(all(test, feature = "test-utils"))]
mod witness_fixtures;

mod snapshot_columns;
