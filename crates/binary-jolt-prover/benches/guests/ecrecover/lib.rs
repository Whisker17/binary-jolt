#![no_std]
//! The secp256k1 benchmark guests: recovery (`ecrecover`) and verification
//! (`ecverify`) over `binary-jolt-secp256k1`, on RV64IM software arithmetic or,
//! with the `precompile` feature, on the Xbigint instructions.
//!
//! The recovery guest reads a count `n` in input word 0, then `n` records of
//! [`RECORD_WORDS`] words each: `z ‖ r ‖ s` as big-endian 32-byte integers and
//! `v` as one little-endian word. It writes the Keccak-256 digest of `n` as a
//! little-endian word followed by the recovered 64-byte keys `x ‖ y` in input
//! order, where a failed recovery contributes 64 zero bytes.

#[cfg(feature = "host")]
pub mod batch;

pub use binary_jolt_secp256k1::*;

/// The recovery guest's input bytes: the count word and [`CAPACITY`] records.
/// With 96 output bytes, the padded I/O region is 64 KiB.
pub const RECOVERY_INPUT_BYTES: u64 = 65_408;

/// Input words per recovery record.
pub const RECORD_WORDS: usize = 13;

/// The most records the recovery guest accepts.
pub const CAPACITY: usize = (RECOVERY_INPUT_BYTES as usize / 8 - 1) / RECORD_WORDS;
