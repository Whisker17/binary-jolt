//! Shared memory settings for the guest linker and host admission.

use binary_jolt_arith::{Addon, Configuration};
use binary_jolt_verifier::join::union::NODE_ADVICE_BYTES as ADMITTED_NODE_ADVICE_BYTES;

pub const HEAP_BYTES: u64 = 1536 * 1024 * 1024;
pub const GROUP_ADVICE_BYTES: usize = 1 << 21;
pub const UNION_ADVICE_BYTES: usize = 1 << 24;
pub const NODE_ADVICE_BYTES: usize = ADMITTED_NODE_ADVICE_BYTES;
pub const UNION_PUBLIC_BYTES: usize = 1 << 16;

pub const CONFIGURATION: Configuration = Configuration::RV64I
    .with(Addon::M)
    .with(Addon::Xgf128)
    .with(Addon::Xkeccak);

/// The compact guest's RAM domain, in words: every recursion capsule fits 2^20 words.
pub const LOG_RAM_WORDS: u32 = 20;

pub const LENGTH_WORD_BYTES: usize = size_of::<u64>();
pub const OUTPUT_BYTES: usize = 17 * 8;

pub const fn input_address(limit: usize) -> usize {
    input_address_with_output(limit, OUTPUT_BYTES)
}

pub const fn input_address_with_output(input: usize, output: usize) -> usize {
    0x8000_0000 - (input + output + 8).next_power_of_two()
}
