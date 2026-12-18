//! Fused Zicclsm straddles: adapter facts and events against byte-level ground
//! truth, continuations that replay them, and their records on the shared port
//! proof.

mod adapter;
mod continuation;
mod fixture;
mod records;

use binary_jolt_prover::test_programs::{asm, interp};
