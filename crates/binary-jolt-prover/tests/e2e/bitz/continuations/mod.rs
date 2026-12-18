//! Integer, Keccak and bigint records across chunk cuts.
use binary_jolt_arith::integer::MOpcode;
use binary_jolt_verifier::{continuation::Role, program::ProgramMode};

use super::support::{
    chunks::{one_record_per_chunk, Fixture},
    RV64IM,
};
use crate::continuations::absence_policy;

mod bigint;
mod masks;
mod tamper;

#[test]
fn advice_free_integer_chunks_join_under_every_policy_that_permits_absence() {
    let fixture = Fixture::new(&one_record_per_chunk(), RV64IM, ProgramMode::Committed, 5);
    assert_eq!(fixture.statement.device.outputs, 15_u64.to_le_bytes());
    let run = fixture.prove();
    let chunks = run.chunks.iter();
    let roles: Vec<_> = chunks
        .map(|chunk| {
            assert!(fixture.header(chunk).advice().is_none());
            assert_eq!(fixture.counts(chunk)[MOpcode::MUL as usize], 1);
            chunk.statement.continuation.as_ref().unwrap().role()
        })
        .collect();
    assert_eq!(roles, [Role::First, Role::Middle, Role::Last]);
    absence_policy::check(
        fixture.preprocessing.verifier(),
        &fixture.execution(8),
        &run.chunks,
        &run.certificates,
    );
}
