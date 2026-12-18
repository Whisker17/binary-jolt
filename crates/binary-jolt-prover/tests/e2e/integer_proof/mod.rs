//! Integer component codecs and staged auxiliary proofs.
use crate::{binary_fixture as fixture, bitz::support::integer, wire};
use binary_jolt_arith::integer::MOpcode;
use binary_jolt_verifier::bitz::{
    plan::PrimeSource,
    proof::{IntegerContext, IntegerProof},
};

mod codec;
mod malformed;
pub(crate) use codec::with_proof;

fn with_multilevel(inspect: impl FnOnce(&IntegerProof, &IntegerContext<'_>)) -> IntegerProof {
    with_proof(&vec![MOpcode::DIV; 16_384], inspect).0
}

// keep: (d) fixed and sampled proofs round-trip through the integer codec
#[test]
fn honest_integer_component_codec_matrix() {
    let cases: &[&[MOpcode]] = &[
        &[],
        &[MOpcode::MUL],
        &[MOpcode::MULW],
        &[MOpcode::DIVU],
        &[MOpcode::REM],
        &[MOpcode::REMW],
        &[MOpcode::DIV, MOpcode::REM, MOpcode::DIV],
        &[MOpcode::MULW, MOpcode::MULW, MOpcode::MULW],
    ];
    let mut fixed = false;
    let mut sampled = false;
    for &ops in cases {
        let (_, source) = with_proof(ops, |_, _| {});
        match source {
            Some(PrimeSource::Fixed { .. }) => fixed = true,
            Some(PrimeSource::Sampled { .. }) => sampled = true,
            None => {}
        }
    }
    assert!(fixed && sampled);
}

// keep: (e) the leading hosted rounds and sparse endpoint values bind the integer route
#[test]
fn sparse_outer_head_and_endpoints_are_bound() {
    let (prepared, mut proof, log) = codec::native(
        &[MOpcode::DIV, MOpcode::DIVU, MOpcode::REM, MOpcode::REMU],
        Some(4),
    );
    let mut outer = log.iter().filter(|item| item.label == "spartan.outer");
    let rounds = outer
        .clone()
        .filter(|item| item.kind == "fields")
        .collect::<Vec<_>>();
    assert_eq!(prepared.witness.cycle_count(), 16);
    assert_eq!(rounds.len(), 12);
    let endpoint = outer.rfind(|item| item.kind == "output").unwrap();
    for offset in [rounds[0].range.start, endpoint.range.start] {
        proof[offset] ^= 1;
        assert!(integer(&prepared, &proof).is_err());
        proof[offset] ^= 1;
    }
}
