//! Proof routes that use the arithmetic and committed-advice fixtures in this suite.
#![expect(
    clippy::unwrap_used,
    clippy::panic,
    reason = "invalid fixtures fail the enclosing test"
)]

#[path = "../e2e/stream/framing.rs"]
mod framing;
#[path = "../support/stream_checks.rs"]
pub(crate) mod stream_checks;

use binary_jolt_arith::integer::MOpcode;
use binary_jolt_prover::prover::wire_log;
use binary_jolt_verifier::{
    advice::AdvicePolicy,
    bitz::proof::IntegerProof,
    error::ProofDecodeError,
    format::{FormatError, FORMAT_EPOCH},
};
use framing::Emitted;

// keep: (e) standalone arithmetic rejects foreign tags, epochs, truncation and trailing bytes
#[test]
fn arithmetic_envelope_rejects_framing_faults() {
    let _ = super::integer_proof::with_proof(&[MOpcode::MUL], |integer, context| {
        let wire = integer.encode(context).unwrap();
        assert_eq!(wire[8], 6);
        assert_eq!(IntegerProof::decode(&wire, context).unwrap(), *integer);
        let mut bad = wire.clone();
        bad[8] = 2;
        assert_eq!(
            IntegerProof::decode(&bad, context),
            Err(FormatError::DisallowedKind(2).into())
        );
        bad[8] = 6;
        bad[4..8].copy_from_slice(&0x0102_0304_u32.to_le_bytes());
        assert_eq!(
            IntegerProof::decode(&bad, context),
            Err(FormatError::WrongEpoch {
                expected: FORMAT_EPOCH,
                received: 0x0102_0304
            }
            .into())
        );
        assert_eq!(
            IntegerProof::decode(&wire[..9], context),
            Err(ProofDecodeError::Truncated)
        );
        let mut trailing = wire;
        trailing.push(0);
        assert_eq!(
            IntegerProof::decode(&trailing, context),
            Err(ProofDecodeError::TrailingBytes)
        );
    });
}

// keep: (e) the committed M proof binds the advice, reduction and opening
#[test]
fn stream_binds_advised_single() {
    let ((preprocessing, statement, bytes), logs) = wire_log::capture(super::advice::wire_fixture);
    let [items] = logs.try_into().unwrap();
    assert_eq!(bytes[8], 7);
    Emitted {
        verifier: preprocessing.verifier(),
        statement: &statement,
        policy: AdvicePolicy::Require,
        bytes,
        items,
    }
    .check_flips();
}
