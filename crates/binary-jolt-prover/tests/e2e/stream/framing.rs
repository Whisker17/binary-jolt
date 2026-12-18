use super::stream_checks;
use binary_jolt_transcript::schedule::Item;
use binary_jolt_verifier::{
    advice::AdvicePolicy,
    commitment::BitsCommitmentScheme,
    error::{BinaryJoltVerifierError, ProofDecodeError},
    format::{FormatError, FORMAT_EPOCH},
    preprocessing::VerifierPreprocessing,
    proof::{inspect, stream::ProofReads},
    statement::Statement,
    verifier::{verify, ByteAdmission, Single, VerifyRequest},
};

pub(super) fn proof_decode_error<T>(
    result: Result<T, BinaryJoltVerifierError>,
) -> Result<T, ProofDecodeError> {
    result.map_err(|error| match error {
        BinaryJoltVerifierError::ProofDecode(error)
        | BinaryJoltVerifierError::Wire { error, .. } => error,
        other => panic!("unexpected verifier error: {other:?}"),
    })
}

pub(super) fn framing_faults(
    bytes: &[u8],
    byte_bound: u64,
    verify: impl Fn(&[u8]) -> Result<(), BinaryJoltVerifierError>,
) {
    let refused = |wire: &[u8]| proof_decode_error(verify(wire)).unwrap_err();
    let mut changed = bytes.to_vec();
    changed[8] = if bytes[8] == 2 { 3 } else { 2 };
    assert_eq!(
        refused(&changed),
        FormatError::DisallowedKind(changed[8]).into()
    );
    changed[8] = bytes[8];
    changed[4..8].copy_from_slice(&0x0102_0304_u32.to_le_bytes());
    assert_eq!(
        refused(&changed),
        FormatError::WrongEpoch {
            expected: FORMAT_EPOCH,
            received: 0x0102_0304,
        }
        .into()
    );
    assert_eq!(
        refused(&bytes[..bytes.len() - 1]),
        ProofDecodeError::Truncated
    );
    if bytes[8] != 7 {
        assert_eq!(refused(&bytes[..9]), ProofDecodeError::Truncated);
    }
    let trailing = [bytes, &[0]].concat();
    let expected = if trailing.len() as u64 > byte_bound {
        ProofDecodeError::Length
    } else {
        ProofDecodeError::TrailingBytes
    };
    assert_eq!(refused(&trailing), expected);
}

/// An emitted proof with its writer's log and the key that verifies it.
pub(super) struct Emitted<'a, S: BitsCommitmentScheme> {
    pub(super) verifier: &'a VerifierPreprocessing<S>,
    pub(super) statement: &'a Statement,
    pub(super) policy: AdvicePolicy,
    pub(super) bytes: Vec<u8>,
    pub(super) items: Vec<Item>,
}

impl<S: BitsCommitmentScheme> Emitted<'_, S> {
    pub(super) fn verify(&self, wire: &[u8]) -> Result<(), BinaryJoltVerifierError> {
        verify(VerifyRequest::bytes(
            self.verifier,
            self.statement,
            wire,
            ByteAdmission::Execution,
            Single(self.policy),
        ))
    }

    /// Refuses the four framing faults, then matches the verifier's reads to the writer's log.
    pub(super) fn check_reads(&self) -> ProofReads {
        let header = inspect(&self.bytes, self.verifier, self.statement).unwrap();
        framing_faults(&self.bytes, header.byte_bound(), |wire| self.verify(wire));
        let reads = ProofReads::capture(|| self.verify(&self.bytes)).unwrap();
        reads
            .replay(&self.bytes, || {
                Ok(inspect(&self.bytes, self.verifier, self.statement)?.body_offset())
            })
            .unwrap();
        stream_checks::tiles(&self.items, self.bytes.len());
        reads
    }

    pub(super) fn check_flips(&self) {
        let _ = self.check_reads();
        let mut bytes = self.bytes.clone();
        stream_checks::endpoints(&mut bytes, &self.items, &|wire| self.verify(wire));
        stream_checks::blind(&mut bytes, &|wire| self.verify(wire));
    }
}
