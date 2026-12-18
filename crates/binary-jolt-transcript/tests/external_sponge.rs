use binary_jolt_transcript::LaneKeccak;
use jolt_field::F64;
use jolt_transcript::{
    protocol_tag, prover_transcript, verifier_transcript, FieldTranscript, PowSponge, UniformBytes,
    VerificationError,
};
use spongefish::{DuplexSpongeInit, DuplexSpongeInterface};

#[derive(Clone)]
struct ExternalSponge(LaneKeccak);

impl DuplexSpongeInit for ExternalSponge {
    fn init(session_id: &[u8; 32]) -> Self {
        Self(LaneKeccak::init(session_id))
    }
}

impl DuplexSpongeInterface for ExternalSponge {
    type U = u8;

    fn absorb(&mut self, input: &[u8]) -> &mut Self {
        let _ = self.0.absorb(input);
        self
    }

    fn squeeze(&mut self, output: &mut [u8]) -> &mut Self {
        let _ = self.0.squeeze(output);
        self
    }
}

// SAFETY: The wrapper forwards initialization and all byte operations to LaneKeccak and clones its state by value.
unsafe impl UniformBytes for ExternalSponge {}

// SAFETY: Cloning the lane sponge copies its state and cursors by value.
unsafe impl PowSponge for ExternalSponge {}

#[test]
fn external_sponge_replays_field_challenge() -> Result<(), VerificationError> {
    let session = protocol_tag(b"external-sponge-test");
    let statement = [0x42u8; 32];
    let message = [0x73u8; 8];
    let mut prover = prover_transcript::<ExternalSponge>(&session, &statement);
    prover.prover_message(&message);
    let prover_challenge: F64 = prover.challenge()?;

    let mut verifier =
        verifier_transcript::<ExternalSponge>(&session, &statement, prover.narg_string());
    assert_eq!(verifier.prover_message::<[u8; 8]>()?, message);
    let verifier_challenge: F64 = verifier.challenge()?;
    assert_eq!(prover_challenge, verifier_challenge);
    verifier.check_eof()
}
