//! The proof stream's tiles, endpoints and blinded reads.

use crate::{stream_checks, wire};
use binary_jolt_prover::{
    backend::BinaryJoltBackend,
    prover::prove,
    test_programs::{program_fixture, Program},
};
use binary_jolt_verifier::verifier::{verify, ByteAdmission, Single, VerifyRequest};

// keep: (e) every emitted proof range tiles the stream and binds both end bytes, and offsets independent of the writer catch unauthenticated payload bytes
#[test]
fn transparent_stream_tiles_binds_each_range_and_rejects_blind_flips() {
    let (statement, preprocessing, witness) = program_fixture(Program::Separating, 8);
    let backend = BinaryJoltBackend::optimized();
    let (mut bytes, items) =
        wire::capture(|| prove(&preprocessing, &statement, &witness, &backend).unwrap());
    let verifier = preprocessing.verifier();
    let _ = wire::check(&bytes, verifier, &statement);
    let verify_proof = |wire: &[u8]| {
        verify(VerifyRequest::bytes(
            verifier,
            &statement,
            wire,
            ByteAdmission::Execution,
            Single::default(),
        ))
    };
    stream_checks::tiles(&items, bytes.len());
    stream_checks::endpoints(&mut bytes, &items, &verify_proof);
    stream_checks::blind(&mut bytes, &verify_proof);
}
