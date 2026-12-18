//! Experimental registrations use the default proof and chunk verifier paths.
use super::*;
pub(super) use binary_jolt_prover::prover::prove;
use binary_jolt_verifier::{proof::stream::ProofReads, verifier::Chunk};

pub(super) fn roundtrip(
    p: &ProverPreprocessing<WhirBits>,
    statement: &Statement,
    proof: &[u8],
) -> Vec<u8> {
    let reads = ProofReads::capture(|| {
        verify(VerifyRequest::chunk_bytes(
            p.verifier(),
            statement,
            proof,
            Chunk::default(),
        ))
        .map(drop)
    })
    .unwrap();
    reads
        .replay(proof, || {
            Ok(inspect(proof, p.verifier(), statement)?.body_offset())
        })
        .unwrap();
    proof.to_vec()
}
