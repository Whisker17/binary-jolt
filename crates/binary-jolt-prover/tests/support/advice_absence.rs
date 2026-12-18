use binary_jolt_verifier::join::{compose, FlatBytes, FlatDecoded, NoObserver};

use binary_jolt_verifier::{
    advice::AdvicePolicy,
    join::{ChunkBytes, ChunkProof, ExecutionStatement},
    preprocessing::VerifierPreprocessing,
    proof::inspect,
    snapshot::SnapshotCertificate,
    whir::WhirBits,
};

pub fn check(
    preprocessing: &VerifierPreprocessing<WhirBits>,
    execution: &ExecutionStatement,
    chunks: &[ChunkProof],
    certificates: &[SnapshotCertificate],
) {
    assert!(chunks.len() > 1);
    assert_eq!(certificates.len(), chunks.len() - 1);
    let proofs = chunks
        .iter()
        .map(|chunk| {
            assert!(inspect(&chunk.proof, preprocessing, &chunk.statement)
                .unwrap()
                .advice()
                .is_none());
            chunk.proof.as_slice()
        })
        .collect::<Vec<_>>();
    let joins = certificates
        .iter()
        .zip(chunks.iter().skip(1))
        .map(|(certificate, chunk)| {
            let n = chunk
                .statement
                .continuation
                .as_ref()
                .unwrap()
                .snapshot_in()
                .unwrap()
                .n();
            let bytes = certificate.to_bytes(n).unwrap();
            let decoded = SnapshotCertificate::from_bytes(n, &bytes).unwrap();
            assert_eq!(decoded, *certificate);
            assert_eq!(decoded.to_bytes(n).unwrap(), bytes);
            bytes
        })
        .collect::<Vec<_>>();
    let borrowed_chunks = chunks
        .iter()
        .zip(&proofs)
        .map(|(chunk, bytes)| ChunkBytes {
            statement: &chunk.statement,
            proof: bytes,
        })
        .collect::<Vec<_>>();
    let borrowed_certificates = joins.iter().map(Vec::as_slice).collect::<Vec<_>>();
    for policy in [
        AdvicePolicy::Forbid,
        AdvicePolicy::Permit,
        AdvicePolicy::Require,
    ] {
        let typed = compose(
            FlatDecoded {
                preprocessing,
                execution,
                chunks,
                certificates,
                policy,
                expected_halt_pc: None,
            },
            NoObserver,
        );
        let wire = compose(
            FlatBytes {
                preprocessing,
                execution,
                chunks: &borrowed_chunks,
                certificates: &borrowed_certificates,
                policy,
                expected_advice: None,
                expected_halt_pc: None,
            },
            NoObserver,
        );
        let accepted = policy != AdvicePolicy::Require;
        assert_eq!(typed.is_ok(), accepted, "typed {policy:?}: {typed:?}");
        assert_eq!(wire.is_ok(), accepted, "wire {policy:?}: {wire:?}");
    }
}
