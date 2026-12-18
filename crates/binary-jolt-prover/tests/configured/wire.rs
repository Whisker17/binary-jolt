//! Select transmitted cells by their prover site and check independent verifier reads.
use binary_jolt_prover::prover::wire_log;
use binary_jolt_transcript::schedule::Item;
use binary_jolt_verifier::{
    commitment::BitsCommitmentScheme,
    preprocessing::VerifierPreprocessing,
    proof::{inspect, stream::ProofReads},
    statement::Statement,
    verifier::{verify, ByteAdmission, Single, VerifyRequest},
};
use jolt_field::F128;
use std::ops::Range;

pub(crate) fn capture<R>(prove: impl FnOnce() -> R) -> (R, Vec<Item>) {
    let (result, logs) = wire_log::capture(prove);
    let [items] = logs.try_into().unwrap();
    (result, items)
}

pub(super) fn ranges<'a>(
    items: &'a [Item],
    label: &'static str,
    kind: &'static str,
) -> impl Iterator<Item = Range<usize>> + 'a {
    items
        .iter()
        .filter(move |item| item.label == label && item.kind == kind)
        .map(|item| item.range.clone())
}

pub(super) fn values(proof: &[u8], range: Range<usize>) -> Vec<F128> {
    let bytes = proof.get(range).unwrap();
    let (cells, tail) = bytes.as_chunks::<16>();
    assert_eq!(tail.len(), 0);
    cells
        .iter()
        .map(|&bytes| F128::from_raw(u128::from_le_bytes(bytes)))
        .collect()
}

pub(super) fn outputs(proof: &[u8], items: &[Item], label: &'static str) -> Vec<F128> {
    ranges(items, label, "output")
        .flat_map(|r| values(proof, r))
        .collect()
}

pub(super) fn check<S: BitsCommitmentScheme>(
    bytes: &[u8],
    key: &VerifierPreprocessing<S>,
    statement: &Statement,
) -> ProofReads {
    let reads = ProofReads::capture(|| {
        verify(VerifyRequest::bytes(
            key,
            statement,
            bytes,
            ByteAdmission::Execution,
            Single::default(),
        ))
    })
    .unwrap();
    reads
        .replay(bytes, || Ok(inspect(bytes, key, statement)?.body_offset()))
        .unwrap();
    reads
}
