//! Snapshot certificates for adjacent chunk receipts, shared by the continuation suites.
use binary_jolt_pcs::snapshot::Snapshot;
use binary_jolt_verifier::{
    snapshot::{SnapshotCertificate, SnapshotContext},
    transcript::Identity,
    verifier::VerifiedChunk,
};

/// One certificate per cut, from that cut's snapshot and the receipts on either side.
pub fn certify(
    snapshots: Vec<Snapshot>,
    receipts: &[VerifiedChunk],
    identity: Identity,
    key_digest: [u8; 32],
) -> Vec<SnapshotCertificate> {
    snapshots
        .into_iter()
        .zip(receipts.windows(2))
        .zip(1u32..)
        .map(|((snapshot, pair), cut)| {
            snapshot
                .prove_certificate(
                    &SnapshotContext {
                        identity,
                        key_digest,
                        cut,
                    },
                    pair[0].request_out().unwrap(),
                    pair[1].request_in().unwrap(),
                    &[pair[0].seal().unwrap(), pair[1].seal().unwrap()],
                )
                .unwrap()
        })
        .collect()
}
