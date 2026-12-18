//! Merkle roots per duplex rate block in every session kind and continuation role.
use binary_jolt_verifier::{
    test_utils::merkle_roots::{
        snapshot_certificate, snapshot_commit, static_commit, worst, Recorded,
    },
    transcript::RecordedTranscript,
    verifier::replay_chunk_bytes,
};

use super::*;
use crate::bitz::support as bitz;

// keep: (c) 3/2^257 needs at most three root ends per rate block; measured 3, in a Middle
#[test]
#[expect(clippy::print_stderr, reason = "prints the root counts")]
fn no_rate_block_ends_more_than_three_merkle_roots() {
    for mode in [ProgramMode::Public, ProgramMode::Committed] {
        let e = rv64i(mode);
        let (p, v) = (&e.preprocessing, e.preprocessing.verifier());
        let single = &e.cut(LOG_12, Some(&[8])).chunks[0];
        let proof = prove(p, &single.statement, &single.witness, backend()).unwrap();
        let request = VerifyRequest::bytes(
            v,
            &single.statement,
            &proof,
            ByteAdmission::Execution,
            Single::default(),
        );
        let replay = || replay_bytes::<RecordedTranscript, _>(request);
        let mut sessions = vec![("Single".to_owned(), Recorded::record(replay).unwrap())];
        let auxiliary = bitz::guest::multilevel(mode);
        let proof = bitz::prove(&auxiliary);
        let replay = || bitz::replay::<RecordedTranscript>(&auxiliary, &proof);
        sessions.push(("BitZ Single".to_owned(), Recorded::record(replay).unwrap()));
        let run = Run::prove(p, &e.statement, e.cut(LOG_10, Some(SHRINKING)));
        for chunk in &run.chunks {
            let block = chunk.statement.continuation.as_ref().unwrap();
            let request =
                VerifyRequest::chunk_bytes(v, &chunk.statement, &chunk.proof, Chunk::default());
            let replay = || replay_chunk_bytes::<RecordedTranscript, _>(request);
            let role = format!("{:?}", block.role());
            sessions.push((role, Recorded::record(replay).unwrap()));
            if let Some(snapshot) = block.snapshot_out() {
                let commit = snapshot_commit(*snapshot).unwrap();
                sessions.push(("snapshot commit".to_owned(), commit));
            }
        }
        for (cut, certificate) in run.certificates.iter().enumerate() {
            let (left, right) = (&run.receipts[cut], &run.receipts[cut + 1]);
            let context = SnapshotContext {
                identity: run.identity(),
                key_digest: v.snapshot_key_digest(),
                cut: cut as u32 + 1,
            };
            let seals = [left.seal().unwrap(), right.seal().unwrap()];
            let (out, input) = (left.request_out().unwrap(), right.request_in().unwrap());
            let session = snapshot_certificate(&context, out, input, &seals, certificate);
            sessions.push(("snapshot certificate".to_owned(), session.unwrap()));
        }
        if let Some(key) = v.key() {
            let session = static_commit(key, v.admission()).unwrap();
            sessions.push(("static key".to_owned(), session));
        }
        let worst = worst(&sessions).unwrap();
        for (session, counts) in &worst {
            eprintln!("{mode:?} {session}: {counts:?}");
        }
        assert!(worst.iter().all(|(_, counts)| counts.per_window <= 3));
    }
}
