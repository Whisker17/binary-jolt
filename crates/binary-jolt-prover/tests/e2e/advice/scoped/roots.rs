//! Merkle roots per duplex rate block in every session of an advised run.
use super::{chunks::prove_run, fixture, genesis::delayed_read};
use binary_jolt_verifier::{
    admission::descriptor::rows::{self, RV64IM_ZICCLSM_XKECCAK},
    advice::AdvicePolicy,
    preprocessing::VerifierPreprocessing,
    proof::admit_advised_single,
    snapshot::SnapshotContext,
    test_utils::merkle_roots::{
        advice_commit, snapshot_certificate, snapshot_commit, static_commit, worst, Recorded,
    },
    transcript::{Identity, RecordedTranscript},
    verifier::{
        replay_bytes, replay_chunk_bytes, verify, ByteAdmission, Chunk, Single, VerifyRequest,
    },
    whir::WhirBits,
};

fn static_key(v: &VerifierPreprocessing<WhirBits>, sessions: &mut Vec<(String, Recorded)>) {
    if let Some(key) = v.key() {
        let session = static_commit(key, v.admission()).unwrap();
        sessions.push(("static key".to_owned(), session));
    }
}

// keep: (c) 3/2^257 needs at most three root ends per rate block; measured 2 with advice
#[test]
#[expect(clippy::print_stderr, reason = "prints the root counts")]
fn advised_sessions_end_at_most_three_merkle_roots_per_rate_block() {
    let row = rows::continuation_advice_benchmark(RV64IM_ZICCLSM_XKECCAK).unwrap();
    let fixture = fixture(&row);
    let proof = fixture.proof(&23_u64.to_le_bytes());
    let v = fixture.preprocessing.verifier();
    let request = VerifyRequest::bytes(
        v,
        &fixture.statement,
        &proof,
        ByteAdmission::Execution,
        Single(AdvicePolicy::Require),
    );
    let replay = || replay_bytes::<RecordedTranscript, _>(request);
    let mut sessions = vec![("Single".to_owned(), Recorded::record(replay).unwrap())];
    let admitted = admit_advised_single(&proof, v, &fixture.statement).unwrap();
    let identity = admitted.header().advice().unwrap().identity;
    sessions.push(("advice commit".to_owned(), advice_commit(identity).unwrap()));
    static_key(v, &mut sessions);

    let bytes = [0x37];
    let traced = delayed_read(&row, &bytes, 6, 2);
    let run = prove_run(&traced, &bytes, 4).unwrap();
    let v = traced.preprocessing.verifier();
    let mut receipts = Vec::new();
    for chunk in &run.chunks {
        let block = chunk.statement.continuation.as_ref().unwrap();
        let request = || {
            VerifyRequest::chunk_bytes(v, &chunk.statement, &chunk.proof, Chunk(Some(&run.common)))
        };
        receipts.push(verify(request()).unwrap());
        let replay = || replay_chunk_bytes::<RecordedTranscript, _>(request());
        let role = format!("{:?}", block.role());
        sessions.push((role, Recorded::record(replay).unwrap()));
        if let Some(snapshot) = block.snapshot_out() {
            let commit = snapshot_commit(*snapshot).unwrap();
            sessions.push(("snapshot commit".to_owned(), commit));
        }
    }
    let parameters = traced.preprocessing.registered_parameters().unwrap();
    for (cut, certificate) in run.certificates.iter().enumerate() {
        let (left, right) = (&receipts[cut], &receipts[cut + 1]);
        let context = SnapshotContext {
            identity: Identity::from_preprocessing(v, parameters.id()),
            key_digest: v.snapshot_key_digest(),
            cut: cut as u32 + 1,
        };
        let seals = [left.seal().unwrap(), right.seal().unwrap()];
        let (out, input) = (left.request_out().unwrap(), right.request_in().unwrap());
        let session = snapshot_certificate(&context, out, input, &seals, certificate);
        sessions.push(("snapshot certificate".to_owned(), session.unwrap()));
    }
    let identity = run.common.identity();
    sessions.push(("advice commit".to_owned(), advice_commit(identity).unwrap()));
    static_key(v, &mut sessions);

    let worst = worst(&sessions).unwrap();
    for (session, counts) in &worst {
        eprintln!("advised {session}: {counts:?}");
    }
    assert!(worst.iter().all(|(_, counts)| counts.per_window <= 3));
}
