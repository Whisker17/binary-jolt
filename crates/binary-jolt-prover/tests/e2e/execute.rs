//! Positive-control execution engine across routes, roles, and thread pools.

use binary_jolt_prover::{
    backend::BinaryJoltBackend,
    continuation::{chunk_execution, ChunkBuilder},
    prover::{prove, prove_with_untrusted_advice},
};
use binary_jolt_verifier::{
    advice::{AdvicePolicy, CheckedAdvisedExecution},
    continuation::Role,
    join::{compose, ChunkProof, ExecutionStatement, FlatDecoded, NoObserver},
    proof::{inspect, stream::ProofReads},
    snapshot::SnapshotCertificate,
    transcript::Identity,
    verifier::{verify, ByteAdmission, Chunk, Single, VerifyRequest},
    whir::WhirBits,
};
use rayon::ThreadPoolBuilder;

use crate::{
    certify,
    matrix::{MatrixCell, Route, ThreadPolicy},
    prepare::{self, AdvisedChunkFixture, ContinuationFixture, SingleFixture},
};

pub struct ChunkRun {
    pub chunks: Vec<ChunkProof>,
    pub certificates: Vec<SnapshotCertificate>,
    pub common: Option<CheckedAdvisedExecution>,
}

pub fn run_positive(cell: &MatrixCell, expected_roles: &[Role]) {
    match cell.route {
        Route::Public | Route::Committed | Route::AdvisedSingle => {
            assert_eq!(expected_roles, &[Role::Single], "cell {}", cell.id);
            let fixture = prepare::prepare_single(cell);
            let proof = prove_single_under_policy(&fixture, cell.threads, cell.id);
            verify_single_positive(&fixture, &proof, cell.id);
        }
        Route::ContinuationChunks { .. } => {
            let fixture = prepare::prepare_continuation(cell);
            let run = prove_continuation_under_policy(&fixture, cell.threads, cell.id);
            verify_continuation_positive(&fixture, &run, expected_roles, cell.id);
        }
        Route::AdvisedChunks { .. } => {
            let fixture = prepare::prepare_advised_chunks(cell);
            let run = prove_advised_chunks_under_policy(&fixture, cell.threads, cell.id);
            verify_advised_chunks_positive(&fixture, &run, expected_roles, cell.id);
        }
    }
}

pub fn run_in_pool<T: Send>(threads: usize, work: impl FnOnce() -> T + Send) -> T {
    ThreadPoolBuilder::new()
        .num_threads(threads)
        .build()
        .unwrap()
        .install(work)
}

pub fn prove_single(fixture: &SingleFixture, threads: usize) -> Vec<u8> {
    run_in_pool(threads, || prove_in_current_pool(fixture))
}

pub fn prove_in_current_pool(fixture: &SingleFixture) -> Vec<u8> {
    let backend = BinaryJoltBackend::optimized();
    match &fixture.advice {
        Some(bytes) => prove_with_untrusted_advice(
            &fixture.preprocessing,
            &fixture.statement,
            &fixture.witness,
            &backend,
            bytes,
        )
        .unwrap(),
        None => prove::<WhirBits>(
            &fixture.preprocessing,
            &fixture.statement,
            &fixture.witness,
            &backend,
        )
        .unwrap(),
    }
}

pub fn verify_single_positive(fixture: &SingleFixture, proof: &[u8], cell_id: &str) {
    let verifier = fixture.preprocessing.verifier();
    if let Some(bytes) = &fixture.advice {
        let authenticated_len = verify(VerifyRequest::required_bytes(
            verifier,
            &fixture.statement,
            proof,
        ))
        .unwrap_or_else(|error| panic!("cell {cell_id}: required_bytes failed: {error:?}"));
        assert_eq!(
            authenticated_len,
            bytes.len() as u64,
            "cell {cell_id}: authenticated advice length mismatch"
        );
        let reads = ProofReads::capture(|| {
            verify(VerifyRequest::bytes(
                verifier,
                &fixture.statement,
                proof,
                ByteAdmission::Execution,
                Single(AdvicePolicy::Require),
            ))
        })
        .unwrap_or_else(|error| panic!("cell {cell_id}: advised verify failed: {error:?}"));
        reads
            .replay(proof, || {
                Ok(inspect(proof, verifier, &fixture.statement)?.body_offset())
            })
            .unwrap();
    } else {
        let reads = ProofReads::capture(|| {
            verify(VerifyRequest::bytes(
                verifier,
                &fixture.statement,
                proof,
                ByteAdmission::Execution,
                Single::default(),
            ))
        })
        .unwrap_or_else(|error| panic!("cell {cell_id}: single verify failed: {error:?}"));
        reads
            .replay(proof, || {
                Ok(inspect(proof, verifier, &fixture.statement)?.body_offset())
            })
            .unwrap();
    }
}

pub fn prove_continuation(fixture: &ContinuationFixture, threads: usize) -> ChunkRun {
    run_in_pool(threads, || {
        let parameters = fixture.preprocessing.registered_parameters().unwrap();
        let prepared = chunk_execution(
            &fixture.preprocessing,
            &fixture.statement,
            fixture.log_t,
            &fixture.facts,
            None,
            &parameters,
        )
        .unwrap();
        let backend = BinaryJoltBackend::optimized();
        let mut chunks = Vec::with_capacity(prepared.chunks.len());
        let mut receipts = Vec::with_capacity(prepared.chunks.len());
        for chunk in prepared.chunks {
            let proof = prove(
                &fixture.preprocessing,
                &chunk.statement,
                &chunk.witness,
                &backend,
            )
            .unwrap();
            let receipt = verify(VerifyRequest::chunk_bytes(
                fixture.preprocessing.verifier(),
                &chunk.statement,
                &proof,
                Chunk::default(),
            ))
            .unwrap();
            receipts.push(receipt);
            chunks.push(ChunkProof {
                statement: chunk.statement,
                proof,
            });
        }
        let certificates = certify::certify(
            prepared.snapshots,
            &receipts,
            Identity::from_preprocessing(fixture.preprocessing.verifier(), parameters.id()),
            fixture.preprocessing.snapshot_key_digest(),
        );
        ChunkRun {
            chunks,
            certificates,
            common: None,
        }
    })
}

pub fn verify_continuation_positive(
    fixture: &ContinuationFixture,
    run: &ChunkRun,
    expected_roles: &[Role],
    cell_id: &str,
) {
    assert_roles(&run.chunks, expected_roles, cell_id);
    for chunk in &run.chunks {
        let receipt = verify(VerifyRequest::chunk_bytes(
            fixture.preprocessing.verifier(),
            &chunk.statement,
            &chunk.proof,
            Chunk::default(),
        ))
        .unwrap_or_else(|error| panic!("cell {cell_id}: chunk verify failed: {error:?}"));
        assert!(receipt.seal().is_some(), "cell {cell_id}: missing seal");
    }
    compose(
        FlatDecoded::new(
            fixture.preprocessing.verifier(),
            &ExecutionStatement {
                statement: fixture.statement.clone(),
                n_max: run.chunks.len() as u32,
            },
            &run.chunks,
            &run.certificates,
        ),
        NoObserver,
    )
    .unwrap_or_else(|error| panic!("cell {cell_id}: continuation compose failed: {error:?}"));
}

pub fn prove_advised_chunks(fixture: &AdvisedChunkFixture, threads: usize) -> ChunkRun {
    run_in_pool(threads, || {
        let parameters = Default::default();
        let backend = BinaryJoltBackend::optimized();
        let mut builder = ChunkBuilder::new(
            &fixture.preprocessing,
            &fixture.statement,
            fixture.log_t,
            None,
            &parameters,
        )
        .unwrap()
        .with_untrusted_advice(&fixture.advice, fixture.max_chunks)
        .unwrap()
        .with_validated_trace_and_ports(
            &fixture.execution.facts,
            &fixture.execution.ports,
            &fixture.execution.straddles,
        )
        .unwrap();
        builder
            .queue_ports(&fixture.execution.ports, &fixture.execution.straddles)
            .unwrap();
        let (mut builder, mut sealer) = builder.into_prover(&backend).into_parts();
        let mut chunks = Vec::new();
        let mut certificates = Vec::new();
        for &fact in &fixture.execution.facts {
            if let Some(chunk) = builder.push_assembled(fact).unwrap() {
                let proved = sealer
                    .prove_assembled(chunk, None)
                    .unwrap()
                    .finish()
                    .unwrap();
                chunks.push(proved.chunk);
                certificates.extend(proved.certificate);
            }
        }
        let proved = sealer
            .prove_assembled(builder.finish_assembled(None).unwrap(), None)
            .unwrap()
            .finish()
            .unwrap();
        chunks.push(proved.chunk);
        certificates.extend(proved.certificate);
        ChunkRun {
            chunks,
            certificates,
            common: Some(sealer.advised_execution().unwrap().clone()),
        }
    })
}

pub fn verify_advised_chunks_positive(
    fixture: &AdvisedChunkFixture,
    run: &ChunkRun,
    expected_roles: &[Role],
    cell_id: &str,
) {
    assert_roles(&run.chunks, expected_roles, cell_id);
    let common = run.common.as_ref().unwrap();
    let verifier = fixture.preprocessing.verifier();
    for chunk in &run.chunks {
        let receipt = verify(VerifyRequest::chunk_bytes(
            verifier,
            &chunk.statement,
            &chunk.proof,
            Chunk(Some(common)),
        ))
        .unwrap_or_else(|error| panic!("cell {cell_id}: advised chunk verify failed: {error:?}"));
        assert!(receipt.seal().is_some(), "cell {cell_id}: missing seal");
    }
    compose(
        FlatDecoded {
            preprocessing: verifier,
            execution: &ExecutionStatement {
                statement: fixture.statement.clone(),
                n_max: fixture.max_chunks,
            },
            chunks: &run.chunks,
            certificates: &run.certificates,
            policy: AdvicePolicy::Require,
            expected_halt_pc: None,
        },
        NoObserver,
    )
    .unwrap_or_else(|error| panic!("cell {cell_id}: advised compose failed: {error:?}"));
}

fn prove_single_under_policy(
    fixture: &SingleFixture,
    policy: ThreadPolicy,
    cell_id: &str,
) -> Vec<u8> {
    match policy {
        ThreadPolicy::Single => prove_single(fixture, 1),
        ThreadPolicy::Parallel => prove_single(fixture, 4),
        ThreadPolicy::Compare1Vs4 => {
            let single = prove_single(fixture, 1);
            let parallel = prove_single(fixture, 4);
            assert_eq!(
                single, parallel,
                "cell {cell_id}: 1-thread and 4-thread proofs diverged"
            );
            single
        }
    }
}

fn prove_continuation_under_policy(
    fixture: &ContinuationFixture,
    policy: ThreadPolicy,
    cell_id: &str,
) -> ChunkRun {
    match policy {
        ThreadPolicy::Single => prove_continuation(fixture, 1),
        ThreadPolicy::Parallel => prove_continuation(fixture, 4),
        ThreadPolicy::Compare1Vs4 => {
            let single = prove_continuation(fixture, 1);
            let parallel = prove_continuation(fixture, 4);
            assert_chunk_runs_equal(&single, &parallel, cell_id);
            single
        }
    }
}

fn prove_advised_chunks_under_policy(
    fixture: &AdvisedChunkFixture,
    policy: ThreadPolicy,
    cell_id: &str,
) -> ChunkRun {
    match policy {
        ThreadPolicy::Single => prove_advised_chunks(fixture, 1),
        ThreadPolicy::Parallel => prove_advised_chunks(fixture, 4),
        ThreadPolicy::Compare1Vs4 => {
            let single = prove_advised_chunks(fixture, 1);
            let parallel = prove_advised_chunks(fixture, 4);
            assert_chunk_runs_equal(&single, &parallel, cell_id);
            single
        }
    }
}

fn assert_roles(chunks: &[ChunkProof], expected_roles: &[Role], cell_id: &str) {
    let actual: Vec<_> = chunks
        .iter()
        .map(|chunk| chunk.statement.continuation.as_ref().unwrap().role())
        .collect();
    assert_eq!(
        actual, expected_roles,
        "cell {cell_id}: unexpected chunk roles"
    );
}

fn assert_chunk_runs_equal(left: &ChunkRun, right: &ChunkRun, cell_id: &str) {
    assert_eq!(
        left.chunks.len(),
        right.chunks.len(),
        "cell {cell_id}: chunk counts diverged across 1 vs 4 threads"
    );
    for (idx, (lhs, rhs)) in left.chunks.iter().zip(&right.chunks).enumerate() {
        assert_eq!(
            lhs.proof, rhs.proof,
            "cell {cell_id}: chunk {idx} proof bytes diverged across 1 vs 4 threads"
        );
    }
    assert_eq!(
        left.certificates.len(),
        right.certificates.len(),
        "cell {cell_id}: certificate counts diverged across 1 vs 4 threads"
    );
    for (idx, ((lhs, rhs), chunk)) in left
        .certificates
        .iter()
        .zip(&right.certificates)
        .zip(left.chunks.iter().skip(1))
        .enumerate()
    {
        let n = chunk
            .statement
            .continuation
            .as_ref()
            .unwrap()
            .snapshot_in()
            .unwrap()
            .n();
        assert_eq!(
            lhs.to_bytes(n).unwrap(),
            rhs.to_bytes(n).unwrap(),
            "cell {cell_id}: certificate {idx} bytes diverged across 1 vs 4 threads"
        );
    }
}
