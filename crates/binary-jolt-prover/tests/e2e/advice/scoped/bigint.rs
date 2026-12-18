use super::{
    chunks::{insert_count, mixed_trace, prove_run, xbigint_configuration},
    package::check_complete_run,
    wire::advised_native_start,
    RecordBlock,
};
use binary_jolt_isa::BigintFlavour;
use binary_jolt_verifier::{
    admission::{
        descriptor::{envelope::REGISTERED_PREFIX_BYTES, rows},
        Admission, DescriptorPolicy,
    },
    advice::AdvicePolicy,
    continuation::Role,
    format::PREFIX_BYTES,
    join::{compose, ExecutionStatement, FlatDecoded, NoObserver},
    proof::{admit_integer_chunk, inspect},
    verifier::{verify, Chunk, VerifyRequest},
};

// keep: (e) the joint proof binds the occupied and empty Xbigint counts
#[test]
fn advised_mixed_continuations_join_and_reject_forged_bigint_counts() {
    let row = rows::continuation_advice_benchmark(xbigint_configuration()).unwrap();
    let admission = Admission::admit(DescriptorPolicy::experimental(), &row.encode()).unwrap();
    let advice = 2_u64.to_le_bytes();
    let occupied = mixed_trace(&admission, true);
    let occupied_run = prove_run(&occupied, &advice, 8).unwrap();
    let calls = occupied_run
        .chunks
        .iter()
        .flat_map(|chunk| {
            inspect(&chunk.proof, &occupied.preprocessing, &chunk.statement)
                .unwrap()
                .counts()
                .unwrap()
                .counts
        })
        .sum::<u64>();
    assert_eq!(calls, 1);
    compose(
        FlatDecoded {
            preprocessing: occupied.preprocessing.verifier(),
            execution: &ExecutionStatement {
                statement: occupied.statement.clone(),
                n_max: 8,
            },
            chunks: &occupied_run.chunks,
            certificates: &occupied_run.certificates,
            policy: AdvicePolicy::Require,
            expected_halt_pc: None,
        },
        NoObserver,
    )
    .unwrap();

    let traced = mixed_trace(&admission, false);
    let run = prove_run(&traced, &advice, 8).unwrap();
    let verifier = traced.preprocessing.verifier();
    assert!(run.chunks.iter().any(|chunk| {
        let admitted = admit_integer_chunk(
            &chunk.proof,
            verifier,
            &chunk.statement,
            Some(&run.common),
            None,
        )
        .unwrap();
        let header = admitted.header();
        let counts = header.counts().unwrap();
        counts.counts.iter().all(|&n| n == 0)
            && counts.integer_counts.iter().all(|&n| n == 0)
            && header.exponents().iter().all(|&n| n == 0)
            && admitted.checked().families().integer_placement().is_some()
    }));
    let roles = run
        .chunks
        .iter()
        .map(|chunk| chunk.statement.continuation.as_ref().unwrap().role())
        .collect::<Vec<_>>();
    assert_eq!(roles.first(), Some(&Role::First));
    assert!(roles.contains(&Role::Middle));
    assert_eq!(roles.last(), Some(&Role::Last));
    for chunk in &run.chunks {
        let receipt = verify(VerifyRequest::chunk_bytes(
            verifier,
            &chunk.statement,
            &chunk.proof,
            Chunk(Some(&run.common)),
        ))
        .unwrap();
        assert!(receipt.seal().is_some());
    }
    assert_eq!(run.common.n_max(), 8);
    check_complete_run(&traced, &run);
    let first = run.chunks.first().unwrap();
    let header = inspect(&first.proof, verifier, &first.statement).unwrap();
    let counts = header.counts().unwrap();
    assert_eq!(counts.counts[0], 0);
    let native = advised_native_start(
        &first.proof,
        run.common.identity().commitment().samples.len(),
    );
    let start = native + REGISTERED_PREFIX_BYTES - PREFIX_BYTES + 2;
    let block = RecordBlock::read(&first.proof, start, header.records());
    let class = BigintFlavour::from_slot(0, false).unwrap();
    for forged in [1u32, 2, (1 << 20) + 1] {
        let changed = insert_count(&first.proof, start, &block, class, forged);
        assert!(verify(VerifyRequest::chunk_bytes(
            verifier,
            &first.statement,
            &changed,
            Chunk(Some(&run.common))
        ))
        .is_err());
    }
    let receipt = verify(VerifyRequest::chunk_bytes(
        verifier,
        &first.statement,
        &first.proof,
        Chunk(Some(&run.common)),
    ))
    .unwrap();
    assert!(receipt.seal().is_some());
}
