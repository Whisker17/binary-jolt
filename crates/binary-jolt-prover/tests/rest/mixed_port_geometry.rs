#![expect(
    clippy::unwrap_used,
    reason = "the fixture and its honest proofs must verify"
)]
use crate::p1_count_header::matrix::{Population, Traced, MIXED};
use binary_jolt_prover::prover::wire_log;
use binary_jolt_verifier::proof::inspect_checked;
use binary_jolt_verifier::{
    admission::descriptor::rows,
    error::BinaryJoltVerifierError,
    proof::inspect,
    test_utils::transcript_inventory::{observe_family_claim_counts, MixedPhaseInventory},
    transcript::RecordedTranscript,
    verifier::{replay_chunk_bytes, verify, Chunk, VerifyRequest},
};

// keep: (b) mixed MUL, MULH, and Xbigint populations must prove and verify in one panel
#[test]
fn mixed_integer_panels_prove_and_verify() {
    let descriptor = rows::scoped_eth_block(MIXED).unwrap();
    let mut failures = Vec::new();
    for (m, bigint) in [
        ([3, 1], [5, 2]),
        ([3, 1], [6, 2]),
        ([3, 1], [7, 2]),
        ([3, 1], [2, 5]),
        ([6, 1], [5, 2]),
        ([1, 0], [5, 2]),
        ([3, 1], [1, 0]),
        ([5, 1], [3, 2]),
    ] {
        let population = Population { m, bigint };
        let traced = Traced::scoped(&descriptor, population, true);
        let (chunks, common) = match traced.prove_joint() {
            Ok(proof) => proof,
            Err(error) => {
                failures.push((m, bigint, error));
                continue;
            }
        };
        for chunk in chunks {
            let frame = inspect(
                &chunk.proof,
                traced.preprocessing.verifier(),
                &chunk.statement,
            )
            .unwrap();
            let header = frame.counts().unwrap();
            assert_eq!(header.integer_counts, population.m_counts());
            assert_eq!(header.counts, population.bigint_counts());
            let receipt = verify(VerifyRequest::chunk_bytes(
                traced.preprocessing.verifier(),
                &chunk.statement,
                &chunk.proof,
                Chunk(Some(&common)),
            ))
            .unwrap();
            assert!(receipt.seal().is_some());
        }
    }
    assert!(failures.is_empty(), "{failures:#?}");
}

// keep: (c) the admitted mixed chunk transcripts fit the prime and Fq component bounds
#[test]
fn mixed_chunk_roles_stay_under_component_bounds() {
    let descriptor = rows::scoped_eth_block(MIXED).unwrap();
    let population = Population {
        m: [3, 1],
        bigint: [5, 2],
    };
    let traced = Traced::scoped(&descriptor, population, true);
    let verifier = traced.preprocessing.verifier();
    let (chunks, common) = traced.prove_joint().unwrap();
    for chunk in chunks {
        let statement = &chunk.statement;
        let proof = chunk.proof;
        let (recorded, family_claim_counts) = observe_family_claim_counts(|| {
            replay_chunk_bytes::<RecordedTranscript, _>(VerifyRequest::chunk_bytes(
                verifier,
                statement,
                &proof,
                Chunk(Some(&common)),
            ))
        })
        .unwrap();
        let checked = inspect_checked(&proof, verifier, statement).unwrap();
        MixedPhaseInventory::from_recorded(&recorded, &checked, &proof)
            .unwrap()
            .assert_production_block_bounds(&recorded, &checked, &proof, family_claim_counts);
    }
}

// keep: (e) moving an opened value outside its family's sent fields invalidates the chunk
#[test]
fn mixed_integer_panel_rejects_fields_swapped_between_families() {
    let descriptor = rows::scoped_eth_block(MIXED).unwrap();
    let population = Population {
        m: [3, 1],
        bigint: [5, 2],
    };
    let traced = Traced::scoped(&descriptor, population, true);
    let ((mut chunks, common), logs) = wire_log::capture(|| traced.prove_joint().unwrap());
    let chunk = chunks.first_mut().unwrap();
    let verifier = traced.preprocessing.verifier();
    let receipt = verify(VerifyRequest::chunk_bytes(
        verifier,
        &chunk.statement,
        &chunk.proof,
        Chunk(Some(&common)),
    ))
    .unwrap();
    assert!(receipt.seal().is_some());

    let checked = inspect_checked(&chunk.proof, verifier, &chunk.statement).unwrap();
    let schedule = checked.port_families().schedule();
    let sent = schedule.fields.iter().sum::<usize>();
    let mut outputs = logs
        .first()
        .unwrap()
        .iter()
        .filter(|item| item.label == "memory.bytecode" && item.kind == "output")
        .rev()
        .take(sent)
        .collect::<Vec<_>>();
    outputs.reverse();
    let (first, others) = outputs.split_at(*schedule.fields.first().unwrap());
    let src = first.last().unwrap().range.clone();
    let dest = others
        .iter()
        .take(*schedule.fields.get(1).unwrap())
        .find(|item| chunk.proof.get(item.range.clone()) != chunk.proof.get(src.clone()))
        .unwrap()
        .range
        .clone();
    let (left, right) = chunk.proof.split_at_mut(dest.start);
    left.get_mut(src)
        .unwrap()
        .swap_with_slice(right.get_mut(..dest.len()).unwrap());
    let result = verify(VerifyRequest::chunk_bytes(
        verifier,
        &chunk.statement,
        &chunk.proof,
        Chunk(Some(&common)),
    ));
    assert!(
        matches!(
            result,
            Err(BinaryJoltVerifierError::Batch {
                batch: "memory.bytecode",
                ..
            })
        ),
        "{:?}",
        result.err()
    );
}
