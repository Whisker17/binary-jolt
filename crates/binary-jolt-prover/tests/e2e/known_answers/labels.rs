//! The eight dotted batch labels in timings and verifier errors.

#[expect(dead_code, reason = "only scoped timing and totals are needed here")]
#[path = "../../../benches/support/stage_timing.rs"]
mod stage_timing;
use crate::support;
use binary_jolt_prover::{
    backend::BinaryJoltBackend, commitment::transparent::TransparentBits,
    prover::prove_with_transcript,
};
use binary_jolt_transcript::prepare_public_grind;
use binary_jolt_verifier::{
    error::BinaryJoltVerifierError,
    grinding::{FrontEndSite, PhaseTable, RoundBatch},
    preprocessing::VerifierPreprocessing,
    proof::stream::ProofReads,
    statement::Statement,
    transcript::{BinaryJoltTranscript, RecordedTranscript},
    verifier::{verify, ByteAdmission, Single, VerifyRequest},
};
use jolt_transcript::TranscriptEvent;
use jolt_verifier::VerifierError;
use stage_timing::StageTiming;

/// The eight batches in proof order.
pub(super) const BATCHES: [&str; 8] = [
    "spartan.outer",
    "router.slots",
    "router.cycles",
    "memory.read",
    "memory.image",
    "memory.value",
    "memory.bytecode",
    "reduce.cycles",
];

type Verifier = VerifierPreprocessing<TransparentBits>;

fn check(
    key: &Verifier,
    statement: &Statement,
    proof: &[u8],
) -> Result<(), BinaryJoltVerifierError> {
    verify(VerifyRequest::bytes(
        key,
        statement,
        proof,
        ByteAdmission::Execution,
        Single::default(),
    ))
    .map(drop)
}

// keep: (a) stage timing reports each batch once under its dotted label
#[test]
fn real_proof_stage_timing_uses_all_eight_dotted_batch_labels() {
    let (statement, preprocessing, witness) = support::counting_loop();
    let timing = StageTiming::scoped(|| {
        let (proof, _) = prove_with_transcript::<TransparentBits, BinaryJoltTranscript>(
            &preprocessing,
            &statement,
            &witness,
            &BinaryJoltBackend::optimized(),
        )
        .unwrap();
        check(preprocessing.verifier(), &statement, &proof).unwrap();
    });
    let labels: Vec<_> = timing
        .take()
        .into_iter()
        .filter(|(key, _)| key.ends_with("::prove"))
        .map(|(key, total)| {
            assert_eq!(total.count, 1);
            key.to_string()
        })
        .collect();
    assert_eq!(
        labels,
        BATCHES.map(|batch| format!("rv64i.{batch}/{batch}::prove"))
    );
}

// keep: (e) a failing round nonce is reported under its batch label
#[test]
fn generated_verifier_failures_use_all_eight_dotted_batch_labels() {
    let (statement, preprocessing, witness) = support::counting_loop();
    let (proof, transcript) = prove_with_transcript::<TransparentBits, RecordedTranscript>(
        &preprocessing,
        &statement,
        &witness,
        &BinaryJoltBackend::optimized(),
    )
    .unwrap();
    let plan = PhaseTable::new(6, 3, 5, Some(2)).unwrap();
    let checks: Vec<_> = transcript
        .events()
        .iter()
        .enumerate()
        .filter_map(|(index, event)| matches!(event, TranscriptEvent::Squeeze(8)).then_some(index))
        .collect();
    assert_eq!(checks.len(), plan.nonce_sites().count());
    let reads =
        ProofReads::capture(|| check(preprocessing.verifier(), &statement, &proof)).unwrap();
    assert_eq!(checks.len(), reads.nonce_offsets().count());
    let mut labels = Vec::new();
    for (((site, bits), check_index), (at, wire_bits)) in
        plan.nonce_sites().zip(checks).zip(reads.nonce_offsets())
    {
        assert_eq!(bits, wire_bits);
        let FrontEndSite::Round { batch, index: 0 } = site else {
            continue;
        };
        let prefix = transcript.inner_at(check_index - 1);
        let snapshot = prepare_public_grind(&prefix).unwrap();
        let failing = (0..bits.nonce_bound())
            .find(|&nonce| snapshot.check_word(nonce) & ((1u64 << bits.get()) - 1) != 0)
            .unwrap();
        let mut changed = proof.clone();
        changed[at..at + 8].copy_from_slice(&failing.to_le_bytes());
        let label = match batch {
            RoundBatch::Outer => "spartan.outer",
            RoundBatch::Slots => "router.slots",
            RoundBatch::Cycles => "router.cycles",
            RoundBatch::Read => "memory.read",
            RoundBatch::Image => "memory.image",
            RoundBatch::Value => "memory.value",
            RoundBatch::Bytecode => "memory.bytecode",
            RoundBatch::Reduction => "reduce.cycles",
            RoundBatch::Columns => panic!("an rv64i plan has no family continuation rounds"),
        };
        match check(preprocessing.verifier(), &statement, &changed).unwrap_err() {
            BinaryJoltVerifierError::Batch { batch, source } => {
                assert_eq!(batch, label);
                match *source {
                    BinaryJoltVerifierError::Verifier(
                        VerifierError::StageClaimSumcheckFailed { stage, .. },
                    ) => {
                        assert_eq!(stage, label);
                    }
                    other => panic!("expected generated sumcheck rejection, found {other}"),
                }
            }
            other => panic!("expected batch {label}, found {other}"),
        }
        labels.push(label);
    }
    assert_eq!(labels, BATCHES);
}
