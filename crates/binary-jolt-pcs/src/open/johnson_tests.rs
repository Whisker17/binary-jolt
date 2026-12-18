#![expect(
    clippy::unwrap_used,
    clippy::panic,
    reason = "tests assert valid synthetic schedules"
)]
//! Opening proofs over synthetic Johnson schedules,
//! `docs/book/src/02-commitment.md`.

use super::open_with_schedule;
use super::test_support::{challenge_tape, Claim, Recorded, RecordedExt, Words};
use crate::commit::commit_with_schedule;
use binary_jolt_verifier::commitment::BitsGeometry;
use binary_jolt_verifier::whir::error::{WhirError, WhirPart};
use binary_jolt_verifier::whir::fold::RoundRecord;
use binary_jolt_verifier::whir::params::{
    LevelKind, OpeningParameters, Queries, Schedule, OOD_SAMPLES,
};
use binary_jolt_verifier::whir::wire::{WhirCommitment, WhirLevelMessage, WhirOpeningProof};
use binary_jolt_verifier::whir::WhirBits;
use jolt_field::{One, F128};
use jolt_transcript::{FieldTranscript, ScriptedTranscript};

struct Opened {
    schedule: Schedule,
    commitment: WhirCommitment,
    proof: WhirOpeningProof,
    claim: Claim,
    initial: Recorded,
    tape: Vec<F128>,
}

impl Opened {
    fn new(schedule: Schedule, seed: u64) -> Self {
        let t = schedule.mu() - 1;
        let geometry = BitsGeometry { log_rows: t };
        let mut rng = Words(seed);
        let rows = rng.rows(t);
        let claim = Claim::new(&rows, rng.elements(t), rng.elements(8));
        let initial = Recorded::new(b"whir_johnson");
        let mut transcript = initial.fork();
        let (commitment, state) =
            commit_with_schedule(geometry, schedule.clone(), &rows, &mut transcript).unwrap();
        let opening = claim.opening();
        let proof = open_with_schedule(schedule.clone(), state, &opening, &mut transcript).unwrap();
        let tape = challenge_tape(&transcript.events()[initial.events().len()..]);
        Self {
            schedule,
            commitment,
            proof,
            claim,
            initial,
            tape,
        }
    }

    fn verify<T: FieldTranscript<F128>>(
        &self,
        proof: &WhirOpeningProof,
        mut transcript: T,
    ) -> Result<(), WhirError> {
        let request = self.claim.opening();
        let state = WhirBits::verify_commit_with_schedule(
            request.geometry,
            self.schedule.clone(),
            &self.commitment,
            &mut transcript,
        )?;
        WhirBits::verify_opening_with_schedule(
            self.schedule.clone(),
            state,
            &request,
            proof,
            &mut transcript,
        )
    }

    /// The verdict on a tampered proof whose challenges stay the prover's, so
    /// the check that owns the tampered value rejects it rather than the first
    /// check after the transcripts diverge. The ordinary verifier rejects it
    /// too.
    fn tampered(
        &self,
        level: usize,
        change: impl FnOnce(&mut Vec<RoundRecord>, &mut Vec<F128>),
    ) -> WhirError {
        self.tampered_proof(|proof| {
            let level = &mut proof.levels[level];
            let (WhirLevelMessage::Intermediate { overflow, .. }
            | WhirLevelMessage::Final { overflow, .. }) = &mut level.message;
            change(&mut level.rounds, overflow);
        })
    }

    /// [`Self::tampered`] for any change to the proof.
    fn tampered_proof(&self, change: impl FnOnce(&mut WhirOpeningProof)) -> WhirError {
        let mut proof = self.proof.clone();
        change(&mut proof);
        assert!(self.verify(&proof, self.initial.fork()).is_err());
        let pinned = ScriptedTranscript::with_script(self.initial.fork(), self.tape.clone());
        self.verify(&proof, pinned).unwrap_err()
    }

    /// The out-of-domain answers that level `level`'s message sends.
    fn answers(proof: &mut WhirOpeningProof, level: usize) -> &mut Vec<F128> {
        let WhirLevelMessage::Intermediate { values, .. } = &mut proof.levels[level].message else {
            panic!("an intermediate level")
        };
        values
    }
}

pub(super) fn schedule(t: usize, levels: &[(usize, usize, usize)], johnson: &[usize]) -> Schedule {
    let levels: Vec<_> = levels
        .iter()
        .map(|&(k, c, d)| (k, c, d, Queries::All, None))
        .collect();
    let geometry = BitsGeometry { log_rows: t };
    let residual = Schedule::from_levels(geometry, &levels).unwrap().res();
    let parameters = OpeningParameters {
        bridge_grind_bits: None,
        closing_grind_bits: vec![None; residual],
    };
    johnson.iter().fold(
        Schedule::from_levels_with_parameters(geometry, &levels, parameters).unwrap(),
        |schedule, &index| schedule.with_johnson_level(index).unwrap(),
    )
}

fn plus_one(value: &mut F128) {
    *value += F128::one();
}

// keep: (d) Johnson level openings round-trip through the wire codec
#[test]
fn johnson_levels_open_verify_and_round_trip_the_wire() {
    let two = [(5, 7, 8), (3, 4, 7)];
    for (t, levels, johnson) in [
        (7, &[(5, 3, 5)][..], &[0][..]),
        (7, &[(4, 4, 5)][..], &[0][..]),
        (11, &two[..], &[0][..]),
        (11, &two[..], &[1][..]),
        (11, &two[..], &[0, 1][..]),
        (11, &[(4, 8, 10), (3, 5, 9), (2, 3, 6)][..], &[1][..]),
        (11, &[(4, 8, 10), (3, 5, 9), (2, 3, 6)][..], &[1, 2][..]),
    ] {
        let opened = Opened::new(schedule(t, levels, johnson), 0x51ed_270b_9a3c_4f11);
        opened.verify(&opened.proof, opened.initial.fork()).unwrap();
        for (index, level) in opened.proof.levels.iter().enumerate() {
            let k = if johnson.contains(&index) {
                levels[index].0
            } else {
                0
            };
            assert_eq!(level.message.overflow().len(), k);
            assert!(level
                .rounds
                .iter()
                .all(|record| matches!(record, RoundRecord::Affine(_)) == (k > 0)));
        }
        let mut bytes = Vec::new();
        opened
            .proof
            .write_for_schedule(&mut bytes, &opened.schedule)
            .unwrap();
        assert_eq!(
            WhirOpeningProof::read_with_schedule(&bytes, &opened.schedule),
            Some(opened.proof.clone())
        );
    }
}

// keep: (e) verifier rejects mutations of Johnson proof components
#[test]
fn johnson_tampering_is_rejected_with_its_typed_error() {
    let opened = Opened::new(
        schedule(11, &[(5, 7, 8), (3, 4, 7)], &[0, 1]),
        0x0bad_c0de_1234_5678,
    );
    for level in 0..2 {
        for coefficient in 0..4 {
            let error = opened.tampered(level, |rounds, _| {
                let RoundRecord::Affine(record) = &mut rounds[1] else {
                    panic!("Johnson level holds affine records")
                };
                plus_one(&mut record[coefficient]);
            });
            assert_eq!(
                error,
                WhirError::ClosingIdentityMismatch,
                "{level} {coefficient}"
            );
        }
    }
    let error = opened.tampered(0, |_, overflow| plus_one(&mut overflow[2]));
    assert_eq!(error, WhirError::ClosingIdentityMismatch);
    let error = opened.tampered(1, |_, overflow| plus_one(&mut overflow[0]));
    assert!(
        matches!(error, WhirError::FinalCodeMismatch { .. }),
        "{error:?}"
    );
    for level in 0..2 {
        let error = opened.tampered(level, |_, overflow| overflow.push(F128::one()));
        assert!(
            matches!(
                error,
                WhirError::Shape {
                    part: WhirPart::Overflow,
                    ..
                }
            ),
            "{error:?}"
        );
    }
}

/// The production Johnson schedule at `t = 15`, a Johnson level 0 with two
/// commit samples and a Johnson level 1 entered with two out-of-domain
/// samples, opens and verifies. The same shapes with a sampled scalar (exact)
/// level 0 and without grinding pin the tampering verdicts: each tampered
/// value reaches the final claim identity under the prover's challenges,
/// where a grinding site after it would otherwise reject first.
// keep: (e) verifier rejects mutated samples and affine rounds
#[test]
fn samples_and_affine_rounds_reject_with_typed_errors() {
    let geometry = BitsGeometry { log_rows: 15 };
    let production = Schedule::public_trace(geometry, Default::default()).unwrap();
    let kinds: Vec<_> = production.levels().iter().map(|level| level.kind).collect();
    assert_eq!(kinds, [LevelKind::Johnson, LevelKind::Johnson]);
    assert_eq!(production.commit_samples(), OOD_SAMPLES);
    assert_eq!(production.samples_after(0), OOD_SAMPLES);
    let opened = Opened::new(production.clone(), 0x5a4e_7e1d_0c3b_2a19);
    opened.verify(&opened.proof, opened.initial.fork()).unwrap();
    let shapes: Vec<_> = production
        .levels()
        .iter()
        .map(|level| (level.k, level.c, level.d, level.queries, None))
        .collect();
    let parameters = OpeningParameters {
        bridge_grind_bits: None,
        closing_grind_bits: vec![None; production.res()],
    };
    let schedule = Schedule::from_levels_with_parameters(geometry, &shapes, parameters)
        .unwrap()
        .with_johnson_level(1)
        .unwrap();
    let opened = Opened::new(schedule, 0x5a4e_7e1d_0c3b_2a19);
    opened.verify(&opened.proof, opened.initial.fork()).unwrap();
    assert_eq!(Opened::answers(&mut opened.proof.clone(), 0).len(), 2);
    // A wrong out-of-domain answer.
    for sample in 0..2 {
        let error = opened.tampered_proof(|proof| plus_one(&mut Opened::answers(proof, 0)[sample]));
        assert_eq!(error, WhirError::ClosingIdentityMismatch, "sample {sample}");
    }
    // Answers that are each right for the other point: γ_1 binds each answer
    // to its own sample.
    let error = opened.tampered_proof(|proof| Opened::answers(proof, 0).swap(0, 1));
    assert_eq!(error, WhirError::ClosingIdentityMismatch);
    // A first Johnson round inconsistent with the γ-batched claim.
    for coefficient in 0..2 {
        let error = opened.tampered(1, |rounds, _| {
            let RoundRecord::Affine(record) = &mut rounds[0] else {
                panic!("Johnson level holds affine records")
            };
            plus_one(&mut record[coefficient]);
        });
        assert_eq!(
            error,
            WhirError::ClosingIdentityMismatch,
            "u slot {coefficient}"
        );
    }
    // e_0 or e_1 off by one, in every round.
    for round in 0..opened.schedule.levels()[1].k {
        for coefficient in [2, 3] {
            let error = opened.tampered(1, |rounds, _| {
                let RoundRecord::Affine(record) = &mut rounds[round] else {
                    panic!("Johnson level holds affine records")
                };
                plus_one(&mut record[coefficient]);
            });
            assert_eq!(
                error,
                WhirError::ClosingIdentityMismatch,
                "round {round} e slot {coefficient}"
            );
        }
    }
}
