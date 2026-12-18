#![expect(
    clippy::unwrap_used,
    clippy::panic,
    reason = "test fixtures assert valid protocol shapes"
)]
use super::engine::{Current, HostEngine};
use super::test_support::{
    assert_stock_replay, changed_records, flip_first_lane, on_threads, replay_calls, Call, Claim,
    Recorded, RecordedExt, Words,
};
use crate::backend::test_support::Definition;
use crate::backend::{CommitPlan, LevelZeroQueries, OwnedCommitInput, PcsExecutionError};
use crate::commit::{
    commit, commit_with_backend, commit_with_parameters, commit_with_schedule, ProverState,
};
use crate::merkle::MerkleTree;
use crate::open::{open, open_with_schedule};
use crate::query::{LevelZeroQueryRequest, QueryPlan, QueryReadback, QueryReply};
use binary_jolt_verifier::commitment::{BitsCommitmentScheme, BitsGeometry, BitsOpening, BitsWire};
use binary_jolt_verifier::grinding::GrindBits;
use binary_jolt_verifier::native_nonce;
use binary_jolt_verifier::points::eq_index;
use binary_jolt_verifier::transcript::PreparedTranscript;
use binary_jolt_verifier::whir::challenge::append_elements;
use binary_jolt_verifier::whir::error::{WhirError, WhirPart, WhirPhase};
use binary_jolt_verifier::whir::merkle::Leaves;
use binary_jolt_verifier::whir::params::{
    LevelKind, OpeningParameters, ParameterSet, Queries, Schedule, OOD_SAMPLES,
};
use binary_jolt_verifier::whir::wire::{WhirCommitment, WhirLevelMessage, WhirOpeningProof};
use binary_jolt_verifier::whir::WhirBits;
use jolt_field::{One, Zero, F128};
use jolt_transcript::{FieldTranscript, Transcript};
use std::convert::Infallible;
use std::sync::Arc;

mod queries;

#[derive(Clone, Copy)]
enum ClaimRows {
    Committed,
    Opening,
}

struct Fixture {
    geometry: BitsGeometry,
    schedule: Schedule,
    commitment: WhirCommitment,
    proof: WhirOpeningProof,
    claim: Claim,
    rows: Arc<[[u64; 4]]>,
    initial: Recorded,
    committed: Recorded,
    prover_committed: Recorded,
    opening: Recorded,
    final_transcript: Recorded,
}

impl Fixture {
    fn new(t: usize) -> Self {
        Self::build(t, None, |_, _| {})
    }

    fn build(
        t: usize,
        explicit: Option<Schedule>,
        mutate: impl FnOnce(&mut WhirCommitment, &mut ProverState),
    ) -> Self {
        let geometry = BitsGeometry { log_rows: t };
        let schedule = explicit
            .clone()
            .unwrap_or_else(|| Schedule::new(geometry).unwrap());
        Self::from_rows(
            geometry,
            schedule,
            explicit.is_some(),
            Words(0x729a_610b_77c2_9031).rows(t),
            ClaimRows::Committed,
            mutate,
        )
    }

    fn from_rows(
        geometry: BitsGeometry,
        schedule: Schedule,
        explicit: bool,
        rows: Arc<[[u64; 4]]>,
        claim_rows: ClaimRows,
        mutate: impl FnOnce(&mut WhirCommitment, &mut ProverState),
    ) -> Self {
        let t = geometry.log_rows;
        let mut initial = Recorded::new(b"whir_contract");
        initial.append_bytes(&(t as u64).to_le_bytes());
        let mut transcript = initial.fork();
        let (mut commitment, mut state) = if explicit {
            commit_with_schedule(geometry, schedule.clone(), &rows, &mut transcript).unwrap()
        } else {
            commit(geometry, &rows, &mut transcript).unwrap()
        };
        let prover_committed = transcript.fork();
        mutate(&mut commitment, &mut state);
        // Replaying a malicious commitment lets terminal checks be exercised
        // with identical challenge histories on both sides.
        transcript = initial.fork();
        let _state = WhirBits::verify_commit_with_schedule(
            geometry,
            schedule.clone(),
            &commitment,
            &mut transcript,
        )
        .unwrap();
        let committed = transcript.fork();
        let row = draws(&mut transcript, t);
        let claimed = match claim_rows {
            ClaimRows::Committed => rows.as_ref(),
            ClaimRows::Opening => state.core.rows.as_ref(),
        };
        let mut claim = Claim::new(claimed, row, Vec::new());
        append_elements(&mut transcript, &claim.values).unwrap();
        claim.column = draws(&mut transcript, 8);
        let opening = transcript.fork();
        let proof = if explicit {
            open_with_schedule(schedule.clone(), state, &claim.opening(), &mut transcript).unwrap()
        } else {
            open(state, &claim.opening(), &mut transcript).unwrap()
        };
        Self {
            geometry,
            schedule,
            commitment,
            proof,
            claim,
            rows,
            initial,
            committed,
            prover_committed,
            opening,
            final_transcript: transcript,
        }
    }

    fn request(&self) -> BitsOpening<'_> {
        self.claim.opening()
    }

    /// The calls that draw the claim's points and absorb its values.
    fn claim_calls(&self) -> &[Call] {
        &self.opening.events()[self.committed.events().len()..]
    }

    fn verify(
        &self,
        commitment: &WhirCommitment,
        proof: &WhirOpeningProof,
        request: &BitsOpening<'_>,
    ) -> Result<(), WhirError> {
        self.verify_recorded(commitment, proof, request).0
    }
    fn verify_recorded(
        &self,
        commitment: &WhirCommitment,
        proof: &WhirOpeningProof,
        request: &BitsOpening<'_>,
    ) -> (Result<(), WhirError>, Recorded) {
        let mut transcript = self.initial.fork();
        let state = match WhirBits::verify_commit_with_schedule(
            self.geometry,
            self.schedule.clone(),
            commitment,
            &mut transcript,
        ) {
            Ok(state) => state,
            Err(error) => return (Err(error), transcript),
        };
        replay_calls(&mut transcript, self.claim_calls());
        let result = WhirBits::verify_opening_with_schedule(
            self.schedule.clone(),
            state,
            request,
            proof,
            &mut transcript,
        );
        (result, transcript)
    }
    fn accepted(&self) {
        self.verify(&self.commitment, &self.proof, &self.request())
            .unwrap();
    }
    fn wire(&self) -> (Vec<u8>, Vec<u8>) {
        let mut commitment = Vec::new();
        let mut proof = Vec::new();
        self.commitment.write(&mut commitment);
        self.proof
            .write_for_schedule(&mut proof, &self.schedule)
            .unwrap();
        (commitment, proof)
    }
}

/// `len` challenges, each its own transcript call.
fn draws(transcript: &mut Recorded, len: usize) -> Vec<F128> {
    (0..len).map(|_| transcript.challenge().unwrap()).collect()
}

fn explicit_three() -> Schedule {
    Schedule::from_levels(
        BitsGeometry { log_rows: 11 },
        &[(5, 7, 8, Queries::All, None), (3, 4, 7, Queries::All, None)],
    )
    .unwrap()
}

fn changed(value: F128) -> F128 {
    value + F128::one()
}

// keep: (c) opened values against direct bitwise multilinear evaluation
#[test]
fn completeness_random_tables_all_small_supported_sizes() {
    for t in 1..=14 {
        let fixture = Fixture::new(t);
        fixture.accepted();
        let mut bitwise = F128::zero();
        let column_weights: [F128; 256] =
            std::array::from_fn(|column| eq_index(&fixture.claim.column, column).unwrap());
        for (cycle, row) in fixture.rows.iter().enumerate() {
            let cycle_weight = eq_index(&fixture.claim.row, cycle).unwrap();
            for column in 0..256 {
                if row[column / 64] >> (column % 64) & 1 != 0 {
                    bitwise += cycle_weight * column_weights[column];
                }
            }
        }
        assert_eq!(fixture.request().value(), bitwise, "t={t}");
        let (commitment, proof) = fixture.wire();
        assert_eq!(
            WhirCommitment::read(&commitment, fixture.geometry),
            Some(fixture.commitment.clone())
        );
        assert_eq!(
            WhirOpeningProof::read_with_parameters(
                &proof,
                fixture.geometry,
                fixture.commitment.parameters
            ),
            Some(fixture.proof.clone())
        );
    }
}

// keep: (e) three-variable terminal fold rejects tampered proof fields
#[test]
fn completeness_explicit_last_fold_of_three() {
    let fixture = Fixture::build(11, Some(explicit_three()), |_, _| {});
    fixture.accepted();
    assert_eq!(fixture.schedule.levels()[1].lanes().unwrap(), 8);
    assert_eq!(fixture.proof.levels[1].leaves.width(), 16);
    reject_wire_field_classes(&fixture);
}

fn reject_wire_field_classes(fixture: &Fixture) {
    let request = fixture.request();
    let honest = &fixture.proof;
    let verify = |proof: &WhirOpeningProof| fixture.verify(&fixture.commitment, proof, &request);
    let mut commitment = fixture.commitment.clone();
    commitment.root[0] ^= 1;
    assert!(fixture.verify(&commitment, honest, &request).is_err());
    for sample in 0..fixture.commitment.samples.len() {
        let mut commitment = fixture.commitment.clone();
        commitment.samples[sample] = changed(commitment.samples[sample]);
        assert!(fixture.verify(&commitment, honest, &request).is_err());
    }
    for (level, sent) in honest.levels.iter().enumerate() {
        for rounds in changed_records(&sent.rounds, changed) {
            let mut proof = honest.clone();
            proof.levels[level].rounds = rounds;
            assert!(verify(&proof).is_err(), "level {level} rounds");
        }
        let mut proof = honest.clone();
        if let WhirLevelMessage::Intermediate { root, .. } = &mut proof.levels[level].message {
            root[0] ^= 1;
            assert!(verify(&proof).is_err(), "level {level} root");
        }
        let (WhirLevelMessage::Intermediate { values, .. }
        | WhirLevelMessage::Final { values, .. }) = &sent.message;
        for index in 0..values.len() {
            let mut proof = honest.clone();
            let (WhirLevelMessage::Intermediate { values, .. }
            | WhirLevelMessage::Final { values, .. }) = &mut proof.levels[level].message;
            values[index] = changed(values[index]);
            assert!(verify(&proof).is_err(), "level {level} value {index}");
        }
        let mut proof = honest.clone();
        proof.levels[level].leaves = flip_first_lane(&sent.leaves);
        let unauthenticated = Err(WhirError::MerkleAuthentication { level });
        assert_eq!(verify(&proof), unauthenticated);
        if !sent.digests.is_empty() {
            let mut proof = honest.clone();
            proof.levels[level].digests[0][0] ^= 1;
            assert_eq!(verify(&proof), unauthenticated);
        }
        for append in [false, true] {
            let mut proof = honest.clone();
            let width = sent.leaves.width();
            let mut lanes = sent.leaves.lanes().to_vec();
            if append {
                lanes.extend_from_within(..width);
            } else {
                lanes.truncate(lanes.len() - width);
            }
            proof.levels[level].leaves = Leaves::new(lanes, width).unwrap();
            assert_eq!(
                verify(&proof),
                Err(WhirError::CountMismatch {
                    level,
                    part: WhirPart::Leaves,
                    expected: sent.leaves.len(),
                    actual: proof.levels[level].leaves.len(),
                })
            );
            let mut proof = honest.clone();
            if append {
                proof.levels[level].digests.push([0; 4]);
            } else if proof.levels[level].digests.pop().is_none() {
                continue;
            }
            assert_eq!(
                verify(&proof),
                Err(WhirError::CountMismatch {
                    level,
                    part: WhirPart::Digests,
                    expected: sent.digests.len(),
                    actual: proof.levels[level].digests.len(),
                })
            );
        }
    }
    for round in 0..honest.closing_rounds.len() {
        for coefficient in 0..2 {
            let mut proof = honest.clone();
            let value = &mut proof.closing_rounds[round][coefficient];
            *value = changed(*value);
            assert!(matches!(
                verify(&proof),
                Err(WhirError::ClosingIdentityMismatch
                    | WhirError::PhaseProofOfWork {
                        phase: WhirPhase::Closing,
                        ..
                    })
            ));
        }
    }
    let (_, wire) = fixture.wire();
    let mut offset = nonce_len(fixture.proof.bridge_nonce);
    for (index, level) in fixture.proof.levels.iter().enumerate() {
        offset += nonce_len(level.batch_nonce)
            + level
                .round_nonces
                .iter()
                .copied()
                .map(nonce_len)
                .sum::<usize>()
            + 32 * level.rounds.len()
            + match &level.message {
                WhirLevelMessage::Intermediate { values, .. } => 32 + 16 * values.len(),
                WhirLevelMessage::Final { values, .. } => 16 * values.len(),
            }
            + nonce_len(level.nonce);
        for count_offset in [
            offset,
            offset + 4 + level.leaves.len() * fixture.schedule.levels()[index].leaf_bytes,
        ] {
            let mut mutated = wire.clone();
            mutated[count_offset] ^= 1;
            if let Some(proof) = WhirOpeningProof::read_with_schedule(&mutated, &fixture.schedule) {
                assert!(verify(&proof).is_err());
            }
        }
        offset += 8
            + level.leaves.len() * fixture.schedule.levels()[index].leaf_bytes
            + 32 * level.digests.len();
    }
}

// keep: (e) proof decoder and verifier reject mutated wire fields
#[test]
fn rejections_each_honest_wire_field_class() {
    for t in [6, 11] {
        reject_wire_field_classes(&Fixture::new(t));
    }
}

// keep: (e) verifier rejects mismatched claims and transcripts
#[test]
fn rejections_wrong_claims_points_geometry_and_stale_transcript() {
    for t in [6, 11] {
        let fixture = Fixture::new(t);
        let Claim {
            row,
            column,
            values,
        } = &fixture.claim;
        let honest = || fixture.request();
        let mut changed_values = values.clone();
        changed_values[0] += F128::one();
        // Two changes that cancel in the claimed scalar.
        let mut same_scalar = values.clone();
        same_scalar[0] += eq_index(column, 1).unwrap();
        same_scalar[1] += eq_index(column, 0).unwrap();
        let mut changed_column = column.clone();
        changed_column[7] += F128::one();
        let mut changed_row = row.clone();
        changed_row[0] += F128::one();
        let same_scalar = BitsOpening {
            columns: &same_scalar,
            ..honest()
        };
        assert_eq!(same_scalar.value(), honest().value());
        for (case, request) in [
            (
                "one value",
                BitsOpening {
                    columns: &changed_values,
                    ..honest()
                },
            ),
            ("two values, same scalar", same_scalar),
            (
                "column point",
                BitsOpening {
                    column_point: &changed_column,
                    ..honest()
                },
            ),
            (
                "row point",
                BitsOpening {
                    row_point: &changed_row,
                    ..honest()
                },
            ),
        ] {
            assert_eq!(
                fixture.verify(&fixture.commitment, &fixture.proof, &request),
                Err(WhirError::ClosingIdentityMismatch),
                "t={t}: {case}"
            );
        }
        let request = BitsOpening {
            geometry: BitsGeometry { log_rows: t + 1 },
            ..fixture.request()
        };
        assert_eq!(
            fixture.verify(&fixture.commitment, &fixture.proof, &request),
            Err(WhirError::GeometryMismatch {
                expected: fixture.geometry,
                actual: request.geometry
            })
        );
        let mut transcript = fixture.initial.fork();
        transcript.append_bytes(b"stale");
        let state = WhirBits::verify_commit_with_schedule(
            fixture.geometry,
            fixture.schedule.clone(),
            &fixture.commitment,
            &mut transcript,
        )
        .unwrap();
        replay_calls(&mut transcript, fixture.claim_calls());
        assert!(WhirBits::verify_opening_with_schedule(
            fixture.schedule.clone(),
            state,
            &fixture.request(),
            &fixture.proof,
            &mut transcript
        )
        .is_err());
        if fixture.proof.levels.len() > 1 {
            let mut proof = fixture.proof.clone();
            proof.levels.swap(0, 1);
            assert!(fixture
                .verify(&fixture.commitment, &proof, &fixture.request())
                .is_err());
        }
    }
}

// keep: (e) verifier rejects corrupt rows and far codewords
#[test]
fn rejections_changed_row_and_far_codeword() {
    for t in [6, 11] {
        let honest = Fixture::new(t);
        honest.accepted();
        for claim_rows in [ClaimRows::Committed, ClaimRows::Opening] {
            let changed_row = Fixture::from_rows(
                honest.geometry,
                honest.schedule.clone(),
                false,
                Arc::clone(&honest.rows),
                claim_rows,
                |_, state| {
                    let mut rows = state.core.rows.to_vec();
                    rows[0][0] ^= 1;
                    state.core.rows = rows.into();
                },
            );
            // Opening claims make the bridge honest for B, isolating linkage
            // to commitment A. Committed claims also pin the original request.
            assert!(matches!(
                changed_row.verify(
                    &changed_row.commitment,
                    &changed_row.proof,
                    &changed_row.request()
                ),
                Err(WhirError::FinalCodeMismatch { .. } | WhirError::ClosingIdentityMismatch)
            ));
            if matches!(claim_rows, ClaimRows::Committed) {
                assert_eq!(changed_row.claim.values, honest.claim.values);
                assert_eq!(changed_row.claim.row, honest.claim.row);
                assert_eq!(changed_row.claim.column, honest.claim.column);
            }
        }
        let mut opening_rows = honest.rows.to_vec();
        opening_rows[0][0] ^= 1;
        Fixture::from_rows(
            honest.geometry,
            honest.schedule.clone(),
            false,
            opening_rows.into(),
            ClaimRows::Committed,
            |_, _| {},
        )
        .accepted();
        let far = Fixture::build(t, None, |commitment, state| {
            let mut rng = Words(0x310c_43a1_497e_0d9b);
            let codeword = state.codeword.as_mut().unwrap();
            for symbol in &mut *codeword {
                *symbol = F128::from_raw(u128::from(rng.next()));
            }
            let lanes = Schedule::new(state.core.geometry).unwrap().levels()[0]
                .lanes()
                .unwrap();
            state.tree = MerkleTree::build_canonical(state.core.suite, codeword, lanes).unwrap();
            commitment.root = *state.tree.root();
        });
        assert!(matches!(
            far.verify(&far.commitment, &far.proof, &far.request()),
            Err(WhirError::FinalCodeMismatch { .. } | WhirError::ClosingIdentityMismatch)
        ));
    }
}

// keep: (e) verifier reports the first modified final code position
#[test]
fn final_code_mismatch_names_the_first_changed_position_at_t6() {
    let fixture = Fixture::new(6);
    let mut proof = fixture.proof.clone();
    if let WhirLevelMessage::Final { values, .. } = &mut proof.levels[0].message {
        values[0] = changed(values[0]);
    }
    assert_eq!(
        fixture.verify(&fixture.commitment, &proof, &fixture.request()),
        Err(WhirError::FinalCodeMismatch { position: 0 })
    );
}

/// A Johnson level 0 binds both commit samples, after the two-byte parameter prefix and root.
// keep: (e) commit samples bind the Johnson level-zero opening
#[test]
fn commit_samples_bind_a_johnson_level_zero_at_t12() {
    let fixture = Fixture::new(12);
    assert_eq!(fixture.schedule.levels()[0].kind, LevelKind::Johnson);
    assert_eq!(fixture.wire().0.len(), 2 + 32 + 16 * OOD_SAMPLES);
    let (proof, request) = (&fixture.proof, fixture.request());
    for sample in 0..OOD_SAMPLES {
        let mut commitment = fixture.commitment.clone();
        commitment.samples[sample] += F128::one();
        assert!(fixture.verify(&commitment, proof, &request).is_err());
    }
    let mut commitment = fixture.commitment.clone();
    let _ = commitment.samples.pop();
    assert_eq!(
        fixture.verify(&commitment, proof, &request),
        Err(WhirError::Shape {
            part: WhirPart::CommitSamples,
            expected: OOD_SAMPLES,
            actual: OOD_SAMPLES - 1,
        })
    );
}

// keep: (e) prover rejects wrong geometry and row counts
#[test]
fn prover_geometry_and_row_errors_preserve_fields() {
    let rows: Arc<[[u64; 4]]> = Arc::from([[0; 4]; 2]);
    for t in [0, 33] {
        let geometry = BitsGeometry { log_rows: t };
        let mut transcript = Recorded::new(b"whir_contract");
        assert!(
            matches!(commit(geometry, &rows, &mut transcript), Err(WhirError::UnsupportedGeometry { log_rows }) if log_rows == t)
        );
    }
    let mut transcript = Recorded::new(b"whir_contract");
    assert!(matches!(
        commit(BitsGeometry { log_rows: 2 }, &rows, &mut transcript),
        Err(WhirError::Shape {
            part: WhirPart::Rows,
            expected: 4,
            actual: 2
        })
    ));
}

// keep: (d) commitment and proof bytes match across thread counts
#[test]
fn deterministic_commitment_and_opening_on_one_and_twelve_threads() {
    for t in [6, 11] {
        let mut baseline = None;
        for threads in [1, 12] {
            for _ in 0..2 {
                let bytes = on_threads(threads, || {
                    let fixture = Fixture::new(t);
                    fixture.accepted();
                    assert_stock_replay(b"whir_contract", &fixture.final_transcript);
                    fixture.wire()
                });
                if let Some(expected) = &baseline {
                    assert_eq!(&bytes, expected);
                } else {
                    baseline = Some(bytes);
                }
            }
        }
    }
}

// keep: (d) reference backend and CPU proof wire compatibility
#[test]
fn definition_backend_reproduces_the_cpu_commitment_and_opening() {
    let fixture = Fixture::new(6);
    let mut transcript = fixture.initial.fork();
    let (commitment, state) = commit_with_backend(
        &mut Definition::default(),
        fixture.geometry,
        ParameterSet::default(),
        &fixture.rows,
        &mut transcript,
    )
    .unwrap();
    assert_eq!(commitment, fixture.commitment);
    assert_eq!(transcript.events(), fixture.prover_committed.events());
    let mut opening = fixture.opening.fork();
    let proof = open(state, &fixture.request(), &mut opening).unwrap();
    assert_eq!(proof, fixture.proof);
    assert_eq!(opening.events(), fixture.final_transcript.events());
}

// keep: (e) opening rejects malformed and invalid nonces
#[test]
fn opening_nonce_faults_have_exact_variants_and_wire_bounds() {
    let bits = GrindBits::new(1);
    let schedule = Schedule::from_levels_with_parameters(
        BitsGeometry { log_rows: 11 },
        &[
            (5, 7, 8, Queries::Count(3), bits),
            (3, 4, 7, Queries::Count(3), bits),
        ],
        OpeningParameters {
            bridge_grind_bits: GrindBits::new(7),
            closing_grind_bits: vec![bits; 4],
        },
    )
    .unwrap()
    .with_level_grinding(0, vec![bits; 5], GrindBits::new(2))
    .unwrap()
    .with_level_grinding(1, vec![bits; 3], None)
    .unwrap();
    let fixture = Fixture::build(11, Some(schedule), |_, _| {});
    fixture.accepted();
    let labels: Vec<_> = fixture
        .final_transcript
        .events()
        .iter()
        .enumerate()
        .filter(|(_, call)| matches!(call, Call::Squeeze(8)))
        .map(|(i, _)| i - 1)
        .collect();
    let mut sites = vec![(WhirPhase::Bridge, 0, 0, GrindBits::new(7).unwrap(), 0usize)];
    let mut offset = nonce_len(fixture.proof.bridge_nonce);
    for (index, level) in fixture.schedule.levels().iter().enumerate() {
        if index != 0 {
            let bits = fixture.schedule.levels()[index - 1]
                .next_batch_grind_bits
                .unwrap();
            sites.push((WhirPhase::Batch, index, 0, bits, offset));
            offset += nonce_len(fixture.proof.levels[index].batch_nonce);
        }
        for (round, bits) in level.fold_grind_bits.iter().enumerate() {
            offset += 32;
            let bits = bits.unwrap();
            sites.push((WhirPhase::Fold, index, round, bits, offset));
            offset += nonce_len(fixture.proof.levels[index].round_nonces[round]);
        }
        offset += match &fixture.proof.levels[index].message {
            WhirLevelMessage::Intermediate { values, .. } => 32 + 16 * values.len(),
            WhirLevelMessage::Final { values, .. } => 16 * values.len(),
        };
        let bits = level.grind_bits.unwrap();
        sites.push((WhirPhase::Positions, index, 0, bits, offset));
        offset += nonce_len(fixture.proof.levels[index].nonce);
        offset += 8
            + fixture.proof.levels[index].leaves.len() * level.leaf_bytes
            + 32 * fixture.proof.levels[index].digests.len();
    }
    for (round, bits) in fixture
        .schedule
        .parameters()
        .closing_grind_bits
        .iter()
        .enumerate()
    {
        offset += 32;
        let bits = bits.unwrap();
        sites.push((
            WhirPhase::Closing,
            fixture.schedule.levels().len(),
            round,
            bits,
            offset,
        ));
        offset += nonce_len(fixture.proof.closing_nonces[round]);
    }
    let (_, wire) = fixture.wire();
    assert_eq!(offset, wire.len());
    assert_eq!(sites.len(), labels.len());
    for ((phase, level, round, bits, offset), label) in sites.into_iter().zip(labels) {
        let prefix = Recorded::replay(
            b"whir_contract",
            &fixture.final_transcript.events()[..label],
        );
        let snapshot = prefix.prepare_pow().unwrap();
        let failing = (0..bits.nonce_bound())
            .map(|value| value as u32)
            .find(|value| {
                snapshot.check_word(u64::from(*value)).trailing_zeros() < u32::from(bits.get())
            })
            .unwrap();
        let set_nonce = |proof: &mut WhirOpeningProof, value| match phase {
            WhirPhase::Bridge => proof.bridge_nonce = value,
            WhirPhase::Fold => proof.levels[level].round_nonces[round] = value,
            WhirPhase::Positions => proof.levels[level].nonce = value,
            WhirPhase::Batch => proof.levels[level].batch_nonce = value,
            WhirPhase::Closing => proof.closing_nonces[round] = value,
        };
        let mut proof = fixture.proof.clone();
        set_nonce(&mut proof, Some(failing));
        let failed_grind = Err(WhirError::PhaseProofOfWork {
            phase,
            level,
            round,
        });
        let (result, rejected) =
            fixture.verify_recorded(&fixture.commitment, &proof, &fixture.request());
        assert_eq!(result, failed_grind);
        assert_eq!(
            &rejected.events()[..label],
            &fixture.final_transcript.events()[..label]
        );
        assert_eq!(
            &rejected.events()[label..],
            &[
                Call::Absorb(u64::from(failing).to_le_bytes().to_vec()),
                Call::Squeeze(8)
            ]
        );
        let mut raw = wire.clone();
        let mut end = offset;
        assert!(native_nonce::read(&raw, &mut end, bits).is_some());
        let mut replacement = Vec::new();
        native_nonce::write(&mut replacement, bits, failing).unwrap();
        drop(raw.splice(offset..end, replacement));
        let parsed = WhirOpeningProof::read_with_schedule(&raw, &fixture.schedule).unwrap();
        assert_eq!(parsed, proof);
        assert_eq!(
            fixture.verify(&fixture.commitment, &parsed, &fixture.request()),
            failed_grind
        );
        set_nonce(&mut proof, None);
        let (result, rejected) =
            fixture.verify_recorded(&fixture.commitment, &proof, &fixture.request());
        assert_eq!(
            result,
            Err(WhirError::NonceShape {
                phase,
                level,
                round
            })
        );
        assert_eq!(rejected.events(), fixture.opening.events());
        let bound = bits.nonce_bound() as u32;
        let mut raw = wire.clone();
        let mut end = offset;
        let _ = native_nonce::read(&raw, &mut end, bits).unwrap();
        let mut encoded = Vec::new();
        native_nonce::write(&mut encoded, GrindBits::new(25).unwrap(), bound).unwrap();
        drop(raw.splice(offset..end, encoded));
        assert!(WhirOpeningProof::read_with_schedule(&raw, &fixture.schedule).is_none());
    }
    let fixture = Fixture::new(6);
    let mut proof = fixture.proof.clone();
    proof.levels[0].nonce = Some(0);
    assert_eq!(
        fixture.verify(&fixture.commitment, &proof, &fixture.request()),
        Err(WhirError::NonceShape {
            phase: WhirPhase::Positions,
            level: 0,
            round: 0
        })
    );
}

// keep: (e) multilevel openings reject tampered commit samples
#[test]
fn configured_nonzero_samples_survive_multiple_levels() {
    let schedule = Schedule::from_levels_with_parameters(
        BitsGeometry { log_rows: 11 },
        &[
            (5, 7, 8, Queries::Count(3), None),
            (3, 4, 7, Queries::All, None),
        ],
        OpeningParameters {
            bridge_grind_bits: None,
            closing_grind_bits: vec![None; 4],
        },
    )
    .unwrap()
    .with_johnson_level(1)
    .unwrap();
    assert_eq!(schedule.samples_after(0), OOD_SAMPLES);
    let fixture = Fixture::build(11, Some(schedule), |_, _| {});
    fixture.accepted();
    assert_eq!(fixture.commitment.samples, [] as [F128; 0]);
    let WhirLevelMessage::Intermediate { values, .. } = &fixture.proof.levels[0].message else {
        panic!("intermediate root")
    };
    assert_eq!(values.len(), 2);
    for sample in 0..2 {
        let mut proof = fixture.proof.clone();
        let WhirLevelMessage::Intermediate { values, .. } = &mut proof.levels[0].message else {
            panic!("intermediate root")
        };
        values[sample] += F128::one();
        assert!(fixture
            .verify(&fixture.commitment, &proof, &fixture.request())
            .is_err());
    }
}

fn nonce_len(nonce: Option<u32>) -> usize {
    nonce.map_or(0, |value| {
        let mut bytes = Vec::new();
        native_nonce::write(&mut bytes, GrindBits::new(25).unwrap(), value).unwrap();
        bytes.len()
    })
}

mod grammar;

mod parameters;
