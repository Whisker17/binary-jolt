use super::{evaluate, WhirBits};
use crate::hash_suite::HashSuite;
use crate::whir::field::OpeningElement;
use crate::{
    commitment::{BitsCommitmentScheme, BitsGeometry, BitsOpening, BitsWire},
    grinding::GrindBits,
    transcript::{absorb, BinaryJoltTranscript, Digest256},
    whir::{
        error::{WhirError, WhirPart, WhirPhase},
        merkle::{digest_lanes, hash_leaf, hash_node, Digest, Leaves, MerkleScratch},
        params::{LevelKind, OracleContext, Schedule, TraceOpening},
        wire::{WhirCommitment, WhirLevelMessage, WhirLevelProof, WhirOpeningProof},
    },
};
use binary_jolt_transcript::LaneKeccak;
use jolt_field::{One, Zero, F128};
use jolt_transcript::FieldTranscript;
use jolt_transcript::{ProverTranscript, Script, ScriptedTranscript, TranscriptEvent};

#[cfg(feature = "test-utils")]
mod snapshot_conformance;
mod streamed;

// The zero word has a constant hash at each tree height, independent of
// its queried positions. This fixture constructs no proving algorithm.
fn zero_tree(leaf_bytes: usize, depth: usize) -> Vec<Digest> {
    let mut hashes = vec![hash_leaf(HashSuite::Sha3_256, &vec![0; leaf_bytes])];
    for _ in 0..depth {
        let child = *hashes.last().unwrap();
        hashes.push(hash_node(HashSuite::Sha3_256, &child, &child));
    }
    hashes
}

fn zero_fixture(t: usize) -> (WhirCommitment, WhirOpeningProof) {
    let schedule = Schedule::new(BitsGeometry { log_rows: t }).unwrap();
    zero_fixture_schedule(&schedule)
}

fn zero_fixture_schedule(schedule: &Schedule) -> (WhirCommitment, WhirOpeningProof) {
    zero_fixture_transcript(schedule, &mut recording())
}

fn zero_fixture_transcript<T: FieldTranscript<F128> + ProverTranscript>(
    schedule: &Schedule,
    transcript: &mut T,
) -> (WhirCommitment, WhirOpeningProof) {
    let (commitment, proof, _) = word_fixture(
        schedule,
        &vec![OpeningElement::zero(); 1 << schedule.res()],
        transcript,
    );
    (commitment, proof)
}

// Zero words at every level with the given final message, which is the
// zero word's message only when it is zero. Also returns the last level's
// positions.
fn word_fixture<T: FieldTranscript<F128> + ProverTranscript>(
    schedule: &Schedule,
    final_values: &[OpeningElement],
    transcript: &mut T,
) -> (WhirCommitment, WhirOpeningProof, Vec<usize>) {
    use crate::whir::challenge::draw_element;

    let first = &schedule.levels()[0];
    let commitment = WhirCommitment {
        parameters: Default::default(),
        root: zero_tree(first.leaf_bytes, first.d)[first.d],
        samples: vec![OpeningElement::zero(); schedule.commit_samples()],
    };
    let _ = WhirBits::commit_with_context(
        HashSuite::Sha3_256,
        BitsGeometry {
            log_rows: schedule.mu() - 1,
        },
        OracleContext::Geometry(schedule.clone()),
        &commitment,
        transcript,
    )
    .unwrap();
    let bridge_nonce = site(transcript, schedule.parameters().bridge_grind_bits);
    let _ = draw_element(transcript).unwrap();
    let (proof, positions) = word_fixture_body(schedule, final_values, bridge_nonce, transcript);
    (commitment, proof, positions)
}

fn site<T: FieldTranscript<F128> + ProverTranscript>(
    transcript: &mut T,
    bits: Option<GrindBits>,
) -> Option<u32> {
    transcript
        .public_grind(bits.map_or(0, |bits| u32::from(bits.get())))
        .unwrap()
        .map(|nonce| u32::try_from(nonce).unwrap())
}

fn word_fixture_body<T: FieldTranscript<F128> + ProverTranscript>(
    schedule: &Schedule,
    final_values: &[OpeningElement],
    bridge_nonce: Option<u32>,
    transcript: &mut T,
) -> (WhirOpeningProof, Vec<usize>) {
    use crate::whir::challenge::{append_elements, draw_element, draw_positions};
    use crate::whir::fold::RoundRecord;
    use crate::whir::merkle::sibling_indices;

    let mut levels = Vec::new();
    let mut last_positions = Vec::new();
    for (i, level) in schedule.levels().iter().enumerate() {
        let johnson = level.kind == LevelKind::Johnson;
        let batch_nonce = if i == 0 {
            None
        } else {
            let nonce = site(transcript, schedule.levels()[i - 1].next_batch_grind_bits);
            let _ = draw_element(transcript).unwrap();
            if johnson {
                let _ = draw_element(transcript).unwrap(); // γ
            }
            nonce
        };
        let mut round_nonces = Vec::new();
        let zero = OpeningElement::zero();
        let rounds = if johnson {
            vec![RoundRecord::Affine([zero; 4]); level.k]
        } else {
            vec![RoundRecord::Scalar([zero; 2]); level.k]
        };
        for (record, &bits) in rounds.iter().zip(&level.fold_grind_bits) {
            record.append(transcript);
            round_nonces.push(site(transcript, bits));
            let _ = draw_element(transcript).unwrap();
            if johnson {
                let _ = draw_element(transcript).unwrap(); // b
            }
        }
        let overflow = vec![zero; if johnson { level.k } else { 0 }];
        let message = if let Some(next) = schedule.levels().get(i + 1) {
            let root = zero_tree(next.leaf_bytes, next.d)[next.d];
            absorb(transcript, &Digest256(root));
            append_elements(transcript, &overflow).unwrap();
            let values = vec![zero; schedule.samples_after(i)];
            for _ in &values {
                let _ = draw_element(transcript).unwrap();
            }
            append_elements(transcript, &values).unwrap();
            WhirLevelMessage::Intermediate {
                root,
                overflow,
                values,
            }
        } else {
            append_elements(transcript, final_values).unwrap();
            append_elements(transcript, &overflow).unwrap();
            WhirLevelMessage::Final {
                values: final_values.to_vec(),
                overflow,
            }
        };
        let nonce = site(transcript, level.grind_bits);
        let positions = draw_positions(transcript, level).unwrap();
        let tree = zero_tree(level.leaf_bytes, level.d);
        let digests = sibling_indices(level.d, &positions, i)
            .unwrap()
            .into_iter()
            .map(|(height, _)| digest_lanes(&tree[height]))
            .collect();
        levels.push(WhirLevelProof {
            rounds,
            round_nonces,
            batch_nonce,
            message,
            nonce,
            leaves: Leaves::new(
                vec![0; positions.len() * level.leaf_bytes / 8],
                level.leaf_bytes / 8,
            )
            .unwrap(),
            digests,
        });
        last_positions = positions;
    }
    let closing_rounds = vec![[OpeningElement::zero(); 2]; schedule.res()];
    let mut closing_nonces = Vec::new();
    for (round, &bits) in closing_rounds
        .iter()
        .zip(&schedule.parameters().closing_grind_bits)
    {
        RoundRecord::Scalar(*round).append(transcript);
        closing_nonces.push(site(transcript, bits));
        let _ = draw_element(transcript).unwrap();
    }
    (
        WhirOpeningProof {
            parameters: Default::default(),
            bridge_nonce,
            levels,
            closing_rounds,
            closing_nonces,
        },
        last_positions,
    )
}

fn check<T: FieldTranscript<F128>>(
    t: usize,
    commitment: &WhirCommitment,
    proof: &WhirOpeningProof,
    transcript: &mut T,
) -> Result<(), WhirError> {
    let geometry = BitsGeometry { log_rows: t };
    let state = WhirBits::verify_commit(
        &(),
        HashSuite::Sha3_256,
        geometry,
        TraceOpening::Public,
        commitment,
        transcript,
    )?;
    WhirBits::verify_opening(
        &(),
        state,
        &BitsOpening {
            geometry,
            column_point: &[F128::zero(); 8],
            row_point: &vec![F128::zero(); t],
            columns: &[F128::zero(); 256],
        },
        proof,
        transcript,
    )
}

type Recording = ScriptedTranscript<BinaryJoltTranscript, F128, Zeros>;
struct Zeros {
    native_checks: bool,
}
impl Script<F128> for Zeros {
    const UNPRICED: bool = false;
    fn draw(&mut self, values: &mut [F128]) {
        values.fill(F128::zero());
    }
    fn check_bytes(&mut self, bytes: &mut [u8]) {
        if !self.native_checks {
            bytes.fill(0);
        }
    }
}
fn recording() -> Recording {
    Recording::scripted_by(
        native_fixture(b"whir-test"),
        Zeros {
            native_checks: false,
        },
    )
}
fn native_fixture(label: &[u8]) -> BinaryJoltTranscript {
    jolt_transcript::prover_transcript::<LaneKeccak>(&jolt_transcript::protocol_tag(label), &0u64)
}
fn calls(recording: &Recording) -> Vec<String> {
    recording
        .events()
        .iter()
        .map(|event| match event {
            TranscriptEvent::Absorb(bytes) => format!("B{}", bytes.len()),
            TranscriptEvent::Squeeze(n) => format!("S{n}"),
            TranscriptEvent::Challenges(_) => "D".into(),
        })
        .collect()
}

// keep: (e) Borrowed opening verification rejects tampered leaves
#[test]
fn borrowed_opening_checks_zero_word_and_rejects_tampered_leaf() {
    for t in [2, 6, 11, 16] {
        let geometry = BitsGeometry { log_rows: t };
        let schedule = Schedule::new(geometry).unwrap();
        let (commitment, mut proof) =
            zero_fixture_transcript(&schedule, &mut native_fixture(b"whir-borrowed"));
        let request = BitsOpening {
            geometry,
            column_point: &[F128::zero(); 8],
            row_point: &vec![F128::zero(); t],
            columns: &[F128::zero(); 256],
        };
        let verify = |proof: &WhirOpeningProof| {
            let mut bytes = Vec::new();
            proof.write(&mut bytes);
            let mut transcript = native_fixture(b"whir-borrowed");
            let state = WhirBits::verify_commit(
                &(),
                HashSuite::Sha3_256,
                geometry,
                TraceOpening::Public,
                &commitment,
                &mut transcript,
            )
            .unwrap();
            WhirBits::verify_opening_bytes(state, &request, &bytes, &mut transcript)
        };
        assert_eq!(verify(&proof), Ok(()));
        let mut transcript = native_fixture(b"whir-borrowed");
        let state = WhirBits::verify_commit(
            &(),
            HashSuite::Sha3_256,
            geometry,
            TraceOpening::Public,
            &commitment,
            &mut transcript,
        )
        .unwrap();
        let empty = WhirOpeningProof {
            parameters: commitment.parameters,
            bridge_nonce: None,
            levels: Vec::new(),
            closing_rounds: Vec::new(),
            closing_nonces: Vec::new(),
        };
        assert!(WhirBits::verify_opening(&(), state, &request, &empty, &mut transcript).is_err());
        let first = &mut proof.levels[0];
        let mut lanes = first.leaves.lanes().to_vec();
        lanes[0] ^= 1;
        first.leaves = Leaves::new(lanes, first.leaves.width()).unwrap();
        assert_eq!(
            verify(&proof),
            Err(WhirError::MerkleAuthentication { level: 0 })
        );
    }
}

// keep: (d) WHIR follows the specified transcript event order
#[test]
fn transcript_literal_call_order_small_and_numeric_levels() {
    let round = "B32 B8 S8 D1";
    for (t, folds, closing, final_bytes) in [(6, 4, 3, 128), (10, 5, 6, 1024), (11, 5, 7, 2048)] {
        let expected = format!(
            "B32 B8 S8 D1 {} B{final_bytes} {}",
            vec![round; folds].join(" "),
            vec![round; closing].join(" ")
        );
        let (commitment, proof) = zero_fixture(t);
        let mut recording = recording();
        assert_eq!(check(t, &commitment, &proof, &mut recording), Ok(()));
        assert_eq!(call_order(&recording), expected, "t={t}");
    }
}

fn call_order(recording: &Recording) -> String {
    let mut compact = Vec::new();
    let mut draws = 0;
    for call in calls(recording) {
        if call == "D" {
            draws += 1;
        } else {
            if draws > 0 {
                compact.push(format!("D{draws}"));
                draws = 0;
            }
            compact.push(call);
        }
    }
    if draws > 0 {
        compact.push(format!("D{draws}"));
    }
    compact.join(" ")
}

// keep: (a) WHIR verifies zero-word openings at small geometries
#[test]
fn verifier_zero_word_supported_small_geometries() {
    for t in 1..=9 {
        let schedule = Schedule::new(BitsGeometry { log_rows: t }).unwrap();
        let (commitment, proof) =
            zero_fixture_transcript(&schedule, &mut native_fixture(b"whir-test"));
        assert_eq!(
            check(t, &commitment, &proof, &mut native_fixture(b"whir-test")),
            Ok(())
        );
    }
}

// keep: (a) Explicit schedules support a three-coordinate final fold
#[cfg(feature = "test-utils")]
#[test]
fn verifier_explicit_schedule_last_fold_three() {
    use crate::whir::params::Queries;
    let geometry = BitsGeometry { log_rows: 11 };
    let schedule = Schedule::from_levels(
        geometry,
        &[(5, 7, 8, Queries::All, None), (3, 4, 7, Queries::All, None)],
    )
    .unwrap();
    let (commitment, proof) =
        zero_fixture_transcript(&schedule, &mut native_fixture(b"whir-explicit"));
    assert_eq!(schedule.levels()[1].lanes().unwrap(), 8);
    assert_eq!(proof.levels[1].leaves.width(), 16);
    let mut transcript = native_fixture(b"whir-explicit");
    let state = WhirBits::verify_commit_with_schedule(
        geometry,
        schedule.clone(),
        &commitment,
        &mut transcript,
    )
    .unwrap();
    assert_eq!(
        WhirBits::verify_opening_with_schedule(
            schedule,
            state,
            &BitsOpening {
                geometry,
                column_point: &[F128::zero(); 8],
                row_point: &[F128::zero(); 11],
                columns: &[F128::zero(); 256],
            },
            &proof,
            &mut transcript
        ),
        Ok(())
    );
}

// keep: (e) WHIR rejects malformed requests and proofs with typed errors and preserves rejection order.
#[test]
fn request_shape_and_terminal_errors_keep_their_precedence() {
    enum Input<'a> {
        Commit(usize, &'a [OpeningElement]),
        Request(BitsOpening<'a>),
        Shape(fn(&mut WhirOpeningProof)),
        Opening(usize, fn(&mut WhirCommitment, &mut WhirOpeningProof)),
    }

    let geometry = BitsGeometry { log_rows: 6 };
    let (commitment, proof) = zero_fixture(geometry.log_rows);
    let request = BitsOpening {
        geometry,
        column_point: &[F128::zero(); 8],
        row_point: &[F128::zero(); 6],
        columns: &[F128::zero(); 256],
    };
    let trace_schedule = Schedule::new(BitsGeometry { log_rows: 22 }).unwrap();
    let shape = |part, expected, actual| WhirError::Shape {
        part,
        expected,
        actual,
    };
    for (name, input, expected) in [
        (
            "log_rows 0",
            Input::Commit(0, &commitment.samples),
            WhirError::UnsupportedGeometry { log_rows: 0 },
        ),
        (
            "log_rows 33",
            Input::Commit(33, &commitment.samples),
            WhirError::UnsupportedGeometry { log_rows: 33 },
        ),
        (
            "31 commit samples",
            Input::Commit(6, &[OpeningElement::zero(); 31]),
            shape(WhirPart::CommitSamples, 0, 31),
        ),
        (
            "opening geometry",
            Input::Request(BitsOpening {
                geometry: BitsGeometry { log_rows: 7 },
                row_point: &[F128::zero(); 7],
                ..request
            }),
            WhirError::GeometryMismatch {
                expected: BitsGeometry { log_rows: 6 },
                actual: BitsGeometry { log_rows: 7 },
            },
        ),
        (
            "column point",
            Input::Request(BitsOpening {
                column_point: &[F128::zero(); 7],
                ..request
            }),
            shape(WhirPart::ColumnPoint, 8, 7),
        ),
        (
            "row point",
            Input::Request(BitsOpening {
                row_point: &[F128::zero(); 5],
                ..request
            }),
            shape(WhirPart::RowPoint, 6, 5),
        ),
        (
            "columns",
            Input::Request(BitsOpening {
                columns: &[F128::zero(); 255],
                ..request
            }),
            shape(WhirPart::Columns, 256, 255),
        ),
        (
            "level count",
            Input::Shape(|proof| proof.levels.clear()),
            shape(WhirPart::Levels, 1, 0),
        ),
        (
            "fold round count",
            Input::Shape(|proof| {
                let _ = proof.levels[0].rounds.pop();
            }),
            shape(WhirPart::Rounds, 4, 3),
        ),
        (
            "final value count",
            Input::Shape(|proof| {
                proof.levels[0].message = WhirLevelMessage::Final {
                    values: vec![OpeningElement::zero(); 7],
                    overflow: vec![],
                };
            }),
            shape(WhirPart::FinalValues, 8, 7),
        ),
        (
            "leaf width",
            Input::Shape(|proof| {
                let leaves = &proof.levels[0].leaves;
                proof.levels[0].leaves =
                    Leaves::new(leaves.lanes()[..31 * leaves.len()].to_vec(), 31).unwrap();
            }),
            shape(WhirPart::Leaves, 256, 248),
        ),
        (
            "closing round count",
            Input::Shape(|proof| {
                let _ = proof.closing_rounds.pop();
            }),
            shape(WhirPart::Rounds, 3, 2),
        ),
        (
            "last level rounds before bad leaf",
            Input::Opening(22, |_, proof| {
                let leaves = &proof.levels[0].leaves;
                let mut lanes = leaves.lanes().to_vec();
                lanes[0] = 1;
                proof.levels[0].leaves = Leaves::new(lanes, leaves.width()).unwrap();
                proof.levels[1].rounds.clear();
            }),
            shape(WhirPart::Rounds, trace_schedule.levels()[1].k, 0),
        ),
        (
            "Merkle authentication",
            Input::Opening(6, |commitment, _| commitment.root[0] ^= 1),
            WhirError::MerkleAuthentication { level: 0 },
        ),
        (
            "extra commit sample",
            Input::Opening(6, |commitment, _| {
                commitment.samples.push(OpeningElement::one());
            }),
            shape(WhirPart::CommitSamples, 0, 1),
        ),
        (
            "final code mismatch",
            Input::Opening(6, |_, proof| {
                if let WhirLevelMessage::Final { values, .. } = &mut proof.levels[0].message {
                    values[0] = OpeningElement::one();
                }
            }),
            WhirError::FinalCodeMismatch { position: 0 },
        ),
        (
            "closing identity mismatch",
            Input::Opening(6, |_, proof| {
                proof.closing_rounds.last_mut().unwrap()[0] = OpeningElement::one();
            }),
            WhirError::ClosingIdentityMismatch,
        ),
    ] {
        let mut transcript = recording();
        let result = match input {
            Input::Commit(log_rows, samples) => WhirBits::verify_commit(
                &(),
                HashSuite::Sha3_256,
                BitsGeometry { log_rows },
                TraceOpening::Public,
                &WhirCommitment {
                    samples: samples.to_vec(),
                    ..commitment
                },
                &mut transcript,
            )
            .map(|_| ()),
            Input::Request(request) => {
                let state = WhirBits::verify_commit(
                    &(),
                    HashSuite::Sha3_256,
                    geometry,
                    TraceOpening::Public,
                    &commitment,
                    &mut transcript,
                );
                assert!(
                    state.is_ok(),
                    "{name}: commit failed: {:?}",
                    state.as_ref().err()
                );
                let before = calls(&transcript).len();
                let result = WhirBits::verify_opening(
                    &(),
                    state.unwrap(),
                    &request,
                    &proof,
                    &mut transcript,
                );
                assert_eq!(
                    calls(&transcript).len(),
                    before,
                    "{name}: transcript changed"
                );
                result
            }
            Input::Shape(change) => {
                let mut proof = proof.clone();
                change(&mut proof);
                let result = check(6, &commitment, &proof, &mut transcript);
                assert_eq!(
                    calls(&transcript).last().map(String::as_str),
                    Some("B32"),
                    "{name}: last transcript call"
                );
                result
            }
            Input::Opening(log_rows, change) => {
                let (mut commitment, mut proof) = if log_rows == 6 {
                    (commitment.clone(), proof.clone())
                } else {
                    zero_fixture_schedule(&trace_schedule)
                };
                change(&mut commitment, &mut proof);
                check(log_rows, &commitment, &proof, &mut transcript)
            }
        };
        assert_eq!(result, Err(expected), "{name}");
    }
}

// keep: (e) Opening verification rejects incorrect full and sampled query counts
#[test]
fn verifier_all_position_counts_and_numeric_counts() {
    for t in [1, 6, 10, 14] {
        let (commitment, proof) = zero_fixture(t);
        let expected = proof.levels[0].leaves.len();
        for append in [false, true] {
            let mut altered = proof.clone();
            let width = altered.levels[0].leaves.width();
            let mut lanes = altered.levels[0].leaves.lanes().to_vec();
            if append {
                lanes.extend_from_within(..width);
            } else {
                lanes.truncate(lanes.len() - width);
            }
            altered.levels[0].leaves = Leaves::new(lanes, width).unwrap();
            assert_eq!(
                check(t, &commitment, &altered, &mut recording()),
                Err(WhirError::CountMismatch {
                    level: 0,
                    part: WhirPart::Leaves,
                    expected,
                    actual: if append { expected + 1 } else { expected - 1 }
                })
            );
        }
        let mut altered = proof.clone();
        altered.levels[0].digests.push([0; 4]);
        assert_eq!(
            check(t, &commitment, &altered, &mut recording()),
            Err(WhirError::CountMismatch {
                level: 0,
                part: WhirPart::Digests,
                expected: proof.levels[0].digests.len(),
                actual: proof.levels[0].digests.len() + 1
            })
        );
        if t == 14 {
            altered.levels[0]
                .digests
                .truncate(proof.levels[0].digests.len() - 1);
            assert_eq!(
                check(t, &commitment, &altered, &mut recording()),
                Err(WhirError::CountMismatch {
                    level: 0,
                    part: WhirPart::Digests,
                    expected: proof.levels[0].digests.len(),
                    actual: proof.levels[0].digests.len() - 1
                })
            );
        }
    }
}

// keep: (e) Verifier rejects a terminal codeword inconsistent with folded leaves
#[test]
fn final_message_mismatch_rejects_at_the_trace_final_shape() {
    use crate::whir::code::DomainTable;
    let t = 22;
    let schedule = Schedule::new(BitsGeometry { log_rows: t }).unwrap();
    let last = schedule.levels().last().unwrap();
    let message: Vec<_> = (0..1u128 << last.c)
        .map(|w| F128::from_raw((w + 7).rotate_left(89) ^ (w * 0x243f_6a88 + 1)))
        .collect();
    let (commitment, proof, positions) =
        word_fixture(&schedule, &message, &mut native_fixture(b"whir-final"));
    assert_eq!(positions.len(), proof.levels.last().unwrap().leaves.len());
    // The code by `Ŵ_l` from the prover's table; every leaf is zero.
    let table = DomainTable::<F128>::new(last.c, last.d).unwrap();
    let code = |x: usize| {
        message
            .iter()
            .enumerate()
            .map(|(w, f)| {
                (0..last.c)
                    .filter(|l| (w >> l) & 1 != 0)
                    .fold(*f, |product, l| product * table.w_hat(l, x as u32))
            })
            .sum::<F128>()
    };
    let position = *positions
        .iter()
        .find(|&&x| code(x) != F128::zero())
        .unwrap();
    assert_eq!(
        check(t, &commitment, &proof, &mut native_fixture(b"whir-final")),
        Err(WhirError::FinalCodeMismatch { position })
    );
}

// keep: (e) Invalid opening nonces fail before their challenge draws
#[test]
fn every_opening_nonce_has_a_typed_first_fault_and_stops_before_challenge() {
    let schedule = Schedule::new(BitsGeometry { log_rows: 22 }).unwrap();
    let (commitment, original) = zero_fixture_schedule(&schedule);
    let sites = [
        (
            WhirPhase::Bridge,
            0,
            0,
            schedule.parameters().bridge_grind_bits.unwrap(),
        ),
        (
            WhirPhase::Fold,
            0,
            0,
            schedule.levels()[0].fold_grind_bits[0].unwrap(),
        ),
        (
            WhirPhase::Positions,
            0,
            0,
            schedule.levels()[0].grind_bits.unwrap(),
        ),
        (
            WhirPhase::Batch,
            1,
            0,
            schedule.levels()[0].next_batch_grind_bits.unwrap(),
        ),
        (
            WhirPhase::Closing,
            schedule.levels().len(),
            0,
            schedule.parameters().closing_grind_bits[0].unwrap(),
        ),
    ];
    for (phase, level, round, bits) in sites {
        for malformed in [None, Some(bits.nonce_bound() as u32)] {
            let mut proof = original.clone();
            match phase {
                WhirPhase::Bridge => proof.bridge_nonce = malformed,
                WhirPhase::Fold => proof.levels[level].round_nonces[round] = malformed,
                WhirPhase::Positions => proof.levels[level].nonce = malformed,
                WhirPhase::Batch => proof.levels[level].batch_nonce = malformed,
                WhirPhase::Closing => proof.closing_nonces[round] = malformed,
            }
            let mut transcript = Recording::scripted_by(
                native_fixture(b"whir-test"),
                Zeros {
                    native_checks: true,
                },
            );
            assert_eq!(
                check(22, &commitment, &proof, &mut transcript),
                Err(WhirError::NonceShape {
                    phase,
                    level,
                    round
                })
            );
            // Only the commitment events: the root, two sample points and
            // their answers.
            assert_eq!(calls(&transcript), ["B32", "D", "D", "B32"]);
        }
        let invalid = 1;
        let mut proof = original.clone();
        match phase {
            WhirPhase::Bridge => proof.bridge_nonce = Some(invalid),
            WhirPhase::Fold => proof.levels[level].round_nonces[round] = Some(invalid),
            WhirPhase::Positions => proof.levels[level].nonce = Some(invalid),
            WhirPhase::Batch => proof.levels[level].batch_nonce = Some(invalid),
            WhirPhase::Closing => proof.closing_nonces[round] = Some(invalid),
        }
        let expected = WhirError::PhaseProofOfWork {
            phase,
            level,
            round,
        };
        for candidate in invalid..bits.nonce_bound() as u32 {
            match phase {
                WhirPhase::Bridge => proof.bridge_nonce = Some(candidate),
                WhirPhase::Fold => proof.levels[level].round_nonces[round] = Some(candidate),
                WhirPhase::Positions => proof.levels[level].nonce = Some(candidate),
                WhirPhase::Batch => proof.levels[level].batch_nonce = Some(candidate),
                WhirPhase::Closing => proof.closing_nonces[round] = Some(candidate),
            }
            let mut transcript = Recording::scripted_by(
                native_fixture(b"whir-test"),
                Zeros {
                    native_checks: true,
                },
            );
            if check(22, &commitment, &proof, &mut transcript) == Err(expected.clone()) {
                break;
            }
        }
        let mut transcript = Recording::scripted_by(
            native_fixture(b"whir-test"),
            Zeros {
                native_checks: true,
            },
        );
        assert_eq!(
            check(22, &commitment, &proof, &mut transcript),
            Err(WhirError::PhaseProofOfWork {
                phase,
                level,
                round
            })
        );
        assert_eq!(calls(&transcript).last().unwrap(), "S8");
    }
}

// keep: (e) Verifier handles corrupt proof bytes without panicking
#[test]
fn verifier_random_strings_and_every_single_byte_mutation_do_not_panic() {
    let geometry = BitsGeometry { log_rows: 6 };
    let (commitment, proof) = zero_fixture(6);
    let mut bytes = Vec::new();
    proof.write(&mut bytes);
    let read = |bytes: &[u8]| {
        WhirOpeningProof::read_with_parameters(bytes, geometry, commitment.parameters)
    };
    assert_eq!(read(&bytes).as_ref(), Some(&proof));
    for index in 0..bytes.len() {
        for difference in 1..=u8::MAX {
            bytes[index] ^= difference;
            if let Some(parsed) = read(&bytes) {
                let _result = check(6, &commitment, &parsed, &mut native_fixture(b"whir-test"));
            }
            bytes[index] ^= difference;
        }
    }
    let mut bytes = Vec::new();
    commitment.write(&mut bytes);
    assert_eq!(
        WhirCommitment::read(&bytes, geometry).as_ref(),
        Some(&commitment)
    );
    for index in 0..bytes.len() {
        for difference in 1..=u8::MAX {
            bytes[index] ^= difference;
            let parsed = WhirCommitment::read(&bytes, geometry);
            assert_eq!(
                parsed.as_ref().map(|c| c.parameters) == Some(commitment.parameters),
                index >= 2
            );
            if let Some(parsed) = parsed {
                let _result = check(6, &parsed, &proof, &mut native_fixture(b"whir-test"));
            }
            bytes[index] ^= difference;
        }
    }
    let mut seed = 0x832b_6cdd_fcf7_96e1u64;
    for i in 0..10_000 {
        let mut raw = vec![0; i % 1024];
        for byte in &mut raw {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            *byte = seed as u8;
        }
        let _opening = WhirOpeningProof::read(&raw, geometry);
        let candidate = WhirCommitment::read(&raw, geometry).unwrap_or_else(|| WhirCommitment {
            parameters: Default::default(),
            root: [0; 32],
            samples: vec![],
        });
        let mut transcript = native_fixture(b"whir-random");
        let result = WhirBits::verify_commit(
            &(),
            HashSuite::Sha3_256,
            geometry,
            TraceOpening::Public,
            &candidate,
            &mut transcript,
        );
        if let Ok(state) = result {
            let candidate =
                WhirOpeningProof::read(&raw, geometry).unwrap_or_else(|| WhirOpeningProof {
                    parameters: Default::default(),
                    bridge_nonce: None,
                    levels: vec![],
                    closing_rounds: vec![],
                    closing_nonces: vec![],
                });
            let _result = WhirBits::verify_opening(
                &(),
                state,
                &BitsOpening {
                    geometry,
                    column_point: &[F128::zero(); 8],
                    row_point: &[F128::zero(); 6],
                    columns: &[F128::zero(); 256],
                },
                &candidate,
                &mut transcript,
            );
        } else {
            let _result = check(
                6,
                &commitment,
                &WhirOpeningProof {
                    parameters: Default::default(),
                    bridge_nonce: None,
                    levels: vec![],
                    closing_rounds: vec![],
                    closing_nonces: vec![],
                },
                &mut transcript,
            );
        }
    }
}

// keep: (e) Terminal evaluation checks table and point dimensions
#[test]
fn final_evaluation_is_the_multilinear_extension_of_its_table() {
    let element = |i: u128| F128::from_raw(i.rotate_left(77) ^ (3 * i + 5));
    for n in 0..=7usize {
        for len in [0, 1, (1usize << n) - 1, 1 << n] {
            let values: Vec<_> = (0..len as u128).map(element).collect();
            for vertex in 0..1usize << n {
                let point: Vec<_> = (0..n)
                    .map(|i| F128::from_raw(((vertex >> i) & 1) as u128))
                    .collect();
                assert_eq!(
                    evaluate(&values, &point).unwrap(),
                    values.get(vertex).copied().unwrap_or_else(F128::zero)
                );
            }
            let point: Vec<_> = (0..n as u128).map(|i| element(100 + i)).collect();
            for i in 0..n {
                let at = |x: F128| {
                    let mut moved = point.clone();
                    moved[i] = x;
                    evaluate(&values, &moved).unwrap()
                };
                let (zero, one) = (at(F128::zero()), at(F128::one()));
                assert_eq!(at(point[i]), zero + point[i] * (one - zero));
            }
        }
    }
    assert_eq!(
        evaluate(&[F128::one(); 3], &[F128::zero()]),
        Err(WhirError::Shape {
            part: WhirPart::FinalValues,
            expected: 1,
            actual: 2
        })
    );
    let wide = |n| vec![F128::zero(); n];
    assert_eq!(
        evaluate(&[F128::one()], &wide(65)),
        Err(WhirError::Shape {
            part: WhirPart::FinalValues,
            expected: 65,
            actual: 0
        })
    );
    assert_eq!(evaluate(&[], &wide(65)), Ok(F128::zero()));
    assert_eq!(evaluate(&[F128::one()], &wide(64)), Ok(F128::one()));
}
