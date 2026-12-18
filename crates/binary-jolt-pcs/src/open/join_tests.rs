#![expect(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    reason = "tests inspect admitted shapes and assert protocol failures"
)]
use binary_jolt_arith::Configuration;
use binary_jolt_transcript::ScriptedLaneInspection;

use super::test_support::{assert_stock_replay, Claim, Recorded, RecordedExt};
use super::*;
use binary_jolt_verifier::whir::params::{
    LevelKind, OracleContext, Schedule, TraceContext, TraceOpening, OOD_SAMPLES,
};
use binary_jolt_verifier::{
    commitment::{
        BitsCommitmentScheme, BitsGeometry, BitsWire, CommittedInput, FaceClaim, StaticGeometry,
    },
    whir::{
        join::{CommittedOpeningProof, EntranceProof, JoinContext, JoinProof},
        join_schedule::Selection,
        params::ParameterSet,
        wire::WhirCommitment,
        WhirBits, WhirStaticState, WhirVerifierState,
    },
};
use jolt_field::One;
use jolt_transcript::FieldTranscript;
use sha3::{Digest as _, Sha3_256};

const LABEL: &[u8] = b"slice-join";

type SelectClaim = fn(&mut Fixture) -> &mut Claim;

fn rows(log_rows: usize, seed: u64, step: u64, turn: usize) -> Vec<[u64; 4]> {
    (0..1u64 << log_rows)
        .map(|z| {
            std::array::from_fn(|i| ((z + seed) * (i as u64 + step)).rotate_left((turn * i) as u32))
        })
        .collect()
}

/// The honest claim over the first `2^dimension` of `rows` at a point `seed` fixes.
fn claim(rows: &[[u64; 4]], dimension: usize, seed: u128) -> Claim {
    let point = |seed: u128, len: usize, turn: u32| {
        (0..len)
            .map(|i| F128::from_raw((seed + i as u128).rotate_left(turn)))
            .collect()
    };
    Claim::new(rows, point(seed, dimension, 43), point(seed + 19, 8, 79))
}

pub(crate) struct Fixture {
    pub(crate) parameters: ParameterSet,
    pub(crate) geometry: BitsGeometry,
    pub(crate) static_geometry: StaticGeometry,
    pub(crate) rows: Arc<[[u64; 4]]>,
    pub(crate) statics: StaticProverState,
    pub(super) key: WhirCommitment,
    pub(super) trace: Claim,
    pub(super) bytecode: Claim,
    pub(super) image: Claim,
}
impl Fixture {
    pub(crate) fn new(t: usize, bs: usize) -> Self {
        Self::with_parameters(t, bs, ParameterSet::default())
    }
    pub(crate) fn with_parameters(t: usize, bs: usize, parameters: ParameterSet) -> Self {
        let geometry = BitsGeometry { log_rows: t };
        let static_geometry = StaticGeometry::new(bs - 1, 2).unwrap();
        let rows: Arc<[[u64; 4]]> = rows(t, 97, 1, 11).into();
        let static_rows = Arc::new(self::rows(bs, 13, 3, 7));
        let trace = claim(&rows, t, 11);
        let bytecode = claim(&static_rows, bs - 1, 37);
        let image = claim(&static_rows[static_geometry.rows_per_face()..], 0, 97);
        let (key, statics) = crate::commit::commit_static(
            static_geometry,
            &static_rows,
            &mut Recorded::new(b"slice-static"),
        )
        .unwrap();
        Self {
            parameters,
            geometry,
            static_geometry,
            rows,
            statics,
            key,
            trace,
            bytecode,
            image,
        }
    }
    pub(crate) fn opening(&self) -> BitsOpening<'_> {
        self.trace.opening()
    }
    pub(crate) fn static_opening(&self) -> StaticOpening<'_> {
        StaticOpening {
            geometry: self.static_geometry,
            bytecode: self.bytecode.face(),
            image: Some(self.image.face()),
        }
    }
    /// The committed-mode opening beside this fixture's static table.
    pub(crate) fn committed(&self) -> TraceOpening {
        TraceOpening::new(Some(self.static_geometry))
    }
    pub(crate) fn context(&self) -> JoinContext {
        JoinContext {
            geometry: self.geometry,
            static_geometry: self.static_geometry,
            parameters: self.parameters,
        }
    }
    pub(crate) fn selection(&self) -> Selection {
        Selection::Join(
            Selection::force_join(self.geometry, self.static_geometry, self.parameters)
                .unwrap()
                .unwrap(),
        )
    }
    pub(crate) fn commit(&self) -> (WhirCommitment, ProverState, Recorded) {
        let mut transcript = Recorded::new(LABEL);
        let (commitment, state) = crate::commit::commit_with_parameters(
            self.geometry,
            self.parameters,
            self.committed(),
            &self.rows,
            &mut transcript,
        )
        .unwrap();
        (commitment, state, transcript)
    }
    pub(crate) fn open(
        &self,
        state: ProverState,
        selection: Selection,
        transcript: &mut Recorded,
    ) -> Result<CommittedOpeningProof, WhirError> {
        open_committed_with_selection(
            state,
            &self.statics,
            &self.opening(),
            &self.static_opening(),
            selection,
            transcript,
        )
    }
    pub(crate) fn prove(
        &self,
        selection: Selection,
    ) -> (WhirCommitment, CommittedOpeningProof, Recorded) {
        let (commitment, state, mut transcript) = self.commit();
        let proof = self.open(state, selection, &mut transcript).unwrap();
        (commitment, proof, transcript)
    }
    /// The standalone bytes of `proof` under an explicit format.
    pub(crate) fn wire(&self, proof: &CommittedOpeningProof, selection: &Selection) -> Vec<u8> {
        let mut bytes = Vec::new();
        proof
            .write_with_selection(&mut bytes, self.context(), Configuration::RV64I, selection)
            .unwrap();
        bytes
    }
    pub(crate) fn static_state(&self) -> WhirStaticState {
        WhirBits::verify_static_commit(
            &(),
            HashSuite::Sha3_256,
            self.static_geometry,
            &self.key,
            &mut Recorded::new(b"slice-static"),
        )
        .unwrap()
    }
    fn verify_commit<T: FieldTranscript<F128>>(
        &self,
        commitment: &WhirCommitment,
        transcript: &mut T,
    ) -> Result<WhirVerifierState, WhirError> {
        WhirBits::verify_commit(
            &(),
            HashSuite::Sha3_256,
            self.geometry,
            self.committed(),
            commitment,
            transcript,
        )
    }
    /// Verifies `proof` of `statics` under an explicit format.
    fn verify_selected<T: FieldTranscript<F128>>(
        &self,
        state: WhirVerifierState,
        statics: &StaticOpening<'_>,
        proof: &CommittedOpeningProof,
        selection: Selection,
        transcript: &mut T,
    ) -> Result<(), WhirError> {
        WhirBits::verify_committed_with_selection(
            state,
            &self.static_state(),
            &self.opening(),
            statics,
            proof,
            (selection, None),
            transcript,
        )
    }
    pub(crate) fn verify(
        &self,
        commitment: &WhirCommitment,
        proof: &CommittedOpeningProof,
        selection: Option<Selection>,
    ) -> Result<Recorded, WhirError> {
        let mut transcript = Recorded::new(LABEL);
        let state = self.verify_commit(commitment, &mut transcript)?;
        let statics = self.static_opening();
        if let Some(selection) = selection {
            self.verify_selected(state, &statics, proof, selection, &mut transcript)?;
        } else {
            WhirBits::verify_committed(
                state,
                &self.static_state(),
                &self.opening(),
                &statics,
                CommittedInput::Owned(proof),
                &mut transcript,
            )?;
        }
        Ok(transcript)
    }
}

/// The fixture of the first production geometry and parameter set `select` accepts.
fn production_fixture(select: impl Fn(JoinContext) -> bool) -> Fixture {
    let (t, bs, parameters) = (6..=19)
        .flat_map(|t| (2..=17).map(move |bs| (t, bs)))
        .flat_map(|(t, bs)| (1..=6).map(move |id| (t, bs, ParameterSet::new(id).unwrap())))
        .find(|&(t, bs, parameters)| {
            select(JoinContext {
                geometry: BitsGeometry { log_rows: t },
                static_geometry: StaticGeometry::new(bs - 1, 2).unwrap(),
                parameters,
            })
        })
        .expect("the generated schedules cover the requested opening");
    Fixture::with_parameters(t, bs, parameters)
}

/// Select a bounded production join from the owner-generated schedules.
/// The two callers cover a continued entrance and a level-zero entrance.
pub(crate) fn production_join_fixture(nonterminal: bool) -> Fixture {
    production_fixture(|context| {
        let selection = Selection::new(
            context.geometry,
            context.static_geometry,
            context.parameters,
        );
        matches!(selection, Ok(Selection::Join(join)) if (join.trace_count > 1) == nonterminal)
    })
}

/// The trace entrance of `proof` for source 0 and its static entrance for source 1.
fn entrance(proof: &mut JoinProof, source: usize) -> &mut EntranceProof {
    if source == 0 {
        &mut proof.trace
    } else {
        &mut proof.statics
    }
}

/// Standalone PCS encodings retain the four-byte vector and section lengths.
fn committed_wire_bytes(proof: &CommittedOpeningProof) -> usize {
    fn nonce(value: Option<u32>) -> usize {
        8 * usize::from(value.is_some())
    }
    fn authentication(leaves: &Leaves, digests: &[[u64; 4]]) -> usize {
        8 + 8 * leaves.lanes().len() + 32 * digests.len()
    }
    fn level(proof: &WhirLevelProof) -> usize {
        let message = match &proof.message {
            WhirLevelMessage::Intermediate {
                overflow, values, ..
            } => 32 + 16 * (overflow.len() + values.len()),
            WhirLevelMessage::Final { values, overflow } => 16 * (values.len() + overflow.len()),
        };
        message
            + 16 * proof.rounds.iter().map(|r| r.values().len()).sum::<usize>()
            + proof.round_nonces.iter().copied().map(nonce).sum::<usize>()
            + nonce(proof.batch_nonce)
            + nonce(proof.nonce)
            + authentication(&proof.leaves, &proof.digests)
    }
    fn opening(proof: &WhirOpeningProof) -> usize {
        nonce(proof.bridge_nonce)
            + proof.levels.iter().map(level).sum::<usize>()
            + 32 * proof.closing_rounds.len()
            + proof
                .closing_nonces
                .iter()
                .copied()
                .map(nonce)
                .sum::<usize>()
    }
    fn entrance(proof: &EntranceProof) -> usize {
        proof.prefix.iter().map(level).sum::<usize>()
            + 16 * (proof.rounds.iter().map(|r| r.values().len()).sum::<usize>()
                + proof.overflow.len())
            + proof.round_nonces.iter().copied().map(nonce).sum::<usize>()
            + nonce(proof.batch_nonce)
            + authentication(&proof.leaves, &proof.digests)
    }
    match proof {
        CommittedOpeningProof::TwoRecursions { trace, statics } => {
            8 + opening(trace) + opening(statics)
        }
        CommittedOpeningProof::Joined(proof) => {
            36 + nonce(proof.bridge_nonce)
                + entrance(&proof.trace)
                + entrance(&proof.statics)
                + 16 * proof.samples.len()
                + nonce(proof.position_nonce)
                + nonce(proof.batch_nonce)
                + opening(&proof.tail)
        }
    }
}

/// Both formats open one commitment, and each verifies and decodes when it is
/// named. The committed selection admits only the format it selects.
// keep: (e) verifier and decoder reject the unselected proof format
#[test]
fn joined_and_two_recursions_complete_and_selection_is_enforced() {
    for t in [6, 8, 10] {
        let fixture = Fixture::new(t, 3);
        let (shared, _, _) = fixture.commit();
        for selection in [fixture.selection(), Selection::TwoRecursions] {
            let (commitment, proof, prover) = fixture.prove(selection.clone());
            assert_eq!(commitment, shared);
            let verifier = fixture
                .verify(&commitment, &proof, Some(selection.clone()))
                .unwrap();
            assert_eq!(prover.events(), verifier.events());
            assert_eq!(prover.state(), verifier.state());
            assert_stock_replay(LABEL, &prover);
            let bytes = fixture.wire(&proof, &selection);
            assert_eq!(
                CommittedOpeningProof::read_with_selection(
                    &bytes,
                    fixture.context(),
                    Configuration::RV64I,
                    &selection
                ),
                Some(proof.clone())
            );
            let (committed, _) = Selection::committed(fixture.context()).unwrap();
            if selection != committed {
                assert_eq!(
                    fixture.verify(&commitment, &proof, None).err(),
                    Some(WhirError::JoinFormatMismatch)
                );
                assert!(CommittedOpeningProof::read(
                    &bytes,
                    fixture.context(),
                    Configuration::RV64I
                )
                .is_none());
            } else {
                let _ = fixture.verify(&commitment, &proof, None).unwrap();
            }
            assert_eq!(bytes.len(), committed_wire_bytes(&proof));
        }
    }
}

// keep: (d) pin the standalone committed opening bytes for both selection branches
#[test]
fn committed_opening_wire_fingerprints() {
    let fixture = Fixture::new(6, 3);
    let fingerprints: [[u8; 32]; 2] =
        [fixture.selection(), Selection::TwoRecursions].map(|selection| {
            let (_, proof, _) = fixture.prove(selection.clone());
            Sha3_256::digest(fixture.wire(&proof, &selection)).into()
        });
    assert_eq!(
        fingerprints,
        [
            [
                179, 68, 62, 88, 7, 56, 138, 79, 32, 36, 208, 35, 255, 46, 235, 98, 128, 216, 115,
                180, 218, 216, 179, 59, 146, 179, 41, 50, 111, 232, 187, 134
            ],
            [
                29, 186, 86, 90, 207, 131, 235, 209, 95, 124, 162, 16, 27, 116, 148, 249, 247, 213,
                150, 50, 201, 223, 173, 23, 22, 109, 58, 164, 185, 82, 104, 159
            ]
        ]
    );
}

// keep: (e) verifier rejects modified join partials and static faces
#[test]
fn joined_partials_and_every_static_face_value_are_bound() {
    let mut fixture = Fixture::new(6, 3);
    let (commitment, proof, _) = fixture.prove(fixture.selection());
    let claims: [SelectClaim; 3] = [|f| &mut f.trace, |f| &mut f.bytecode, |f| &mut f.image];
    for column in 0..256 {
        for (face, claim) in claims.into_iter().enumerate() {
            claim(&mut fixture).values[column] += F128::one();
            let verdict = fixture.verify(&commitment, &proof, Some(fixture.selection()));
            assert!(verdict.is_err(), "claim {face} column {column}");
            claim(&mut fixture).values[column] += F128::one();
        }
    }
}

// keep: (e) verifier binds join authentication and transcript order
#[test]
fn joined_authentication_roots_nonces_coefficients_and_prefix_order_are_bound() {
    let fixture = Fixture::new(14, 10);
    let (commitment, proof, _) = fixture.prove(fixture.selection());
    let CommittedOpeningProof::Joined(original) = &proof else {
        panic!("join expected")
    };
    let reject = |change: &dyn Fn(&mut JoinProof)| {
        let mut changed = original.clone();
        change(&mut changed);
        let changed = CommittedOpeningProof::Joined(changed);
        assert!(fixture
            .verify(&commitment, &changed, Some(fixture.selection()))
            .is_err());
    };
    reject(&|proof| proof.h_root[0] ^= 1);
    reject(&|proof| std::mem::swap(&mut proof.trace, &mut proof.statics));
    for site in 0..4 {
        reject(&|proof| {
            let nonce = match site {
                0 => &mut proof.bridge_nonce,
                1 => &mut proof.position_nonce,
                2 => &mut proof.batch_nonce,
                _ => proof.tail.closing_nonces.last_mut().unwrap(),
            };
            *nonce = Some(u32::MAX);
        });
    }
    for (source, honest) in [&original.trace, &original.statics].into_iter().enumerate() {
        assert_ne!(honest.digests, [] as [[u64; 4]; 0]);
        for index in 0..honest.leaves.lanes().len() {
            reject(&|proof| {
                let leaves = &mut entrance(proof, source).leaves;
                let mut lanes = leaves.lanes().to_vec();
                lanes[index] ^= 1;
                *leaves = Leaves::new(lanes, leaves.width()).unwrap();
            });
        }
        for index in 0..honest.digests.len() {
            reject(&|proof| entrance(proof, source).digests[index][0] ^= 1);
        }
    }
    let WhirLevelMessage::Final { values, .. } = &original.tail.levels.last().unwrap().message
    else {
        panic!("final expected")
    };
    for index in 0..values.len() {
        reject(&|proof| {
            let WhirLevelMessage::Final { values, .. } =
                &mut proof.tail.levels.last_mut().unwrap().message
            else {
                panic!("final expected")
            };
            values[index] += F128::one();
        });
    }
}

// keep: (d) production join wire round-trip with a nonterminal trace prefix
#[test]
fn production_selected_join_roundtrips_with_a_nonterminal_trace_prefix() {
    let fixture = production_join_fixture(true);
    let (selection, _) = Selection::committed(fixture.context()).unwrap();
    let (commitment, proof, prover) = fixture.prove(selection);
    let mut bytes = Vec::new();
    proof
        .write(&mut bytes, fixture.context(), Configuration::RV64I)
        .unwrap();
    let decoded =
        CommittedOpeningProof::read(&bytes, fixture.context(), Configuration::RV64I).unwrap();
    assert_eq!(decoded, proof);
    let verifier = fixture.verify(&commitment, &decoded, None).unwrap();
    assert_eq!(prover.events(), verifier.events());
    assert_eq!(prover.state(), verifier.state());
}

/// A proof opened on another compatible source schedule does not verify
/// against the source selected for the committed opening.
// keep: (e) verifier rejects proofs under a different schedule
#[test]
fn a_proof_on_another_schedule_than_its_source_is_rejected() {
    let own = |context: JoinContext| {
        Schedule::nonterminal_trace(context.geometry, context.parameters).unwrap()
    };
    let fixture = production_fixture(|context| {
        matches!(
            Selection::committed(context),
            Ok((Selection::TwoRecursions, source)) if own(context) != source
        )
    });
    let (commitment, proof, _) = fixture.prove(Selection::TwoRecursions);
    assert!(fixture.verify(&commitment, &proof, None).is_ok());

    let (same, mut state, mut transcript) = fixture.commit();
    assert_eq!(same, commitment);
    state.core.context = OracleContext::Geometry(own(fixture.context()));
    let forged = fixture
        .open(state, Selection::TwoRecursions, &mut transcript)
        .unwrap();
    assert_ne!(forged, proof);
    assert!(fixture.verify(&commitment, &forged, None).is_err());
}

// keep: (e) verifier rejects a spurious second static face
#[test]
fn one_face_static_claim_verifies_in_join_and_two_recursions_and_rejects_extra_face() {
    let fixture = Fixture::new(6, 3);
    for selection in [fixture.selection(), Selection::TwoRecursions] {
        let request = StaticOpening {
            image: None,
            ..fixture.static_opening()
        };
        let (commitment, state, mut transcript) = fixture.commit();
        let proof = open_committed_with_selection(
            state,
            &fixture.statics,
            &fixture.opening(),
            &request,
            selection.clone(),
            &mut transcript,
        )
        .unwrap();
        let verify = |request: &StaticOpening<'_>| {
            let mut transcript = Recorded::new(LABEL);
            let state = fixture.verify_commit(&commitment, &mut transcript)?;
            let selection = selection.clone();
            fixture.verify_selected(state, request, &proof, selection, &mut transcript)?;
            Ok::<_, WhirError>(transcript)
        };
        assert_eq!(verify(&request).unwrap().state(), transcript.state());
        assert!(verify(&fixture.static_opening()).is_err());
        let mut wrong = fixture.bytecode.values.clone();
        wrong[0] += F128::one();
        assert!(verify(&StaticOpening {
            bytecode: FaceClaim {
                columns: &wrong,
                ..request.bytecode
            },
            ..request
        })
        .is_err());
    }
}

/// A trace commitment carries the commit samples of the schedule it is opened
/// on. Committed mode opens a source with the public schedule's level 0, so at a
/// Johnson level 0 both modes carry two samples, for every parameter set; each
/// side refuses a commitment whose sample count or schedule differs from that
/// opening's.
// keep: (e) verifier rejects modified committed samples
#[test]
fn commit_samples_follow_the_opening_schedule() {
    let public = TraceOpening::Public;
    let wire = |commitment: &WhirCommitment| {
        let mut bytes = Vec::new();
        commitment.write(&mut bytes);
        bytes
    };
    let samples = |expected, actual| WhirError::Shape {
        part: WhirPart::CommitSamples,
        expected,
        actual,
    };
    for id in 1..=6 {
        let parameters = ParameterSet::new(id).unwrap();
        let fixture = Fixture::with_parameters(12, 3, parameters);
        let schedule = Schedule::public_trace(fixture.geometry, parameters).unwrap();
        assert_eq!(schedule.levels()[0].kind, LevelKind::Johnson, "set {id}");
        let prefix = if id == 1 { 0 } else { 2 };
        let read =
            |bytes: &[u8], opening| WhirCommitment::read_for(bytes, fixture.geometry, opening);

        let (commitment, proof, _) = fixture.prove(Selection::TwoRecursions);
        let bytes = wire(&commitment);
        assert_eq!(bytes.len(), prefix + 32 + 16 * OOD_SAMPLES, "set {id}");
        for opening in [fixture.committed(), public] {
            assert_eq!(
                read(&bytes, opening).as_ref(),
                Some(&commitment),
                "set {id}"
            );
        }
        assert!(fixture
            .verify(&commitment, &proof, Some(Selection::TwoRecursions))
            .is_ok());

        let mut bare = commitment.clone();
        bare.samples.clear();
        let bare_bytes = wire(&bare);
        assert_eq!(bare_bytes.len(), prefix + 32, "set {id}");
        assert_eq!(read(&bare_bytes, fixture.committed()), None, "set {id}");
        let result = fixture.verify(&bare, &proof, Some(Selection::TwoRecursions));
        assert_eq!(result.err(), Some(samples(OOD_SAMPLES, 0)), "set {id}");

        let (_, mut state, mut transcript) = fixture.commit();
        state.core.sample_points.clear();
        let opened = fixture.open(state, Selection::TwoRecursions, &mut transcript);
        assert_eq!(opened.err(), Some(samples(OOD_SAMPLES, 0)), "set {id}");

        let (_, mut state, mut transcript) = fixture.commit();
        let other = BitsGeometry {
            log_rows: fixture.geometry.log_rows + 1,
        };
        state.core.context =
            OracleContext::Trace(TraceContext::for_opening(other, parameters, public).unwrap());
        let opened = fixture.open(state, Selection::TwoRecursions, &mut transcript);
        assert_eq!(
            opened.err(),
            Some(WhirError::InvalidSchedule { level: 0 }),
            "set {id}"
        );
    }
}

mod adversarial;
mod johnson;
