#![expect(
    clippy::unwrap_used,
    clippy::panic,
    non_snake_case,
    reason = "acceptance fixtures assert valid protocol shapes"
)]
use super::open_static;
use super::test_support::{
    eq_e, flip_first_lane, packed, packed_rows, phi, Call, Claim, Recorded, RecordedExt, Words,
};
use crate::commit::{commit_static, StaticProverState};
use binary_jolt_transcript::ScriptedLaneInspection;
use binary_jolt_verifier::commitment::{
    BitsCommitmentScheme, Face, FaceClaim, StaticGeometry, StaticOpening, StaticOpeningWire,
};
use binary_jolt_verifier::grinding::GrindBits;
use binary_jolt_verifier::hash_suite::HashSuite;
use binary_jolt_verifier::points::eq_index;
use binary_jolt_verifier::transcript::PreparedTranscript;
use binary_jolt_verifier::whir::bridge::{slice_claims, BridgeWeight};
use binary_jolt_verifier::whir::challenge::draw_positions;
use binary_jolt_verifier::whir::code::DomainTable;
use binary_jolt_verifier::whir::error::{WhirError, WhirPhase};
use binary_jolt_verifier::whir::params::{Queries, Schedule, TERMINAL_CLOSING_BITS};
use binary_jolt_verifier::whir::wire::{
    StaticOpeningProof, WhirCommitment, WhirLevelMessage, WhirOpeningProof,
};
use binary_jolt_verifier::whir::{WhirBits, WhirStaticState};
use jolt_field::{One, Zero, F128};
use jolt_transcript::Transcript;
use sha3::{Digest, Sha3_256};
use std::sync::Arc;

const LABEL: &[u8] = b"static_contract";

struct Fixture {
    key: WhirCommitment,
    state: StaticProverState,
    proof: StaticOpeningProof,
    transcript: Recorded,
    geometry: StaticGeometry,
    rows: Arc<Vec<[u64; 4]>>,
    bytecode: Claim,
    image: Claim,
}
impl Fixture {
    fn new(b: usize, m: usize) -> Self {
        let geometry = StaticGeometry::new(b, m).unwrap();
        let mut rows = vec![[0; 4]; 1usize << geometry.log_rows()];
        let mut rng = Words(0x729a_610b_77c2_9031);
        for (face, dimension) in [(Face::Bytecode, b), (Face::Image, m - 2)] {
            let offset = geometry.face_offset(face);
            rows[offset..offset + (1 << dimension)].copy_from_slice(&rng.rows(dimension));
        }
        let rows = Arc::new(rows);
        let point = |len, offset: u128| {
            (0..len)
                .map(|i| F128::from_raw((1u128 << (70 + i % 50)) + offset + i as u128))
                .collect()
        };
        let face_rows = |face| &rows[geometry.face_offset(face)..];
        let bytecode = Claim::new(face_rows(Face::Bytecode), point(b, 17), point(8, 101));
        let image = Claim::new(face_rows(Face::Image), point(m - 2, 43), point(8, 211));
        let (key, state) = commit_static(geometry, &rows, &mut Recorded::new(LABEL)).unwrap();
        let request = StaticOpening {
            geometry,
            bytecode: bytecode.face(),
            image: Some(image.face()),
        };
        let mut transcript = Recorded::new(LABEL);
        let proof = open_static(&state, &request, &mut transcript).unwrap();
        Self {
            key,
            state,
            proof,
            transcript,
            geometry,
            rows,
            bytecode,
            image,
        }
    }
    fn request(&self) -> StaticOpening<'_> {
        StaticOpening {
            geometry: self.geometry,
            bytecode: self.bytecode.face(),
            image: Some(self.image.face()),
        }
    }
    fn last_closing_nonce(&self) -> u32 {
        let nonces = &self.proof.opening().closing_nonces;
        nonces.last().copied().flatten().unwrap()
    }
    fn rebuild(&self, mut opening: WhirOpeningProof, nonce: u32) -> StaticOpeningProof {
        *opening.closing_nonces.last_mut().unwrap() = Some(nonce);
        StaticOpeningProof::new(opening, self.geometry).unwrap()
    }
    fn verifier_state(&self) -> WhirStaticState {
        WhirBits::verify_static_commit(
            &(),
            HashSuite::Sha3_256,
            self.geometry,
            &self.key,
            &mut Recorded::new(LABEL),
        )
        .unwrap()
    }
    fn verify(
        &self,
        request: &StaticOpening<'_>,
        proof: &StaticOpeningProof,
    ) -> Result<Recorded, WhirError> {
        let (result, transcript) = self.verify_recorded(request, proof);
        result.map(|()| transcript)
    }
    fn verify_recorded(
        &self,
        request: &StaticOpening<'_>,
        proof: &StaticOpeningProof,
    ) -> (Result<(), WhirError>, Recorded) {
        let state = self.verifier_state();
        let mut transcript = Recorded::new(LABEL);
        let result = WhirBits::verify_static_opening(&(), &state, request, proof, &mut transcript);
        (result, transcript)
    }
    fn positions(&self) -> Vec<usize> {
        let schedule = Schedule::static_opening(self.geometry).unwrap();
        let first = &schedule.levels()[0];
        let WhirLevelMessage::Intermediate { root: digest, .. } =
            &self.proof.opening().levels[0].message
        else {
            panic!("first level root")
        };
        let events = self.transcript.events();
        let root = events
            .iter()
            .position(|event| matches!(event, Call::Absorb(bytes) if bytes.as_slice()==digest))
            .unwrap();
        // The root's overflow and the next level's samples absorb fields
        // and draw challenges. The first squeeze after the root is the
        // positions site or, without one, the positions.
        let squeeze = events[root..]
            .iter()
            .position(|event| matches!(event, Call::Squeeze(_)))
            .unwrap();
        let cutoff = root + squeeze + usize::from(first.grind_bits.is_some());
        let mut transcript = Recorded::replay(LABEL, &events[..cutoff]);
        draw_positions(&mut transcript, first).unwrap()
    }
}

fn embedded_slices(fixture: &Fixture, face: Face, claim: &FaceClaim<'_>) -> [F128; 128] {
    let point = fixture.geometry.embed(face, claim).unwrap();
    slice_claims(
        &FaceClaim {
            row_point: &point[1..],
            ..*claim
        },
        fixture.geometry.table(),
    )
    .unwrap()
}
fn direct_face(
    fixture: &Fixture,
    point: &[F128],
    alpha: F128,
    halves: std::ops::Range<usize>,
) -> F128 {
    fixture
        .rows
        .iter()
        .enumerate()
        .map(|(row, words)| {
            halves
                .clone()
                .map(|g| {
                    packed([words[2 * g], words[2 * g + 1]])
                        * phi(eq_index(point, 2 * row + g).unwrap(), alpha)
                })
                .sum::<F128>()
        })
        .sum()
}
fn bridge_at(point: &[F128], q: &[F128], alpha: F128) -> F128 {
    let mut recurrence = BridgeWeight::new();
    for (&r, &q) in point.iter().zip(q) {
        recurrence.absorb(r, q);
    }
    recurrence.finish(alpha)
}

// keep: (e) terminal static opening rejects mutated proof values
#[test]
fn terminal_site() {
    let fixture = Fixture::new(7, 2);
    let other = Fixture::new(7, 3);
    assert_ne!(other.geometry, fixture.geometry);
    let mut transcript = Recorded::new(LABEL);
    let state = fixture.verifier_state();
    assert!(
        matches!(
            WhirBits::verify_static_opening(
                &(),
                &state,
                &fixture.request(),
                &other.proof,
                &mut transcript
            ),
            Err(WhirError::StaticOpeningContextMismatch { .. })
        ) && transcript.events().is_empty()
    );
    for (b, m) in [(1, 2), (9, 4), (11, 4)] {
        let fixture = Fixture::new(b, m);
        let schedule = Schedule::static_opening(fixture.geometry).unwrap();
        if b == 11 {
            assert!(schedule
                .levels()
                .iter()
                .all(|level| matches!(level.queries, Queries::Count(_))));
        }
        let mut bytes = Vec::new();
        fixture.proof.write(&mut bytes);
        if b == 11 {
            let fingerprint: [u8; 32] = Sha3_256::digest(&bytes).into();
            assert_eq!(
                fingerprint,
                [
                    75, 62, 113, 164, 36, 183, 101, 140, 9, 79, 86, 156, 149, 96, 210, 148, 174, 9,
                    194, 60, 36, 87, 51, 149, 216, 214, 151, 92, 186, 190, 100, 152
                ]
            );
        }
        let decoded = StaticOpeningProof::read(&bytes, fixture.geometry).unwrap();
        assert_eq!(decoded, fixture.proof);
        assert_eq!(
            fixture
                .verify(&fixture.request(), &decoded)
                .unwrap()
                .events(),
            fixture.transcript.events()
        );
        let rounds = fixture.transcript.round_events(&schedule, 3);
        let closing = &rounds[rounds.len() - schedule.res()..];
        for round in &rounds {
            let index = round.record;
            assert!(
                matches!(&fixture.transcript.events()[index], Call::Absorb(bytes) if bytes.len()==32)
            );
            assert!(
                matches!(&fixture.transcript.events()[index+1], Call::Absorb(bytes) if bytes.len()==8)
            );
            assert_eq!(fixture.transcript.events()[index + 2], Call::Squeeze(8));
            assert!(
                matches!(&fixture.transcript.events()[index+3],Call::Challenges(values) if values.len()==1)
            );
        }
        let last = closing.last().unwrap().record;
        let calls = &fixture.transcript.events()[last..];
        assert_eq!(calls.len(), 4);
        let polynomial: Vec<_> = fixture
            .proof
            .opening()
            .closing_rounds
            .last()
            .unwrap()
            .iter()
            .flat_map(|v| v.to_raw().to_le_bytes())
            .collect();
        assert_eq!(calls[0], Call::Absorb(polynomial));
        let nonce = fixture.last_closing_nonce();
        assert_eq!(
            calls[1],
            Call::Absorb(u64::from(nonce).to_le_bytes().to_vec())
        );
        let prefix = Recorded::replay(LABEL, &fixture.transcript.events()[..=last]);
        let snapshot = prefix.prepare_pow().unwrap();
        let bits = GrindBits::new(TERMINAL_CLOSING_BITS).unwrap();
        let failing = (0..bits.nonce_bound())
            .map(|n| n as u32)
            .find(|&n| snapshot.check_word(u64::from(n)).trailing_zeros() < u32::from(bits.get()))
            .unwrap();
        let proof = fixture.rebuild(fixture.proof.opening().clone(), failing);
        let (result, rejected) = fixture.verify_recorded(&fixture.request(), &proof);
        assert_eq!(
            result,
            Err(WhirError::PhaseProofOfWork {
                phase: WhirPhase::Closing,
                level: schedule.levels().len(),
                round: schedule.res() - 1,
            })
        );
        assert_eq!(
            &rejected.events()[..=last],
            &fixture.transcript.events()[..=last]
        );
        assert_eq!(
            &rejected.events()[last + 1..],
            &[
                Call::Absorb(u64::from(failing).to_le_bytes().to_vec()),
                Call::Squeeze(8)
            ]
        );
        let mut encoded = Vec::new();
        binary_jolt_verifier::native_nonce::write(&mut encoded, bits, nonce).unwrap();
        assert!(bytes.ends_with(&encoded));
        let length = bytes.len();
        drop(bytes.splice(length - encoded.len().., [0x80, 0x10]));
        assert!(StaticOpeningProof::read(&bytes, fixture.geometry).is_none());
    }
}

// keep: (e) two-face static opening rejects altered claims and transcript state
#[test]
fn two_face_claims_and_reset() {
    for (b, m) in [(5, 4), (15, 4), (3, 5)] {
        let fixture = Fixture::new(b, m);
        let request = fixture.request();
        assert_eq!(
            fixture.verify(&request, &fixture.proof).unwrap().state(),
            fixture.transcript.state()
        );
        let schedule = Schedule::static_opening(fixture.geometry).unwrap();
        let q = fixture.transcript.round_points(&schedule, 3);
        for (face, claim) in [
            (Face::Bytecode, request.bytecode),
            (Face::Image, request.image.unwrap()),
        ] {
            let point = fixture.geometry.embed(face, &claim).unwrap();
            let occupied = claim.row_point.len() + 1;
            assert!(point[occupied..point.len() - 1].iter().all(Zero::is_zero));
            let slices = embedded_slices(&fixture, face, &claim);
            let weights: Vec<_> = (0..2 * fixture.rows.len())
                .map(|row| eq_index(&point, row).unwrap())
                .collect();
            for (bit, &value) in slices.iter().enumerate() {
                let independent: F128 = fixture
                    .rows
                    .iter()
                    .enumerate()
                    .map(|(row, words)| {
                        (0..2)
                            .filter(|&g| words[2 * g + bit / 64] >> (bit % 64) & 1 != 0)
                            .map(|g| weights[2 * row + g])
                            .sum::<F128>()
                    })
                    .sum();
                assert_eq!(value, independent);
            }
        }
        let mut columns = fixture.bytecode.values.clone();
        columns[0] += F128::one();
        let mut point = fixture.bytecode.row.clone();
        point[0] += F128::one();
        for bytecode in [
            FaceClaim {
                columns: &columns,
                ..request.bytecode
            },
            FaceClaim {
                row_point: &point,
                ..request.bytecode
            },
        ] {
            let invalid = StaticOpening {
                bytecode,
                ..request
            };
            assert!(fixture.verify(&invalid, &fixture.proof).is_err());
        }
        if b == 3 {
            assert!(matches!(
                fixture.verify(
                    &StaticOpening {
                        bytecode: request.image.unwrap(),
                        image: Some(request.bytecode),
                        ..request
                    },
                    &fixture.proof
                ),
                Err(WhirError::ClosingIdentityMismatch)
            ));
        }
        if b == 15 {
            assert_eq!(
                schedule
                    .levels()
                    .iter()
                    .map(|level| (level.k, level.c, level.d))
                    .collect::<Vec<_>>(),
                [(5, 12, 15), (3, 9, 12)]
            );
            let first = &schedule.levels()[0];
            let lanes = 1usize << first.k;
            let low = &q[..first.k];
            let message = packed_rows(&fixture.rows);
            let folded: Vec<F128> = message
                .chunks_exact(lanes)
                .map(|symbols| {
                    let weighted = symbols.iter().enumerate();
                    weighted.map(|(lane, &v)| v * eq_e(low, lane)).sum()
                })
                .collect();
            let table = DomainTable::new(first.c, first.d).unwrap();
            let next = &schedule.levels()[1];
            let successor = DomainTable::new(next.c, next.d).unwrap();
            let positions = fixture.positions();
            assert!(positions.iter().any(|&x| x >= 1 << next.d));
            let mut saw_bad_dimension = false;
            for (&x, leaf) in positions
                .iter()
                .zip(&fixture.proof.opening().levels[0].leaves)
            {
                let inherited: F128 = leaf
                    .as_chunks::<2>()
                    .0
                    .iter()
                    .enumerate()
                    .map(|(lane, words)| packed([words[0], words[1]]) * eq_e(low, lane))
                    .sum();
                let evaluate = |domain: &DomainTable, c: usize| {
                    folded
                        .iter()
                        .take(1 << c)
                        .enumerate()
                        .map(|(z, &value)| {
                            value
                                * ((0..c)
                                    .filter(|&l| z >> l & 1 != 0)
                                    .map(|l| domain.w_hat(l, x as u32))
                                    .product::<F128>())
                        })
                        .sum::<F128>()
                };
                assert_eq!(inherited, evaluate(&table, first.c));
                if x >= 1 << next.d {
                    assert_ne!(inherited, evaluate(&successor, next.c));
                    saw_bad_dimension = true;
                }
            }
            assert!(saw_bad_dimension);
            let nonce = fixture.last_closing_nonce();
            let honest = fixture.proof.opening();
            let mut body = honest.clone();
            let WhirLevelMessage::Intermediate { root, .. } = &mut body.levels[0].message else {
                panic!("reset message")
            };
            root[0] ^= 1;
            assert!(fixture
                .verify(&request, &fixture.rebuild(body, nonce))
                .is_err());
            let mut body = honest.clone();
            let WhirLevelMessage::Intermediate { values, .. } = &mut body.levels[0].message else {
                panic!("reset message")
            };
            values.push(F128::one());
            assert!(StaticOpeningProof::new(body, fixture.geometry).is_err());
            let mut body = honest.clone();
            body.levels[0].leaves = flip_first_lane(&body.levels[0].leaves);
            assert!(fixture
                .verify(&request, &fixture.rebuild(body, nonce))
                .is_err());
        }
    }
}

// keep: (c) batched claims and bridge weights agree with direct face evaluations
#[test]
fn face_batching() {
    let fixture = Fixture::new(3, 3);
    let request = fixture.request();
    let state = fixture.verifier_state();
    let mut transcript = Recorded::new(LABEL);
    let mut sigma = None;
    WhirBits::verify_static_opening_observed(
        &state,
        &request,
        &fixture.proof,
        &mut transcript,
        |value| sigma = Some(value),
    )
    .unwrap();
    // The static opening's first phase draws `α_B`, `α_I` and `λ_S` as the first three
    // single challenges.
    let draws: Vec<_> = (0..transcript.events().len())
        .filter(
            |&at| matches!(&transcript.events()[at], Call::Challenges(values) if values.len() == 1),
        )
        .take(3)
        .map(|at| transcript.element(at))
        .collect();
    let [alpha_B, alpha_I, lambda] = draws[..] else {
        panic!("the static opening draws three face challenges")
    };
    let point_B = fixture
        .geometry
        .embed(Face::Bytecode, &request.bytecode)
        .unwrap();
    let point_I = fixture
        .geometry
        .embed(Face::Image, &request.image.unwrap())
        .unwrap();
    let u_0 = fixture.proof.opening().levels[0].rounds[0].values()[0];
    let u_1 = direct_face(&fixture, &point_B, alpha_B, 1..2)
        + lambda * direct_face(&fixture, &point_I, alpha_I, 1..2);
    assert_eq!(Some(u_0 + u_1), sigma);
    assert_eq!(
        sigma.unwrap(),
        direct_face(&fixture, &point_B, alpha_B, 0..2)
            + lambda * direct_face(&fixture, &point_I, alpha_I, 0..2)
    );
    let q: Vec<_> = (0..fixture.geometry.packed_variables())
        .map(|i| packed([43 + i as u64, 53 + 2 * i as u64]))
        .collect();
    let direct = (0..1usize << q.len())
        .map(|z| {
            eq_e(&q, z)
                * (phi(eq_index(&point_B, z).unwrap(), alpha_B)
                    + lambda * phi(eq_index(&point_I, z).unwrap(), alpha_I))
        })
        .sum::<F128>();
    assert_eq!(
        bridge_at(&point_B, &q, alpha_B) + lambda * bridge_at(&point_I, &q, alpha_I),
        direct
    );
}

// keep: (a) static openings reuse the preprocessed row, codeword and tree allocations
#[test]
fn shared_level_zero_state() {
    let fixture = Fixture::new(5, 4);
    let codeword = fixture.state.shared.codeword.as_deref().unwrap().as_ptr();
    let tree = fixture.state.shared.tree.root().as_ptr();
    assert!(Arc::ptr_eq(&fixture.rows, &fixture.state.shared.core.rows));
    for binding in [b"first".as_slice(), b"second".as_slice()] {
        let mut transcript = Recorded::new(LABEL);
        transcript.append_bytes(binding);
        let mut observed = None;
        let proof = super::open_static_impl(
            &fixture.state,
            &fixture.request(),
            &mut transcript,
            &mut |values, actual_tree| {
                observed = Some((values.as_ptr(), actual_tree.root().as_ptr()));
            },
        )
        .unwrap();
        assert_eq!(observed, Some((codeword, tree)));
        let state = fixture.verifier_state();
        let mut verifier = Recorded::new(LABEL);
        verifier.append_bytes(binding);
        WhirBits::verify_static_opening(&(), &state, &fixture.request(), &proof, &mut verifier)
            .unwrap();
        assert_eq!(verifier.state(), transcript.state());
    }
}
