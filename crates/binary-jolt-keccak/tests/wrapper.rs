#![cfg(feature = "prover")]
#![expect(clippy::unwrap_used, reason = "tests")]

use std::{ops::Range, sync::OnceLock};

use binary_jolt_keccak::{
    census::Census, event_schedule, prove, verify, verify_head, Action, Challenger, Claims, Error,
    EventSchedule, OutputClaim, PermutationStatement, Phase, Proof, Shape, VerifierError, Witness,
};
use binary_jolt_transcript::LaneKeccak;
use jolt_field::{One, Zero, F128};
use jolt_transcript::{
    prover_transcript, session_id, verifier_transcript, FieldTranscript, KeepChallenges,
    PrivateChannel, ProverState, Script, ScriptedTranscript, TranscriptEvent,
};

type Native = ProverState<LaneKeccak>;

fn native() -> Native {
    prover_transcript::<LaneKeccak>(&[0x36; 32], &[0x42u64; 4])
}

struct Fixture {
    statement: PermutationStatement,
    witness: Witness,
    proof: Proof,
    claims: Claims,
    next: F128,
}

impl Fixture {
    fn get() -> &'static Self {
        static FIXTURE: OnceLock<Fixture> = OnceLock::new();
        FIXTURE.get_or_init(|| {
            let shape = Shape::new(9, 12).unwrap();
            let inputs: Vec<[u64; 25]> = (0..512u64)
                .map(|g| {
                    std::array::from_fn(|lane| {
                        (g.wrapping_mul(0x9e37_79b9_7f4a_7c15) ^ lane as u64)
                            .rotate_left(lane as u32)
                    })
                })
                .collect();
            let witness = Witness::generate(shape, &inputs).unwrap();
            let instance: Vec<_> = (0..9)
                .map(|i| F128::from_raw((0x9876 << 64) | (0x1234 + i)))
                .collect();
            let output = OutputClaim::of_inputs(shape, &inputs, instance).unwrap();
            let statement = PermutationStatement::new(shape, output).unwrap();
            let mut transcript = native();
            let (proof, claims) = prove(&mut transcript, &statement, &witness).unwrap();
            let next = transcript.challenge().unwrap();
            Self {
                statement,
                witness,
                proof,
                claims,
                next,
            }
        })
    }
}

#[test]
fn honest_round_trip_and_one_bit_transcript_change() {
    let f = Fixture::get();
    let mut transcript = verifier_transcript::<LaneKeccak>(&[0x36; 32], &[0x42u64; 4], &[]);
    assert_eq!(
        verify(&mut transcript, &f.statement, &f.proof).unwrap(),
        f.claims
    );
    let next: F128 = transcript.challenge().unwrap();
    assert_eq!(next, f.next);
    transcript.check_eof().unwrap();
    let mut changed =
        verifier_transcript::<LaneKeccak>(&[0x36; 32], &[0x43u64, 0x42, 0x42, 0x42], &[]);
    assert!(verify(&mut changed, &f.statement, &f.proof).is_err());
}

// keep: (d) A lone Keccak step uses the standalone layer messages and challenges.
#[test]
fn lone_keccak_tick_matches_the_standalone_layer() {
    let f = Fixture::get();
    let initial = ScriptedTranscript::<Native, F128, _>::from_native_session(
        &session_id(),
        &[0x36u8; 32],
        KeepChallenges,
    );
    let (proof, _) = prove(&mut initial.fork(), &f.statement, &f.witness).unwrap();
    let step = |ticked| {
        let mut transcript = initial.fork();
        let mut proof = proof.clone();
        proof
            .messages
            .truncate(f.witness.shape().proof_len_with_ticks(ticked));
        let (mut adapter, head) =
            verify_head(&mut transcript, &f.statement, &proof, ticked).unwrap();
        let _state = head.verify_layer(&mut adapter).unwrap();
        adapter.check_error().unwrap();
        let next: F128 = transcript.challenge().unwrap();
        (
            transcript.events().to_vec(),
            transcript.grinds().to_vec(),
            next,
        )
    };
    let above_head = (1 << f.witness.shape().depth()) - 2;
    assert_eq!(step(0), step(above_head));
}

#[test]
fn changed_first_scalar_and_middle_opening_fail() {
    let f = Fixture::get();
    let schedule = event_schedule(f.witness.shape()).unwrap();
    let middle = schedule
        .iter()
        .filter(|event| {
            matches!(event.action, Action::Observe { .. })
                && !matches!(event.phase, Phase::NativeShape | Phase::OutputLanes)
        })
        .position(|event| event.phase == Phase::MiddleWord)
        .unwrap();
    for index in [0, middle] {
        let mut changed = f.proof.clone();
        changed.messages[index] += F128::one();
        assert!(verify(&mut native(), &f.statement, &changed).is_err());
    }
}

#[test]
fn message_and_nonce_streams_are_exact_and_canonical() {
    let f = Fixture::get();
    for len in [f.proof.messages.len() - 1, f.proof.messages.len() + 1] {
        let mut changed = f.proof.clone();
        changed.messages.resize(len, F128::zero());
        assert!(matches!(
            verify(&mut native(), &f.statement, &changed),
            Err(Error::MessageCount { .. })
        ));
    }
    let schedule = EventSchedule::new(f.witness.shape(), 0).unwrap();
    let bound = schedule.nonce_bits().unwrap()[0]
        .nonce_bound()
        .to_le_bytes();
    let honest = f.proof.nonces.as_slice();
    for (nonces, error) in [
        ([honest, &[0]].concat(), Error::ExtraNonces),
        (Vec::new(), Error::MissingNonce),
        (honest[..honest.len() - 1].to_vec(), Error::MissingNonce),
        ([&bound[..], &honest[8..]].concat(), Error::NonceEncoding),
    ] {
        let mut changed = f.proof.clone();
        changed.nonces = nonces;
        assert_eq!(verify(&mut native(), &f.statement, &changed), Err(error));
    }
    let mut changed = f.proof.clone();
    changed.nonces[0] ^= 1;
    assert!(verify(&mut native(), &f.statement, &changed).is_err());
}

struct ForceProduct {
    target: Range<usize>,
    draws: usize,
    value: F128,
}

impl Script<F128> for ForceProduct {
    const UNPRICED: bool = false;
    fn draw(&mut self, challenges: &mut [F128]) {
        for value in challenges {
            if self.target.contains(&self.draws) {
                *value = self.value;
            }
            self.draws += 1;
        }
    }
}

fn drawn(transcript: &ScriptedTranscript<Native, F128, ForceProduct>) -> usize {
    transcript
        .events()
        .iter()
        .filter_map(|event| match event {
            TranscriptEvent::Challenges(values) => Some(values.len()),
            _ => None,
        })
        .sum()
}

// keep: (a) each layer retries subfield product samples and the proof keeps its shape
#[test]
fn subfield_product_samples_are_redrawn_at_every_layer() {
    let f = Fixture::get();
    let nontrivial = F128::from_raw(0x6165_1fea_6b58_32b9_44e5_98a7_95a2_99f4);
    let census = Census::family(9).unwrap();
    let sites = census.verified_nonces(&f.proof).unwrap().len();
    let mut honest = ScriptedTranscript::scripted_by(
        native(),
        ForceProduct {
            target: 0..0,
            draws: 0,
            value: F128::zero(),
        },
    );
    let _honest = prove(&mut honest, &f.statement, &f.witness).unwrap();
    let honest_draws = drawn(&honest);
    // At k9, each layer draws product + 6 pack/segment + 11 position + beta.
    for (layer, value) in (0..12).zip([F128::zero(), F128::one(), nontrivial].into_iter().cycle()) {
        let start = 6 + 19 * layer;
        for discarded in 1..=3 {
            let scripted = || {
                ScriptedTranscript::scripted_by(
                    native(),
                    ForceProduct {
                        target: start..start + discarded,
                        draws: 0,
                        value,
                    },
                )
            };
            let mut prover = scripted();
            let (proof, claims) = prove(&mut prover, &f.statement, &f.witness).unwrap();
            assert_eq!(drawn(&prover), honest_draws + discarded, "layer {layer}");
            assert_eq!(proof.messages.len(), f.proof.messages.len());
            assert_eq!(census.verified_nonces(&proof).unwrap().len(), sites);
            assert_eq!(
                verify(&mut scripted(), &f.statement, &proof).unwrap(),
                claims
            );
        }
    }
}

// keep: (e) Shared Product redraws and batch coefficients use exactly one protection phase.
#[test]
fn shared_product_redraws_and_coefficients_are_one_phase() {
    let f = Fixture::get();
    let all_layers = (1 << f.witness.shape().depth()) - 1;
    let mut proof = f.proof.clone();
    proof
        .messages
        .truncate(f.witness.shape().proof_len_with_ticks(all_layers));
    let first_product = 6;
    for failed_draws in 0..=4 {
        let mut transcript = ScriptedTranscript::scripted_by(
            native(),
            ForceProduct {
                target: first_product..first_product + failed_draws,
                draws: 0,
                value: F128::one(),
            },
        );
        let (mut adapter, mut claim) =
            verify_head(&mut transcript, &f.statement, &proof, all_layers).unwrap();
        let product = claim.layer_prologue(&mut adapter);
        adapter.check_error().unwrap();
        let used = if failed_draws == 4 {
            assert_eq!(product, Err(VerifierError::SubfieldChallenge));
            4
        } else {
            let _ = product.unwrap();
            let _alpha_b = adapter.sample();
            let _alpha_k = adapter.sample();
            adapter.check_error().unwrap();
            adapter.transcript().append_private(&[F128::one(); 5][..]);
            failed_draws + 3
        };
        assert_eq!(drawn(&transcript), first_product + used);
        let grinds = transcript.grinds();
        assert_eq!(grinds.len(), 2);
        assert_eq!(grinds[1].bits, 6);
        assert!(grinds[1].nonce.is_some());
        let start = transcript.draws()[first_product].event;
        assert!(transcript.events()[start..start + used].iter().all(
            |event| matches!(event, TranscriptEvent::Challenges(values) if values.len() == 1)
        ));
        if failed_draws < 4 {
            assert!(matches!(
                transcript.events().get(start + used),
                Some(TranscriptEvent::Absorb(bytes)) if bytes.len() == 5 * 16
            ));
        }
    }
}

// keep: (e) only a layer's product sample admits a redraw
#[test]
fn a_redraw_outside_a_product_site_is_rejected() {
    for k in [9, 18] {
        let schedule = event_schedule(Shape::new(k, 12).unwrap()).unwrap();
        let admitted: Vec<_> = schedule
            .iter()
            .filter(|event| event.admits_redraw())
            .map(|event| event.phase)
            .collect();
        assert_eq!(
            admitted,
            (0..12)
                .map(|layer| Phase::Product { layer })
                .collect::<Vec<_>>()
        );
        assert!(schedule
            .iter()
            .filter(|event| event.admits_redraw())
            .all(|event| matches!(event.action, Action::Sample { .. })));
    }
}

#[derive(Default)]
struct ZeroBatches {
    at: usize,
}

impl Script<F128> for ZeroBatches {
    const UNPRICED: bool = false;
    fn draw(&mut self, values: &mut [F128]) {
        for value in values {
            if !(6..250).contains(&self.at) || (self.at - 6) % 19 == 18 {
                *value = F128::from_raw(0);
            }
            self.at += 1;
        }
    }
}

#[test]
fn zero_segment_lane_beta_and_slice_coefficients_round_trip() {
    let f = Fixture::get();
    let mut prover = ScriptedTranscript::scripted_by(native(), ZeroBatches::default());
    let (proof, claims) = prove(&mut prover, &f.statement, &f.witness).unwrap();
    let mut verifier = ScriptedTranscript::scripted_by(native(), ZeroBatches::default());
    assert_eq!(verify(&mut verifier, &f.statement, &proof).unwrap(), claims);
    assert_eq!(prover.script().at, 256);
    assert_eq!(verifier.script().at, 256);
    assert!(claims.lane_point().iter().all(|&x| x == F128::zero()));
    assert!(claims.inputs.point[claims.inputs.point.len() - 6..]
        .iter()
        .all(|&x| x == F128::zero()));
}

#[derive(Default)]
struct MoveOutput {
    absorbs: usize,
    draws: usize,
    delayed: Vec<u8>,
}

impl Script<F128> for MoveOutput {
    const UNPRICED: bool = false;
    fn draw(&mut self, values: &mut [F128]) {
        self.draws += values.len();
    }
    fn absorb_bytes(&mut self, bytes: &mut Vec<u8>) {
        // Two labels with their tags, nine coordinates, then two tagged shape fields.
        if (17..67).contains(&self.absorbs) {
            self.delayed.append(bytes);
        } else if self.draws == 6 && !self.delayed.is_empty() {
            self.delayed.append(bytes);
            std::mem::swap(bytes, &mut self.delayed);
        }
        self.absorbs += 1;
    }
}

#[test]
fn moving_output_binding_after_initial_challenges_fails() {
    let f = Fixture::get();
    let mut late = ScriptedTranscript::scripted_by(native(), MoveOutput::default());
    let (proof, _) = prove(&mut late, &f.statement, &f.witness).unwrap();
    assert_eq!(late.script().draws, 256);
    assert!(verify(&mut native(), &f.statement, &proof).is_err());
    assert_ne!(proof.messages, f.proof.messages);
}
