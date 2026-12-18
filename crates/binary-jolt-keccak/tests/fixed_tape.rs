#![cfg(feature = "prover")]
#![expect(
    clippy::unwrap_used,
    clippy::indexing_slicing,
    reason = "fixed native challenge tapes and exhaustive adversarial wire coordinates"
)]

use std::sync::OnceLock;

use binary_jolt_keccak::{
    event_schedule, prove, verify, Action, Claims, Error, Event, OutputClaim, PermutationStatement,
    Phase, Proof, Shape, Witness,
};
use binary_jolt_keccak_gkr::VerifierError;
use binary_jolt_transcript::LaneKeccak;
use jolt_field::{One, F128};
use jolt_transcript::{
    prover_transcript, KeepChallenges, ProverState, Script, ScriptedTranscript, TranscriptEvent,
};

type Native = ProverState<LaneKeccak>;

fn native() -> Native {
    prover_transcript::<LaneKeccak>(&[0x74; 32], &[0x6973_6f6c_6174_6564_u64; 4])
}

struct Fixture {
    shape: Shape,
    statement: PermutationStatement,
    proof: Proof,
    claims: Claims,
    tape: Vec<F128>,
    schedule: Vec<Event>,
}

impl Fixture {
    fn new(k: usize) -> Self {
        let shape = Shape::new(k, 12).unwrap();
        let state = std::array::from_fn(|lane| {
            (0x9e37_79b9_7f4a_7c15_u64 ^ lane as u64).rotate_left(lane as u32)
        });
        let inputs = vec![state; shape.n()];
        let witness = Witness::generate(shape, &inputs).unwrap();
        let instance = (0..k)
            .map(|bit| F128::from_raw((0x9876 << 64) | (0x1234 + bit as u128)))
            .collect();
        let output = OutputClaim::of_inputs(shape, &inputs, instance).unwrap();
        let statement = PermutationStatement::new(shape, output).unwrap();
        let mut transcript = ScriptedTranscript::scripted_by(native(), KeepChallenges);
        let (proof, claims) = prove(&mut transcript, &statement, &witness).unwrap();
        assert_eq!(verify(&mut native(), &statement, &proof).unwrap(), claims);
        let tape = challenges(transcript.events());
        let schedule = event_schedule(shape).unwrap();
        assert_eq!(tape.len(), sample_count(&schedule));
        Self {
            shape,
            statement,
            proof,
            claims,
            tape,
            schedule,
        }
    }

    fn fixtures() -> [&'static Self; 2] {
        static K9: OnceLock<Fixture> = OnceLock::new();
        static K14: OnceLock<Fixture> = OnceLock::new();
        [
            K9.get_or_init(|| Self::new(9)),
            K14.get_or_init(|| Self::new(14)),
        ]
    }

    fn replay(&self) -> ScriptedTranscript<Native, F128, FixedTape<'_>> {
        ScriptedTranscript::scripted_by(
            native(),
            FixedTape {
                values: &self.tape,
                at: 0,
                checks: 0,
            },
        )
    }

    fn coefficients(&self, class: Class) -> Vec<Coefficient> {
        let mut wire = 0;
        let mut coefficients = Vec::new();
        for event in &self.schedule {
            let Action::Observe { message } = event.action else {
                continue;
            };
            if matches!(event.phase, Phase::NativeShape | Phase::OutputLanes) {
                continue;
            }
            let terminal = match event.phase {
                Phase::PackSegment { layer, .. } | Phase::Position { layer, .. } => {
                    Some((Phase::Beta { layer }, VerifierError::KeccakLayer))
                }
                Phase::MiddleRound { .. } => {
                    Some((Phase::MiddleWord, VerifierError::KeccakMiddleOpening))
                }
                Phase::InputPack { .. } | Phase::InputSlot { .. } => {
                    Some((Phase::Slices, VerifierError::KeccakInputOpening))
                }
                _ => None,
            };
            if let Some((boundary, expected)) = terminal.filter(|_| class.contains(event.phase)) {
                let end = self
                    .schedule
                    .iter()
                    .position(|event| event.phase == boundary)
                    .unwrap();
                coefficients.push(Coefficient {
                    phase: event.phase,
                    message,
                    wire,
                    expected,
                    draws: sample_count(&self.schedule[..end]),
                    checks: protected_count(&self.schedule[..end]),
                });
            }
            wire += 1;
        }
        assert_eq!(wire, self.shape.proof_len());
        coefficients
    }
}

// Fixed randomness and isolated PoW check bytes make this an algebraic oracle,
// not a Fiat–Shamir/grinding test. The real wrapper still parses each nonce and
// enforces its complete event schedule; the original proof is also verified
// above with an unmodified native transcript before any replay is used.
struct FixedTape<'a> {
    values: &'a [F128],
    at: usize,
    checks: usize,
}

impl Script<F128> for FixedTape<'_> {
    const UNPRICED: bool = false;

    fn draw(&mut self, challenges: &mut [F128]) {
        let end = self.at + challenges.len();
        challenges.copy_from_slice(&self.values[self.at..end]);
        self.at = end;
    }

    fn check_bytes(&mut self, bytes: &mut [u8]) {
        assert_eq!(bytes.len(), 8, "only native public PoW checks are isolated");
        bytes.fill(0);
        self.checks += 1;
    }
}

fn challenges(events: &[TranscriptEvent<F128>]) -> Vec<F128> {
    events
        .iter()
        .flat_map(|event| match event {
            TranscriptEvent::Challenges(values) => values.as_slice(),
            TranscriptEvent::Absorb(_) | TranscriptEvent::Squeeze(_) => &[],
        })
        .copied()
        .collect()
}

fn sample_count(events: &[Event]) -> usize {
    events
        .iter()
        .filter(|event| matches!(event.action, Action::Sample { .. }))
        .count()
}

fn protected_count(events: &[Event]) -> usize {
    events
        .iter()
        .filter(|event| matches!(event.action, Action::Sample { bits, .. } if bits > 0))
        .count()
}

#[derive(Clone, Copy, Debug)]
enum Class {
    Pack,
    Position,
    Opening,
}

impl Class {
    fn contains(self, phase: Phase) -> bool {
        match self {
            Self::Pack => matches!(phase, Phase::PackSegment { .. }),
            Self::Position => matches!(phase, Phase::Position { .. }),
            Self::Opening => matches!(
                phase,
                Phase::MiddleRound { .. } | Phase::InputPack { .. } | Phase::InputSlot { .. }
            ),
        }
    }
}

#[derive(Debug)]
struct Coefficient {
    phase: Phase,
    message: usize,
    wire: usize,
    expected: VerifierError,
    draws: usize,
    checks: usize,
}

fn check_coefficients(class: Class, cardinalities: [usize; 2]) {
    for (fixture, cardinality) in Fixture::fixtures().into_iter().zip(cardinalities) {
        let cases = fixture.coefficients(class);
        let k = fixture.shape.n_log();
        assert_eq!(cases.len(), cardinality, "{class:?}, k={k}");
        for coefficient in cases {
            let mut bad = fixture.proof.clone();
            bad.messages[coefficient.wire] += F128::one();
            let mut transcript = fixture.replay();
            assert_eq!(
                verify(&mut transcript, &fixture.statement, &bad),
                Err(Error::Verify(coefficient.expected)),
                "k={k}, phase {:?}, sent coefficient {}, wire {}",
                coefficient.phase,
                coefficient.message,
                coefficient.wire,
            );
            assert_eq!(transcript.script().at, coefficient.draws, "{coefficient:?}");
            assert_eq!(
                transcript.script().checks,
                coefficient.checks,
                "{coefficient:?}"
            );
            assert_eq!(
                challenges(transcript.events()),
                fixture.tape[..coefficient.draws],
                "{coefficient:?}"
            );
        }
    }
}

#[test]
fn honest_wrapped_native_proofs_accept_the_complete_fixed_tape_at_k9_and_k14() {
    for fixture in Fixture::fixtures() {
        let mut transcript = fixture.replay();
        assert_eq!(
            verify(&mut transcript, &fixture.statement, &fixture.proof).unwrap(),
            fixture.claims
        );
        assert_eq!(transcript.script().at, fixture.tape.len());
        assert_eq!(
            transcript.script().checks,
            protected_count(&fixture.schedule)
        );
    }
}

// keep: (e) Every sent pack, position and opening coefficient is checked at its own boundary.
#[test]
fn every_sent_coefficient_rejects_at_its_own_boundary_with_fixed_challenges() {
    for (class, cardinalities) in [
        (Class::Pack, [144, 264]),
        (Class::Position, [396, 396]),
        (Class::Opening, [32, 32]),
    ] {
        check_coefficients(class, cardinalities);
    }
}
