#![expect(
    clippy::unwrap_used,
    clippy::panic,
    reason = "tests assert valid synthetic schedules and typed rejections"
)]
//! Johnson join entrances, join samples and a Johnson static body over
//! synthetic schedules (committed mode in `docs/book/src/02-commitment.md`).

use crate::commit::commit_with_schedule;
use crate::open::johnson_tests::schedule;
use crate::open::join_tests::Fixture;
use crate::open::open_static_with_schedule;
use crate::open::test_support::{assert_stock_replay, challenge_tape, Call, Recorded, RecordedExt};
use binary_jolt_transcript::ScriptedLaneInspection;
use binary_jolt_verifier::grinding::GrindBits;
use binary_jolt_verifier::whir::error::{WhirError, WhirPart};
use binary_jolt_verifier::whir::join::{CommittedOpeningProof, JoinProof};
use binary_jolt_verifier::whir::join_schedule::{JoinSchedule, Selection};
use binary_jolt_verifier::whir::params::{Schedule, OOD_SAMPLES};
use binary_jolt_verifier::whir::wire::{WhirCommitment, WhirLevelMessage};
use binary_jolt_verifier::whir::WhirBits;
use jolt_field::F128;
use jolt_transcript::{FieldTranscript, Script, ScriptedTranscript};
use std::collections::VecDeque;

const LABEL: &[u8] = b"johnson-join";

/// A join whose trace enters at Johnson level 1 after a Johnson level 0, whose
/// static side enters at its `Static0` level 0, and whose tail's level 0 is
/// Johnson. Both entrances have `c = 2` lane variables, so `M = 2`. The joint
/// bridge site grinds 7 bits.
struct Joined {
    fixture: Fixture,
    trace: Schedule,
    selection: Selection,
    commitment: WhirCommitment,
    proof: JoinProof,
    prover: Recorded,
}

impl Joined {
    fn new() -> Self {
        let fixture = Fixture::new(8, 3);
        let trace = schedule(8, &[(4, 5, 7), (3, 2, 5)], &[0, 1]);
        let selection = Selection::Join(JoinSchedule {
            trace: trace.clone(),
            bridge: GrindBits::new(7),
            trace_count: 2,
            static_count: 1,
            tail: schedule(2, &[(1, 2, 3)], &[0]),
            gq: None,
            gb: None,
            query_count: 0,
            m: 2,
        });
        let mut prover = Recorded::new(LABEL);
        let (commitment, state) =
            commit_with_schedule(fixture.geometry, trace.clone(), &fixture.rows, &mut prover)
                .unwrap();
        let proof = fixture.open(state, selection.clone(), &mut prover);
        let CommittedOpeningProof::Joined(proof) = proof.unwrap() else {
            panic!("a join")
        };
        Self {
            fixture,
            trace,
            selection,
            commitment,
            proof,
            prover,
        }
    }

    fn verify<T: FieldTranscript<F128>>(
        &self,
        proof: &JoinProof,
        transcript: &mut T,
    ) -> Result<(), WhirError> {
        let state = WhirBits::verify_commit_with_schedule(
            self.fixture.geometry,
            self.trace.clone(),
            &self.commitment,
            transcript,
        )?;
        self.fixture.verify_selected(
            state,
            &self.fixture.static_opening(),
            &CommittedOpeningProof::Joined(proof.clone()),
            self.selection.clone(),
            transcript,
        )
    }

    /// The verdict on a tampered proof whose challenges stay the prover's and
    /// whose grinding sites all pass, so the check that owns the tampered
    /// value rejects it. The ordinary verifier rejects it too.
    fn tampered(&self, change: impl FnOnce(&mut JoinProof)) -> WhirError {
        let mut proof = self.proof.clone();
        change(&mut proof);
        assert!(self.verify(&proof, &mut Recorded::new(LABEL)).is_err());
        let start = Recorded::new(LABEL).events().len();
        let tape = challenge_tape(&self.prover.events()[start..]);
        let mut pinned = ScriptedTranscript::scripted_by(Recorded::new(LABEL), Pinned(tape));
        self.verify(&proof, &mut pinned).unwrap_err()
    }
}

/// The prover's challenges in order, with every proof-of-work squeeze read
/// as zero bytes. A tampered absorb moves the sponge, so without the second
/// rule the next grinding site would reject first.
struct Pinned(VecDeque<F128>);

impl Script<F128> for Pinned {
    const UNPRICED: bool = true;
    fn draw(&mut self, challenges: &mut [F128]) {
        self.0.draw(challenges);
    }
    fn check_bytes(&mut self, bytes: &mut [u8]) {
        bytes.fill(0);
    }
}

/// One transcript call, with each draw counted once and each grinding site's
/// nonce absorb and squeeze folded into [`Event::Site`].
#[derive(Clone, Debug, PartialEq, Eq)]
enum Event {
    Site,
    Word(u64),
    Fields(usize),
    Draw,
}

fn events(calls: &[Call]) -> Vec<Event> {
    let mut out = Vec::new();
    let mut calls = calls.iter().peekable();
    while let Some(call) = calls.next() {
        match call {
            Call::Absorb(bytes) if bytes.len() == 8 => {
                if calls
                    .next_if(|call| matches!(call, Call::Squeeze(8)))
                    .is_some()
                {
                    out.push(Event::Site);
                } else {
                    out.push(Event::Word(u64::from_le_bytes(
                        bytes.as_slice().try_into().unwrap(),
                    )));
                }
            }
            Call::Absorb(bytes) => {
                out.push(Event::Fields(bytes.len() / 16));
            }
            Call::Challenges(values) => out.extend(values.iter().map(|_| Event::Draw)),
            Call::Squeeze(len) => panic!("an unexpected squeeze of {len} bytes"),
        }
    }
    out
}

// keep: (d) Johnson entrance prefix round-trips with transcript order
#[test]
fn johnson_entrance_prefix_round_trips() {
    let joined = Joined::new();
    let mut verifier = Recorded::new(LABEL);
    joined.verify(&joined.proof, &mut verifier).unwrap();
    assert_eq!(joined.prover.events(), verifier.events());
    assert_eq!(joined.prover.state(), verifier.state());
    assert_stock_replay(LABEL, &joined.prover);
    assert_eq!(joined.proof.samples.len(), OOD_SAMPLES);
    assert_eq!(joined.proof.trace.overflow.len(), 3);
    assert_eq!(joined.proof.statics.overflow.len(), 0);

    // A Johnson round sends u_0, u_2, e_0, e_1 and draws a, b.
    let johnson_round = [Event::Fields(4), Event::Draw, Event::Draw];
    let scalar_round = |site: bool| {
        let mut round = vec![Event::Fields(2)];
        round.extend(site.then_some(Event::Site));
        round.push(Event::Draw);
        round
    };
    let root = Event::Fields(2);
    let mut expected = vec![
        // The joint bridge phase: the 7-bit site, then α_T, γ_0, α_B, α_I and λ_S.
        Event::Site,
        Event::Draw,
        Event::Draw,
        Event::Draw,
        Event::Draw,
        Event::Draw,
    ];
    // Trace level 0 (Johnson, k = 4), a complete prefix level: its folds,
    // `root_1`, its overflow, then two samples for Johnson level 1.
    for _ in 0..4 {
        expected.extend(johnson_round.clone());
    }
    expected.extend([
        root.clone(),
        Event::Fields(4),
        Event::Draw,
        Event::Draw,
        Event::Fields(2),
    ]);
    // Trace entrance, level 1 (Johnson, k = 3): λ_1, γ_1, its folds, then
    // its overflow before `h_root`.
    expected.extend([Event::Draw, Event::Draw]);
    for _ in 0..3 {
        expected.extend(johnson_round.clone());
    }
    expected.push(Event::Fields(3));
    // Static entrance, level 0 (`Static0`, k = 2): scalar rounds at the
    // production static schedule's fold sites, with no overflow.
    let statics = Schedule::static_opening(joined.fixture.static_geometry).unwrap();
    for bits in &statics.levels()[0].fold_grind_bits {
        expected.extend(scalar_round(bits.is_some()));
    }
    // `h_root`, then the Johnson tail's sample points and answers. Every
    // entrance opens all positions, so no position words are drawn.
    expected.extend([root.clone(), Event::Draw, Event::Draw, Event::Fields(2)]);
    // λ_join and γ_join.
    expected.extend([Event::Draw, Event::Draw]);
    // Tail level 0 (Johnson, k = 1): one fold, `f_R` on two variables and one
    // overflow coefficient, then two closing rounds.
    expected.extend(johnson_round);
    expected.extend([Event::Fields(4), Event::Fields(1)]);
    for _ in 0..2 {
        expected.extend(scalar_round(false));
    }

    let start = Recorded::new(LABEL).events().len() + 1 + OOD_SAMPLES + 1;
    assert_eq!(events(&verifier.events()[start..]), expected);
}

fn flip_low_byte(value: &mut F128) {
    *value = F128::from_raw(value.to_raw() ^ 0xff);
}

// keep: (e) verifier rejects mutated Johnson entrance overflow
#[test]
fn entrance_overflow_tamper_rejects() {
    let joined = Joined::new();
    for index in 0..joined.proof.trace.overflow.len() {
        let error = joined.tampered(|proof| flip_low_byte(&mut proof.trace.overflow[index]));
        assert_eq!(
            error,
            WhirError::ClosingIdentityMismatch,
            "coefficient {index}"
        );
    }
    let error = joined.tampered(|proof| proof.trace.overflow.truncate(2));
    assert_eq!(
        error,
        WhirError::Shape {
            part: WhirPart::Overflow,
            expected: 3,
            actual: 2,
        }
    );
    let error = joined.tampered(|proof| proof.statics.overflow.push(F128::from_raw(1)));
    assert_eq!(
        error,
        WhirError::Shape {
            part: WhirPart::Overflow,
            expected: 0,
            actual: 1,
        }
    );
}

// keep: (e) verifier rejects mutated join samples
#[test]
fn join_sample_tamper_rejects() {
    let joined = Joined::new();
    for index in 0..joined.proof.samples.len() {
        let error = joined.tampered(|proof| flip_low_byte(&mut proof.samples[index]));
        assert_eq!(error, WhirError::ClosingIdentityMismatch, "sample {index}");
    }
    let error = joined.tampered(|proof| proof.samples.truncate(OOD_SAMPLES - 1));
    assert_eq!(
        error,
        WhirError::Shape {
            part: WhirPart::CommitSamples,
            expected: OOD_SAMPLES,
            actual: OOD_SAMPLES - 1,
        }
    );
}

// keep: (d) Johnson static body round-trips through the wire codec
#[test]
fn static_body_with_johnson_level_one_round_trips() {
    let fixture = Fixture::new(6, 16);
    let schedule = Schedule::static_opening(fixture.static_geometry)
        .unwrap()
        .with_johnson_level(1)
        .unwrap();
    let mut prover = Recorded::new(LABEL);
    let proof = open_static_with_schedule(
        &fixture.statics,
        &fixture.static_opening(),
        schedule.clone(),
        &mut prover,
    )
    .unwrap();
    let WhirLevelMessage::Intermediate {
        values, overflow, ..
    } = &proof.levels[0].message
    else {
        panic!("an intermediate level 0")
    };
    assert_eq!(values.len(), OOD_SAMPLES);
    assert_eq!(overflow.len(), 0);
    assert_eq!(
        proof.levels[1].message.overflow().len(),
        schedule.levels()[1].k
    );
    let mut verifier = Recorded::new(LABEL);
    WhirBits::verify_static_opening_with_schedule(
        &fixture.static_state(),
        &fixture.static_opening(),
        &proof,
        schedule,
        &mut verifier,
    )
    .unwrap();
    assert_eq!(prover.events(), verifier.events());
    assert_stock_replay(LABEL, &prover);
}
