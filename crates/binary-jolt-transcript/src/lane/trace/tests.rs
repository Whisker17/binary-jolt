#![expect(
    clippy::indexing_slicing,
    clippy::panic,
    clippy::unwrap_used,
    reason = "hand-built permutation traces"
)]

use spongefish::{DuplexSpongeInit, DuplexSpongeInterface};

use super::super::{permute, LaneKeccak, LANE_RATE_BYTES};
use super::{
    trace_permutations, PermutationEvent, SuffixChecker, SuffixViolation, TraceError, TraceSummary,
};

const SESSION: [u8; 32] = [0x5a; 32];
const ZERO: [u64; 25] = [0; 25];
const START: PermutationEvent = PermutationEvent::Start { instance: 0 };
const FORK: PermutationEvent = PermutationEvent::Fork {
    parent: 0,
    child: 1,
};

fn permuted(input: [u64; 25]) -> [u64; 25] {
    let mut output = input;
    permute(&mut output);
    output
}

fn permute_event(instance: u64, input: [u64; 25]) -> PermutationEvent {
    PermutationEvent::Permute {
        instance,
        input,
        output: permuted(input),
    }
}

fn candidate_event(instance: u64, input: [u64; 25]) -> PermutationEvent {
    PermutationEvent::Candidate {
        instance,
        input,
        output: permuted(input),
    }
}

fn with_lane(mut state: [u64; 25], lane: usize, word: u64) -> [u64; 25] {
    state[lane] = word;
    state
}

fn verdict(accepted: &[PermutationEvent], last: &PermutationEvent) -> Result<(), SuffixViolation> {
    let mut checker = SuffixChecker::default();
    for &event in accepted {
        checker.observe(event).unwrap();
    }
    checker.observe(*last)
}

/// Absorbs and squeezes on both sides of the rate boundary, empty operations,
/// and clones taken before the first permutation, after a lazy full absorb,
/// and from another clone. The counts follow from the 128-byte rate.
#[test]
fn live_sequences_and_clones_keep_the_suffix() {
    let ((), summary) = trace_permutations(|| {
        let mut live = LaneKeccak::init(&SESSION);
        let mut fresh = live.clone();
        let _ = live.absorb(&[]).squeeze(&mut []);
        let _ = live.absorb(&[0x11; LANE_RATE_BYTES - 32]);
        let _ = live.absorb(&[0x22; 3]);
        let mut forked = live.clone();
        let _ = live.squeeze(&mut [0; 2 * LANE_RATE_BYTES + 5]);
        let _ = forked
            .absorb(&[0x33; LANE_RATE_BYTES + 1])
            .squeeze(&mut [0; 8]);
        let mut nested = forked.clone();
        let _ = nested.squeeze(&mut [0; LANE_RATE_BYTES]);
        let _ = fresh.absorb(&[0x44; 8]).squeeze(&mut [0; 8]);
    })
    .unwrap();
    assert_eq!(
        summary,
        TraceSummary {
            starts: 1,
            forks: 3,
            permutations: 8,
            candidates: 0,
        }
    );
}

/// A full prover transcript with a lazy full-rate grind, replayed by the
/// verifier. The prepared clone permutes once, then every candidate the
/// search evaluates starts from that clone's output.
#[cfg(feature = "prover-grinding")]
#[test]
fn grinding_transcripts_keep_the_suffix_for_every_candidate() {
    use crate::prepare_public_grind;
    use jolt_transcript::{protocol_tag, ProverState, ProverTranscript, Transcript, VerifierState};
    use spongefish::SessionId;

    let instance = protocol_tag(b"suffix-trace");
    let bits = 6;
    let ((nonce, prepared_candidates), summary) = trace_permutations(|| {
        let mut prover = ProverState::<LaneKeccak>::new(&SessionId::from(SESSION), &instance);
        prover.public_message_as(&[0x76u8; LANE_RATE_BYTES - 64], |bytes| bytes.as_slice());
        let prepared = prepare_public_grind(&prover).unwrap();
        assert_eq!(prepared.nonce_word_index(), 0);
        let (searched, candidates) = prepared.search_from(bits, 0).unwrap();
        let nonce = prover.public_grind(bits).unwrap();
        assert_eq!(nonce, searched);
        let challenge = prover.verifier_message::<[u8; 16]>();
        let mut verifier = VerifierState::<LaneKeccak>::new(
            &SessionId::from(SESSION),
            &instance,
            prover.narg_string(),
        );
        verifier.public_message_as(&[0x76u8; LANE_RATE_BYTES - 64], |bytes| bytes.as_slice());
        verifier.check_public_grind(bits, nonce).unwrap();
        assert_eq!(verifier.verifier_message::<[u8; 16]>(), challenge);
        (nonce.unwrap(), candidates)
    })
    .unwrap();
    assert!(summary.permutations >= 4);
    if cfg!(feature = "arch") {
        assert!(summary.candidates >= 2 * (nonce + 1));
        assert!(summary.candidates >= prepared_candidates);
    } else {
        assert_eq!(summary.candidates, 0);
        assert!(summary.forks > 2 * nonce);
    }
}

/// A one-bit write to lane 20 between two squeezes leaves the permutation
/// count unchanged; the trace rejects the next permutation.
#[test]
fn trace_rejects_a_live_suffix_write_with_unchanged_counts() {
    let run = |corrupt: bool| {
        let mut sponge = LaneKeccak::init(&SESSION);
        let _ = sponge.squeeze(&mut [0; 8]);
        if corrupt {
            sponge.state[20] ^= 1;
        }
        let _ = sponge.absorb(&[0; 8]).squeeze(&mut [0; 8]);
        sponge.work_counts()
    };
    let (honest, _) = trace_permutations(|| run(false)).unwrap();
    let mut corrupt = None;
    let error = trace_permutations(|| corrupt = Some(run(true))).unwrap_err();
    assert_eq!(corrupt, Some(honest));
    let TraceError::Violation {
        first: SuffixViolation::SuffixWrite {
            expected, found, ..
        },
        count: 1,
    } = error
    else {
        panic!("expected one suffix write, got {error:?}");
    };
    assert_eq!(found[4], expected[4] ^ 1);
}

#[test]
fn nested_traces_are_refused() {
    let ((), _) = trace_permutations(|| {
        assert_eq!(
            trace_permutations(|| ()).map(|_| ()),
            Err(TraceError::Active)
        );
    })
    .unwrap();
}

#[test]
fn fresh_instances_start_from_a_zero_suffix() {
    assert_eq!(
        verdict(&[START], &permute_event(0, with_lane(ZERO, 15, 7))),
        Ok(())
    );
    assert!(matches!(
        verdict(&[START], &permute_event(0, with_lane(ZERO, 16, 7))),
        Err(SuffixViolation::SuffixWrite { instance: 0, .. })
    ));
}

/// Every lane of the suffix is checked against the preceding output, and a
/// rate write before the next permutation is allowed.
#[test]
fn each_suffix_lane_must_equal_the_preceding_output() {
    let first = with_lane(ZERO, 3, 9);
    let accepted = [START, permute_event(0, first)];
    let output = permuted(first);
    assert_eq!(
        verdict(&accepted, &permute_event(0, with_lane(output, 0, 1))),
        Ok(())
    );
    for lane in 16..25 {
        let input = with_lane(output, lane, output[lane] ^ 1);
        let Err(SuffixViolation::SuffixWrite {
            instance: 0,
            expected,
            found,
        }) = verdict(&accepted, &permute_event(0, input))
        else {
            panic!("lane {lane} write accepted");
        };
        assert_eq!(expected.as_slice(), &output[16..]);
        assert_eq!(found.as_slice(), &input[16..]);
    }
}

/// A clone starts from its parent's state at the fork, not the parent's
/// later state or a fresh zero state.
#[test]
fn clones_inherit_the_parent_state_at_the_fork() {
    let parent_output = permuted(ZERO);
    let early = [START, FORK, permute_event(0, ZERO)];
    assert_eq!(verdict(&early, &permute_event(1, ZERO)), Ok(()));
    assert!(verdict(&early, &permute_event(1, parent_output)).is_err());

    let late = [START, permute_event(0, ZERO), FORK];
    assert_eq!(verdict(&late, &permute_event(1, parent_output)), Ok(()));
    assert!(verdict(&late, &permute_event(1, ZERO)).is_err());
}

/// After normalization a nonce index is at most 15; word 16 is capacity.
/// Candidates leave the prepared instance's state unchanged.
#[test]
fn candidates_may_overwrite_only_the_rate() {
    let prepared = permuted(ZERO);
    let accepted = [
        START,
        permute_event(0, ZERO),
        candidate_event(0, with_lane(prepared, 15, 3)),
    ];
    assert_eq!(verdict(&accepted, &permute_event(0, prepared)), Ok(()));
    assert!(matches!(
        verdict(&accepted, &candidate_event(0, with_lane(prepared, 16, 3))),
        Err(SuffixViolation::SuffixWrite { instance: 0, .. })
    ));
}

#[test]
fn outputs_must_be_the_permutation_of_their_inputs() {
    for last in [
        PermutationEvent::Permute {
            instance: 0,
            input: ZERO,
            output: ZERO,
        },
        PermutationEvent::Candidate {
            instance: 0,
            input: ZERO,
            output: with_lane(permuted(ZERO), 24, 0),
        },
    ] {
        assert_eq!(
            verdict(&[START], &last),
            Err(SuffixViolation::WrongOutput(0))
        );
    }
}

#[test]
fn instances_must_be_live_and_distinct() {
    let end = PermutationEvent::End { instance: 0 };
    let child = PermutationEvent::Start { instance: 1 };
    let unknown = SuffixViolation::UnknownInstance(0);
    for (accepted, last, violation) in [
        (&[][..], permute_event(0, ZERO), unknown),
        (&[START, end], candidate_event(0, ZERO), unknown),
        (&[], FORK, unknown),
        (&[START, end], end, unknown),
        (&[START], START, SuffixViolation::DuplicateInstance(0)),
        (&[START, child], FORK, SuffixViolation::DuplicateInstance(1)),
    ] {
        assert_eq!(
            verdict(accepted, &last),
            Err(violation),
            "{last:?} after {accepted:?}"
        );
    }
}
