//! Scripted inspection and native replay for the lane sponge.

#[cfg(feature = "prover-grinding")]
use jolt_transcript::RegrindingTranscript as SpongeRegrindingTranscript;
#[cfg(feature = "lane-cursor")]
use jolt_transcript::Script;
use jolt_transcript::{ProverState, ScriptedTranscript};

use crate::{inspect_prover_lane, LaneInspection, LaneKeccak};
#[cfg(feature = "lane-cursor")]
use crate::{LaneCursor, LaneTranscript};

/// Read-only lane inspection of a scripted prover transcript.
pub trait ScriptedLaneInspection {
    /// Full lane state and byte cursors for read-only effect comparisons.
    fn state(&self) -> LaneInspection;
}

impl<F, S> ScriptedLaneInspection for ScriptedTranscript<ProverState<LaneKeccak>, F, S> {
    fn state(&self) -> LaneInspection {
        inspect_prover_lane(self.inner())
    }
}

/// Native replay adapter for tests targeting algebraic checks after a mutation.
/// Every public PoW site searches anew using production `public_grind`; supplied
/// nonces are ignored, but challenges, pricing and sponge effects stay native.
#[cfg(feature = "prover-grinding")]
pub type RegrindingTranscript = SpongeRegrindingTranscript<LaneKeccak>;

#[cfg(feature = "lane-cursor")]
impl<T: LaneTranscript, F, S: Script<F>> LaneTranscript for ScriptedTranscript<T, F, S> {
    fn lane_cursor(&self) -> LaneCursor {
        self.inner().lane_cursor()
    }
}

#[cfg(all(feature = "lane-cursor", feature = "prover-grinding"))]
impl LaneTranscript for RegrindingTranscript {
    fn lane_cursor(&self) -> LaneCursor {
        LaneCursor::from_sponge(self.sponge())
    }
}

#[cfg(all(test, feature = "prover-grinding", feature = "test-codecs"))]
mod replay_tests {
    #![expect(
        clippy::unwrap_used,
        reason = "fixture setup and independent native comparisons"
    )]
    use super::*;
    use crate::LANE_RATE_BYTES;
    use jolt_field::F128;
    use jolt_transcript::{
        protocol_tag, session_id, FieldTranscript, KeepChallenges, ProverTranscript, Script,
        Transcript, TranscriptEvent,
    };

    #[test]
    fn native_replay_keeps_public_pow_check_and_successor_state() {
        let mut transcript = ScriptedTranscript::<ProverState<LaneKeccak>,F128,KeepChallenges>::from_native_session(
            &session_id(), &protocol_tag(b"native-replay-test"),KeepChallenges,
        );
        transcript.append_values(&[37u64; 8]);
        assert_eq!(transcript.state().absorb_pos, LANE_RATE_BYTES);
        let prefix = transcript.events().len();
        let nonce = transcript.public_grind(3).unwrap().unwrap();
        let challenge: F128 = transcript.challenge().unwrap();
        let mut independent = transcript.inner_at(prefix);
        independent.check_public_grind(3, Some(nonce)).unwrap();
        assert_eq!(
            FieldTranscript::<F128>::challenge(&mut independent).unwrap(),
            challenge
        );
        assert_eq!(inspect_prover_lane(&independent), transcript.state());
        let replay = transcript.fork();
        assert_eq!(replay.events(), transcript.events());
        assert_eq!(replay.state(), transcript.state());
    }

    #[test]
    fn regrinding_uses_native_search_and_preserves_the_successor() {
        let tag = protocol_tag(b"round-regrind-test");
        let mut replay = RegrindingTranscript::new(ProverState::new(&session_id(), &tag));
        replay.append(&37u64);
        let mut normal = ProverState::<LaneKeccak>::new(&session_id(), &tag);
        normal.append(&37u64);
        let prepared = crate::prepare_public_grind(&normal).unwrap();
        let stale = (0..1u64 << 15)
            .find(|&nonce| prepared.check_word(nonce) & 255 != 0)
            .unwrap();
        assert!(normal.check_public_grind(8, Some(stale)).is_err());
        let mut expected = ProverState::<LaneKeccak>::new(&session_id(), &tag);
        expected.append(&37u64);
        let least = expected.public_grind(8).unwrap();
        assert_eq!(least, prepared.search(8).unwrap());
        replay.check_public_grind(8, Some(stale)).unwrap();
        assert_eq!(replay.sponge().inspect(), inspect_prover_lane(&expected));
        let actual: F128 = replay.challenge().unwrap();
        let wanted: F128 = expected.challenge().unwrap();
        assert_eq!(actual, wanted);
        replay.check_public_grind(0, None).unwrap();
        assert_eq!(replay.sponge().inspect(), inspect_prover_lane(&expected));
    }

    #[derive(Clone)]
    struct ReplaceMessage;
    impl Script<F128> for ReplaceMessage {
        const UNPRICED: bool = false;
        fn draw(&mut self, _values: &mut [F128]) {}
        fn absorb_bytes(&mut self, bytes: &mut Vec<u8>) {
            bytes.copy_from_slice(&19u64.to_le_bytes());
        }
    }
    #[test]
    fn native_absorb_override_records_and_replays_actual_bytes() {
        let tag = protocol_tag(b"native-override-test");
        let mut transcript=ScriptedTranscript::<ProverState<LaneKeccak>,F128,ReplaceMessage>::from_native_session(&session_id(),&tag,ReplaceMessage);
        transcript.append(&11u64);
        assert_eq!(
            transcript.events(),
            &[TranscriptEvent::Absorb(19u64.to_le_bytes().to_vec())]
        );
        let mut independent = ProverState::<LaneKeccak>::new(&session_id(), &tag);
        independent.append(&19u64);
        let expected: F128 = independent.challenge().unwrap();
        assert_eq!(transcript.challenge().unwrap(), expected);
        assert_eq!(transcript.fork().state(), inspect_prover_lane(&independent));
    }
}
