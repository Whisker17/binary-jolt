use super::{gkr_schedule, Challenger, Shape, TranscriptPolicy, F128};
use binary_jolt_transcript::schedule::Op;
use binary_jolt_transcript::LaneKeccak;
use jolt_field::{CanonicalBytes, CanonicalEncoding};
use jolt_transcript::{ProverState, Script, ScriptedTranscript};
use std::collections::VecDeque;

pub(super) const POLICY: TranscriptPolicy = TranscriptPolicy {
    label_prefix: None,
    field_prefix: None,
    grind_bits: |_| 0,
};

pub(super) struct ChallengerScript<'a> {
    ch: &'a mut dyn Challenger,
    filtered: VecDeque<bool>,
    label: bool,
    redraw: bool,
}

impl Script<F128> for ChallengerScript<'_> {
    const UNPRICED: bool = false;

    fn absorb_bytes(&mut self, bytes: &mut Vec<u8>) {
        self.redraw = false;
        if std::mem::replace(&mut self.label, false) {
            let len = u64::from_le_bytes(bytes[..8].try_into().unwrap());
            let len = usize::try_from(len).unwrap();
            self.ch.observe_label(&bytes[8..8 + len]);
        } else {
            for field in bytes.as_chunks::<{ F128::NUM_BYTES }>().0 {
                self.ch.observe(F128::from_bytes_le_checked(field).unwrap());
            }
        }
    }

    fn draw(&mut self, challenges: &mut [F128]) {
        for challenge in challenges {
            *challenge = if self.redraw {
                self.ch.redraw()
            } else {
                self.redraw = self.filtered.pop_front().unwrap();
                self.ch.sample()
            };
        }
    }
}

// The legacy goldens hash the test challenger's draws. The runner uses those
// draws while the verifier still calls the challenger without this bridge.
pub(super) fn tape(
    ch: &mut dyn Challenger,
    shape: Shape,
) -> ScriptedTranscript<ProverState<LaneKeccak>, F128, ChallengerScript<'_>> {
    let plan = gkr_schedule(shape, POLICY).unwrap();
    let mut filtered = VecDeque::new();
    for op in plan.schedule().ops() {
        match op {
            Op::Squeeze { into } => {
                filtered.extend(std::iter::repeat_n(false, into.len as usize));
            }
            Op::SqueezeFiltered { .. } => filtered.push_back(true),
            _ => {}
        }
    }
    let script = ChallengerScript {
        ch,
        filtered,
        label: true,
        redraw: false,
    };
    ScriptedTranscript::scripted_by(ProverState::new(&[0; 32].into(), &0u64), script)
}
