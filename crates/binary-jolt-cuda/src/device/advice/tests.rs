use binary_jolt_transcript::schedule::{run_host_transcript, OpSink, ProducerInputs, RoundMessage};
use common::jolt_device::{MemoryConfig, MemoryLayout};

use super::{capture, instance, round_pow_bits, schedule, schedule_values, verify_single};
use super::{AdviceRegion, BinaryJoltTranscript, Failure, SingleSumcheckProof, DEGREE, F128};

struct FakeRounds(F128);

impl OpSink for FakeRounds {
    fn computed_field(&mut self, _: u32, _: ProducerInputs<'_>) -> Result<F128, Failure> {
        Ok(self.0)
    }

    fn round_message(
        &mut self,
        _: u32,
        input: ProducerInputs<'_>,
    ) -> Result<RoundMessage, Failure> {
        let claim = input
            .recorded
            .squeezed
            .iter()
            .fold(self.0, |claim, &r| claim * r);
        Ok(RoundMessage {
            compressed: vec![F128::from_raw(0); DEGREE],
            omitted: claim,
        })
    }
}

// keep: (d) the device program reproduces the canonical scalar sumcheck transcript
#[test]
#[expect(
    clippy::unwrap_used,
    reason = "fixture geometry and transcript must be valid"
)]
fn scheduled_advice_rounds_match_scalar_sumcheck() {
    let layout = MemoryLayout::new(&MemoryConfig {
        max_input_size: 8,
        max_trusted_advice_size: 0,
        max_untrusted_advice_size: 256,
        max_output_size: 8,
        stack_size: 8,
        heap_size: 8,
        program_size: Some(32),
    });
    let region = AdviceRegion::new(&layout, 104).unwrap();
    let evaluation = F128::from_raw(0x9ffb_c829_35a2_7baf);
    let mut scheduled: BinaryJoltTranscript = region.commit_session().unwrap();
    let mut canonical: BinaryJoltTranscript = region.commit_session().unwrap();
    let rounds = u32::from(region.log_words());
    let bits = round_pow_bits::<F128, BinaryJoltTranscript>(DEGREE).unwrap();
    let schedule = schedule(rounds, bits).unwrap();
    let (records, _) = run_host_transcript(
        &schedule,
        &mut scheduled,
        &mut schedule_values(rounds as usize),
        &mut FakeRounds(evaluation),
    )
    .unwrap();
    let proof = SingleSumcheckProof {
        rounds: records
            .rounds
            .into_iter()
            .map(|wire| wire.compressed)
            .collect(),
        pow_nonces: records.nonces.into_iter().flatten().collect(),
    };
    let verified = verify_single(&instance(&region, evaluation), &proof, &mut canonical).unwrap();
    assert_eq!(verified.challenges, records.squeezed);
    assert_eq!(
        capture(&mut canonical).unwrap(),
        capture(&mut scheduled).unwrap()
    );
}
