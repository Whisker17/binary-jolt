//! Challenge counts for the surviving common increment link.
use super::support;
use binary_jolt_transcript::ScriptedLaneInspection;
use binary_jolt_verifier::transcript::recorded_fixture;
use jolt_field::F128;
use jolt_transcript::FieldTranscript;
use jolt_verifier::stages::relations::ConcreteSumcheck;
const LABEL: &[u8] = b"increment-link-challenge-count";
/// The challenge draw is the transcript's: a twin transcript drawing the same
/// number of plain challenges lands in the same state.
#[test]
fn bits_reduction_draws_five_challenges_unlinked_and_six_linked() {
    let (statement, preprocessing, witness) = support::separating_fixture();
    let reference = support::reference_batches(&statement, &preprocessing, &witness);
    let batch = &reference.reduce_cycles.inputs.batch;
    let unlinked = batch.bits_reduction.clone();
    assert!(!unlinked.is_linked());
    assert!(unlinked.input_points().inc_link.is_none());
    for (reduction, count) in [(unlinked.clone(), 5), (unlinked.with_inc_link(), 6)] {
        let mut transcript = recorded_fixture(LABEL);
        let mut twin = recorded_fixture(LABEL);
        let challenges = reduction.draw_challenges(&mut transcript).unwrap();
        let drawn: Vec<F128> = (0..count).map(|_| twin.challenge().unwrap()).collect();
        assert_eq!(transcript.state(), twin.state(), "{count} draws");
        assert_eq!(challenges.inc, drawn[4]);
        assert_eq!(challenges.inc_link, drawn.get(5).copied());
        assert_eq!(reduction.input_points().inc_link.is_some(), count == 6);
    }
}
