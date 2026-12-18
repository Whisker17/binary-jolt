use binary_jolt_verifier::{
    error::BinaryJoltVerifierError,
    statement::CheckedInputs,
    test_utils::transcript_inventory::{observe_family_claim_counts, MixedPhaseInventory},
    transcript::RecordedTranscript,
    whir::WhirBits,
};

pub(super) fn check(
    checked: &CheckedInputs<'_, WhirBits>,
    proof: &[u8],
    replay: impl FnOnce() -> Result<RecordedTranscript, BinaryJoltVerifierError>,
) -> RecordedTranscript {
    let (recorded, family_claim_counts) = observe_family_claim_counts(replay).unwrap();
    MixedPhaseInventory::from_recorded(&recorded, checked, proof)
        .unwrap()
        .assert_production_block_bounds(&recorded, checked, proof, family_claim_counts);
    recorded
}
