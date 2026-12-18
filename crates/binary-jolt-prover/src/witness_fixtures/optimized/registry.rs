//! Final-RAM admission for the CPU registry.
#![expect(
    clippy::unwrap_used,
    reason = "fixture failures fail their enclosing test"
)]

use super::support;

use binary_jolt_prover::{
    backend::BinaryJoltBackend, commitment::transparent::TransparentBits,
    error::BinaryJoltProverError, prover::prove,
};
use std::sync::Arc;
#[test]
fn final_ram_admission_rejects_each_available_slot_and_its_complement() {
    let (statement, verifier, mut witness) = support::counting_loop();
    let preprocessing = verifier;
    let expected = witness.final_ram.len();
    let _ = Arc::get_mut(&mut witness.final_ram).unwrap().pop();
    assert!(matches!(
        prove::<TransparentBits>(&preprocessing, &statement, &witness, &BinaryJoltBackend::optimized()),
        Err(BinaryJoltProverError::FinalRamLength { expected: found_expected, found })
            if found_expected == expected && found == expected - 1
    ));
}
