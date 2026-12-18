use super::*;
use crate::bitz::{
    bridge::bigint::BigintBridgeProof,
    proof::{wire::WireBound, ArithmeticProof, IntegerProof},
};

pub(super) fn payload_bound<S: BitsCommitmentScheme>(
    checked: &CheckedInputs<'_, S>,
) -> Result<u64, BinaryJoltVerifierError> {
    let families = checked.families();
    let mut bound = WireBound::default();
    if families.has_bigint_records() {
        bound.append(BigintBridgeProof::wire_bound(families)?)?;
    }
    if families.layout().configuration().m() {
        bound.append(IntegerProof::wire_bound(&checked.integer_context()?)?)?;
    } else if let Some(shape) = checked.bigint_arithmetic() {
        bound.append(ArithmeticProof::wire_bound(shape)?)?;
    }
    Ok(bound.bytes())
}
