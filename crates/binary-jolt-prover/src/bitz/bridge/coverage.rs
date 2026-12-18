//! Existing product kernels for the committed record-and-pointer relation.

use super::members::BridgeMember;
use crate::stages::hosted::HostedProver;
use binary_jolt_arith::BitsRow;
use binary_jolt_verifier::bitz::bridge::coverage::RecordReduction;
#[cfg(test)]
use binary_jolt_verifier::proof::RouterCycleValues;
#[cfg(test)]
use jolt_field::{Zero, F128};
use jolt_verifier::VerifierError;

/// Builds the hosted member from actual original-root cells. The first d
/// pointer outputs are reused by the record relation and mirror certificate.
pub fn member(
    reduction: &RecordReduction,
    rows: &[BitsRow],
) -> Result<Box<dyn HostedProver>, VerifierError> {
    Ok(Box::new(BridgeMember::committed(reduction, rows)?))
}

/// Router-cycle values whose only nonzero claim is `Advice(r_3)`.
#[cfg(test)]
pub(super) fn advice_values(advice: F128) -> RouterCycleValues {
    let zero = F128::zero();
    RouterCycleValues {
        straddle: None,
        rs1_value: zero,
        rs2_value: zero,
        rd_pre_value: zero,
        imm: zero,
        fall_through_pc: zero,
        pc_plus_imm: zero,
        pc: zero,
        next_pc: zero,
        variant_bits: zero,
        variant: zero,
        advice: Some(advice),
        shift_kind: zero,
        pos_ra_0: zero,
        pos_ra_1: zero,
        ram_read_value: zero,
        access_kind: zero,
        inc: None,
        key_kind: zero,
        branch: zero,
        should_branch: zero,
        exit: None,
        common_inc_link: None,
        ports: Default::default(),
    }
}

#[cfg(test)]
mod tests;

#[cfg(test)]
mod equation_tests;
