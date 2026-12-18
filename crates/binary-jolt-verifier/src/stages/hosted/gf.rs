//! Binary multiplication's product member of the constraint sum-check.

use super::HostedMember;
use crate::points;
use binary_jolt_arith::family::capacity::RecordEntries;
use binary_jolt_arith::FamilyKind;
use jolt_field::F128;
use jolt_verifier::VerifierError;

/// The first three values go to the gather. The last opens the committed product term.
#[derive(Clone, Debug)]
pub struct ProductEndpoint {
    pub family: FamilyKind,
    pub point: Vec<F128>,
    pub values: [F128; 4],
}

pub fn rounds(records: &RecordEntries) -> impl Iterator<Item = (FamilyKind, usize)> + '_ {
    [FamilyKind::GfMultiply, FamilyKind::CarrylessMultiply]
        .into_iter()
        .filter_map(|family| {
            let capacity = records.family_capacity(family);
            Some((family, capacity.checked_sub(1)?.bit_width() as usize))
        })
}

pub fn degrees(rounds: usize) -> Vec<usize> {
    vec![3; rounds]
}

pub(crate) struct ProductCheck {
    pub tau: Vec<F128>,
    pub degrees: Vec<usize>,
    pub values: [F128; 4],
}

impl HostedMember for ProductCheck {
    fn degrees(&self) -> &[usize] {
        &self.degrees
    }

    fn input_claim(&self) -> F128 {
        F128::default()
    }

    fn absorbs_input(&self) -> bool {
        false
    }

    fn output_claims(&self) -> &[F128] {
        &self.values
    }

    fn expected_final_claim(&self, point: &[F128]) -> Result<F128, VerifierError> {
        let weight = points::eq(&self.tau, point).map_err(|error| {
            VerifierError::StageClaimSumcheckFailed {
                stage: "spartan.outer".to_owned(),
                reason: error.to_string(),
            }
        })?;
        let [a, b, virtual_product, high] = self.values;
        Ok(weight * (a * b + virtual_product + high))
    }
}
