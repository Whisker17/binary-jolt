//! Combine trace gathers at the shared router cycle point.

use crate::stages::{hosted::HostedMember, reduce::cycles::bits_reduction::BitsColumnClaim};
use jolt_field::F128;
use jolt_verifier::VerifierError;

pub(super) struct JoinedCycle<'a> {
    members: Vec<&'a dyn HostedMember>,
    outputs: Vec<F128>,
}

impl<'a> JoinedCycle<'a> {
    pub(super) fn new(members: impl Iterator<Item = &'a dyn HostedMember>) -> Option<Self> {
        let members: Vec<_> = members.collect();
        if members.is_empty() {
            return None;
        }
        let outputs = members
            .iter()
            .flat_map(|m| m.output_claims().iter().copied())
            .collect();
        Some(Self { members, outputs })
    }
}

impl HostedMember for JoinedCycle<'_> {
    fn absorbs_input(&self) -> bool {
        self.members.iter().any(|m| m.absorbs_input())
    }

    fn degrees(&self) -> &[usize] {
        self.members.first().map_or(&[], |m| m.degrees())
    }

    fn input_claim(&self) -> F128 {
        self.members.iter().map(|m| m.input_claim()).sum()
    }

    fn output_claims(&self) -> &[F128] {
        &self.outputs
    }

    fn expected_final_claim(&self, point: &[F128]) -> Result<F128, VerifierError> {
        self.members
            .iter()
            .map(|m| m.expected_final_claim(point))
            .sum()
    }
}

pub fn merge_columns(
    first: Option<BitsColumnClaim<F128>>,
    second: Option<BitsColumnClaim<F128>>,
) -> Option<BitsColumnClaim<F128>> {
    match (first, second) {
        (Some(mut first), Some(second)) => {
            first.value += second.value;
            first.support.extend(second.support);
            Some(first)
        }
        (first, second) => first.or(second),
    }
}
