//! The two live Bits maps and their typed output claims.
use crate::plane::{BinaryJoltPlane, BinaryWitnessView, DigitWord};
use crate::state::BinaryProofState;
#[cfg(feature = "allocative")]
use allocative::Allocative;
use binary_jolt_kernels::reduction::{BitsReductionCore, BitsReductionInputs, BitsReductionPlan};
use binary_jolt_kernels::BinaryJoltKernelError;
use binary_jolt_verifier::stages::reduce::cycles::{
    bits_reduction::{BitsReductionInputClaims, BitsReductionOutputClaims},
    BitsReduction,
};
use jolt_field::{One, F128};
use jolt_kernels::{
    KernelError, PrepareKernelWithPlane, ProverInputs, SumcheckKernel, SumcheckKernelError,
};
use jolt_poly::UnivariatePoly;
use jolt_sumcheck::{ProveRounds, SumcheckError};
use std::sync::Arc;

/// Builds the two grouped reduction tables; returns committed columns at the bound cycle point.
#[derive(Default)]
pub struct BitsReductionPrepare;

#[cfg_attr(feature = "allocative", derive(Allocative))]
pub(crate) struct BitsKernel {
    #[cfg_attr(feature = "allocative", allocative(skip))]
    pub(crate) core: BitsCore,
}

pub(crate) enum BitsCore {
    Host(BitsReductionCore),
}

impl<D: DigitWord>
    PrepareKernelWithPlane<F128, BitsReduction<F128>, BinaryJoltPlane, BinaryProofState<D>>
    for BitsReductionPrepare
{
    fn prepare_with_plane(
        &self,
        session: &mut BinaryProofState<D>,
        witness: BinaryWitnessView<'_>,
        inputs: ProverInputs<'_, F128, BitsReduction<F128>>,
    ) -> Result<
        Box<dyn SumcheckKernel<F128, BinaryProofState<D>, Relation = BitsReduction<F128>>>,
        KernelError<F128>,
    > {
        let c = inputs.challenges;
        let mut coefficients = [
            c.variant_bits,
            c.pos_ra_0,
            c.pos_ra_1,
            c.should_branch,
            c.inc,
        ];
        let mut claims = [
            inputs.claims.variant_bits,
            inputs.claims.pos_ra_0,
            inputs.claims.pos_ra_1,
            inputs.claims.should_branch,
            inputs.claims.inc,
        ];
        let mut supports = inputs.relation.weights().clone();
        // The extra claims share ShouldBranch's point, so fold them into its
        // functional and give that leg unit coefficient.
        let inc_link = c
            .inc_link
            .zip(inputs.claims.inc_link)
            .map(|(coefficient, claim)| {
                let [.., inc] = &supports;
                (inc.clone(), coefficient, claim)
            });
        let bridge = c
            .bridge
            .zip(inputs.claims.bridge)
            .map(|(coefficient, claim)| {
                (
                    inputs.relation.bridge_support().to_vec(),
                    coefficient,
                    claim,
                )
            });
        let straddle = c
            .straddle
            .as_ref()
            .map(|claim| (claim.support.clone(), F128::one(), claim.value));
        let folded = inc_link
            .into_iter()
            .chain(bridge)
            .chain(straddle)
            .collect::<Vec<_>>();
        if !folded.is_empty() {
            let [.., branch, _] = &mut supports;
            for (_, weight) in branch.iter_mut() {
                *weight *= c.should_branch;
            }
            claims[3] *= c.should_branch;
            coefficients[3] = F128::one();
            for (support, coefficient, claim) in folded {
                branch.extend(
                    support
                        .iter()
                        .map(|&(column, weight)| (column, coefficient * weight)),
                );
                claims[3] += coefficient * claim;
            }
        }
        let plan = BitsReductionPlan::new(BitsReductionInputs {
            columns: witness.layout.columns(),
            supports: &supports,
            coefficients,
            claims,
            pos_zero: inputs.relation.pos_zero(),
            points: [
                inputs.relation.r_3().to_vec(),
                inputs.relation.r_5().to_vec(),
            ],
        })
        .map_err(BinaryJoltKernelError::from)?;
        let trace = session.prepare_source()?;
        let backing = witness.bits.host()?;
        let core = BitsReductionCore::new_from_trace(
            Arc::clone(&trace),
            trace.source().layout().column_map(),
            plan,
            Arc::clone(backing),
            witness.bits.len(),
        )
        .map_err(BinaryJoltKernelError::from)?;
        Ok(Box::new(BitsKernel {
            core: BitsCore::Host(core),
        }))
    }
}

impl ProveRounds<F128> for BitsKernel {
    fn num_rounds(&self) -> usize {
        match &self.core {
            BitsCore::Host(core) => core.num_rounds(),
        }
    }
    fn prove_round(
        &mut self,
        bind: Option<F128>,
        round: usize,
        previous_claim: F128,
    ) -> Result<UnivariatePoly<F128>, SumcheckError<F128>> {
        match &mut self.core {
            BitsCore::Host(core) => core.prove_round(bind, round, previous_claim),
        }
    }
    fn finish_rounds(&mut self, bind: F128) -> Result<(), SumcheckError<F128>> {
        match &mut self.core {
            BitsCore::Host(core) => core.finish_rounds(bind),
        }
    }
}

impl<D: DigitWord> SumcheckKernel<F128, BinaryProofState<D>> for BitsKernel {
    type Relation = BitsReduction<F128>;
    fn output_claims(
        &mut self,
        _inputs: &BitsReductionInputClaims<F128>,
    ) -> Result<BitsReductionOutputClaims<F128>, SumcheckKernelError<F128>> {
        let columns = match &self.core {
            BitsCore::Host(core) => core.columns(),
        }
        .map_err(BinaryJoltKernelError::from)?
        .to_vec();
        Ok(BitsReductionOutputClaims { columns })
    }
}
