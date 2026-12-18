//! `RouterShortCore` over the one-lane domain: the shared
//! folds against the lane column weights instead of `eq(w, ·)`.

use crate::plane::{BinaryJoltPlane, BinaryWitnessView, DigitWord};
use crate::state::BinaryProofState;
#[cfg(feature = "allocative")]
use allocative::Allocative;
use binary_jolt_kernels::router::shape::RouterError;
use binary_jolt_kernels::router::short::RouterShortCore;
use binary_jolt_kernels::BinaryJoltKernelError;
use binary_jolt_verifier::ids::{DerivedId, Router, RouterShortDerived};
use binary_jolt_verifier::public::routes::ROUTERS;
use binary_jolt_verifier::stages::router::slots::{
    RouterShortChallenges, RouterShortLane, RouterShortLaneInputClaims, RouterShortOutputClaims,
};
use jolt_field::F128;
use jolt_kernels::{
    KernelError, PrepareKernelWithPlane, ProverInputs, SumcheckKernel, SumcheckKernelError,
};
use jolt_poly::UnivariatePoly;
use jolt_sumcheck::{ProveRounds, SumcheckError};
use jolt_verifier::stages::relations::ConcreteSumcheck;

pub(super) fn output_error(reason: &'static str) -> SumcheckKernelError<F128> {
    SumcheckKernelError::InvariantViolation { reason }
}

pub(super) fn final_value_error(error: RouterError, remaining: usize) -> SumcheckKernelError<F128> {
    match error {
        RouterError::Unfinished => SumcheckKernelError::NotFullyBound { remaining },
        error => BinaryJoltKernelError::from(error).into(),
    }
}

/// Runs `fold_pass` and `RouterShortCore` against `LaneWeights::columns`, sharing
/// preparation and the plan with batch `router.cycles`. Checks each final idle-weight
/// scalar against `RouteWeight`. A route running the router slots on the device
/// contracts the device folds there instead.
#[derive(Default)]
pub struct RouterShortLanePrepare;

#[cfg_attr(feature = "allocative", derive(Allocative))]
struct LaneKernel {
    #[cfg_attr(feature = "allocative", allocative(skip))]
    core: RouterShortCore,
    bound: usize,
}

impl<D: DigitWord>
    PrepareKernelWithPlane<F128, RouterShortLane<F128>, BinaryJoltPlane, BinaryProofState<D>>
    for RouterShortLanePrepare
{
    fn prepare_with_plane(
        &self,
        session: &mut BinaryProofState<D>,
        witness: BinaryWitnessView<'_>,
        inputs: ProverInputs<'_, F128, RouterShortLane<F128>>,
    ) -> Result<
        Box<dyn SumcheckKernel<F128, BinaryProofState<D>, Relation = RouterShortLane<F128>>>,
        KernelError<F128>,
    > {
        let relation = inputs.relation;
        let weights = relation
            .weights(inputs.challenges.lane_a, inputs.challenges.lane_b)
            .and_then(|weights| weights.columns())
            .map_err(KernelError::backend)?;
        session.share_fold(witness, relation.r_1())?;
        let folded = session.take_fold(relation.r_1())?;
        let core =
            RouterShortCore::with_output_weights(&session.router_shapes(), &weights, folded.folds)
                .map_err(BinaryJoltKernelError::from)?;
        Ok(Box::new(LaneKernel { core, bound: 0 }))
    }
}

impl ProveRounds<F128> for LaneKernel {
    fn num_rounds(&self) -> usize {
        self.core.num_rounds()
    }
    fn prove_round(
        &mut self,
        bind: Option<F128>,
        round: usize,
        previous_claim: F128,
    ) -> Result<UnivariatePoly<F128>, SumcheckError<F128>> {
        let message = self.core.prove_round(bind, round, previous_claim)?;
        self.bound += usize::from(bind.is_some());
        Ok(message)
    }
    fn finish_rounds(&mut self, bind: F128) -> Result<(), SumcheckError<F128>> {
        self.core.finish_rounds(bind)?;
        self.bound += 1;
        Ok(())
    }
}

impl LaneKernel {
    fn values(&self) -> Result<Vec<(F128, F128)>, SumcheckKernelError<F128>> {
        self.core.final_values().map_err(|error| {
            final_value_error(error, self.core.num_rounds().saturating_sub(self.bound))
        })
    }
}

impl<D: DigitWord> SumcheckKernel<F128, BinaryProofState<D>> for LaneKernel {
    type Relation = RouterShortLane<F128>;
    fn output_claims(
        &mut self,
        _: &RouterShortLaneInputClaims<F128>,
    ) -> Result<RouterShortOutputClaims<F128>, SumcheckKernelError<F128>> {
        let pairs = self.values()?;
        let value = |router: Router| {
            pairs
                .get(router.index())
                .map(|pair| pair.0)
                .ok_or_else(|| output_error("router short fold claim is absent"))
        };
        Ok(RouterShortOutputClaims {
            variant: value(Router::Variant)?,
            shift: value(Router::Shift)?,
            memory: value(Router::Memory)?,
            compare: value(Router::Compare)?,
            branch: value(Router::Branch)?,
        })
    }
    fn validate_derived_tables(
        &self,
        relation: &Self::Relation,
        input_points: &RouterShortLaneInputClaims<Vec<F128>>,
        output_points: &RouterShortOutputClaims<Vec<F128>>,
        challenges: &RouterShortChallenges<F128>,
    ) -> Result<(), SumcheckKernelError<F128>> {
        let pairs = self.values()?;
        for (router, (_, got)) in ROUTERS.into_iter().zip(pairs) {
            let id = DerivedId::RouterShort(RouterShortDerived::RouteWeight(router));
            let expected =
                relation.derive_output_term(&id, input_points, output_points, challenges)?;
            if got != expected {
                return Err(SumcheckKernelError::DerivedTableDrift {
                    id: id.into(),
                    expected,
                    got,
                });
            }
        }
        Ok(())
    }
}
