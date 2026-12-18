//! The packed lane adapter of the one-lane zero-check `SpartanOuter`.

use crate::plane::{BinaryJoltPlane, BinaryWitnessView, DigitWord};
use crate::stages::spartan::lane::lane_split;
use crate::state::BinaryProofState;
#[cfg(feature = "allocative")]
use allocative::Allocative;
use binary_jolt_kernels::outer::lane_rows::{LaneSplit, OuterLaneRowsCore};
use binary_jolt_kernels::BinaryJoltKernelError;
use binary_jolt_verifier::stages::spartan::lane::spartan_outer::SpartanOuterInputClaims;
use binary_jolt_verifier::stages::spartan::lane::{SpartanOuter, SpartanOuterOutputClaims};
use jolt_field::F128;
use jolt_kernel_algorithms::mem::drop_in_background_thread;
use jolt_kernels::{
    KernelError, PrepareKernelWithPlane, ProverInputs, SumcheckKernel, SumcheckKernelError,
};
use jolt_poly::UnivariatePoly;
use jolt_sumcheck::{ProveRounds, SumcheckError};

/// Prepares [`OuterLaneRowsCore`] over every cycle's lane. The relation is
/// required of the witness and not checked: a cycle that violates it, or the
/// lane-source contract, is summed exactly from its field rows, and the
/// verifier rejects the false zero-check.
#[derive(Default)]
pub struct SpartanOuterLanePrepare;

#[cfg_attr(feature = "allocative", derive(Allocative))]
struct LaneKernel {
    #[cfg_attr(feature = "allocative", allocative(skip))]
    core: OuterLaneRowsCore,
}

impl<D: DigitWord>
    PrepareKernelWithPlane<F128, SpartanOuter<F128>, BinaryJoltPlane, BinaryProofState<D>>
    for SpartanOuterLanePrepare
{
    fn prepare_with_plane(
        &self,
        session: &mut BinaryProofState<D>,
        witness: BinaryWitnessView<'_>,
        inputs: ProverInputs<'_, F128, SpartanOuter<F128>>,
    ) -> Result<
        Box<dyn SumcheckKernel<F128, BinaryProofState<D>, Relation = SpartanOuter<F128>>>,
        KernelError<F128>,
    > {
        let LaneSplit {
            words,
            flags,
            irregular,
        } = lane_split(session, witness)?;
        let _construct = tracing::info_span!("lane.construct").entered();
        let core = OuterLaneRowsCore::from_words(words, flags, irregular, inputs.relation.tau())
            .map_err(BinaryJoltKernelError::from)?;
        Ok(Box::new(LaneKernel { core }))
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
        self.core.prove_round(bind, round, previous_claim)
    }
    fn finish_rounds(&mut self, bind: F128) -> Result<(), SumcheckError<F128>> {
        self.core.finish_rounds(bind)
    }
}

impl<D: DigitWord> SumcheckKernel<F128, BinaryProofState<D>> for LaneKernel {
    type Relation = SpartanOuter<F128>;
    fn output_claims(
        &mut self,
        _inputs: &SpartanOuterInputClaims<F128>,
    ) -> Result<SpartanOuterOutputClaims<F128>, SumcheckKernelError<F128>> {
        let [az, bz, cz] = self.core.final_values()?;
        Ok(SpartanOuterOutputClaims { az, bz, cz })
    }

    #[expect(unused_variables, reason = "a device hook")]
    fn park_residue(self: Box<Self>, session: &mut BinaryProofState<D>) {
        drop_in_background_thread(self.core);
    }
}
