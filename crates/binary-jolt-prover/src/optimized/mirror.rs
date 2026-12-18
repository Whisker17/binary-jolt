//! Adapter for the mirror one-hot test of the trace chunks.

use crate::plane::{BinaryJoltPlane, BinaryWitnessView, DigitWord};
use crate::stages::reduce::cycles::walk::{self, MirrorValues, WalkMember};
use crate::state::BinaryProofState;
#[cfg(feature = "allocative")]
use allocative::Allocative;
use binary_jolt_kernels::chunk_mirror::{ChunkMirrorCore, MirrorDigits};
use binary_jolt_kernels::BinaryJoltKernelError;
use binary_jolt_verifier::ids::{ChunkMirrorDerived, DerivedId};
use binary_jolt_verifier::stages::reduce::cycles::chunk_mirror::{
    ChunkMirror, ChunkMirrorChallenges, ChunkMirrorInputClaims, ChunkMirrorOutputClaims,
};
use jolt_field::F128;
use jolt_kernel_algorithms::lazy_ra::RetainedMemoryPolicy;
use jolt_kernels::{
    BoxedSumcheckGroup, KernelError, PrepareKernelWithPlane, ProverInputs, SumcheckKernel,
    SumcheckKernelError,
};
use jolt_poly::UnivariatePoly;
use jolt_sumcheck::{ProveRounds, RoundGroupMember, SumcheckError};
use jolt_verifier::stages::relations::ConcreteSumcheck;

/// Joins the cycle walk over the products' digit groups and the Pos group
/// when it forms; otherwise decodes one digit per chunk and cycle from the
/// committed bits and runs the mirror cycle sum-check over them.
#[derive(Default)]
pub struct ChunkMirrorPrepare;

#[cfg_attr(feature = "allocative", derive(Allocative))]
struct MirrorKernel {
    #[cfg_attr(feature = "allocative", allocative(skip))]
    core: MirrorCore,
}

#[expect(
    clippy::large_enum_variant,
    reason = "the core is already in the boxed mirror kernel; boxing Host adds an allocation"
)]
enum MirrorCore {
    Host(ChunkMirrorCore),
    Walk(WalkMember<(), MirrorValues>),
}

impl MirrorKernel {
    fn final_values(&self) -> Result<MirrorValues, SumcheckKernelError<F128>> {
        match &self.core {
            MirrorCore::Host(core) => core
                .final_values()
                .map_err(|error| BinaryJoltKernelError::from(error).into()),
            MirrorCore::Walk(member) => member.values(),
        }
    }
}

impl<D: DigitWord>
    PrepareKernelWithPlane<F128, ChunkMirror<F128>, BinaryJoltPlane, BinaryProofState<D>>
    for ChunkMirrorPrepare
{
    fn prepare_with_plane(
        &self,
        session: &mut BinaryProofState<D>,
        witness: BinaryWitnessView<'_>,
        inputs: ProverInputs<'_, F128, ChunkMirror<F128>>,
    ) -> Result<
        Box<dyn SumcheckKernel<F128, BinaryProofState<D>, Relation = ChunkMirror<F128>>>,
        KernelError<F128>,
    > {
        let chunks = inputs.relation.chunks();
        let cycles = witness.cycle_count();
        if let Some(member) = walk::form(
            session,
            witness.layout,
            inputs.relation,
            &inputs.challenges.mu,
        )? {
            return Ok(Box::new(MirrorKernel {
                core: MirrorCore::Walk(member),
            }));
        }
        let rows = witness.bits.host()?;
        let descriptors: Vec<_> = chunks.iter().map(|(chunk, _)| *chunk).collect();
        let points: Vec<Vec<F128>> = chunks.iter().map(|(_, point)| point.clone()).collect();
        let digits = MirrorDigits::from_committed_rows(&descriptors, cycles, rows)
            .map_err(BinaryJoltKernelError::from)?;
        let core = ChunkMirrorCore::new(
            digits,
            &points,
            inputs.challenges.mu.clone(),
            inputs.relation.r_3(),
        )
        .map_err(BinaryJoltKernelError::from)?
        .with_memory_policy(RetainedMemoryPolicy::Retain);
        Ok(Box::new(MirrorKernel {
            core: MirrorCore::Host(core),
        }))
    }
}

impl ProveRounds<F128> for MirrorKernel {
    fn num_rounds(&self) -> usize {
        match &self.core {
            MirrorCore::Host(core) => core.num_rounds(),
            MirrorCore::Walk(member) => member.rounds(),
        }
    }
    fn prove_round(
        &mut self,
        bind: Option<F128>,
        round: usize,
        previous_claim: F128,
    ) -> Result<UnivariatePoly<F128>, SumcheckError<F128>> {
        match &mut self.core {
            MirrorCore::Host(core) => core.prove_round(bind, round, previous_claim),
            MirrorCore::Walk(_) => Err(grouped()),
        }
    }
    fn finish_rounds(&mut self, bind: F128) -> Result<(), SumcheckError<F128>> {
        match &mut self.core {
            MirrorCore::Host(core) => core.finish_rounds(bind),
            MirrorCore::Walk(_) => Err(grouped()),
        }
    }
    fn round_group(&self) -> Option<RoundGroupMember> {
        match &self.core {
            MirrorCore::Host(_) => None,
            MirrorCore::Walk(member) => member.round_group(),
        }
    }
    fn accept_group_round(
        &mut self,
        bind: Option<F128>,
        round: usize,
    ) -> Result<(), SumcheckError<F128>> {
        match &self.core {
            MirrorCore::Host(_) => Err(SumcheckError::UnsupportedGroupAcknowledgement),
            MirrorCore::Walk(member) => member.accept_round(bind, round),
        }
    }
    fn accept_group_finish(&mut self, bind: F128) -> Result<(), SumcheckError<F128>> {
        match &self.core {
            MirrorCore::Host(_) => Err(SumcheckError::UnsupportedGroupAcknowledgement),
            MirrorCore::Walk(member) => member.accept_finish(bind),
        }
    }
}

fn grouped() -> SumcheckError<F128> {
    SumcheckError::MissingEvaluationSource {
        kind: "a cycle walk member's rounds",
    }
}

impl<D: DigitWord> SumcheckKernel<F128, BinaryProofState<D>> for MirrorKernel {
    type Relation = ChunkMirror<F128>;
    fn output_claims(
        &mut self,
        _inputs: &ChunkMirrorInputClaims<F128>,
    ) -> Result<ChunkMirrorOutputClaims<F128>, SumcheckKernelError<F128>> {
        let (_, chunks, flips) = self.final_values()?;
        Ok(ChunkMirrorOutputClaims { chunks, flips })
    }
    fn validate_derived_tables(
        &self,
        relation: &Self::Relation,
        input_points: &ChunkMirrorInputClaims<Vec<F128>>,
        output_points: &ChunkMirrorOutputClaims<Vec<F128>>,
        challenges: &ChunkMirrorChallenges<F128>,
    ) -> Result<(), SumcheckKernelError<F128>> {
        let expected = relation.derive_output_term(
            &DerivedId::ChunkMirror(ChunkMirrorDerived::EqCycle),
            input_points,
            output_points,
            challenges,
        )?;
        let (actual, _, _) = self.final_values()?;
        if actual != expected {
            return Err(SumcheckKernelError::InvariantViolation {
                reason: "mirror cycle weight disagrees with the relation's derived term",
            });
        }
        Ok(())
    }
    fn take_round_group(
        &mut self,
        state: &mut BinaryProofState<D>,
    ) -> Result<Option<BoxedSumcheckGroup<F128, BinaryProofState<D>>>, KernelError<F128>> {
        Ok(match self.core {
            MirrorCore::Host(_) => None,
            MirrorCore::Walk(_) => state.cycle_walk.take_owner(),
        })
    }
}
