//! Tail adapters for the packed kernels.

pub(crate) mod bits;
pub use bits::BitsReductionPrepare;

use crate::plane::{BinaryJoltPlane, BinaryWitnessView, DigitWord};
use crate::stages::reduce::cycles::walk::{ProductValues, WalkMember};
use crate::state::BinaryProofState;
#[cfg(feature = "allocative")]
use allocative::Allocative;
use binary_jolt_arith::MAX_CHUNKS;
use binary_jolt_kernels::chunk_product::{
    AddressProductCore, BytecodeLane, BytecodeWeightPlan, ChunkProductError, ChunkWeight,
    ChunkWeightTerm, EqTerm, RamLane,
};
use binary_jolt_kernels::BinaryJoltKernelError;
use binary_jolt_verifier::ids::{
    BytecodeCycleDerived, CycleWeight, DerivedId, RamRaProductDerived,
};
use binary_jolt_verifier::stages::reduce::cycles::bytecode_read_cycle::{
    BytecodeReadCycleInputClaims, BytecodeReadCycleOutputClaims,
};
use binary_jolt_verifier::stages::reduce::cycles::ram_ra_product::{
    RamRaProductChallenges, RamRaProductInputClaims, RamRaProductOutputClaims,
};
use binary_jolt_verifier::stages::reduce::cycles::{BytecodeReadCycle, RamRaProduct};
use jolt_field::F128;
use jolt_kernel_algorithms::lazy_ra::RetainedMemoryPolicy;
use jolt_kernels::{
    BoxedSumcheckGroup, KernelError, PrepareKernelWithPlane, ProverInputs, SumcheckKernel,
    SumcheckKernelError,
};
use jolt_poly::UnivariatePoly;
use jolt_protocol_traits::claims::NoChallenges;
use jolt_sumcheck::{ProveRounds, RoundGroupMember, SumcheckError};
use jolt_verifier::stages::relations::ConcreteSumcheck;

fn chunk_values(core: &AddressProductCore) -> Result<(F128, Vec<F128>), SumcheckKernelError<F128>> {
    core.final_values()
        .map_err(|error| SumcheckKernelError::from(BinaryJoltKernelError::from(error)))
}

/// Consumes the session's bytecode group; a second preparation is rejected.
#[derive(Default)]
pub struct BytecodeReadCyclePrepare;

#[cfg_attr(feature = "allocative", derive(Allocative))]
pub(crate) struct BytecodeKernel {
    #[cfg_attr(feature = "allocative", allocative(skip))]
    pub(crate) core: BytecodeCore,
}

impl BytecodeKernel {
    /// Leaves a lane no walk took to its host core.
    fn settle(&mut self) -> Result<(), ChunkProductError> {
        if let BytecodeCore::Walk(member) = &self.core {
            if let Some(lane) = member.release() {
                self.core = BytecodeCore::Host(Box::new(
                    AddressProductCore::new(
                        lane.group,
                        lane.points,
                        ChunkWeight::Bytecode(lane.weight),
                    )?
                    .with_memory_policy(RetainedMemoryPolicy::Retain),
                ));
            }
        }
        Ok(())
    }
}

/// The error of a walk member asked for its own rounds.
fn grouped() -> SumcheckError<F128> {
    SumcheckError::MissingEvaluationSource {
        kind: "a cycle walk member's rounds",
    }
}

pub(crate) enum BytecodeCore {
    Host(Box<AddressProductCore>),
    /// The product the cycle walk proves when it forms.
    Walk(WalkMember<BytecodeLane, ProductValues>),
}

impl BytecodeCore {
    fn walk(&self) -> Option<&WalkMember<BytecodeLane, ProductValues>> {
        if let Self::Walk(member) = self {
            Some(member)
        } else {
            None
        }
    }
    fn values(&self) -> Result<(F128, Vec<F128>), SumcheckKernelError<F128>> {
        match self {
            Self::Host(core) => chunk_values(core),
            Self::Walk(member) => member.values(),
        }
    }
}

impl<D: DigitWord>
    PrepareKernelWithPlane<F128, BytecodeReadCycle<F128>, BinaryJoltPlane, BinaryProofState<D>>
    for BytecodeReadCyclePrepare
{
    fn prepare_with_plane(
        &self,
        session: &mut BinaryProofState<D>,
        _witness: BinaryWitnessView<'_>,
        inputs: ProverInputs<'_, F128, BytecodeReadCycle<F128>>,
    ) -> Result<
        Box<dyn SumcheckKernel<F128, BinaryProofState<D>, Relation = BytecodeReadCycle<F128>>>,
        KernelError<F128>,
    > {
        let _ = session.prepare_source()?;
        let group = session.source.take_bytecode_group()?;
        let log_t = group.cycles().ilog2() as usize;
        let lane = BytecodeLane {
            group,
            points: inputs
                .relation
                .chunks()
                .iter()
                .map(|(_, point)| point.clone())
                .collect(),
            weight: BytecodeWeightPlan::new(log_t, cycle_terms(inputs.relation, log_t))
                .map_err(BinaryJoltKernelError::from)?,
        };
        Ok(Box::new(BytecodeKernel {
            core: BytecodeCore::Walk(session.cycle_walk.bytecode(lane, inputs.relation.chunks())),
        }))
    }
}

/// The five `[Router, Read, Val, Entry, Next]` cycle weights at their folds.
fn cycle_terms(relation: &BytecodeReadCycle<F128>, log_t: usize) -> [ChunkWeightTerm; 5] {
    let [router, read, val, entry, next] = relation.folds();
    [
        ChunkWeightTerm::Eq {
            coefficient: router,
            point: relation.r_3().to_vec(),
        },
        ChunkWeightTerm::Eq {
            coefficient: read,
            point: relation.r_4().to_vec(),
        },
        ChunkWeightTerm::Eq {
            coefficient: val,
            point: relation.r_5().to_vec(),
        },
        ChunkWeightTerm::Eq {
            coefficient: entry,
            point: vec![F128::from_raw(0); log_t],
        },
        ChunkWeightTerm::Next {
            coefficient: next,
            point: relation.r_3().to_vec(),
        },
    ]
}

impl ProveRounds<F128> for BytecodeKernel {
    fn num_rounds(&self) -> usize {
        match &self.core {
            BytecodeCore::Host(core) => core.num_rounds(),
            BytecodeCore::Walk(member) => member.rounds(),
        }
    }
    fn prove_round(
        &mut self,
        bind: Option<F128>,
        round: usize,
        previous_claim: F128,
    ) -> Result<UnivariatePoly<F128>, SumcheckError<F128>> {
        self.settle().map_err(BinaryJoltKernelError::from)?;
        match &mut self.core {
            BytecodeCore::Host(core) => core.prove_round(bind, round, previous_claim),
            BytecodeCore::Walk(_) => Err(grouped()),
        }
    }
    fn finish_rounds(&mut self, bind: F128) -> Result<(), SumcheckError<F128>> {
        match &mut self.core {
            BytecodeCore::Host(core) => core.finish_rounds(bind),
            BytecodeCore::Walk(_) => Err(grouped()),
        }
    }
    fn round_group(&self) -> Option<RoundGroupMember> {
        self.core.walk().and_then(WalkMember::round_group)
    }
    fn accept_group_round(
        &mut self,
        bind: Option<F128>,
        round: usize,
    ) -> Result<(), SumcheckError<F128>> {
        self.core.walk().map_or(
            Err(SumcheckError::UnsupportedGroupAcknowledgement),
            |member| member.accept_round(bind, round),
        )
    }
    fn accept_group_finish(&mut self, bind: F128) -> Result<(), SumcheckError<F128>> {
        self.core.walk().map_or(
            Err(SumcheckError::UnsupportedGroupAcknowledgement),
            |member| member.accept_finish(bind),
        )
    }
}

impl<D: DigitWord> SumcheckKernel<F128, BinaryProofState<D>> for BytecodeKernel {
    type Relation = BytecodeReadCycle<F128>;
    fn take_round_group(
        &mut self,
        state: &mut BinaryProofState<D>,
    ) -> Result<Option<BoxedSumcheckGroup<F128, BinaryProofState<D>>>, KernelError<F128>> {
        self.settle().map_err(BinaryJoltKernelError::from)?;
        Ok(self.core.walk().and_then(|_| state.cycle_walk.take_owner()))
    }
    fn output_claims(
        &mut self,
        _inputs: &BytecodeReadCycleInputClaims<F128>,
    ) -> Result<BytecodeReadCycleOutputClaims<F128>, SumcheckKernelError<F128>> {
        let (_, chunks) = self.core.values()?;
        Ok(BytecodeReadCycleOutputClaims {
            chunks,
            ram_address: None,
        })
    }
    fn validate_derived_tables(
        &self,
        relation: &Self::Relation,
        input_points: &BytecodeReadCycleInputClaims<Vec<F128>>,
        output_points: &BytecodeReadCycleOutputClaims<Vec<F128>>,
        challenges: &NoChallenges<F128>,
    ) -> Result<(), SumcheckKernelError<F128>> {
        let mut expected = F128::from_raw(0);
        for (weight, fold) in [
            CycleWeight::Router,
            CycleWeight::Read,
            CycleWeight::Val,
            CycleWeight::Entry,
            CycleWeight::Next,
        ]
        .into_iter()
        .zip(relation.folds())
        {
            expected += fold
                * relation.derive_output_term(
                    &DerivedId::BytecodeReadCycle(BytecodeCycleDerived::Weight(weight)),
                    input_points,
                    output_points,
                    challenges,
                )?;
        }
        let (actual, _) = self.core.values()?;
        if actual != expected {
            return Err(SumcheckKernelError::InvariantViolation {
                reason: "bytecode combined weight disagrees with the relation's derived terms",
            });
        }
        Ok(())
    }
}

/// Consumes the session's RAM group; a second preparation is rejected. On the
/// RAM terminal route the member runs on the device over the retained RAM
/// group, and the host group is retired unread.
#[derive(Default)]
pub struct RamRaProductPrepare;

#[cfg_attr(feature = "allocative", derive(Allocative))]
pub(crate) struct RamKernel {
    #[cfg_attr(feature = "allocative", allocative(skip))]
    pub(crate) core: RamCore,
}

/// The RAM product's rounds: the CPU core over the host group, or the engine
/// whose rounds and finish the device member evaluates.
#[expect(
    clippy::large_enum_variant,
    reason = "the core is already in the boxed RAM kernel; boxing Host adds an allocation"
)]
pub(crate) enum RamCore {
    Host(AddressProductCore),
    /// The product the cycle walk proves when it forms.
    Walk(WalkMember<RamLane, ProductValues>),
}

impl RamCore {
    fn walk(&self) -> Option<&WalkMember<RamLane, ProductValues>> {
        if let Self::Walk(member) = self {
            Some(member)
        } else {
            None
        }
    }
    fn values(&self) -> Result<(F128, Vec<F128>), SumcheckKernelError<F128>> {
        match self {
            Self::Host(core) => chunk_values(core),
            Self::Walk(member) => member.values(),
        }
    }
}

impl<D: DigitWord>
    PrepareKernelWithPlane<F128, RamRaProduct<F128>, BinaryJoltPlane, BinaryProofState<D>>
    for RamRaProductPrepare
{
    fn prepare_with_plane(
        &self,
        session: &mut BinaryProofState<D>,
        _witness: BinaryWitnessView<'_>,
        inputs: ProverInputs<'_, F128, RamRaProduct<F128>>,
    ) -> Result<
        Box<dyn SumcheckKernel<F128, BinaryProofState<D>, Relation = RamRaProduct<F128>>>,
        KernelError<F128>,
    > {
        if inputs.relation.chunks().len() > MAX_CHUNKS {
            return Err(KernelError::Unsupported {
                reason: "RAM chunk count above the chunk-product range",
            });
        }
        let terms = vec![
            EqTerm {
                coefficient: inputs.challenges.read,
                point: inputs.relation.r_4().to_vec(),
                claim: inputs.challenges.read * inputs.claims.ram_ra_read,
            },
            EqTerm {
                coefficient: inputs.challenges.val,
                point: inputs.relation.r_5().to_vec(),
                claim: inputs.challenges.val * inputs.claims.ram_ra_val,
            },
        ];
        let points = inputs
            .relation
            .chunks()
            .iter()
            .map(|(_, point)| point.clone())
            .collect();
        let _ = session.prepare_source()?;
        let group = session.take_ram_group()?;
        let lane = RamLane {
            group,
            points,
            terms,
        };
        Ok(Box::new(RamKernel {
            core: RamCore::Walk(session.cycle_walk.ram(lane, inputs.relation.chunks())),
        }))
    }
}

impl RamKernel {
    /// Leaves a lane no walk took to its host core.
    fn settle(&mut self) -> Result<(), ChunkProductError> {
        if let RamCore::Walk(member) = &self.core {
            if let Some(lane) = member.release() {
                self.core = RamCore::Host(
                    AddressProductCore::new(
                        lane.group,
                        lane.points,
                        ChunkWeight::EqTerms(lane.terms),
                    )?
                    .with_memory_policy(RetainedMemoryPolicy::Retain),
                );
            }
        }
        Ok(())
    }
}

impl ProveRounds<F128> for RamKernel {
    fn num_rounds(&self) -> usize {
        match &self.core {
            RamCore::Host(core) => core.num_rounds(),
            RamCore::Walk(member) => member.rounds(),
        }
    }
    fn prove_round(
        &mut self,
        bind: Option<F128>,
        round: usize,
        previous_claim: F128,
    ) -> Result<UnivariatePoly<F128>, SumcheckError<F128>> {
        self.settle().map_err(BinaryJoltKernelError::from)?;
        match &mut self.core {
            RamCore::Host(core) => core.prove_round(bind, round, previous_claim),
            RamCore::Walk(_) => Err(grouped()),
        }
    }
    fn finish_rounds(&mut self, bind: F128) -> Result<(), SumcheckError<F128>> {
        match &mut self.core {
            RamCore::Host(core) => core.finish_rounds(bind),
            RamCore::Walk(_) => Err(grouped()),
        }
    }
    fn round_group(&self) -> Option<RoundGroupMember> {
        self.core.walk().and_then(WalkMember::round_group)
    }
    fn accept_group_round(
        &mut self,
        bind: Option<F128>,
        round: usize,
    ) -> Result<(), SumcheckError<F128>> {
        self.core.walk().map_or(
            Err(SumcheckError::UnsupportedGroupAcknowledgement),
            |member| member.accept_round(bind, round),
        )
    }
    fn accept_group_finish(&mut self, bind: F128) -> Result<(), SumcheckError<F128>> {
        self.core.walk().map_or(
            Err(SumcheckError::UnsupportedGroupAcknowledgement),
            |member| member.accept_finish(bind),
        )
    }
}

impl<D: DigitWord> SumcheckKernel<F128, BinaryProofState<D>> for RamKernel {
    type Relation = RamRaProduct<F128>;
    fn take_round_group(
        &mut self,
        state: &mut BinaryProofState<D>,
    ) -> Result<Option<BoxedSumcheckGroup<F128, BinaryProofState<D>>>, KernelError<F128>> {
        self.settle().map_err(BinaryJoltKernelError::from)?;
        Ok(self.core.walk().and_then(|_| state.cycle_walk.take_owner()))
    }
    fn output_claims(
        &mut self,
        _inputs: &RamRaProductInputClaims<F128>,
    ) -> Result<RamRaProductOutputClaims<F128>, SumcheckKernelError<F128>> {
        let (_, chunks) = self.core.values()?;
        Ok(RamRaProductOutputClaims { chunks })
    }
    fn validate_derived_tables(
        &self,
        relation: &Self::Relation,
        input_points: &RamRaProductInputClaims<Vec<F128>>,
        output_points: &RamRaProductOutputClaims<Vec<F128>>,
        challenges: &RamRaProductChallenges<F128>,
    ) -> Result<(), SumcheckKernelError<F128>> {
        let mut expected = F128::from_raw(0);
        for (term, coefficient) in [
            (RamRaProductDerived::EqRead, challenges.read),
            (RamRaProductDerived::EqVal, challenges.val),
        ] {
            expected += coefficient
                * relation.derive_output_term(
                    &DerivedId::RamRaProduct(term),
                    input_points,
                    output_points,
                    challenges,
                )?;
        }
        let (actual, _) = self.core.values()?;
        if actual != expected {
            return Err(SumcheckKernelError::InvariantViolation {
                reason: "RAM combined weight disagrees with the relation's derived terms",
            });
        }
        Ok(())
    }
}
