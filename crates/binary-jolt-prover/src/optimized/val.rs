//! Independently registered value reductions sharing one common preparation.
//! The first take hook after all prepares transfers the shared core out of the
//! session as the batch's one round group.

use crate::plane::{BinaryJoltPlane, BinaryWitnessView, DigitWord};
use crate::state::{BinaryProofState, ValGroup, ValueGroupState};
#[cfg(feature = "allocative")]
use allocative::Allocative;
use binary_jolt_kernels::val_evaluation::{ValEvaluationCore, ValEvaluationMember};
use binary_jolt_kernels::BinaryJoltKernelError;
use binary_jolt_verifier::stages::memory::value::val_evaluation::{
    RamValEvaluation, RamValEvaluationInputClaims, RamValEvaluationOutputClaims,
    RegistersValEvaluation, RegistersValEvaluationInputClaims, RegistersValEvaluationOutputClaims,
};
use jolt_field::F128;
use jolt_kernel_algorithms::mem::drop_in_background_thread;
use jolt_kernels::{
    BoxedSumcheckGroup, KernelError, LifecycleViolation, PrepareKernelWithPlane, ProverInputs,
    SumcheckGroup, SumcheckKernel, SumcheckKernelError,
};
use jolt_poly::UnivariatePoly;
use jolt_sumcheck::{ProveRounds, RoundGroupMember, SumcheckError};
use std::marker::PhantomData;

pub(crate) enum ValueCore {
    Cpu(ValEvaluationCore),
}

impl ValueCore {
    fn registers(
        &mut self,
        a_reg: &[F128],
        coefficients: [F128; 2],
        high: Option<Vec<(usize, F128)>>,
    ) -> Result<ValEvaluationMember, KernelError<F128>> {
        let member = match self {
            Self::Cpu(core) => core.registers_with_pair(a_reg, coefficients, high),
        };
        member
            .map_err(BinaryJoltKernelError::from)
            .map_err(Into::into)
    }
}

impl<D: DigitWord> BinaryProofState<D> {
    /// Canonical lazy value-group construction, by the first value preparation
    /// of batch `memory.value`. The CPU core shares the memory trace and takes the Inc lift;
    /// the device core uses only its device producer contracts. Later
    /// preparations share the group at the same `r_4` and `r_bit`; after the
    /// transfer, preparation is a lifecycle error rather than a rebuild.
    pub fn value_group(
        &mut self,
        r_4: &[F128],
        r_bit: &[F128],
    ) -> Result<&mut ValGroup, KernelError<F128>> {
        if matches!(self.value_group, ValueGroupState::Unprepared) {
            let core = self.prepare_value_core(r_4, r_bit)?;
            self.value_group = ValueGroupState::Prepared(ValGroup {
                r_4: r_4.to_vec(),
                r_bit: r_bit.to_vec(),
                core,
            });
        }
        let ValueGroupState::Prepared(group) = &mut self.value_group else {
            return Err(KernelError::Lifecycle {
                resource: "value group",
                violation: LifecycleViolation::AlreadyTaken,
            });
        };
        if group.r_4 != r_4 || group.r_bit != r_bit {
            return Err(KernelError::Lifecycle {
                resource: "value group",
                violation: LifecycleViolation::PointMismatch,
            });
        }
        Ok(group)
    }

    fn prepare_value_core(
        &mut self,
        r_4: &[F128],
        r_bit: &[F128],
    ) -> Result<ValueCore, KernelError<F128>> {
        let memory = self.memory_trace()?;
        let inc = self.take_inc(r_bit)?;
        Ok(ValueCore::Cpu(
            ValEvaluationCore::new(memory, inc, r_4).map_err(BinaryJoltKernelError::from)?,
        ))
    }

    /// Moves the prepared group out as the batch's round group. A taken state
    /// means a sibling's hook already transferred it; an unprepared state stays
    /// unprepared.
    pub fn take_value_group(
        &mut self,
    ) -> Result<Option<BoxedSumcheckGroup<F128, BinaryProofState<D>>>, KernelError<F128>> {
        match std::mem::replace(&mut self.value_group, ValueGroupState::Taken) {
            ValueGroupState::Prepared(group) => match group.core {
                ValueCore::Cpu(core) => Ok(Some(Box::new(core))),
            },
            ValueGroupState::Taken => Ok(None),
            ValueGroupState::Unprepared => {
                self.value_group = ValueGroupState::Unprepared;
                Err(KernelError::Lifecycle {
                    resource: "value group",
                    violation: LifecycleViolation::Unwritten,
                })
            }
        }
    }
}

/// The value batch's CPU round-group owner. Members read the core's finished
/// terminals through their own handles, so retirement publishes nothing.
impl<D: DigitWord> SumcheckGroup<F128, BinaryProofState<D>> for ValEvaluationCore {
    fn park_residue(self: Box<Self>, _session: &mut BinaryProofState<D>) {
        drop_in_background_thread(self);
    }
}

#[derive(Default)]
pub struct RegistersValEvaluationPrepare;

#[derive(Default)]
pub struct RamValEvaluationPrepare;

#[cfg_attr(feature = "allocative", derive(Allocative), allocative(bound = ""))]
struct ValKernel<A> {
    #[cfg_attr(feature = "allocative", allocative(skip))]
    member: ValEvaluationMember,
    adapter: PhantomData<A>,
}

impl<A> ValKernel<A> {
    fn new(member: ValEvaluationMember) -> Self {
        Self {
            member,
            adapter: PhantomData,
        }
    }
    fn values(&self) -> Result<[F128; 3], SumcheckKernelError<F128>> {
        self.member
            .final_values()
            .map_err(|error| BinaryJoltKernelError::from(error).into())
    }
}

impl<A> ProveRounds<F128> for ValKernel<A> {
    fn num_rounds(&self) -> usize {
        self.member.num_rounds()
    }
    fn prove_round(
        &mut self,
        bind: Option<F128>,
        round: usize,
        claim: F128,
    ) -> Result<UnivariatePoly<F128>, SumcheckError<F128>> {
        self.member.prove_round(bind, round, claim)
    }
    fn finish_rounds(&mut self, bind: F128) -> Result<(), SumcheckError<F128>> {
        self.member.finish_rounds(bind)
    }
    fn round_group(&self) -> Option<RoundGroupMember> {
        self.member.round_group()
    }
    fn accept_group_round(
        &mut self,
        bind: Option<F128>,
        round: usize,
    ) -> Result<(), SumcheckError<F128>> {
        self.member.accept_group_round(bind, round)
    }
    fn accept_group_finish(&mut self, bind: F128) -> Result<(), SumcheckError<F128>> {
        self.member.accept_group_finish(bind)
    }
}

impl<D: DigitWord>
    PrepareKernelWithPlane<F128, RegistersValEvaluation<F128>, BinaryJoltPlane, BinaryProofState<D>>
    for RegistersValEvaluationPrepare
{
    fn prepare_with_plane(
        &self,
        session: &mut BinaryProofState<D>,
        witness: BinaryWitnessView<'_>,
        inputs: ProverInputs<'_, F128, RegistersValEvaluation<F128>>,
    ) -> Result<
        Box<dyn SumcheckKernel<F128, BinaryProofState<D>, Relation = RegistersValEvaluation<F128>>>,
        KernelError<F128>,
    > {
        let high = inputs
            .relation
            .has_pair_writes()
            .then(|| witness.high_increments(inputs.relation.r_bit()))
            .transpose()?;
        let member = session
            .value_group(inputs.relation.r_4(), inputs.relation.r_bit())?
            .core
            .registers(
                inputs.relation.a_reg(),
                [
                    inputs.challenges.val_coefficient,
                    inputs.challenges.final_coefficient,
                ],
                high,
            )?;
        Ok(Box::new(ValKernel::<Self>::new(member)))
    }
}

impl<D: DigitWord>
    PrepareKernelWithPlane<F128, RamValEvaluation<F128>, BinaryJoltPlane, BinaryProofState<D>>
    for RamValEvaluationPrepare
{
    fn prepare_with_plane(
        &self,
        session: &mut BinaryProofState<D>,
        _witness: BinaryWitnessView<'_>,
        inputs: ProverInputs<'_, F128, RamValEvaluation<F128>>,
    ) -> Result<
        Box<dyn SumcheckKernel<F128, BinaryProofState<D>, Relation = RamValEvaluation<F128>>>,
        KernelError<F128>,
    > {
        let _ = session.value_group(inputs.relation.r_4(), inputs.relation.r_bit())?;
        let coefficients = [
            inputs.challenges.val_coefficient,
            inputs.challenges.final_coefficient,
        ];
        let table = session.take_address(inputs.relation.a_ram())?;
        let member = match &mut session
            .value_group(inputs.relation.r_4(), inputs.relation.r_bit())?
            .core
        {
            ValueCore::Cpu(core) => core.ram(
                table,
                Vec::new(),
                coefficients,
                inputs.relation.protection_weight(),
            ),
        }
        .map_err(BinaryJoltKernelError::from)?;
        Ok(Box::new(ValKernel::<Self>::new(member)))
    }
}

impl<D: DigitWord> SumcheckKernel<F128, BinaryProofState<D>>
    for ValKernel<RegistersValEvaluationPrepare>
{
    type Relation = RegistersValEvaluation<F128>;

    fn output_claims(
        &mut self,
        _inputs: &RegistersValEvaluationInputClaims<F128>,
    ) -> Result<RegistersValEvaluationOutputClaims<F128>, SumcheckKernelError<F128>> {
        let [rd_wa, store, inc] = self.values()?;
        let pair = self
            .member
            .final_pair()
            .map_err(BinaryJoltKernelError::from)?;
        Ok(RegistersValEvaluationOutputClaims {
            rd_wa,
            store,
            inc,
            rd_reflected: pair.map(|[rd, _]| rd),
            inc_hi: pair.map(|[_, inc]| inc),
        })
    }
    fn take_round_group(
        &mut self,
        session: &mut BinaryProofState<D>,
    ) -> Result<Option<BoxedSumcheckGroup<F128, BinaryProofState<D>>>, KernelError<F128>> {
        session.take_value_group()
    }
}

impl<D: DigitWord> SumcheckKernel<F128, BinaryProofState<D>>
    for ValKernel<RamValEvaluationPrepare>
{
    type Relation = RamValEvaluation<F128>;

    fn output_claims(
        &mut self,
        _inputs: &RamValEvaluationInputClaims<F128>,
    ) -> Result<RamValEvaluationOutputClaims<F128>, SumcheckKernelError<F128>> {
        let [ram_ra, store, inc] = self.values()?;
        Ok(RamValEvaluationOutputClaims::native(ram_ra, store, inc))
    }
    fn take_round_group(
        &mut self,
        session: &mut BinaryProofState<D>,
    ) -> Result<Option<BoxedSumcheckGroup<F128, BinaryProofState<D>>>, KernelError<F128>> {
        session.take_value_group()
    }
}
