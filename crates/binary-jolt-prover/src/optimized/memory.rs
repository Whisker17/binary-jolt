//! Register read checking over shared compact memory groups.

use crate::plane::{BinaryJoltPlane, BinaryWitnessView, DigitWord};
use crate::state::BinaryProofState;
#[cfg(feature = "allocative")]
use allocative::Allocative;
use binary_jolt_arith::{BitLinearMap, Configuration};
use binary_jolt_kernels::memory::{row_weights, RowWeight};
use binary_jolt_kernels::packed::scatter::ScatterPlan;
use binary_jolt_kernels::registers::{
    register_claims_with_reflection, PairReads, RawInc, RegistersCore,
};
use binary_jolt_kernels::round::eq::eq_table;
use binary_jolt_kernels::source::layout::TraceLayout;
use binary_jolt_kernels::source::trace::TraceView;
use binary_jolt_kernels::source::ValidatedTrace;
use binary_jolt_kernels::BinaryJoltKernelError;
use binary_jolt_verifier::points::WordLift;
use binary_jolt_verifier::stages::memory::read::registers_read_checking::{
    RegistersReadChecking, RegistersReadCheckingInputClaims, RegistersReadCheckingOutputClaims,
};
use jolt_field::{Zero, F128};
use jolt_kernel_algorithms::mem::drop_in_background_thread;
use jolt_kernels::{
    KernelError, PrepareKernelWithPlane, ProverInputs, SumcheckKernel, SumcheckKernelError,
};
use jolt_poly::UnivariatePoly;
use jolt_sumcheck::{ProveRounds, SumcheckError};
use std::sync::Arc;

#[derive(Default)]
pub struct RegistersReadCheckingPrepare;

#[cfg_attr(feature = "allocative", derive(Allocative))]
struct HostRegisters<D: DigitWord> {
    #[cfg_attr(feature = "allocative", allocative(skip))]
    configuration: Configuration,
    #[cfg_attr(feature = "allocative", allocative(skip))]
    core: RegistersCore,
    #[cfg_attr(feature = "allocative", allocative(skip))]
    trace: Arc<ValidatedTrace<TraceView<D>>>,
    #[cfg_attr(feature = "allocative", allocative(skip))]
    plan: Arc<ScatterPlan<TraceView<D>>>,
    residue: Option<(Vec<F128>, Vec<F128>)>,
}

#[cfg_attr(feature = "allocative", derive(Allocative))]
struct RegistersKernel<D: DigitWord> {
    core: RegisterCore<D>,
    point: Vec<F128>,
}

#[cfg_attr(feature = "allocative", derive(Allocative))]
enum RegisterCore<D: DigitWord> {
    Host(Box<HostRegisters<D>>),
}

impl<D: DigitWord>
    PrepareKernelWithPlane<F128, RegistersReadChecking<F128>, BinaryJoltPlane, BinaryProofState<D>>
    for RegistersReadCheckingPrepare
{
    fn prepare_with_plane(
        &self,
        session: &mut BinaryProofState<D>,
        witness: BinaryWitnessView<'_>,
        inputs: ProverInputs<'_, F128, RegistersReadChecking<F128>>,
    ) -> Result<
        Box<dyn SumcheckKernel<F128, BinaryProofState<D>, Relation = RegistersReadChecking<F128>>>,
        KernelError<F128>,
    > {
        let _span = tracing::info_span!("rv64i.memory.read.registers.prepare").entered();
        let memory = session.memory_trace()?;
        let inc = session.inc_lift(inputs.relation.r_bit())?;
        let trace = session.prepare_source()?;
        let plan = session.source.plan()?;
        let coefficients = [
            inputs.challenges.rs1,
            inputs.challenges.rs2,
            inputs.challenges.rd,
        ];
        let mut initial = [F128::zero(); 64];
        if witness.initial_registers.iter().any(|&word| word != 0) {
            let lift = WordLift::new(inputs.relation.r_bit()).map_err(KernelError::backend)?;
            for (target, &word) in initial.iter_mut().zip(witness.initial_registers) {
                *target = lift.evaluate(word);
            }
        }
        let pair = if inputs.relation.has_pair_reads() {
            let coefficients = match [
                inputs.challenges.rs1_hi,
                inputs.challenges.rs2_hi,
                inputs.challenges.rd_hi,
            ] {
                [Some(rs1), Some(rs2), Some(rd)] => [rs1, rs2, rd],
                _ => {
                    return Err(KernelError::InvariantViolation {
                        reason: "occupied Xgf128 needs three reflected coefficients",
                    })
                }
            };
            Some(PairReads {
                coefficients,
                increments: witness.high_increments(inputs.relation.r_bit())?,
            })
        } else {
            None
        };
        let bit_weights: [F128; 64] =
            eq_table(inputs.relation.r_bit(), None)
                .try_into()
                .map_err(|_: Vec<F128>| KernelError::InvariantViolation {
                    reason: "Inc lift requires 64 bit weights",
                })?;
        let raw_lift = BitLinearMap::new(&bit_weights);
        let raw_words = trace
            .source()
            .as_slice()
            .word_column(TraceLayout::inc_word());
        let core = RegistersCore::with_raw_inc(
            memory,
            inc,
            inputs.relation.r_3(),
            coefficients,
            &initial,
            session.read_cycles.clone(),
            pair,
            Some(RawInc {
                words: raw_words,
                lift: &raw_lift,
            }),
        )
        .map_err(BinaryJoltKernelError::from)?;
        let point = Vec::with_capacity(core.num_rounds());
        Ok(Box::new(RegistersKernel {
            core: RegisterCore::Host(Box::new(HostRegisters {
                configuration: inputs.relation.configuration(),
                core,
                trace,
                plan,
                residue: None,
            })),
            point,
        }))
    }
}

impl<D: DigitWord> ProveRounds<F128> for RegistersKernel<D> {
    fn num_rounds(&self) -> usize {
        match &self.core {
            RegisterCore::Host(host) => host.core.num_rounds(),
        }
    }
    fn prove_round(
        &mut self,
        bind: Option<F128>,
        round: usize,
        previous_claim: F128,
    ) -> Result<UnivariatePoly<F128>, SumcheckError<F128>> {
        let message = match &mut self.core {
            RegisterCore::Host(host) => host.core.prove_round(bind, round, previous_claim),
        }?;
        if let Some(bind) = bind {
            self.point.push(bind);
        }
        Ok(message)
    }
    fn finish_rounds(&mut self, bind: F128) -> Result<(), SumcheckError<F128>> {
        match &mut self.core {
            RegisterCore::Host(host) => host.core.finish_rounds(bind)?,
        }
        self.point.push(bind);
        Ok(())
    }
}

impl<D: DigitWord> SumcheckKernel<F128, BinaryProofState<D>> for RegistersKernel<D> {
    type Relation = RegistersReadChecking<F128>;
    fn output_claims(
        &mut self,
        _inputs: &RegistersReadCheckingInputClaims<F128>,
    ) -> Result<RegistersReadCheckingOutputClaims<F128>, SumcheckKernelError<F128>> {
        match &mut self.core {
            RegisterCore::Host(host) => host.output_claims(&self.point),
        }
    }
    fn park_residue(self: Box<Self>, session: &mut BinaryProofState<D>) {
        match self.core {
            RegisterCore::Host(mut host) => {
                if let Some((point, weights)) = host.residue.take() {
                    session.slots.read_weights.publish(point, Arc::new(weights));
                }
                drop_in_background_thread(host);
            }
        }
    }
}

impl<D: DigitWord> HostRegisters<D> {
    fn output_claims(
        &mut self,
        point: &[F128],
    ) -> Result<RegistersReadCheckingOutputClaims<F128>, SumcheckKernelError<F128>> {
        if point.len() != self.core.num_rounds() {
            return Err(SumcheckKernelError::NotFullyBound {
                remaining: self.core.num_rounds().saturating_sub(point.len()),
            });
        }
        let _span = tracing::info_span!("rv64i.memory.read.registers.claims").entered();
        let (address, cycle) = point.split_at(self.configuration.log_register_count());
        let (_, weights) = match &mut self.residue {
            Some(weights) => weights,
            residue => {
                let weights = row_weights(&self.plan, RowWeight::Eq(cycle))
                    .map_err(BinaryJoltKernelError::from)?;
                residue.insert((cycle.to_vec(), weights))
            }
        };
        let columns = self.trace.source().layout();
        let pair = self.core.pair_value();
        let ([rs1_ra, rs2_ra, rd_wa], reflected) = register_claims_with_reflection(
            self.configuration,
            &self.trace,
            [columns.rs1(), columns.rs2(), columns.rd()],
            address,
            weights,
            pair.is_some(),
        )
        .map_err(BinaryJoltKernelError::from)?;
        Ok(RegistersReadCheckingOutputClaims {
            pair,
            rs1_reflected: reflected.map(|[rs1, _, _]| rs1),
            rs2_reflected: reflected.map(|[_, rs2, _]| rs2),
            rd_reflected: reflected.map(|[_, _, rd]| rd),
            rs1_ra,
            rs2_ra,
            rd_wa,
            registers_val: self.core.final_values()[1],
        })
    }
}
