//! Bytecode address pair sums with retained or lazily scattered row weights.
use crate::key::StaticRows;
use crate::plane::{BinaryJoltPlane, BinaryWitnessView, DigitWord};
use crate::public_tables::{bytecode_tables_with_weights, BytecodeMembership};
use crate::state::BinaryProofState;
#[cfg(feature = "allocative")]
use allocative::Allocative;
use jolt_field::F128;
use jolt_kernel_algorithms::mem::drop_in_background_thread;
use jolt_kernels::{
    KernelError, PrepareKernelWithPlane, ProverInputs, SumcheckKernel, SumcheckKernelError,
};
use jolt_poly::UnivariatePoly;

use binary_jolt_kernels::memory::{CycleWeights, RowWeight};
use binary_jolt_kernels::pair_sum::{BytecodePairs, PairSelector};
use binary_jolt_kernels::source::CycleSource;
use binary_jolt_kernels::BinaryJoltKernelError;
use binary_jolt_verifier::stages::memory::bytecode::{
    BytecodeReadAddress, BytecodeReadAddressInputClaims, BytecodeReadAddressOutputClaims,
};
use jolt_sumcheck::{ProveRounds, SumcheckError};
use jolt_verifier::stages::relations::ConcreteSumcheck;

/// Prepares four address pairs and final-PC membership, consuming `R_Router`
/// and `R_Read` at their checked points.
/// Missing tables are scattered from the shared plan; its session handle is
/// released after the last scatter. Entry and Next share an unscaled PC table.
#[derive(Default)]
pub struct BytecodeReadAddressPrepare;

impl<D: DigitWord>
    PrepareKernelWithPlane<F128, BytecodeReadAddress<F128>, BinaryJoltPlane, BinaryProofState<D>>
    for BytecodeReadAddressPrepare
{
    fn prepare_with_plane(
        &self,
        session: &mut BinaryProofState<D>,
        witness: BinaryWitnessView<'_>,
        inputs: ProverInputs<'_, F128, BytecodeReadAddress<F128>>,
    ) -> Result<
        Box<dyn SumcheckKernel<F128, BinaryProofState<D>, Relation = BytecodeReadAddress<F128>>>,
        KernelError<F128>,
    > {
        if inputs.relation.rounds() != witness.layout.log_K_bytecode() {
            return Err(KernelError::geometry(
                "bytecode address domain differs from the witness",
            ));
        }
        let static_rows = session.static_rows::<F128>()?.clone();
        let trace = session.prepare_source()?;
        let plan = session.source.plan()?;
        let points = inputs.relation.public_points();
        session.slots.router_weights.check(&points.r_3)?;
        session.slots.read_weights.check(&points.r_4)?;
        let router = session.take_router_weights(&points.r_3, &plan)?;
        let read = session.take_read_weights(&points.r_4, &plan)?;
        let weights = inputs
            .relation
            .public_weights(inputs.challenges)
            .map_err(KernelError::backend)?;
        let val = CycleWeights::new(plan.cycles(), RowWeight::Eq(&points.r_5))
            .map_err(BinaryJoltKernelError::from)?;
        let next = CycleWeights::scaled(
            plan.cycles(),
            RowWeight::Next(&points.r_3),
            inputs.challenges.next,
        )
        .map_err(BinaryJoltKernelError::from)?;
        let [val, mut pc] = plan.scatter(|cycle| [val.value(cycle), next.value(cycle)]);
        *pc.get_mut(trace.source().bytecode_index(0)).ok_or(
            KernelError::InvariantViolation {
                reason: "entry bytecode row exceeds the address domain",
            },
        )? += inputs.challenges.entry;
        session.source.release_plan()?;
        drop_in_background_thread(plan);
        drop(trace);
        let [h_router, h_read, h_val, h_pc] =
            bytecode_tables_with_weights(witness.bytecode, &weights)?;
        let pairs = vec![(h_router, router), (h_read, read), (h_val, val), (h_pc, pc)];
        let membership =
            BytecodeMembership::new(witness.bytecode, inputs.relation, inputs.challenges.kappa)?;
        let core = BytecodePairs::new(
            pairs,
            membership.valid,
            PairSelector {
                index: membership.index,
                factor: membership.factor,
            },
        )
        .map_err(KernelError::backend)?;
        Ok(Box::new(AddressKernel {
            core,
            point: Vec::with_capacity(inputs.relation.rounds()),
            static_rows,
        }))
    }
}

#[cfg_attr(feature = "allocative", derive(Allocative))]
struct AddressKernel {
    core: BytecodePairs,
    point: Vec<F128>,
    static_rows: StaticRows,
}
impl ProveRounds<F128> for AddressKernel {
    fn num_rounds(&self) -> usize {
        self.core.num_rounds()
    }
    fn prove_round(
        &mut self,
        bind: Option<F128>,
        round: usize,
        previous_claim: F128,
    ) -> Result<UnivariatePoly<F128>, SumcheckError<F128>> {
        let polynomial = self.core.prove_round(bind, round, previous_claim)?;
        if let Some(value) = bind {
            self.point.push(value);
        }
        Ok(polynomial)
    }

    fn finish_rounds(&mut self, bind: F128) -> Result<(), SumcheckError<F128>> {
        self.core.finish_rounds(bind)?;
        self.point.push(bind);
        Ok(())
    }
}
impl<D: DigitWord> SumcheckKernel<F128, BinaryProofState<D>> for AddressKernel {
    type Relation = BytecodeReadAddress<F128>;
    fn output_claims(
        &mut self,
        _inputs: &BytecodeReadAddressInputClaims<F128>,
    ) -> Result<BytecodeReadAddressOutputClaims<F128>, SumcheckKernelError<F128>> {
        let terminal = self.core.final_values()?;
        let values = terminal.values();
        let columns = self
            .static_rows
            .bytecode_columns(&self.point)
            .map_err(SumcheckKernelError::backend)?;
        Ok(BytecodeReadAddressOutputClaims {
            columns,
            address_claim: values.iter().map(|(h, r)| *h * *r).sum(),
        })
    }
}
