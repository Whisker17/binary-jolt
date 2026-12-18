//! Port-aware prepares of batches `memory.read` and
//! `memory.value`. Only a nonempty port plan selects them.

use crate::optimized::ram::{RamKernel, RamReadCheckingPrepare};
use crate::optimized::val::ValueCore;
use crate::plane::{BinaryWitnessView, DigitWord};
use crate::state::BinaryProofState;
#[cfg(feature = "allocative")]
use allocative::Allocative;
use binary_jolt_kernels::memory::{CycleWeights, RowWeight};
use binary_jolt_kernels::val_evaluation::ValEvaluationMember;
use binary_jolt_kernels::BinaryJoltKernelError;
use binary_jolt_verifier::stages::memory::read::ram_read_checking::{
    RamReadChecking, RamReadCheckingInputClaims, RamReadCheckingOutputClaims,
};
use binary_jolt_verifier::stages::memory::value::val_evaluation::{
    RamValEvaluation, RamValEvaluationInputClaims, RamValEvaluationOutputClaims,
};
use jolt_field::{Zero, F128};
use jolt_kernels::{
    BoxedSumcheckGroup, KernelError, ProverInputs, SumcheckKernel, SumcheckKernelError,
};
use jolt_poly::{eq_index, PointRef, UnivariatePoly};
use jolt_sumcheck::{ProveRounds, RoundGroupMember, SumcheckError};
use rayon::prelude::*;
use std::collections::BTreeMap;

type Kernel<D, R> = Box<dyn SumcheckKernel<F128, BinaryProofState<D>, Relation = R>>;

pub(crate) fn prepare_read<D: DigitWord>(
    session: &mut BinaryProofState<D>,
    witness: BinaryWitnessView<'_>,
    inputs: ProverInputs<'_, F128, RamReadChecking<F128>>,
) -> Result<Kernel<D, RamReadChecking<F128>>, KernelError<F128>> {
    let relation = inputs.relation;
    let ports = relation.ports();
    // The transcript binds q for every reserved writer. The kernel needs it
    // only when a write occurs, including a write with zero increment.
    let q = ports.q.as_deref().filter(|_| {
        witness
            .ram_ports
            .records()
            .any(|(_, words)| words.iter().any(|word| word.access.delta().is_some()))
    });
    let kernel = RamReadCheckingPrepare::cpu_kernel(session, witness, relation, q)?;
    let writers = match relation.protection() {
        Some(_) => ports.plan().writers().map(|family| family.id).collect(),
        None => Vec::new(),
    };
    Ok(Box::new(PortReadKernel {
        kernel,
        readers: ports.plan().accessors().map(|family| family.id).collect(),
        writers,
    }))
}

/// The scoped read member, opening `RA_P` per accessing family and, under
/// protection, `WA_P` per writing family in plan order.
#[cfg_attr(feature = "allocative", derive(Allocative))]
struct PortReadKernel {
    kernel: RamKernel,
    readers: Vec<usize>,
    writers: Vec<usize>,
}

impl ProveRounds<F128> for PortReadKernel {
    fn num_rounds(&self) -> usize {
        self.kernel.num_rounds()
    }
    fn prove_round(
        &mut self,
        bind: Option<F128>,
        round: usize,
        previous_claim: F128,
    ) -> Result<UnivariatePoly<F128>, SumcheckError<F128>> {
        let reply = self.kernel.prove_round(bind, round, previous_claim)?;
        Ok(reply)
    }
    fn finish_rounds(&mut self, bind: F128) -> Result<(), SumcheckError<F128>> {
        self.kernel.finish_rounds(bind)?;
        Ok(())
    }
}

impl<D: DigitWord> SumcheckKernel<F128, BinaryProofState<D>> for PortReadKernel {
    type Relation = RamReadChecking<F128>;
    fn output_claims(
        &mut self,
        _inputs: &RamReadCheckingInputClaims<F128>,
    ) -> Result<RamReadCheckingOutputClaims<F128>, SumcheckKernelError<F128>> {
        let (claims, shares) = self.kernel.values()?;
        let share = |family| {
            shares
                .binary_search_by_key(&family, |share| share.family)
                .ok()
                .and_then(|index| shares.get(index))
        };
        Ok(RamReadCheckingOutputClaims {
            port_ra: self
                .readers
                .iter()
                .map(|&family| share(family).map_or(F128::zero(), |share| share.ra))
                .collect(),
            port_wa: self
                .writers
                .iter()
                .map(|&family| {
                    share(family)
                        .and_then(|share| share.wa)
                        .unwrap_or(F128::zero())
                })
                .collect(),
            ..claims
        })
    }
    fn park_residue(self: Box<Self>, session: &mut BinaryProofState<D>) {
        SumcheckKernel::<F128, BinaryProofState<D>>::park_residue(Box::new(self.kernel), session);
    }
}

/// Builds the RAM value member over the read's retired address column and
/// port write columns.
pub(crate) fn prepare_value<D: DigitWord>(
    session: &mut BinaryProofState<D>,
    inputs: ProverInputs<'_, F128, RamValEvaluation<F128>>,
) -> Result<Kernel<D, RamValEvaluation<F128>>, KernelError<F128>> {
    let relation = inputs.relation;
    let _ = session.value_group(relation.r_4(), relation.r_bit())?;
    let (table, writes) =
        session.take_address_with_port_writes(relation.a_ram(), relation.r_bit())?;
    let coefficients = [
        inputs.challenges.val_coefficient,
        inputs.challenges.final_coefficient,
    ];
    let member = match &mut session.value_group(relation.r_4(), relation.r_bit())?.core {
        ValueCore::Cpu(core) => {
            core.ram(table, &writes, coefficients, relation.protection_weight())
        }
    }
    .map_err(BinaryJoltKernelError::from)?;
    let mut by_family: BTreeMap<_, _> = writes
        .into_iter()
        .map(|column| (column.family, column.values))
        .collect();
    let columns = relation
        .ports()
        .writers()
        .map(|family| by_family.remove(&family.id).unwrap_or_default())
        .collect();
    Ok(Box::new(PortValueKernel {
        member,
        columns,
        point: Vec::new(),
    }))
}

/// The RAM value member with `WA_P(a_ram, r_bit, r_5) = Σ_j eq(r_5, j) W_P(j)`
/// per writing family, evaluated from its retired write column.
#[cfg_attr(feature = "allocative", derive(Allocative))]
struct PortValueKernel {
    #[cfg_attr(feature = "allocative", allocative(skip))]
    member: ValEvaluationMember,
    /// Each plan writer's increasing `(cycle, W_P(cycle))` column.
    columns: Vec<Vec<(usize, F128)>>,
    point: Vec<F128>,
}

impl ProveRounds<F128> for PortValueKernel {
    fn num_rounds(&self) -> usize {
        self.member.num_rounds()
    }
    fn prove_round(
        &mut self,
        bind: Option<F128>,
        round: usize,
        claim: F128,
    ) -> Result<UnivariatePoly<F128>, SumcheckError<F128>> {
        let message = self.member.prove_round(bind, round, claim)?;
        self.point.extend(bind);
        Ok(message)
    }
    fn finish_rounds(&mut self, bind: F128) -> Result<(), SumcheckError<F128>> {
        self.member.finish_rounds(bind)?;
        self.point.push(bind);
        Ok(())
    }
    fn round_group(&self) -> Option<RoundGroupMember> {
        self.member.round_group()
    }
    fn accept_group_round(
        &mut self,
        bind: Option<F128>,
        round: usize,
    ) -> Result<(), SumcheckError<F128>> {
        self.member.accept_group_round(bind, round)?;
        self.point.extend(bind);
        Ok(())
    }
    fn accept_group_finish(&mut self, bind: F128) -> Result<(), SumcheckError<F128>> {
        self.member.accept_group_finish(bind)?;
        self.point.push(bind);
        Ok(())
    }
}

impl<D: DigitWord> SumcheckKernel<F128, BinaryProofState<D>> for PortValueKernel {
    type Relation = RamValEvaluation<F128>;

    fn output_claims(
        &mut self,
        _inputs: &RamValEvaluationInputClaims<F128>,
    ) -> Result<RamValEvaluationOutputClaims<F128>, SumcheckKernelError<F128>> {
        let [ram_ra, store, inc] = self
            .member
            .final_values()
            .map_err(BinaryJoltKernelError::from)?;
        let entries = self.columns.iter().map(Vec::len).sum::<usize>();
        let rounds = self.point.len();
        // The split tables cost about 2^ceil(n/2) products on one thread, then
        // one product per entry; eq_index costs n products per entry on the
        // workers. A sparse or empty writer set skips the tables.
        let tables = (entries * rounds >= 2 << rounds.div_ceil(2))
            .then(|| CycleWeights::new(1 << rounds, RowWeight::Eq(&self.point)))
            .transpose()
            .map_err(BinaryJoltKernelError::from)?;
        let point = PointRef::low_to_high(&self.point);
        let weight = |cycle: usize| match &tables {
            Some(tables) => tables.value(cycle),
            None => eq_index(&point, cycle as u128),
        };
        Ok(RamValEvaluationOutputClaims {
            port_wa: self
                .columns
                .iter()
                .map(|column| {
                    column
                        .par_iter()
                        .map(|&(cycle, value)| weight(cycle) * value)
                        .reduce(F128::zero, |sum, value| sum + value)
                })
                .collect(),
            ..RamValEvaluationOutputClaims::native(ram_ra, store, inc)
        })
    }
    fn take_round_group(
        &mut self,
        session: &mut BinaryProofState<D>,
    ) -> Result<Option<BoxedSumcheckGroup<F128, BinaryProofState<D>>>, KernelError<F128>> {
        session.take_value_group()
    }
}
