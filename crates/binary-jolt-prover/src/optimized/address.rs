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

use binary_jolt_kernels::memory::{CycleWeights, MemoryError, RowWeight};
use binary_jolt_kernels::packed::scatter::ScatterPlan;
use binary_jolt_kernels::pair_sum::{BytecodePairs, PairSelector};
use binary_jolt_kernels::round::eq::eq_table;
use binary_jolt_kernels::source::trace::TraceView;
use binary_jolt_kernels::source::CycleSource;
use binary_jolt_kernels::BinaryJoltKernelError;
use binary_jolt_verifier::stages::memory::bytecode::{
    BytecodeReadAddress, BytecodeReadAddressInputClaims, BytecodeReadAddressOutputClaims,
};
use jolt_sumcheck::{ProveRounds, SumcheckError};
use jolt_verifier::stages::relations::ConcreteSumcheck;
use rayon::prelude::*;

const BLOCK_BITS: usize = 5;
const BLOCK: usize = 1 << BLOCK_BITS;
const ZERO: F128 = F128::from_raw(0);
type WeightedBlock<const N: usize> = ([u16; BLOCK], [F128; N]);

/// For each point, scatter Eq or (with a scale) the preceding cycle's Eq.
/// Repeated PC blocks share the low equality table. Accumulate their high
/// factors before multiplying, checking the entire block on every cache hit.
pub(super) fn scatter_weights<D: DigitWord, const N: usize>(
    trace: &TraceView<D>,
    plan: &ScatterPlan<TraceView<D>>,
    points: [(&[F128], Option<F128>); N],
) -> Result<[Vec<F128>; N], MemoryError> {
    let rows = plan.bytecode_rows();
    let cycles = plan.cycles();
    let workers = rayon::current_num_threads();
    // Bound per-worker scratch and amortize the final row reduction.
    if rows > 8192
        || cycles / workers < 16 * rows.max(BLOCK)
        || points
            .iter()
            .any(|(point, _)| point.len() != cycles.ilog2() as usize)
    {
        let weights = points
            .into_iter()
            .map(|(point, scale)| match scale {
                Some(scale) => CycleWeights::scaled(cycles, RowWeight::Next(point), scale),
                None => CycleWeights::new(cycles, RowWeight::Eq(point)),
            })
            .collect::<Result<Vec<_>, _>>()?;
        return Ok(plan.scatter(|cycle| std::array::from_fn(|i| weights[i].value(cycle))));
    }

    let view = trace.as_slice();
    let fields = view.fields();
    let pc = fields.fields().bytecode_index();
    scatter_blocks(view.digits(), rows, points, |digits| {
        fields.read(pc, digits) as u16
    })
}

fn scatter_blocks<D: Copy + Sync, const N: usize>(
    digits: &[D],
    rows: usize,
    points: [(&[F128], Option<F128>); N],
    index_of: impl Fn(D) -> u16 + Sync,
) -> Result<[Vec<F128>; N], MemoryError> {
    let blocks = digits.as_chunks::<BLOCK>().0;
    let low = points.map(|(point, scale)| eq_table(&point[..BLOCK_BITS], scale));
    let high = points
        .into_iter()
        .map(|(point, _)| CycleWeights::new(blocks.len(), RowWeight::Eq(&point[BLOCK_BITS..])))
        .collect::<Result<Vec<_>, _>>()?;
    let piece = blocks.len().div_ceil(2 * rayon::current_num_threads());
    let empty = || std::array::from_fn(|_| vec![ZERO; rows]);
    let sums = blocks
        .par_chunks(piece)
        .enumerate()
        .map(|(job, blocks)| {
            let mut out: [Vec<F128>; N] = empty();
            let mut cache = vec![None::<WeightedBlock<N>>; rows];
            let flush = |out: &mut [Vec<F128>; N], (indices, factors): WeightedBlock<N>| {
                for i in 0..N {
                    let shift = usize::from(points[i].1.is_some());
                    for (&row, &weight) in indices[shift..].iter().zip(&low[i]) {
                        out[i][usize::from(row)] += factors[i] * weight;
                    }
                }
            };
            // The shifted weight of a block's first row comes from the previous
            // block, including at worker boundaries. Cycle zero has no predecessor.
            let mut previous: [F128; N] = std::array::from_fn(|i| {
                (job * piece)
                    .checked_sub(1)
                    .map_or(ZERO, |j| high[i].value(j))
            });
            for (offset, block) in blocks.iter().enumerate() {
                let index = job * piece + offset;
                let indices = block.map(&index_of);
                let factors: [F128; N] = std::array::from_fn(|i| high[i].value(index));
                let slot = &mut cache[usize::from(indices[0])];
                match slot {
                    Some((old, sums)) if *old == indices => {
                        for (sum, factor) in sums.iter_mut().zip(factors) {
                            *sum += factor;
                        }
                    }
                    _ => {
                        if let Some(previous) = slot.replace((indices, factors)) {
                            flush(&mut out, previous);
                        }
                    }
                }
                for i in 0..N {
                    if points[i].1.is_some() {
                        out[i][usize::from(indices[0])] += previous[i] * low[i][BLOCK - 1];
                    }
                }
                previous = factors;
            }
            for entry in cache.into_iter().flatten() {
                flush(&mut out, entry);
            }
            out
        })
        .reduce_with(|mut left, right| {
            for (a, b) in left.iter_mut().zip(right) {
                for (a, b) in a.iter_mut().zip(b) {
                    *a += b;
                }
            }
            left
        });
    Ok(sums.unwrap_or_else(empty))
}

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
        let [val, mut pc] = scatter_weights(
            trace.source(),
            &plan,
            [
                (&points.r_5, None),
                (&points.r_3, Some(inputs.challenges.next)),
            ],
        )
        .map_err(BinaryJoltKernelError::from)?;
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

// keep: (c) cache collisions and shifted weights across worker boundaries preserve every row sum.
#[test]
fn repeated_pc_scatter_matches_cycle_weights() -> Result<(), MemoryError> {
    let point = (2..17).map(F128::from_raw).collect::<Vec<_>>();
    let scale = F128::from_raw(37);
    let digits = (0..1 << point.len())
        .map(|i| ((i % BLOCK) * (1 + (i / BLOCK / 3) % 2) % 7) as u16)
        .collect::<Vec<_>>();
    let actual = scatter_blocks(&digits, 7, [(&point, None), (&point, Some(scale))], |i| i)?;
    let eq = CycleWeights::new(digits.len(), RowWeight::Eq(&point))?;
    let next = CycleWeights::scaled(digits.len(), RowWeight::Next(&point), scale)?;
    let mut expected = [vec![ZERO; 7], vec![ZERO; 7]];
    for (cycle, &row) in digits.iter().enumerate() {
        expected[0][usize::from(row)] += eq.value(cycle);
        expected[1][usize::from(row)] += next.value(cycle);
    }
    assert_eq!(actual, expected);
    Ok(())
}
