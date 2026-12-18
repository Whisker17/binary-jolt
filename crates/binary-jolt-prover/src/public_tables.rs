//! Tables over the public bytecode and its fetched rows.

use crate::error::BinaryJoltProverError;
use crate::plane::BinaryWitnessView;
#[cfg(feature = "allocative")]
use allocative::Allocative;
use binary_jolt_arith::decode::SourceParts;
use binary_jolt_arith::{Bytecode, BytecodeColumn, BytecodeRow, Variant};
use binary_jolt_verifier::points::PointsError;
use binary_jolt_verifier::public::bytecode::{BytecodeWeights, HaltSuccessor};
use binary_jolt_verifier::stages::memory::bytecode::{
    BytecodeReadAddress, BytecodeReadAddressChallenges,
};
use jolt_field::JoltField;
use jolt_kernels::KernelError;
use rayon::prelude::{IndexedParallelIterator, IntoParallelRefIterator, ParallelIterator};
#[cfg(test)]
use std::sync::atomic::Ordering;
use std::sync::Mutex;

pub(crate) const PARALLEL_BYTECODE_ROWS: usize = 8192;

/// Unscaled `[H_Router, H_Read, H_Val, Pc]` tables in bytecode-row order.
/// The verifier's row-parts operation owns every row value, including unmasked geometry.
/// Errors name the lowest offending row independently of the Rayon pool.
pub fn bytecode_tables<F: JoltField>(
    bytecode: &Bytecode,
    relation: &BytecodeReadAddress<F>,
    challenges: &BytecodeReadAddressChallenges<F>,
) -> Result<[Vec<F>; 4], KernelError<F>> {
    let weights = relation
        .public_weights(challenges)
        .map_err(KernelError::backend)?;
    bytecode_tables_with_weights(bytecode, &weights)
}

pub(crate) fn bytecode_tables_with_weights<F: JoltField>(
    bytecode: &Bytecode,
    weights: &BytecodeWeights<F>,
) -> Result<[Vec<F>; 4], KernelError<F>> {
    if bytecode.configuration() != weights.configuration() {
        return Err(KernelError::backend(PointsError::BytecodeConfiguration {
            configuration: bytecode.configuration(),
        }));
    }
    let count = bytecode.rows().len();
    if rayon::current_num_threads() == 1 || count < PARALLEL_BYTECODE_ROWS {
        let mut tables: [Vec<F>; 4] = std::array::from_fn(|_| Vec::with_capacity(count));
        for (index, row) in bytecode.rows().iter().enumerate() {
            for (table, value) in tables.iter_mut().zip(
                weights
                    .row_parts(
                        row,
                        bytecode
                            .pc_at_index(index)
                            .ok_or(PointsError::Index {
                                index,
                                variables: bytecode.log_K(),
                            })
                            .map_err(KernelError::backend)?,
                    )
                    .map_err(KernelError::backend)?,
            ) {
                table.push(value);
            }
        }
        return Ok(tables);
    }
    let first_error = Mutex::new(None::<(usize, PointsError)>);
    let (router, (read, (val, pc))) = bytecode
        .rows()
        .par_iter()
        .enumerate()
        .map(|(index, row)| {
            let values = match bytecode
                .pc_at_index(index)
                .ok_or(PointsError::Index {
                    index,
                    variables: bytecode.log_K(),
                })
                .and_then(|pc| weights.row_parts(row, pc))
            {
                Ok(values) => values,
                Err(error) => {
                    let mut first = first_error
                        .lock()
                        .unwrap_or_else(|error| error.into_inner());
                    if first.as_ref().is_none_or(|(previous, _)| index < *previous) {
                        *first = Some((index, error));
                    }
                    [F::zero(); 4]
                }
            };
            let [router, read, val, pc] = values;
            (router, (read, (val, pc)))
        })
        .collect::<(Vec<F>, (Vec<F>, (Vec<F>, Vec<F>)))>();
    if let Some((_, error)) = first_error
        .into_inner()
        .unwrap_or_else(|error| error.into_inner())
    {
        return Err(KernelError::backend(error));
    }
    Ok([router, read, val, pc])
}

#[cfg_attr(
    feature = "allocative",
    derive(Allocative),
    allocative(bound = "F: JoltField")
)]
pub(crate) struct BytecodeMembership<F: JoltField> {
    pub index: usize,
    pub factor: F,
    pub valid: Vec<F>,
}

impl<F: JoltField> BytecodeMembership<F> {
    pub(crate) fn new(
        bytecode: &Bytecode,
        relation: &BytecodeReadAddress<F>,
        kappa: F,
    ) -> Result<Self, KernelError<F>> {
        let index = relation.final_index()?;
        if index >= bytecode.rows().len() {
            return Err(KernelError::geometry(
                "final index exceeds the bytecode domain",
            ));
        }
        Ok(Self {
            index,
            factor: kappa,
            valid: if let Some(panic) = relation.halt() {
                bytecode
                    .rows()
                    .iter()
                    .map(|row| {
                        F::from_bytes_le_reduced(
                            &HaltSuccessor::row_value(row, panic).to_le_bytes(),
                        )
                    })
                    .collect()
            } else {
                bytecode
                    .rows()
                    .iter()
                    .map(|row| F::from_u64(row.column(BytecodeColumn::Valid)))
                    .collect()
            },
        })
    }
}

/// The bytecode row index a cycle fetches, read from its committed indicator bits.
pub(crate) fn bytecode_index(
    witness: BinaryWitnessView<'_>,
    cycle: usize,
) -> Result<u64, BinaryJoltProverError> {
    if cycle >= witness.cycle_count() {
        return Err(BinaryJoltProverError::CycleIndex {
            cycle,
            rows: witness.cycle_count(),
        });
    }
    let rows = witness.host_bits()?;
    let (index, _) = SourceParts::from_checked_bits(witness.layout, |sheet| {
        &rows[sheet * witness.cycle_count() + cycle]
    })
    .map_err(|error| BinaryJoltProverError::MultipleIndicators {
        cycle,
        start: error.start,
    })?;
    Ok(index)
}

pub(crate) fn fetched(
    witness: BinaryWitnessView<'_>,
    cycle: usize,
) -> Result<&BytecodeRow, BinaryJoltProverError> {
    #[cfg(test)]
    let _ = witness.fetch_counts.rows.fetch_add(1, Ordering::Relaxed);
    let index = bytecode_index(witness, cycle)?;
    usize::try_from(index)
        .ok()
        .and_then(|i| witness.bytecode.rows().get(i))
        .filter(|r| r.variant.is_some())
        .ok_or(BinaryJoltProverError::InvalidBytecode { cycle, index })
}

pub(crate) fn fetched_branch(
    witness: BinaryWitnessView<'_>,
    cycle: usize,
) -> Result<u64, BinaryJoltProverError> {
    Ok(u64::from(
        fetched(witness, cycle)?
            .variant
            .is_some_and(|variant| variant.branch().is_some()),
    ))
}

/// The Advice flag and immediate of the row `cycle` fetched, from one fetch.
pub(crate) fn fetched_advice_imm(
    witness: BinaryWitnessView<'_>,
    cycle: usize,
) -> Result<[u64; 2], BinaryJoltProverError> {
    fetched(witness, cycle).map(advice_imm)
}

/// The Advice flag and Imm word of a fetched row.
pub(crate) fn advice_imm(row: &BytecodeRow) -> [u64; 2] {
    [u64::from(row.variant == Some(Variant::ADVICE)), row.imm]
}

pub(crate) fn fetched_advice(
    witness: BinaryWitnessView<'_>,
    cycle: usize,
) -> Result<u64, BinaryJoltProverError> {
    fetched_advice_imm(witness, cycle).map(|[advice, _]| advice)
}

pub(crate) fn fetched_imm(
    witness: BinaryWitnessView<'_>,
    cycle: usize,
) -> Result<u64, BinaryJoltProverError> {
    fetched_advice_imm(witness, cycle).map(|[_, imm]| imm)
}
