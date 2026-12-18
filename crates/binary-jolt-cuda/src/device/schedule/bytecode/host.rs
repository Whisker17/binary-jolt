//! The host-built inputs of a folded bytecode run.

use binary_jolt_arith::{Bytecode, BytecodeColumn, ROW_WORDS};
use binary_jolt_prover::public_tables::bytecode_tables;
use binary_jolt_transcript::schedule::Failure;
use binary_jolt_verifier::program::encode_bytecode;
use binary_jolt_verifier::public::bytecode::HaltSuccessor;
use binary_jolt_verifier::stages::memory::bytecode::{
    MemoryBytecodeBatchChallenges, MemoryBytecodeBatchSumchecks,
};
use jolt_field::F128;

use super::super::outer::equality;
use super::{Geometry, ScheduleError};

/// The host scalars of a run.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Scalars {
    /// Added to `R_pc` at the row of cycle 0.
    pub(super) entry: F128,
    /// Scales `R_pc`, which the scatter leaves unscaled.
    pub(super) next: F128,
    /// The membership selector's factor before any bind.
    pub(super) kappa: F128,
    /// The final PC's bytecode row.
    pub(super) final_index: usize,
}

/// The tables a run uploads, in the layouts of `cuda/device/bytecode.cu`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) struct BytecodeInputs {
    pub(super) geometry: Geometry,
    /// `H_router`, `H_read`, `H_val`, `H_pc`, then `Valid`, one field per row.
    pub(super) public: Vec<F128>,
    /// Each cycle's bytecode row as a 32-bit index, four per field, low first.
    pub(super) indices: Option<Vec<F128>>,
    /// The low halves of `eq(r_3)`, `eq(r_4)`, `eq(r_5)` over the cycle bits,
    /// then their high halves, split at [`Geometry::lo_bits`].
    pub(super) eq: Vec<F128>,
    /// Each static row's four words, two per field, low first.
    pub(super) rows: Vec<F128>,
    pub(super) scalars: Scalars,
}

impl BytecodeInputs {
    /// Builds the inputs from the batch's relation and draws, the bytecode row
    /// of every cycle, and `bytecode`, which gives both the public weights and
    /// the packed static rows. Refuses a cycle count or row count that is not
    /// the relation's, a row index outside the bytecode, and a final index
    /// outside it.
    pub(super) fn new(
        batch: &MemoryBytecodeBatchSumchecks<F128>,
        challenges: &MemoryBytecodeBatchChallenges<F128>,
        bytecode: &Bytecode,
        cycles: Option<&[u32]>,
        compact: bool,
    ) -> Result<Self, ScheduleError> {
        let shape = || ScheduleError::at(0, Failure::TableShape);
        let relation = &batch.bytecode_read_address;
        let challenges = &challenges.bytecode_read_address;
        let points = relation.public_points();
        let count = bytecode.rows().len();
        let log_t = points.r_3.len();
        let log_k = count.checked_ilog2().ok_or_else(shape)? as usize;
        let geometry = Geometry::new(log_t, log_k).ok_or_else(shape)?;
        let final_index = relation.final_index().map_err(|_| shape())?;
        let valid = count == geometry.rows()
            && [&points.r_3, &points.r_4, &points.r_5]
                .iter()
                .all(|point| point.len() == log_t)
            && cycles.is_none_or(|cycles| {
                cycles.len() == geometry.cycles()
                    && cycles.iter().all(|&row| (row as usize) < count)
            })
            && final_index < count;
        valid.then_some(()).ok_or_else(shape)?;

        let rows = if cycles.is_some() {
            let mut words = vec![[0; ROW_WORDS]; count];
            encode_bytecode(bytecode, &mut words).map_err(|_| shape())?;
            words
                .iter()
                .flat_map(|row| {
                    row.as_chunks::<2>()
                        .0
                        .iter()
                        .map(|pair| F128::from_raw(u128::from(pair[1]) << 64 | u128::from(pair[0])))
                })
                .collect()
        } else {
            Vec::new()
        };
        let mut public = Vec::new();
        if !compact {
            let tables = bytecode_tables(bytecode, relation, challenges).map_err(|_| shape())?;
            public.reserve_exact(geometry.fields()[0]);
            for table in &tables {
                (table.len() == count).then_some(()).ok_or_else(shape)?;
                public.extend_from_slice(table);
            }
            public.extend(bytecode.rows().iter().map(|row| match relation.halt() {
                Some(panic) => F128::from_raw(u128::from(HaltSuccessor::row_value(row, panic))),
                None => F128::from_raw(u128::from(row.column(BytecodeColumn::Valid))),
            }));
        }

        let indices = cycles.map(|cycles| {
            cycles
                .chunks(4)
                .map(|chunk| {
                    let packed = chunk
                        .iter()
                        .rev()
                        .fold(0, |acc, &row| acc << 32 | u128::from(row));
                    F128::from_raw(packed)
                })
                .collect()
        });
        let mut eq = Vec::with_capacity(geometry.eq_fields());
        let halves =
            [&points.r_3, &points.r_4, &points.r_5].map(|point| point.split_at(geometry.lo_bits()));
        eq.extend(halves.iter().flat_map(|(lo, _)| equality(lo)));
        eq.extend(halves.iter().flat_map(|(_, hi)| equality(hi)));
        Ok(Self {
            geometry,
            public,
            indices,
            eq,
            rows,
            scalars: Scalars {
                entry: challenges.entry,
                next: challenges.next,
                kappa: challenges.kappa,
                final_index,
            },
        })
    }
}
