//! Each BitZ PIOP prover kernel alone, over a whole instance at fixed
//! challenges, for the `bitz_piop` bench.

use binary_jolt_integer::{ProofPrime, Residue};
use binary_jolt_verifier::bitz::bridge::weights::dummy_mass;
use binary_jolt_verifier::bitz::piop::{IntegerLayout, Rectangle};
use jolt_sumcheck::ConstantTail;

use super::ops::{eq_table, SplitEq};
use super::query::{column_sums, row_values};
use super::witness::{BlockForms, BlockWitness, Witness};
use super::zerocheck::{Materialize, RoundSums, Tables, Terms};
use super::{fold, ProverError};
use crate::bitz::witness::PackedLogical;

/// One rectangle's packed rows, its block, and the eq table of fixed bit
/// coordinates.
type Packed<'q> = (Rectangle, usize, Vec<Residue<'q>>);

pub struct Kernels<'q> {
    fq: ProofPrime<'q>,
    logical: PackedLogical,
    rectangles: Vec<Packed<'q>>,
    /// `R_c` per block.
    records: Vec<SplitEq<'q>>,
    tail_masses: Vec<Residue<'q>>,
    /// The blocks with a slot variable, and their pair weights in rounds 0
    /// and 1.
    blocks: Vec<(BlockForms<'q>, [SplitEq<'q>; 2])>,
    challenge: Residue<'q>,
}

/// Every block's tables after round 0, from [`Kernels::materialize`].
pub struct BoundTables<'q>(Vec<Tables<'q>>);

impl<'q> Kernels<'q> {
    pub fn new(
        fq: &ProofPrime<'q>,
        layout: &IntegerLayout,
        witness: &Witness,
    ) -> Result<Self, ProverError> {
        if layout.shared_width().is_some() {
            return Err(ProverError::Shape);
        }
        let logical = PackedLogical::new(layout, witness).map_err(|_| ProverError::Shape)?;
        let point = |len: usize, salt: u64| -> Vec<Residue<'q>> {
            (salt..salt + len as u64)
                .map(|i| fq.from_u64(i.wrapping_mul(0x9e37_79b9_7f4a_7c15)))
                .collect()
        };
        let rho = point(layout.log_slots(), 1);
        let records = layout
            .blocks()
            .iter()
            .map(|block| {
                SplitEq::for_columns(
                    fq,
                    fq.one(),
                    &rho[..block.log_capacity],
                    block.records as usize,
                )
            })
            .collect();
        let tail_masses = layout
            .blocks()
            .iter()
            .map(|block| {
                if block.records == 1u64 << block.log_capacity {
                    Ok(fq.zero())
                } else {
                    dummy_mass(&rho[..block.log_capacity], block.records as usize)
                        .map_err(|_| ProverError::Shape)
                }
            })
            .collect::<Result<_, _>>()?;
        let rectangles = layout
            .rectangles()
            .iter()
            .map(|rectangle| {
                let eq = eq_table(fq, fq.one(), &point(rectangle.log_width, 2));
                (*rectangle, rectangle.block, eq)
            })
            .collect();
        let blocks = layout
            .blocks()
            .iter()
            .filter(|block| block.opcode().is_some() && block.log_capacity > 0)
            .map(|&block| {
                let low = point(block.log_capacity - 1, 3);
                let first = SplitEq::new(fq, fq.one(), &low);
                let mut second = SplitEq::new(fq, fq.one(), &low);
                second.halve(fq)?;
                Ok((BlockForms::compile(fq, &logical, block)?, [first, second]))
            })
            .collect::<Result<_, ProverError>>()?;
        Ok(Self {
            fq: *fq,
            logical,
            rectangles,
            records,
            tail_masses,
            blocks,
            challenge: fq.from_u64(7),
        })
    }

    /// Every rectangle's column sums `Y_k`.
    pub fn column_sums(&self) -> Result<Vec<Vec<Residue<'q>>>, ProverError> {
        self.rectangles
            .iter()
            .map(|(rectangle, block, eq)| {
                let rows = self.logical.rectangle(rectangle);
                column_sums(
                    &self.fq,
                    &rows,
                    &self.records[*block],
                    eq.len(),
                    self.tail_masses[*block],
                )
            })
            .collect()
    }

    /// Binds the low variable of every nonscalar column-sum table at the
    /// benchmark's fixed challenge. Callers prepare mutable tables before timing.
    pub fn fold_columns(&self, columns: &mut [Vec<Residue<'q>>]) -> Result<(), ProverError> {
        for column in columns.iter_mut().filter(|column| column.len() > 1) {
            fold(&self.fq, column, self.challenge)?;
        }
        Ok(())
    }

    /// Every rectangle's `x(r, i)` on every slot.
    pub fn row_values(&self) -> Result<Vec<ConstantTail<Residue<'q>>>, ProverError> {
        self.rectangles
            .iter()
            .map(|(rectangle, _, eq)| row_values(&self.fq, &self.logical.rectangle(rectangle), eq))
            .collect()
    }

    /// Every block's tables after round 0's challenge.
    pub fn materialize(&self) -> Result<BoundTables<'q>, ProverError> {
        let fq = &self.fq;
        Ok(BoundTables(
            self.blocks
                .iter()
                .map(|(forms, [first, _])| {
                    let block = BlockWitness::borrowed(&self.logical, forms);
                    fq.run_lazy(Materialize::new(fq, &block, first.len(), self.challenge))
                })
                .collect::<Result<_, _>>()?,
        ))
    }

    /// Round 1's `q(0)` and leading coefficient per block and equation.
    pub fn round_sums(&self, tables: &BoundTables<'q>) -> Vec<Vec<[Residue<'q>; 2]>> {
        let fq = &self.fq;
        tables
            .0
            .iter()
            .zip(&self.blocks)
            .map(|(tables, (_, [_, second]))| {
                fq.run_lazy(RoundSums {
                    fq: *fq,
                    weights: second,
                    tables,
                    terms: Terms::Nodes,
                })
                .into_iter()
                .map(|sums| sums.map(|sum| sum.reduce(fq)))
                .collect()
            })
            .collect()
    }
}
