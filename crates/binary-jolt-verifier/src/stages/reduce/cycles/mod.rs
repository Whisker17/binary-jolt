//! Four-member terminal batch with column projections and a shared opening.
pub mod bits_reduction;
pub mod bytecode_read_cycle;
pub mod chunk_mirror;
pub mod columns;
pub mod family;
pub mod ram_ra_product;
pub mod verify;
pub use verify::Output;

use crate::points::PointsError;
use crate::public::routes::SHORT_VARIABLES;
use crate::statement::LOG_T_MAX;
use binary_jolt_arith::Layout;
pub use bits_reduction::{
    BitsReduction, BitsReductionChallenges, BitsReductionInputClaims, BitsReductionOutputClaims,
};
pub use bytecode_read_cycle::{
    BytecodeReadCycle, BytecodeReadCycleInputClaims, BytecodeReadCycleOutputClaims,
};
pub use chunk_mirror::{
    ChunkMirror, ChunkMirrorChallenges, ChunkMirrorInputClaims, ChunkMirrorOutputClaims,
};
use jolt_field::{JoltField, F128};
use jolt_transcript::{ChallengeCodec, FieldTranscript};
use jolt_verifier::stages::relations::{ConcreteSumcheck, SumcheckBatch};
use jolt_verifier::VerifierError;
pub use ram_ra_product::{
    RamRaProduct, RamRaProductChallenges, RamRaProductInputClaims, RamRaProductOutputClaims,
};
use std::borrow::Cow;

/// Generated terminal member order, with cycle variables bound low first in every member.
#[derive(SumcheckBatch)]
#[sumcheck_batch(
    round_encoding = "scheduled_width",
    no_draw_challenges,
    no_opening_values,
    no_output_shape
)]
pub struct ReduceCyclesBatchSumchecks<F: JoltField> {
    pub bytecode_read_cycle: BytecodeReadCycle<F>,
    pub ram_ra_product: RamRaProduct<F>,
    pub bits_reduction: BitsReduction<F>,
    pub chunk_mirror: ChunkMirror<F>,
}
impl<F: JoltField> ReduceCyclesBatchSumchecks<F> {
    /// Constructs dimension-only members for the generated schedule without a statement or witness.
    /// Concrete constructors validate all short, chunk and cycle dimensions from the layout.
    pub fn for_geometry(log_T: usize, layout: &Layout) -> Result<Self, PointsError> {
        if log_T > usize::from(LOG_T_MAX) {
            return Err(PointsError::Dimension {
                expected: usize::from(LOG_T_MAX),
                actual: log_T,
            });
        }
        Ok(Self {
            bytecode_read_cycle: BytecodeReadCycle::new(
                layout,
                [F::zero(); 5],
                vec![F::zero(); layout.log_K_bytecode()],
                vec![F::zero(); log_T],
                vec![F::zero(); log_T],
                vec![F::zero(); log_T],
            )?,
            ram_ra_product: RamRaProduct::new(
                layout,
                vec![F::zero(); layout.log_K_ram()],
                vec![F::zero(); log_T],
                vec![F::zero(); log_T],
            )?,
            bits_reduction: BitsReduction::new(
                layout,
                vec![F::zero(); log_T],
                vec![F::zero(); log_T],
                vec![F::zero(); SHORT_VARIABLES],
            )?,
            chunk_mirror: ChunkMirror::new(
                layout,
                &vec![F::zero(); layout.log_K_bytecode()],
                &vec![F::zero(); layout.log_K_ram()],
                &[F::zero(); SHORT_VARIABLES],
                vec![F::zero(); log_T],
            )?,
        })
    }

    /// Draw the committed-functional coefficients, then the two RAM coefficients,
    /// then the `N_cert` mirror coefficients `μ_c` in chunk order.
    pub fn draw_challenges<T: FieldTranscript<F>>(
        &self,
        transcript: &mut T,
    ) -> Result<ReduceCyclesBatchChallenges<F>, VerifierError>
    where
        F: ChallengeCodec,
    {
        let bits_reduction = self.bits_reduction.draw_challenges(transcript)?;
        let ram_ra_product = self.ram_ra_product.draw_challenges(transcript)?;
        let chunk_mirror = self.chunk_mirror.draw_challenges(transcript)?;
        let bytecode_read_cycle = self.bytecode_read_cycle.draw_challenges(transcript)?;
        Ok(ReduceCyclesBatchChallenges {
            bytecode_read_cycle,
            ram_ra_product,
            bits_reduction,
            chunk_mirror,
        })
    }
    /// Reconstruct both chunk vectors from the layout-width committed column evaluations.
    pub fn expand(&self, columns: &[F]) -> Result<ReduceCyclesBatchOutputClaims<F>, VerifierError> {
        self.expand_columns(Cow::Borrowed(columns))
    }

    fn expand_columns(
        &self,
        columns: Cow<'_, [F]>,
    ) -> Result<ReduceCyclesBatchOutputClaims<F>, VerifierError> {
        if columns.len() != self.bits_reduction.columns() {
            return Err(VerifierError::StageClaimSumcheckFailed {
                stage: "reduce.cycles".to_owned(),
                reason: format!(
                    "column vector has {} values, expected {}",
                    columns.len(),
                    self.bits_reduction.columns()
                ),
            });
        }
        let bytecode_read_cycle = self
            .bytecode_read_cycle
            .project(&columns)
            .map_err(BytecodeReadCycle::<F>::term_error)?;
        let ram_ra_product = self
            .ram_ra_product
            .project(&columns)
            .map_err(RamRaProduct::<F>::term_error)?;
        // `A_c` of the bytecode and RAM chunks are the members' own chunk reads.
        let known = self
            .bytecode_read_cycle
            .chunks()
            .iter()
            .chain(self.ram_ra_product.chunks())
            .zip(
                bytecode_read_cycle
                    .chunks
                    .iter()
                    .chain(&ram_ra_product.chunks),
            )
            .filter_map(|((chunk, _), &value)| chunk.needs_mirror().then_some(value));
        let chunk_mirror = self
            .chunk_mirror
            .project_with(&columns, known)
            .map_err(ChunkMirror::<F>::term_error)?;
        Ok(ReduceCyclesBatchOutputClaims {
            bytecode_read_cycle,
            ram_ra_product,
            bits_reduction: BitsReductionOutputClaims {
                columns: columns.into_owned(),
            },
            chunk_mirror,
        })
    }
    pub fn opening_values(&self, claims: &ReduceCyclesBatchOutputClaims<F>) -> Vec<F> {
        claims.bits_reduction.columns.clone()
    }
}

impl ReduceCyclesBatchSumchecks<F128> {
    /// Absorbs the batch's output claims by the canonical rule.
    pub fn append_output_claims<T: FieldTranscript<F128>>(
        &self,
        transcript: &mut T,
        claims: &ReduceCyclesBatchOutputClaims<F128>,
    ) {
        crate::stages::append_output_values(transcript, &claims.bits_reduction.columns);
    }
}

use crate::proof::batch_geometry;
reduce_cycles_batch_sumchecks_members!(batch_geometry);
