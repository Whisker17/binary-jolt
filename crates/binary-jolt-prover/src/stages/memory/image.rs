//! Degree-two committed-image reduction over the image region, without a trace pass.
use crate::recorder::{ClaimRecorder, StreamRecorder};
use binary_jolt_transcript::schedule::Output as Wire;

use crate::backend::delegate_kernels;
use crate::error::BinaryJoltProverError;
use crate::key::ImageRows;
use crate::plane::{BinaryJoltPlane, BinaryWitnessView, DigitWord};
use crate::stages::StageProver;
use crate::state::{BinaryProofState, PrepareImageTables};
#[cfg(feature = "allocative")]
use allocative::Allocative;
use binary_jolt_arith::{LOG_ROW_WORDS, ROW_WORDS};
use binary_jolt_kernels::pair_sum::PairSumCore;
use binary_jolt_kernels::BinaryJoltKernelError;
use binary_jolt_verifier::commitment::{BitsCommitmentScheme, Face};
use binary_jolt_verifier::error::{BinaryJoltVerifierError, ProofDecodeError};
use binary_jolt_verifier::points::{self, PointsError, WordLift};
use binary_jolt_verifier::proof::{BatchProof, ImageBatchProof, StaticColumns};
use binary_jolt_verifier::public::bytecode::packed_columns;
use binary_jolt_verifier::stages::memory::image::{
    verify::{self, Inputs},
    ImageInitEval, ImageInitEvalInputClaims, ImageInitEvalOutputClaims, MemoryImageBatchChallenges,
    MemoryImageBatchInputClaims, MemoryImageBatchInputPoints, MemoryImageBatchOutputClaims,
    MemoryImageBatchOutputPoints, Output,
};
use binary_jolt_verifier::stages::memory::read::Output as MemoryReadBatchOutput;
use binary_jolt_verifier::stages::router::slots::Output as RouterSlotsBatchOutput;
use binary_jolt_verifier::statement::CheckedInputs;
use jolt_field::{JoltField, F128};
use jolt_kernels::{
    KernelContext, KernelError, KernelSlots, PrepareKernelWithPlane, ProverInputs, SumcheckKernel,
    SumcheckKernelError,
};
use jolt_poly::UnivariatePoly;
use jolt_prover::ProverError;
use jolt_sumcheck::{ProveRounds, SequentialRounds, SumcheckError, SumcheckRecorder};
use jolt_transcript::{FieldTranscript, ProverTranscript};
use jolt_utils::unsafe_allocate_zero_vec;
use jolt_verifier::stages::relations::ConcreteSumcheck;
use rayon::prelude::{
    IndexedParallelIterator, IntoParallelRefIterator, ParallelIterator, ParallelSliceMut,
};

pub use binary_jolt_verifier::stages::memory::image::MemoryImageBatchSumchecks;
#[derive(KernelSlots)]
pub struct MemoryImageBatchKernels<F: JoltField, D: DigitWord = u64> {
    pub image_init_eval:
        Box<dyn PrepareKernelWithPlane<F, ImageInitEval<F>, BinaryJoltPlane, BinaryProofState<D>>>,
}
/// The reference and optimized registries share this slot: it reads static rows, never the witness.
impl<D: DigitWord> Default for MemoryImageBatchKernels<F128, D> {
    fn default() -> Self {
        Self {
            image_init_eval: Box::<ImageInitEvalPrepare>::default(),
        }
    }
}
binary_jolt_verifier::memory_image_batch_sumchecks_members!(impl_binary_stage_prover label="memory.image", hosting=None, driver={plane=BinaryJoltPlane,},);

/// Proves the image's RAM evaluation and carries its checked claim to batch `memory.value`.
/// The front evaluates the claim from the proof state's static rows, without a transcript
/// operation, and retains its tables for the `image_init_eval` slot.
pub fn prove<
    B: ?Sized,
    D: DigitWord,
    S: BitsCommitmentScheme,
    T: FieldTranscript<F128> + ProverTranscript,
>(
    checked: &CheckedInputs<'_, S>,
    kernels: &mut KernelContext<'_, F128, B, BinaryJoltPlane, BinaryProofState<D>>,
    transcript: &mut T,
    router_slots: &RouterSlotsBatchOutput,
    memory_read: &MemoryReadBatchOutput,
) -> Result<(ImageBatchProof, Output), BinaryJoltProverError>
where
    MemoryImageBatchSumchecks<F128>: StageProver<F128, B, BinaryProofState<D>>,
{
    let (rounds, ram_initial_image, output) = run(
        checked,
        kernels,
        transcript,
        router_slots,
        memory_read,
        ClaimRecorder::default(),
    )?;
    let values = StaticColumns(output.face_claim().columns.to_vec());
    Ok((
        ImageBatchProof {
            ram_initial_image,
            batch: BatchProof { rounds, values },
        },
        output,
    ))
}

/// Send the image evaluation with the input claim and the columns before the static draw.
pub fn prove_stream<
    B: ?Sized,
    D: DigitWord,
    S: BitsCommitmentScheme,
    T: FieldTranscript<F128> + ProverTranscript,
>(
    checked: &CheckedInputs<'_, S>,
    kernels: &mut KernelContext<'_, F128, B, BinaryJoltPlane, BinaryProofState<D>>,
    transcript: &mut T,
    router_slots: &RouterSlotsBatchOutput,
    memory_read: &MemoryReadBatchOutput,
    wire: &mut Wire,
) -> Result<Output, BinaryJoltProverError>
where
    MemoryImageBatchSumchecks<F128>: StageProver<F128, B, BinaryProofState<D>>,
{
    let recorder = StreamRecorder::new(wire, "memory.image").send_inputs(0..1);
    let (_, _, output) = run(
        checked,
        kernels,
        transcript,
        router_slots,
        memory_read,
        recorder,
    )?;
    Ok(output)
}

fn run<
    B: ?Sized,
    R: SumcheckRecorder<F128>,
    D: DigitWord,
    S: BitsCommitmentScheme,
    T: FieldTranscript<F128> + ProverTranscript,
>(
    checked: &CheckedInputs<'_, S>,
    kernels: &mut KernelContext<'_, F128, B, BinaryJoltPlane, BinaryProofState<D>>,
    transcript: &mut T,
    router_slots: &RouterSlotsBatchOutput,
    memory_read: &MemoryReadBatchOutput,
    recorder: R,
) -> Result<(R::Proof, F128, Output), BinaryJoltProverError>
where
    MemoryImageBatchSumchecks<F128>: StageProver<F128, B, BinaryProofState<D>>,
{
    let Inputs { batch, points } = verify::from_upstream(checked, router_slots, memory_read)
        .map_err(BinaryJoltVerifierError::from)?;
    let geometry = checked
        .static_geometry()
        .ok_or(BinaryJoltVerifierError::ProofShape(
            ProofDecodeError::ProofShape,
        ))?;
    let relation = &batch.image_init_eval;
    let ram_initial_image = kernels.apply_state(PrepareImageTables {
        image_offset: geometry.face_offset(Face::Image),
        image_rows: 1 << (relation.rounds() - LOG_ROW_WORDS),
        relation,
    })?;
    let challenges = batch
        .draw_challenges(transcript)
        .map_err(BinaryJoltVerifierError::from)?;
    let self_checks = kernels.session().prover_self_checks();
    let proved = batch.prove_with_self_checks(
        kernels,
        &mut SequentialRounds,
        &verify::input_claims(ram_initial_image),
        &points,
        &challenges,
        recorder,
        transcript,
        self_checks,
    )?;
    let output = verify::finish(
        transcript,
        ram_initial_image,
        points,
        proved.output_claims,
        proved.output_points,
    )?;
    Ok((proved.recorded.proof, ram_initial_image, output))
}

/// The image claim's two degree-one factors over the image region's words, and the rows
/// whose columns the reduction opens.
#[cfg_attr(feature = "allocative", derive(Allocative))]
pub(crate) struct ImageTables {
    address: Vec<F128>,
    words: Vec<F128>,
    image: ImageRows,
}

impl ImageTables {
    /// Builds the shifted address weights and lifted words in one pass over the image rows;
    /// their inner product is the image claim.
    pub(crate) fn build(
        image: ImageRows,
        relation: &ImageInitEval<F128>,
    ) -> Result<(F128, Self), BinaryJoltProverError> {
        let start =
            usize::try_from(relation.start()).map_err(|_| ProverError::InvariantViolation {
                reason: "image start index exceeds the admitted RAM domain",
            })?;
        let (low_point, high_point) = relation.a_ram().split_at(relation.rounds());
        let mut address = points::equality_table(low_point)?;
        if image.rows().len() * ROW_WORDS != address.len() {
            return Err(PointsError::Dimension {
                expected: address.len() / ROW_WORDS,
                actual: image.rows().len(),
            }
            .into());
        }
        let lift = WordLift::new_for_words(relation.r_bit(), address.len())?;
        let offset = start & (address.len() - 1);
        let first_block = start >> relation.rounds();
        let first_weight = points::eq_index(high_point, first_block)?;
        let last_weight = if offset == 0 {
            first_weight
        } else {
            points::eq_index(high_point, first_block + 1)?
        };
        address.rotate_left(offset);
        let boundary = address.len() - offset;
        let mut words = unsafe_allocate_zero_vec(address.len());
        let ram_initial_image = image
            .rows()
            .par_iter()
            .zip(address.par_chunks_exact_mut(ROW_WORDS))
            .zip(words.par_chunks_exact_mut(ROW_WORDS))
            .enumerate()
            .map(|(index, ((row, weights), words))| {
                let mut evaluation = F128::from_raw(0);
                for (lane, ((weight, word), value)) in
                    weights.iter_mut().zip(words).zip(row).enumerate()
                {
                    *word = lift.evaluate(*value);
                    *weight *= if index * ROW_WORDS + lane < boundary {
                        first_weight
                    } else {
                        last_weight
                    };
                    evaluation += *weight * *word;
                }
                evaluation
            })
            .sum();
        Ok((
            ram_initial_image,
            Self {
                address,
                words,
                image,
            },
        ))
    }
}

/// Takes the tables the batch `memory.image` front prepared and proves their pair sum.
#[derive(Default)]
struct ImageInitEvalPrepare;

impl<D: DigitWord>
    PrepareKernelWithPlane<F128, ImageInitEval<F128>, BinaryJoltPlane, BinaryProofState<D>>
    for ImageInitEvalPrepare
{
    fn prepare_with_plane(
        &self,
        session: &mut BinaryProofState<D>,
        _witness: BinaryWitnessView<'_>,
        inputs: ProverInputs<'_, F128, ImageInitEval<F128>>,
    ) -> Result<
        Box<dyn SumcheckKernel<F128, BinaryProofState<D>, Relation = ImageInitEval<F128>>>,
        KernelError<F128>,
    > {
        let ImageTables {
            address,
            words,
            image,
        } = session.take_image_tables()?;
        Ok(Box::new(ImageInitKernel {
            core: PairSumCore::new(vec![(address, words)]).map_err(BinaryJoltKernelError::from)?,
            point: Vec::with_capacity(inputs.relation.rounds()),
            image,
        }))
    }
}

#[cfg_attr(feature = "allocative", derive(Allocative))]
struct ImageInitKernel {
    #[cfg_attr(feature = "allocative", allocative(skip))]
    core: PairSumCore,
    point: Vec<F128>,
    image: ImageRows,
}

impl ProveRounds<F128> for ImageInitKernel {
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
        self.point.extend(bind);
        Ok(polynomial)
    }

    fn finish_rounds(&mut self, bind: F128) -> Result<(), SumcheckError<F128>> {
        self.core.finish_rounds(bind)?;
        self.point.push(bind);
        Ok(())
    }
}

impl<D: DigitWord> SumcheckKernel<F128, BinaryProofState<D>> for ImageInitKernel {
    type Relation = ImageInitEval<F128>;

    /// The 256 image columns at the row point, which drops the two word selectors.
    fn output_claims(
        &mut self,
        _inputs: &ImageInitEvalInputClaims<F128>,
    ) -> Result<ImageInitEvalOutputClaims<F128>, SumcheckKernelError<F128>> {
        let remaining = self.core.num_rounds() - self.point.len();
        if remaining != 0 {
            return Err(SumcheckKernelError::NotFullyBound { remaining });
        }
        let row_point = self.point.get(LOG_ROW_WORDS..).ok_or_else(|| {
            SumcheckKernelError::backend(PointsError::Dimension {
                expected: LOG_ROW_WORDS,
                actual: self.point.len(),
            })
        })?;
        Ok(ImageInitEvalOutputClaims {
            columns: packed_columns(self.image.rows(), row_point)
                .map_err(SumcheckKernelError::backend)?
                .to_vec(),
        })
    }
}

binary_jolt_verifier::memory_image_batch_sumchecks_members!(delegate_kernels stage=memory_image,);

#[cfg(test)]
#[expect(
    clippy::unwrap_used,
    clippy::indexing_slicing,
    reason = "independent acceptance tables are bounded by m <= 5 and a <= 9"
)]
mod tests {
    use super::*;
    use binary_jolt_arith::BitsRow;
    use binary_jolt_transcript::LaneKeccak;
    use binary_jolt_verifier::public::image_init::{shift_eq, word_weights};
    use jolt_field::{One, Ring, Zero};
    use jolt_poly::Polynomial;
    use jolt_transcript::{protocol_tag, prover_transcript};
    use std::sync::Arc;

    fn basis(point: &[F128], index: usize) -> F128 {
        point
            .iter()
            .enumerate()
            .map(|(bit, x)| {
                if index >> bit & 1 == 0 {
                    F128::one() + *x
                } else {
                    *x
                }
            })
            .product()
    }

    fn evaluate(table: Vec<F128>, point: &[F128]) -> F128 {
        Polynomial::new(table).evaluate(&point.iter().rev().copied().collect::<Vec<_>>())
    }

    fn word(value: u64, point: &[F128]) -> F128 {
        evaluate(
            (0..64)
                .map(|bit| F128::from_u64(value >> bit & 1))
                .collect(),
            point,
        )
    }

    #[test]
    fn image_tables_match_their_definitions() {
        // ImageInitEval depends on the t=5 upstream transcript only through these points.
        let mut seed =
            prover_transcript::<LaneKeccak>(&protocol_tag(b"image-init-definition-t5"), b"image");
        for a in [6, 9] {
            for m in [2, 3, 5] {
                for start in [0, 1 << m, (1 << m) - 1, (1 << a) - (1 << m) - 1] {
                    let a_ram = seed.challenge_vector(a).unwrap();
                    let r_bit = seed.challenge_vector(6).unwrap();
                    let u = seed.challenge_vector(m).unwrap();
                    let words: Vec<_> = (0..1usize << m)
                        .map(|_| {
                            let value: F128 = seed.challenge().unwrap();
                            value.to_raw() as u64
                        })
                        .collect();
                    let image: Vec<BitsRow> = words.as_chunks::<4>().0.to_vec();
                    let relation =
                        ImageInitEval::new(a_ram.clone(), r_bit.clone(), start as u64, m).unwrap();
                    let rows = ImageRows::new(Arc::new(image.clone()), 0, image.len()).unwrap();
                    let (ram_initial_image, tables) = ImageTables::build(rows, &relation).unwrap();
                    let direct: F128 = words
                        .iter()
                        .enumerate()
                        .map(|(j, value)| basis(&a_ram, start + j) * word(*value, &r_bit))
                        .sum();
                    assert_eq!(ram_initial_image, direct, "a={a} m={m} s={start}");
                    let direct_shift: F128 = (0..1usize << m)
                        .map(|j| basis(&u, j) * basis(&a_ram, start + j))
                        .sum();
                    assert_eq!(evaluate(tables.address, &u), direct_shift);
                    assert_eq!(shift_eq(&a_ram, start as u64, &u).unwrap(), direct_shift);
                    let direct_word: F128 = words
                        .iter()
                        .enumerate()
                        .map(|(j, value)| basis(&u, j) * word(*value, &r_bit))
                        .sum();
                    assert_eq!(evaluate(tables.words, &u), direct_word);
                    let weights = word_weights(&u[..2], &r_bit).unwrap();
                    let mut columns = [F128::zero(); 256];
                    for (lane, column) in columns.iter_mut().enumerate() {
                        let table = image
                            .iter()
                            .map(|row| F128::from_u64(row[lane >> 6] >> (lane & 63) & 1))
                            .collect();
                        *column = evaluate(table, &u[2..]);
                    }
                    let from_columns: F128 = weights
                        .iter()
                        .zip(columns)
                        .map(|(weight, column)| *weight * column)
                        .sum();
                    assert_eq!(from_columns, direct_word);
                }
            }
        }
    }
}
