//! Checked hand-off from the image reduction to RAM evaluation and static opening.

use super::{
    ImageInitEval, ImageInitEvalInputClaims, ImageInitEvalOutputClaims,
    MemoryImageBatchInputClaims, MemoryImageBatchInputPoints, MemoryImageBatchOutputClaims,
    MemoryImageBatchOutputPoints, MemoryImageBatchSumchecks,
};
use crate::commitment::{BitsCommitmentScheme, Face, FaceClaim};
use crate::error::BinaryJoltVerifierError;
use crate::points::PointsError;
use crate::proof::stream::ProofChannel;
#[cfg(any(test, feature = "test-utils"))]
use crate::proof::ImageBatchProof;
use crate::stages::memory::read::Output as MemoryReadBatchOutput;
use crate::stages::router::slots::Output as RouterSlotsBatchOutput;
use crate::stages::{
    append_output_values,
    hosted::{self, TerminalError},
};
use crate::statement::CheckedInputs;
#[cfg(any(test, feature = "test-utils"))]
use crate::sumcheck::RoundEvidence;
use binary_jolt_arith::{LOG_ROW_WORDS, SHEET_COLUMNS};
use jolt_field::F128;
use jolt_transcript::FieldTranscript;
use jolt_verifier::stages::relations::ConcreteSumcheck;
use jolt_verifier::VerifierError;

/// The checked image claim and its static face, with low-variable-first points.
pub struct Output {
    ram_initial_image: F128,
    input_point: Vec<F128>,
    row_point: Vec<F128>,
    column_point: Vec<F128>,
    columns: Vec<F128>,
}

impl Output {
    pub fn face_claim(&self) -> FaceClaim<'_> {
        FaceClaim {
            row_point: &self.row_point,
            column_point: &self.column_point,
            columns: &self.columns,
        }
    }

    pub(crate) fn checked_ram_initial_image(&self, point: &[F128]) -> Result<F128, VerifierError> {
        if self.input_point != point {
            return Err(VerifierError::StageClaimSumcheckFailed {
                stage: "memory.value".to_owned(),
                reason: "image claim differs from the checked RAM address and bit point".to_owned(),
            });
        }
        Ok(self.ram_initial_image)
    }
}

/// Instance and consumed points derived from the accepted value reductions.
pub struct Inputs {
    pub batch: MemoryImageBatchSumchecks<F128>,
    pub points: MemoryImageBatchInputPoints<F128>,
}

pub fn from_upstream<S: BitsCommitmentScheme>(
    checked: &CheckedInputs<'_, S>,
    router_slots: &RouterSlotsBatchOutput,
    memory_read: &MemoryReadBatchOutput,
) -> Result<Inputs, VerifierError> {
    let point = memory_read.final_point().map_err(term_error)?;
    let a = checked.log_K_ram();
    if point.len() != a + 6 {
        return Err(term_error(PointsError::Dimension {
            expected: a + 6,
            actual: point.len(),
        }));
    }
    let (a_ram, r_bit) = point.split_at(a);
    if router_slots.x.get(..6) != Some(r_bit) {
        return Err(VerifierError::StageClaimSumcheckFailed {
            stage: "memory.image".to_owned(),
            reason: "image bit point differs from the checked router bit point".to_owned(),
        });
    }
    let metadata = checked.preprocessing().program().metadata();
    let relation = ImageInitEval::new(
        a_ram.to_vec(),
        r_bit.to_vec(),
        metadata.image_start,
        metadata.geometry.log_image_words(),
    )
    .map_err(term_error)?;
    let points = MemoryImageBatchInputPoints {
        image_init_eval: relation.input_points(),
    };
    Ok(Inputs {
        batch: MemoryImageBatchSumchecks {
            image_init_eval: relation,
        },
        points,
    })
}

pub fn input_claims(ram_initial_image: F128) -> MemoryImageBatchInputClaims<F128> {
    MemoryImageBatchInputClaims {
        image_init_eval: ImageInitEvalInputClaims { ram_initial_image },
    }
}

/// The supplied initial-image evaluation is the sole batch input.
pub fn verify_stream<S: BitsCommitmentScheme, T: FieldTranscript<F128>>(
    checked: &CheckedInputs<'_, S>,
    channel: &mut ProofChannel<'_, T>,
    router_slots: &RouterSlotsBatchOutput,
    memory_read: &MemoryReadBatchOutput,
) -> Result<Output, BinaryJoltVerifierError> {
    let Inputs {
        batch,
        points: input_points,
    } = from_upstream(checked, router_slots, memory_read)?;
    let challenges = batch.draw_challenges(&mut channel.transcript)?;
    let member = &batch.image_init_eval;
    let geometry = MemoryImageBatchSumchecks::geometry_for_image(member.rounds())?;
    let [ram_initial_image] = channel.stream.values()?;
    let input = member.input_claim(
        &input_claims(ram_initial_image).image_init_eval,
        &challenges.image_init_eval,
    )?;
    let rounds = hosted::reduce_stream("memory.image", &geometry, &[input], &[], channel)?;
    let points = batch.derive_opening_points(rounds.native_point(), &input_points)?;
    let claims = MemoryImageBatchOutputClaims {
        image_init_eval: ImageInitEvalOutputClaims {
            columns: channel.stream.vector(SHEET_COLUMNS)?,
        },
    };
    batch.validate_output_claims(&claims)?;
    batch.validate_aliases(&claims)?;
    let term = member.expected_output(
        &input_points.image_init_eval,
        &claims.image_init_eval,
        &points.image_init_eval,
        &challenges.image_init_eval,
    )?;
    let _endpoints = rounds
        .check_terminal("memory.image", &[term], &[])
        .map_err(|error| match error {
            TerminalError::Mismatch => VerifierError::StageClaimOutputMismatch { stage: 5 },
            TerminalError::Invalid(source) => source,
        })?;
    append_output_values(&mut channel.transcript, &batch.opening_values(&claims));
    finish(
        &mut channel.transcript,
        ram_initial_image,
        input_points,
        claims,
        points,
    )
}

#[cfg(any(test, feature = "test-utils"))]
pub fn verify<S: BitsCommitmentScheme, T: FieldTranscript<F128>>(
    checked: &CheckedInputs<'_, S>,
    proof: &ImageBatchProof,
    transcript: &mut T,
    router_slots: &RouterSlotsBatchOutput,
    memory_read: &MemoryReadBatchOutput,
) -> Result<Output, BinaryJoltVerifierError> {
    let rounds = RoundEvidence::Owned(&proof.batch.rounds);
    let Inputs {
        batch,
        points: input_points,
    } = from_upstream(checked, router_slots, memory_read)?;
    let claims = MemoryImageBatchOutputClaims {
        image_init_eval: ImageInitEvalOutputClaims {
            columns: proof.batch.values.0.clone(),
        },
    };
    batch.validate_output_claims(&claims)?;
    crate::stages::admit_rounds::<T>(
        rounds,
        &MemoryImageBatchSumchecks::geometry_for_image(
            checked
                .preprocessing()
                .program()
                .metadata()
                .geometry
                .log_image_words(),
        )?,
    )?;
    let challenges = batch.draw_challenges(transcript)?;
    let points = batch.verify_clear_with(
        &input_claims(proof.ram_initial_image),
        &input_points,
        &challenges,
        &claims,
        |degrees, claim, transcript| rounds.reduce(degrees, claim, transcript),
        transcript,
        5,
    )?;
    append_output_values(transcript, &batch.opening_values(&claims));
    finish(
        transcript,
        proof.ram_initial_image,
        input_points,
        claims,
        points,
    )
}

/// Completes the shared column absorption boundary after the accepted sumcheck.
/// Its complete word point projects to the static row by dropping the two word selectors.
pub fn finish<T: FieldTranscript<F128>>(
    transcript: &mut T,
    ram_initial_image: F128,
    inputs: MemoryImageBatchInputPoints<F128>,
    claims: MemoryImageBatchOutputClaims<F128>,
    points: MemoryImageBatchOutputPoints<F128>,
) -> Result<Output, BinaryJoltVerifierError> {
    let point = points
        .image_init_eval
        .columns
        .first()
        .ok_or_else(|| term_error(PointsError::MissingColumn { column: 0 }))?;
    let row_point = point
        .get(LOG_ROW_WORDS..)
        .ok_or_else(|| {
            term_error(PointsError::Dimension {
                expected: LOG_ROW_WORDS,
                actual: point.len(),
            })
        })?
        .to_vec();
    let column_point = crate::transcript::static_columns(transcript, Face::Image)?;
    Ok(Output {
        ram_initial_image,
        input_point: inputs.image_init_eval.ram_initial_image,
        row_point,
        column_point,
        columns: claims.image_init_eval.columns,
    })
}

pub(super) fn term_error(error: PointsError) -> VerifierError {
    VerifierError::StageClaimSumcheckFailed {
        stage: "memory.image".to_owned(),
        reason: error.to_string(),
    }
}
