//! Batch `memory.value` binds the batch `memory.read` values to canonical initial RAM.

use super::{
    MemoryValueBatchInputClaims, MemoryValueBatchInputPoints, MemoryValueBatchOutputClaims,
    MemoryValueBatchOutputPoints, MemoryValueBatchSumchecks, RamValEvaluationInputClaims,
    RamValEvaluationOutputClaims, RegistersValEvaluationInputClaims,
    RegistersValEvaluationOutputClaims,
};
use crate::commitment::BitsCommitmentScheme;
use crate::error::BinaryJoltVerifierError;
use crate::points::PointsError;
use crate::program::Program;
use crate::proof::stream::{Channel, Source};
use crate::proof::ValEvaluationValues;
use crate::public::ram_init;
use crate::stages::memory::image::Output as MemoryImageBatchOutput;
use crate::stages::memory::read::verify::Output as MemoryReadBatchOutput;
use crate::stages::router::slots::verify::Output as RouterSlotsBatchOutput;
use crate::stages::{append_output_values, hosted};
use crate::statement::CheckedInputs;
use crate::sumcheck::RoundEvidence;
use jolt_field::{Zero, F128};
use jolt_transcript::FieldTranscript;
use jolt_verifier::VerifierError;

/// Update cells with low-variable-first points, consumed by batches `memory.bytecode` and `reduce.cycles`.
pub struct Output {
    /// Update values read by batches `memory.bytecode` and `reduce.cycles`.
    pub claims: MemoryValueBatchOutputClaims<F128>,
    /// Cycle points, prefixed by register/address or bit coordinates where appropriate, read by batches `memory.bytecode` and `reduce.cycles`.
    pub points: MemoryValueBatchOutputPoints<F128>,
}

impl Output {
    /// The low-variable-first cycle point consumed by batches `memory.bytecode` and `reduce.cycles`.
    pub fn r_5(&self) -> &[F128] {
        &self.points.registers_val_evaluation.store
    }
}

/// Evaluations of the transcript-bound snapshot columns at this chunk's RAM point.
#[derive(Clone, Copy, Default)]
pub struct SnapshotEvaluations {
    pub input: Option<F128>,
    pub output: Option<F128>,
}

/// Genesis may authenticate an advice contribution. The protected `Z` endpoint
/// is reduced on every proof, with the weight batch `memory.read` returns.
#[derive(Clone, Copy, Default)]
pub struct AdvisedRam {
    pub genesis: Option<F128>,
}

/// The batch and consumed cells established by `from_upstream` from verified batch `memory.read` points.
pub struct Inputs {
    pub batch: MemoryValueBatchSumchecks<F128>,
    pub claims: MemoryValueBatchInputClaims<F128>,
    pub points: MemoryValueBatchInputPoints<F128>,
}

/// Checks the upstream points and derives the RAM terms.
/// The evaluator returns the canonical fold of the supplied words at the address and bit points.
pub fn from_upstream<S: BitsCommitmentScheme>(
    checked: &CheckedInputs<'_, S>,
    router_slots: &RouterSlotsBatchOutput,
    memory_read: &MemoryReadBatchOutput,
    memory_image: Option<&MemoryImageBatchOutput>,
    snapshots: &SnapshotEvaluations,
    advice: AdvisedRam,
    evaluate_words: impl Fn(
        &CheckedInputs<'_, S>,
        &[(u64, u64)],
        &[F128],
        &[F128],
    ) -> Result<F128, PointsError>,
) -> Result<Inputs, VerifierError> {
    from_upstream_with_evaluators(
        checked,
        router_slots,
        memory_read,
        memory_image,
        snapshots,
        advice,
        |checked, a_ram, r_bit| evaluate_words(checked, checked.input_words(), a_ram, r_bit),
        &evaluate_words,
    )
}

#[expect(
    clippy::too_many_arguments,
    reason = "one argument per upstream claim source and evaluator"
)]
fn from_upstream_with_evaluators<S: BitsCommitmentScheme>(
    checked: &CheckedInputs<'_, S>,
    router_slots: &RouterSlotsBatchOutput,
    memory_read: &MemoryReadBatchOutput,
    memory_image: Option<&MemoryImageBatchOutput>,
    snapshots: &SnapshotEvaluations,
    advice: AdvisedRam,
    evaluate_input: impl FnOnce(&CheckedInputs<'_, S>, &[F128], &[F128]) -> Result<F128, PointsError>,
    evaluate_image: impl FnOnce(
        &CheckedInputs<'_, S>,
        &[(u64, u64)],
        &[F128],
        &[F128],
    ) -> Result<F128, PointsError>,
) -> Result<Inputs, VerifierError> {
    let source = &memory_read.points;
    let short_bit = router_slots.x.get(..6).ok_or_else(|| {
        term_error(PointsError::Dimension {
            expected: 6,
            actual: router_slots.x.len(),
        })
    })?;
    let final_point = memory_read.final_point().map_err(term_error)?;
    let final_bit = final_point.get(checked.log_K_ram()..);
    if final_bit != Some(short_bit) {
        return Err(VerifierError::StageClaimSumcheckFailed {
            stage: "memory.value".to_owned(),
            reason: "value points differ from the verified router bit point".to_owned(),
        });
    }
    let mut batch = MemoryValueBatchSumchecks::from_points(
        checked,
        &source.registers_read_checking.registers_val,
        &source.ram_read_checking.ram_val,
        final_point,
        |checked, a_ram, r_bit| match snapshots.input {
            Some(_) => Ok(F128::zero()),
            None => evaluate_input(checked, a_ram, r_bit),
        },
    )?;
    let has_input = checked
        .continuation()
        .is_some_and(|continuation| continuation.has_input());
    let has_output = checked
        .continuation()
        .is_some_and(|continuation| continuation.has_output());
    if snapshots.input.is_some() != has_input || snapshots.output.is_some() != has_output {
        return Err(VerifierError::StageClaimSumcheckFailed {
            stage: "memory.value".to_owned(),
            reason: "snapshot evaluations do not match the continuation role".to_owned(),
        });
    }
    batch.ram_val_evaluation = batch
        .ram_val_evaluation
        .with_snapshots(snapshots.input, snapshots.output)
        .with_advice_eval(advice.genesis)
        .with_protection_weight(memory_read.protection_weight);
    {
        batch.ram_val_evaluation = batch.ram_val_evaluation.with_port_plan(checked.port_plan());
    }
    let ram_initial_image = if has_input {
        if memory_image.is_some() {
            return Err(VerifierError::StageClaimSumcheckFailed {
                stage: "memory.value".to_owned(),
                reason: "continuation input must not also supply a genesis image".to_owned(),
            });
        }
        F128::zero()
    } else {
        match (checked.preprocessing().program(), memory_image) {
            (Program::Committed(_), Some(memory_image)) => {
                memory_image.checked_ram_initial_image(final_point)?
            }
            (Program::Public(program), None) => {
                let (a_ram, r_bit) = final_point
                    .split_at_checked(checked.log_K_ram())
                    .ok_or_else(|| {
                        term_error(PointsError::Dimension {
                            expected: checked.log_K_ram() + 6,
                            actual: final_point.len(),
                        })
                    })?;
                evaluate_image(checked, program.image(), a_ram, r_bit).map_err(term_error)?
            }
            (Program::Committed(_), None) | (Program::Public(_), Some(_)) => {
                return Err(VerifierError::StageClaimSumcheckFailed {
                    stage: "memory.value".to_owned(),
                    reason: "image claim source differs from the program mode".to_owned(),
                });
            }
        }
    };
    record!(image(ram_initial_image, final_point));
    let ram_final = match (snapshots.output, &memory_read.claims.ram_output_check) {
        (Some(_), None) => F128::zero(),
        (None, Some(output)) => output.ram_final,
        _ => {
            return Err(VerifierError::StageClaimSumcheckFailed {
                stage: "memory.value".to_owned(),
                reason: "final RAM claim source differs from continuation role".to_owned(),
            });
        }
    };
    let points = batch.input_points();
    let claims = MemoryValueBatchInputClaims {
        registers_val_evaluation: RegistersValEvaluationInputClaims {
            registers_val: memory_read.claims.registers_read_checking.registers_val,
        },
        ram_val_evaluation: RamValEvaluationInputClaims {
            ram_val: memory_read.claims.ram_read_checking.ram_val,
            ram_final,
            ram_initial_image,
        },
    };
    Ok(Inputs {
        batch,
        claims,
        points,
    })
}

/// Rejects a port section whose length differs from the plan's before any
/// stage copies it.
fn check_port_values<S: BitsCommitmentScheme>(
    checked: &CheckedInputs<'_, S>,
    wire: &ValEvaluationValues,
) -> Result<(), VerifierError> {
    if !wire.ports.fits(checked.port_plan().fields(false)) {
        return Err(VerifierError::StageClaimSumcheckFailed {
            stage: "memory.value".to_owned(),
            reason: "port values differ from the plan's section".to_owned(),
        });
    }
    Ok(())
}

fn prepared_inputs<S: BitsCommitmentScheme>(
    checked: &CheckedInputs<'_, S>,
    router_slots: &RouterSlotsBatchOutput,
    memory_read: &MemoryReadBatchOutput,
    memory_image: Option<&MemoryImageBatchOutput>,
    snapshots: &SnapshotEvaluations,
    advice: AdvisedRam,
    cached_input: impl FnOnce(&[F128], &[F128]) -> Option<F128>,
) -> Result<Inputs, VerifierError> {
    from_upstream_with_evaluators(
        checked,
        router_slots,
        memory_read,
        memory_image,
        snapshots,
        advice,
        |checked, a_ram, r_bit| {
            // from_points validates both point dimensions before this callback.
            if checked.statement().device.inputs.is_empty() {
                return Ok(F128::zero());
            }
            if let Some(value) = cached_input(a_ram, r_bit) {
                return Ok(value);
            }
            let words = checked.input_words();
            if words.is_empty() {
                return Ok(F128::zero());
            }
            ram_init::evaluate_words(checked, words, a_ram, r_bit)
        },
        ram_init::evaluate_words,
    )
}

/// The register and RAM members share the Store and Inc openings on the wire.
#[expect(
    clippy::too_many_arguments,
    reason = "one argument per upstream claim source"
)]
pub fn verify_stream<'a, B: BitsCommitmentScheme, S: Source<'a>, T: FieldTranscript<F128>>(
    checked: &CheckedInputs<'_, B>,
    channel: &mut Channel<'a, S, T>,
    router_slots: &RouterSlotsBatchOutput,
    memory_read: &MemoryReadBatchOutput,
    memory_image: Option<&MemoryImageBatchOutput>,
    snapshots: &SnapshotEvaluations,
    advice: AdvisedRam,
    cached_input: impl FnOnce(&[F128], &[F128]) -> Option<F128>,
) -> Result<Output, BinaryJoltVerifierError> {
    let Inputs {
        batch,
        claims: inputs,
        points: input_points,
    } = prepared_inputs(
        checked,
        router_slots,
        memory_read,
        memory_image,
        snapshots,
        advice,
        cached_input,
    )?;
    let challenges = batch.draw_ordered_challenges(&mut channel.transcript)?;
    record!(ram_val(&challenges.ram_val_evaluation));
    let native = batch.native_claims(&inputs, &challenges)?;
    let rounds = hosted::reduce_stream("memory.value", &batch.geometry()?, &native, &[], channel)?;
    let points = batch.derive_opening_points(rounds.native_point(), &input_points)?;
    let [rd_wa, store, inc] = channel.stream.values()?;
    let [rd_reflected, inc_hi] = if batch.registers_val_evaluation.has_pair_writes() {
        channel.stream.values()?.map(Some)
    } else {
        [None; 2]
    };
    let [ram_ra] = channel.stream.values()?;
    let ports = checked.port_plan().fields(false);
    let claims = MemoryValueBatchOutputClaims {
        registers_val_evaluation: RegistersValEvaluationOutputClaims {
            rd_wa,
            store,
            inc,
            rd_reflected,
            inc_hi,
        },
        ram_val_evaluation: RamValEvaluationOutputClaims {
            ram_ra,
            store,
            inc,
            port_wa: channel.stream.vector(ports.value_writers)?,
        },
    };
    let _endpoints =
        batch.check_outputs(&input_points, &claims, &points, &challenges, &rounds, &[])?;
    append_output_values(&mut channel.transcript, &claims.native_values());
    append_output_values(&mut channel.transcript, &claims.ram_val_evaluation.port_wa);
    Ok(Output { claims, points })
}

/// Verifies the value batch with its snapshot and advice claims.
/// A cached evaluation must match the requested address and bit points.
#[expect(
    clippy::too_many_arguments,
    reason = "one argument per upstream claim source"
)]
pub fn verify_with_advice<S: BitsCommitmentScheme, T: FieldTranscript<F128>>(
    checked: &CheckedInputs<'_, S>,
    wire: &ValEvaluationValues,
    rounds: RoundEvidence<'_>,
    transcript: &mut T,
    router_slots: &RouterSlotsBatchOutput,
    memory_read: &MemoryReadBatchOutput,
    memory_image: Option<&MemoryImageBatchOutput>,
    snapshots: &SnapshotEvaluations,
    advice: AdvisedRam,
    cached_input: impl FnOnce(&[F128], &[F128]) -> Option<F128>,
) -> Result<Output, BinaryJoltVerifierError> {
    check_port_values(checked, wire)?;
    let Inputs {
        batch,
        claims: inputs,
        points: input_points,
    } = prepared_inputs(
        checked,
        router_slots,
        memory_read,
        memory_image,
        snapshots,
        advice,
        cached_input,
    )?;
    let challenges = batch.draw_ordered_challenges(transcript)?;
    record!(ram_val(&challenges.ram_val_evaluation));
    let claims = wire.expand();
    let (points, _) = batch.verify_hosted_with_rounds(
        &inputs,
        &input_points,
        &challenges,
        &claims,
        rounds,
        &[],
        transcript,
        &claims.native_values(),
    )?;
    // The RAM port write addresses follow the native outputs.
    append_output_values(transcript, &claims.ram_val_evaluation.port_wa);
    Ok(Output { claims, points })
}

fn term_error(error: PointsError) -> VerifierError {
    VerifierError::StageClaimSumcheckFailed {
        stage: "memory.value".to_owned(),
        reason: error.to_string(),
    }
}
