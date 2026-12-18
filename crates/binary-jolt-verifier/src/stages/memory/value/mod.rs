//! Batch `memory.value` reduces register and RAM values to shared cycle update cells.

pub mod val_evaluation;
pub mod verify;

use crate::commitment::BitsCommitmentScheme;
use crate::points::{self, PointsError, WordLift};
use crate::proof::batch_geometry;
use crate::proof::{LinkPresence, ValEvaluationValues, ValuePortValues};
use crate::public::ram_init;
use crate::statement::{CheckedInputs, LOG_T_MAX};
use binary_jolt_arith::Layout;
use jolt_field::{JoltField, Zero, F128};
use jolt_transcript::FieldTranscript;
use jolt_verifier::{
    stages::relations::{absorbed_opening_values, ConcreteSumcheck, SumcheckBatch},
    VerifierError,
};
pub use val_evaluation::{
    RamValEvaluation, RamValEvaluationChallenges, RamValEvaluationInputClaims,
    RamValEvaluationOutputClaims, RegistersValEvaluation, RegistersValEvaluationInputClaims,
    RegistersValEvaluationOutputClaims,
};

/// Batch `memory.value` reduces values at shared address/bit points over low-variable-first cycles.
#[derive(SumcheckBatch)]
#[sumcheck_batch(round_encoding = "scheduled_width", no_draw_challenges)]
pub struct MemoryValueBatchSumchecks<F: JoltField> {
    pub registers_val_evaluation: RegistersValEvaluation<F>,
    pub ram_val_evaluation: RamValEvaluation<F>,
}

impl MemoryValueBatchSumchecks<F128> {
    /// Establishes shared address, bit and cycle geometry from the low-variable-first batch `memory.read` value points.
    /// Rejects inconsistent points and dimensions before evaluating the canonical initial RAM.
    pub fn new<S: BitsCommitmentScheme>(
        checked: &CheckedInputs<'_, S>,
        points: &MemoryValueBatchInputPoints<F128>,
    ) -> Result<Self, VerifierError> {
        if points.ram_val_evaluation.ram_initial_image != points.ram_val_evaluation.ram_final {
            return Err(VerifierError::StageClaimSumcheckFailed {
                stage: "memory.value".to_owned(),
                reason: "image claim has a different RAM address and bit point".to_owned(),
            });
        }
        Self::from_points(
            checked,
            &points.registers_val_evaluation.registers_val,
            &points.ram_val_evaluation.ram_val,
            &points.ram_val_evaluation.ram_final,
            ram_init::evaluate,
        )
    }

    pub(super) fn from_points<S: BitsCommitmentScheme>(
        checked: &CheckedInputs<'_, S>,
        register_point: &[F128],
        cycle_point: &[F128],
        final_point: &[F128],
        evaluate_input_words: impl FnOnce(
            &CheckedInputs<'_, S>,
            &[F128],
            &[F128],
        ) -> Result<F128, PointsError>,
    ) -> Result<Self, VerifierError> {
        let failed = |error: PointsError| VerifierError::StageClaimSumcheckFailed {
            stage: "memory.value".to_owned(),
            reason: error.to_string(),
        };
        let a = checked.log_K_ram();
        let t = checked.log_T();
        for (point, expected) in [
            (final_point, a + 6),
            (cycle_point, a + 6 + t),
            (
                register_point,
                checked.layout().configuration().log_register_count() + 6 + t,
            ),
        ] {
            if point.len() != expected {
                return Err(failed(PointsError::Dimension {
                    expected,
                    actual: point.len(),
                }));
            }
        }
        let (a_ram, r_bit) = final_point.split_at(a);
        let r_4 = cycle_point.get(a + 6..).ok_or_else(|| {
            failed(PointsError::Dimension {
                expected: a + 6 + t,
                actual: cycle_point.len(),
            })
        })?;
        let register_start = a
            .checked_sub(checked.layout().configuration().log_register_count())
            .ok_or_else(|| {
                failed(PointsError::Dimension {
                    expected: checked.layout().configuration().log_register_count(),
                    actual: a,
                })
            })?;
        let a_reg = a_ram.get(register_start..).ok_or_else(|| {
            failed(PointsError::Dimension {
                expected: checked.layout().configuration().log_register_count(),
                actual: a,
            })
        })?;
        if cycle_point.get(..a + 6) != Some(final_point)
            || cycle_point.get(register_start..) != Some(register_point)
        {
            return Err(VerifierError::StageClaimSumcheckFailed {
                stage: "memory.value".to_owned(),
                reason: "consumed value claims have inconsistent address, bit or cycle points"
                    .to_owned(),
            });
        }
        let init = evaluate_input_words(checked, a_ram, r_bit).map_err(failed)?;
        let lift_registers = |registers: &[u64]| -> Result<F128, PointsError> {
            let lift = WordLift::new(r_bit)?;
            let weights = points::equality_table(a_reg)?;
            if weights.len() != registers.len() {
                return Err(PointsError::Dimension {
                    expected: weights.len(),
                    actual: registers.len(),
                });
            }
            Ok(weights
                .iter()
                .zip(registers)
                .map(|(&weight, &word)| weight * lift.evaluate(word))
                .sum())
        };
        let registers_initial = checked
            .continuation()
            .and_then(|continuation| continuation.r_in())
            .map(lift_registers)
            .transpose()
            .map_err(failed)?
            .unwrap_or_else(F128::zero);
        let registers_final = checked
            .continuation()
            .and_then(|continuation| continuation.r_out())
            .map(lift_registers)
            .transpose()
            .map_err(failed)?;
        let batch = Self {
            registers_val_evaluation: RegistersValEvaluation::new(
                checked.layout().configuration(),
                a_reg.to_vec(),
                r_bit.to_vec(),
                r_4.to_vec(),
            )
            .map_err(failed)?
            .with_boundaries(registers_initial, registers_final)
            .with_pair_writes(LinkPresence::of_families(checked.families()).gf),
            ram_val_evaluation: RamValEvaluation::new(
                a_ram.to_vec(),
                r_bit.to_vec(),
                r_4.to_vec(),
                init,
            )
            .map_err(failed)?,
        };
        Ok(batch)
    }
    /// RAM coefficients precede the optional register endpoint coefficients.
    pub fn draw_ordered_challenges<T: FieldTranscript<F128>>(
        &self,
        transcript: &mut T,
    ) -> Result<MemoryValueBatchChallenges<F128>, VerifierError> {
        let ram_val_evaluation = self.ram_val_evaluation.draw_challenges(transcript)?;
        let registers_val_evaluation = self.registers_val_evaluation.draw_challenges(transcript)?;
        Ok(MemoryValueBatchChallenges {
            registers_val_evaluation,
            ram_val_evaluation,
        })
    }

    /// Value opening points in register/address, six bit, then cycle order.
    pub fn input_points(&self) -> MemoryValueBatchInputPoints<F128> {
        MemoryValueBatchInputPoints {
            registers_val_evaluation: self.registers_val_evaluation.input_points(),
            ram_val_evaluation: self.ram_val_evaluation.input_points(),
        }
    }
}
impl ValEvaluationValues {
    pub fn expand(&self) -> MemoryValueBatchOutputClaims<F128> {
        MemoryValueBatchOutputClaims {
            registers_val_evaluation: RegistersValEvaluationOutputClaims {
                rd_wa: self.rd_wa,
                store: self.store,
                inc: self.inc,
                rd_reflected: self.pair.map(|[rd, _]| rd),
                inc_hi: self.pair.map(|[_, inc]| inc),
            },
            ram_val_evaluation: RamValEvaluationOutputClaims {
                port_wa: self.ports.wa.clone(),
                ..RamValEvaluationOutputClaims::native(self.ram_ra, self.store, self.inc)
            },
        }
    }
}
impl<F: JoltField> MemoryValueBatchOutputClaims<F> {
    /// The batch's absorbed output values without `WA_P`, which closes the
    /// RAM member's canonical order and follows the hosted outputs.
    pub fn native_values(&self) -> Vec<F> {
        let ram = &self.ram_val_evaluation;
        let mut values =
            absorbed_opening_values::<F, RegistersValEvaluation<F>>(&self.registers_val_evaluation);
        values.extend(absorbed_opening_values::<F, RamValEvaluation<F>>(
            &RamValEvaluationOutputClaims::native(ram.ram_ra, ram.store, ram.inc),
        ));
        values
    }
}
impl MemoryValueBatchOutputClaims<F128> {
    pub fn into_wire(self) -> ValEvaluationValues {
        ValEvaluationValues {
            rd_wa: self.registers_val_evaluation.rd_wa,
            store: self.registers_val_evaluation.store,
            inc: self.registers_val_evaluation.inc,
            ram_ra: self.ram_val_evaluation.ram_ra,
            pair: self.registers_val_evaluation.rd_reflected
                .zip(self.registers_val_evaluation.inc_hi)
                .map(|(rd, inc)| [rd, inc]),
            ports: ValuePortValues {
                wa: self.ram_val_evaluation.port_wa,
            },
        }
    }
}

pub use verify::Output;

impl MemoryValueBatchSumchecks<F128> {
    /// Constructs geometry instances with bounded address/bit points and no witness or public-memory table.
    /// Returns `PointsError` for unsupported trace widths before allocation; the generated schedule reads the concrete members.
    pub fn for_geometry(log_T: usize, layout: &Layout) -> Result<Self, PointsError> {
        if !(1..=usize::from(LOG_T_MAX)).contains(&log_T) {
            return Err(PointsError::Dimension {
                expected: usize::from(LOG_T_MAX),
                actual: log_T,
            });
        }
        Ok(Self {
            registers_val_evaluation: RegistersValEvaluation::new(
                layout.configuration(),
                vec![F128::zero(); layout.configuration().log_register_count()],
                vec![F128::zero(); 6],
                vec![F128::zero(); log_T],
            )?,
            ram_val_evaluation: RamValEvaluation::new(
                vec![F128::zero(); layout.log_K_ram()],
                vec![F128::zero(); 6],
                vec![F128::zero(); log_T],
                F128::zero(),
            )?,
        })
    }
}
memory_value_batch_sumchecks_members!(batch_geometry);
