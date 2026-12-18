//! Batch `memory.read` wiring: read checking followed by agreement with public I/O.

use super::ports::{RamMemoryRead, RamPortFamily, RamPortPlan, RamReadPorts};
use super::ram_output_check::{PublicInputEvaluation, RamOutputCheck, RamOutputCheckOutputClaims};
use super::ram_read_checking::RamReadCheckingOutputClaims;
use super::ram_read_checking::{RamReadChecking, RamReadCheckingInputClaims};
use super::registers_read_checking::{
    RegistersReadCheckingChallenges, RegistersReadCheckingInputClaims,
    RegistersReadCheckingOutputClaims,
};
pub use super::{
    MemoryReadBatchChallenges, MemoryReadBatchInputClaims, MemoryReadBatchInputPoints,
    MemoryReadBatchOutputClaims, MemoryReadBatchOutputPoints, MemoryReadBatchSumchecks,
};
use crate::advice::{AdviceError, AdviceRegion};
use crate::commitment::BitsCommitmentScheme;
use crate::error::BinaryJoltVerifierError;
use crate::grinding::{
    register_read_coefficients, GroupKind, PhaseGroups, PhaseSite, StreamPhases, VectorChallenges,
};
use crate::ids::{ChallengeId, DerivedId, FamilyExpr, OpeningId};
use crate::points::PointsError;
use crate::proof::stream::{Channel, Source};
#[cfg(any(test, feature = "test-utils"))]
use crate::proof::BatchProof;
use crate::proof::{ReadCheckingValues, ReadPortValues};
use crate::stages::router::cycles::Output as RouterCyclesBatchOutput;
use crate::stages::router::slots::Output as RouterSlotsBatchOutput;
use crate::stages::{append_output_values, hosted};
use crate::statement::{CheckedInputs, LOG_T_MAX};
use binary_jolt_arith::{word_mask::WordMask, Configuration};
use common::protected_words::ProtectedWords;
use jolt_field::{JoltField, F128};
use jolt_protocol_traits::claims::{OutputClaims, SumcheckChallenges};
use jolt_transcript::FieldTranscript;
use jolt_verifier::VerifierError;
use std::collections::BTreeMap;
use std::sync::Arc;

/// Read-checking cells and their low-variable-first points, consumed by batches `memory.value`, `memory.bytecode` and `reduce.cycles`.
pub struct Output {
    pub log_K_ram: usize,
    /// Register selectors and state values read by batches `memory.value` and `memory.bytecode`; RAM selector read by batch `reduce.cycles`.
    /// The RAM value cell is the protected endpoint `Z = Val + γ C(a_ram) U(r_4)`.
    pub claims: MemoryReadBatchOutputClaims<F128>,
    /// Address-first points, followed by bit and/or cycle coordinates, read by batches `memory.value`, `memory.bytecode` and `reduce.cycles`.
    pub points: MemoryReadBatchOutputPoints<F128>,
    /// The virtual read fold and protection point `reduce.ports` reads.
    pub ports: RamReadPorts<F128>,
    /// `γ C(a_ram)`, the public weight with which batch `memory.value`
    /// authenticates the protected term of `Z`.
    pub protection_weight: F128,
}
impl Output {
    /// The low-variable-first RAM address point consumed by batches `memory.value`, `memory.bytecode` and `reduce.cycles`.
    pub fn a_ram(&self) -> Result<&[F128], PointsError> {
        ram_address(&self.points, self.log_K_ram)
    }

    /// Address and bit prefix used by RAM boundary requests.
    pub fn final_point(&self) -> Result<&[F128], PointsError> {
        self.points
            .ram_read_checking
            .ram_val
            .get(..self.log_K_ram + 6)
            .ok_or(PointsError::Dimension {
                expected: self.log_K_ram + 6,
                actual: self.points.ram_read_checking.ram_val.len(),
            })
    }
    /// The final configured register-address coordinates of the RAM point, consumed by batch `memory.bytecode` as the register address point.
    pub fn a_reg(&self, configuration: Configuration) -> Result<&[F128], PointsError> {
        let address = self.a_ram()?;
        let start = address
            .len()
            .checked_sub(configuration.log_register_count())
            .ok_or(PointsError::Dimension {
                expected: configuration.log_register_count(),
                actual: address.len(),
            })?;
        address.get(start..).ok_or(PointsError::Dimension {
            expected: configuration.log_register_count(),
            actual: address.len(),
        })
    }
    /// The low-variable-first cycle point consumed by batches `memory.value`, `memory.bytecode` and `reduce.cycles`.
    pub fn r_4(&self) -> Result<&[F128], PointsError> {
        let a = self.a_ram()?.len();
        let point = &self.points.ram_read_checking.ram_ra;
        point.get(a..).ok_or(PointsError::Dimension {
            expected: a,
            actual: point.len(),
        })
    }
}

fn ram_address(
    points: &MemoryReadBatchOutputPoints<F128>,
    log_K_ram: usize,
) -> Result<&[F128], PointsError> {
    let point = &points.ram_read_checking.ram_ra;
    point.get(..log_K_ram).ok_or(PointsError::Dimension {
        expected: log_K_ram,
        actual: point.len(),
    })
}

/// The batch and consumed cells established by `from_upstream` from verified router outputs.
pub struct Inputs {
    pub batch: MemoryReadBatchSumchecks<F128>,
    pub claims: MemoryReadBatchInputClaims<F128>,
    pub points: MemoryReadBatchInputPoints<F128>,
}

/// Draws register coefficients, RAM protection and the shared virtual read fold.
pub fn finish_read<const INSTALL_MEMORY: bool, T: FieldTranscript<F128>>(
    checked: &CheckedInputs<'_, impl BitsCommitmentScheme>,
    inputs: &mut Inputs,
    memory: Option<RamMemoryRead<F128>>,
    transcript: &mut T,
    vectors: &mut impl VectorChallenges<T>,
) -> Result<(MemoryReadBatchChallenges<F128>, RamProtection), BinaryJoltVerifierError> {
    let pair = inputs.batch.registers_read_checking.has_pair_reads();
    let coefficients = vectors.phase(transcript, PhaseSite::RegisterRead, |draws| {
        draws.linear_scalars(register_read_coefficients(pair))
    })?;
    record!(fields("gamma.read", &coefficients));
    let challenges = MemoryReadBatchChallenges {
        registers_read_checking: RegistersReadCheckingChallenges::from_transcript_values(
            coefficients.into_iter(),
        )
        .map_err(VerifierError::from)?,
        ram_read_checking: Default::default(),
        ram_output_check: inputs
            .batch
            .ram_output_check
            .as_ref()
            .map(|_| Default::default()),
    };
    let read = &mut inputs.batch.ram_read_checking;
    let protection =
        RamProtection::draw::<INSTALL_MEMORY, _>(checked, read, memory, transcript, vectors)?;
    Ok((challenges, protection))
}

/// The coefficient and public word mask shared by the read and value checks.
pub struct RamProtection {
    mask: WordMask<F128>,
    gamma: F128,
}

impl RamProtection {
    /// Draw after the native read challenges, before the first family coefficient.
    /// An occupied port writer draws `q` before `γ`.
    fn draw<const INSTALL_MEMORY: bool, T: FieldTranscript<F128>>(
        checked: &CheckedInputs<'_, impl BitsCommitmentScheme>,
        read: &mut RamReadChecking<F128>,
        memory_read: Option<RamMemoryRead<F128>>,
        transcript: &mut T,
        vectors: &mut impl VectorChallenges<T>,
    ) -> Result<Self, BinaryJoltVerifierError> {
        let metadata = checked.preprocessing().program().metadata();
        let memory = &checked.statement().device.memory_layout;
        let words_in_domain = 1_u64 << checked.log_K_ram();
        for (address, bytes) in [
            (memory.trusted_advice_start, memory.max_trusted_advice_size),
            (
                memory.untrusted_advice_start,
                memory.max_untrusted_advice_size,
            ),
        ] {
            if bytes > 0 {
                let start = memory
                    .remapped_word_address(address)
                    .map_err(BinaryJoltVerifierError::MemoryLayout)?;
                let words = AdviceRegion::aligned_capacity_words(start, bytes)?;
                if start
                    .checked_add(words)
                    .is_none_or(|end| end > words_in_domain)
                {
                    return Err(AdviceError::Region.into());
                }
            }
        }
        let words = ProtectedWords::new(memory, metadata.pc_base, metadata.extent, words_in_domain)
            .map_err(BinaryJoltVerifierError::MemoryLayout)?;
        let gamma = if read.ports().plan().is_empty() {
            let gamma = transcript.challenge()?;
            if INSTALL_MEMORY {
                read.ports_mut().read_memory(memory_read)?;
            }
            gamma
        } else {
            vectors.phase(transcript, PhaseSite::RamProtect, |draws| {
                read.ports_mut()
                    .draw_address(checked.log_K_ram(), |len| draws.point(len))?;
                let gamma = draws.scalar()?;
                if INSTALL_MEMORY {
                    read.ports_mut().read_memory(memory_read)?;
                }
                if let Some(memory) = &mut read.ports_mut().memory {
                    memory.fold = draws.scalar()?;
                }
                Ok::<_, BinaryJoltVerifierError>(gamma)
            })?
        };
        record!(scalar("gamma.protect", gamma));
        read.set_protection(words.ranges().into(), gamma);
        Ok(Self {
            mask: WordMask::new(words.ranges()),
            gamma,
        })
    }

    /// The groups of the phase [`Self::draw`] opens with a port plan
    /// (`docs/book/src/07-soundness.md`): `q` over `log_K_ram`
    /// coordinates when a writer is occupied, `γ`, then the virtual read fold.
    /// The address and coefficients share a relation when a writer is present.
    pub fn groups(plan: &RamPortPlan, log_K_ram: usize) -> PhaseGroups {
        let mut phase = PhaseGroups::new(PhaseSite::RamProtect);
        let writer = plan.writers().next().is_some();
        if writer {
            phase.push(GroupKind::Point { len: log_K_ram }, 0);
        }
        phase.push(GroupKind::Linear { len: 1 }, 0);
        let virtual_read = plan.families().iter().any(RamPortFamily::reads_virtually);
        let folds = usize::from(virtual_read);
        phase.push(GroupKind::Linear { len: folds }, usize::from(!writer));
        phase
    }

    /// The output of `read`, with the protection weight `γ C(a_ram)` at its
    /// RAM address point.
    pub fn output(
        mut self,
        read: &RamReadChecking<F128>,
        claims: MemoryReadBatchOutputClaims<F128>,
        points: MemoryReadBatchOutputPoints<F128>,
    ) -> Result<Output, BinaryJoltVerifierError> {
        let log_K_ram = read.a();
        for &coordinate in ram_address(&points, log_K_ram).map_err(term_error)? {
            self.mask.bind_low(coordinate);
        }
        Ok(Output {
            log_K_ram,
            claims,
            points,
            ports: read.ports().output_metadata(),
            protection_weight: self.gamma * self.mask.at_suffix(0),
        })
    }
}

/// Converts batches `router.slots` and `router.cycles` at their verified bit-first, cycle-second points.
/// Rejects inconsistent read points before drawing the public output-check challenge.
pub fn from_upstream<S: BitsCommitmentScheme, T: FieldTranscript<F128>>(
    checked: &CheckedInputs<'_, S>,
    transcript: &mut T,
    vectors: &mut impl VectorChallenges<T>,
    router_slots: &RouterSlotsBatchOutput,
    router_cycles: &RouterCyclesBatchOutput,
) -> Result<Inputs, BinaryJoltVerifierError> {
    let bit = router_slots.x.get(..6).ok_or_else(|| {
        term_error(PointsError::Dimension {
            expected: 6,
            actual: router_slots.x.len(),
        })
    })?;
    record!(fields("p", bit));
    let point = &router_cycles.points.memory.ram_read_value;
    let expected = 6 + checked.log_T();
    if point.len() != expected {
        return Err(term_error(PointsError::Dimension {
            expected,
            actual: point.len(),
        })
        .into());
    }
    for other in [
        &router_cycles.points.variant.rs1_value,
        &router_cycles.points.variant.rs2_value,
        &router_cycles.points.variant.rd_pre_value,
    ] {
        if other != point {
            return Err(VerifierError::StageClaimSumcheckFailed {
                stage: "memory.read".to_owned(),
                reason: "read claims do not share a bit and cycle point".to_owned(),
            }
            .into());
        }
    }
    if point.get(..6) != Some(bit) {
        return Err(VerifierError::StageClaimSumcheckFailed {
            stage: "memory.read".to_owned(),
            reason: "read points differ from the verified router bit point".to_owned(),
        }
        .into());
    }
    let (_, cycle) = point.split_at(6);
    let tau = if checked
        .continuation()
        .is_some_and(|continuation| continuation.has_output())
    {
        None
    } else {
        Some(vectors.draw(transcript, PhaseSite::Output, checked.layout().log_K_ram())?)
    };
    record!(fields("tau.out", tau.as_deref().unwrap_or_default()));
    let mut batch = MemoryReadBatchSumchecks::new_with_output(
        checked.layout(),
        bit.to_vec(),
        cycle.to_vec(),
        Arc::clone(checked.shared_io()),
        tau,
        checked.port_plan().clone(),
    )
    .map_err(term_error)?;
    let pair = router_cycles.reflected;
    batch.registers_read_checking = batch
        .registers_read_checking
        .with_pair_reads(pair.is_some());
    let points = MemoryReadBatchInputPoints {
        registers_read_checking: batch.registers_read_checking.input_points(),
        ram_read_checking: batch.ram_read_checking.input_points(),
        ram_output_check: batch.ram_output_check.as_ref().map(|_| Default::default()),
    };
    let claims = MemoryReadBatchInputClaims {
        registers_read_checking: RegistersReadCheckingInputClaims {
            rs1_value: router_cycles.claims.variant.rs1_value,
            rs2_value: router_cycles.claims.variant.rs2_value,
            rd_pre_value: router_cycles.claims.variant.rd_pre_value,
            rs1_hi_value: pair.map(|[rs1, _, _]| rs1),
            rs2_hi_value: pair.map(|[_, rs2, _]| rs2),
            rd_hi_pre_value: pair.map(|[_, _, rd]| rd),
        },
        ram_read_checking: RamReadCheckingInputClaims {
            ram_read_value: router_cycles.claims.memory.ram_read_value,
        },
        ram_output_check: batch.ram_output_check.as_ref().map(|_| Default::default()),
    };
    Ok(Inputs {
        batch,
        claims,
        points,
    })
}

/// Verifies the read and public output checks from batches `router.slots` and `router.cycles` at their verified points.
#[cfg(any(test, feature = "test-utils"))]
pub fn verify<S: BitsCommitmentScheme, T: FieldTranscript<F128>>(
    checked: &CheckedInputs<'_, S>,
    proof: &BatchProof<ReadCheckingValues>,
    transcript: &mut T,
    vectors: &mut impl VectorChallenges<T>,
    router_slots: &RouterSlotsBatchOutput,
    router_cycles: &RouterCyclesBatchOutput,
) -> Result<Output, BinaryJoltVerifierError> {
    if !proof.values.ports.fits(checked.port_plan().fields(true)) {
        return Err(VerifierError::StageClaimSumcheckFailed {
            stage: "memory.read".to_owned(),
            reason: "port values differ from the plan's sections".to_owned(),
        }
        .into());
    }
    let mut inputs = from_upstream(checked, transcript, vectors, router_slots, router_cycles)?;
    let (challenges, protection) = finish_read::<true, _>(
        checked,
        &mut inputs,
        router_slots.memory.clone(),
        transcript,
        vectors,
    )?;
    let claims = MemoryReadBatchOutputClaims::from_wire(&proof.values);
    let (points, _) = inputs.batch.verify_hosted(
        &inputs.claims,
        &inputs.points,
        &challenges,
        &claims,
        &proof.rounds,
        &[],
        transcript,
        &claims.native_values(),
    )?;
    append_output_values(transcript, &claims.ram_read_checking.port_ra);
    append_output_values(transcript, &claims.ram_read_checking.port_wa);
    protection.output(&inputs.batch.ram_read_checking, claims, points)
}

pub struct VerifiedRead {
    pub output: Output,
    pub(crate) input_evaluation: Option<PublicInputEvaluation<F128>>,
}

pub fn verify_stream<'a, B: BitsCommitmentScheme, S: Source<'a>, T: FieldTranscript<F128>>(
    checked: &CheckedInputs<'_, B>,
    channel: &mut Channel<'a, S, T>,
    phases: &mut StreamPhases,
    router_slots: &RouterSlotsBatchOutput,
    router_cycles: &RouterCyclesBatchOutput,
) -> Result<VerifiedRead, BinaryJoltVerifierError> {
    let mut inputs = phases.with(
        &mut channel.stream,
        &mut channel.transcript,
        |transcript, vectors| {
            from_upstream(checked, transcript, vectors, router_slots, router_cycles)
        },
    )?;
    if let Some(output) = &mut inputs.batch.ram_output_check {
        output.capture_public_input(&checked.statement().device.inputs);
    }
    let (challenges, protection) = phases.with(
        &mut channel.stream,
        &mut channel.transcript,
        |transcript, vectors| {
            finish_read::<true, _>(
                checked,
                &mut inputs,
                router_slots.memory.clone(),
                transcript,
                vectors,
            )
        },
    )?;
    let batch = &mut inputs.batch;
    let native = batch.native_claims(&inputs.claims, &challenges)?;
    let rounds = hosted::reduce_stream("memory.read", &batch.geometry()?, &native, &[], channel)?;
    let points = batch.derive_opening_points(rounds.native_point(), &inputs.points)?;
    let [rs1_ra, rs2_ra, rd_wa, registers_val] = channel.stream.values()?;
    let [pair, rs1_reflected, rs2_reflected, rd_reflected] =
        if batch.registers_read_checking.has_pair_reads() {
            channel.stream.values()?.map(Some)
        } else {
            [None; 4]
        };
    let [ram_ra, ram_val] = channel.stream.values()?;
    let ram_output_check = if batch.ram_output_check.is_some() {
        let [ram_final] = channel.stream.values()?;
        Some(RamOutputCheckOutputClaims { ram_final })
    } else {
        None
    };
    let ports = checked.port_plan().fields(true);
    let claims = MemoryReadBatchOutputClaims {
        registers_read_checking: RegistersReadCheckingOutputClaims {
            rs1_ra,
            rs2_ra,
            rd_wa,
            registers_val,
            pair,
            rs1_reflected,
            rs2_reflected,
            rd_reflected,
        },
        ram_read_checking: RamReadCheckingOutputClaims {
            ram_ra,
            ram_val,
            port_ra: channel.stream.vector(ports.ra())?,
            port_wa: channel.stream.vector(ports.read_writers)?,
        },
        ram_output_check,
    };
    let _endpoints =
        batch.check_outputs(&inputs.points, &claims, &points, &challenges, &rounds, &[])?;
    append_output_values(&mut channel.transcript, &claims.native_values());
    append_output_values(&mut channel.transcript, &claims.ram_read_checking.port_ra);
    append_output_values(&mut channel.transcript, &claims.ram_read_checking.port_wa);
    Ok(VerifiedRead {
        output: protection.output(&batch.ram_read_checking, claims, points)?,
        input_evaluation: batch
            .ram_output_check
            .as_mut()
            .and_then(RamOutputCheck::take_public_input_evaluation),
    })
}

#[cfg(any(test, feature = "test-utils"))]
pub use converted::verify_inputs;

#[cfg(any(test, feature = "test-utils"))]
mod converted {
    use super::*;

    /// Runs the same verification from converted low-variable-first inputs of
    /// a batch without the protection draw, returning its claims and points.
    /// Batch-local callers establish bounds through `MemoryReadBatchSumchecks::new` before drawing member challenges.
    pub fn verify_inputs<T: FieldTranscript<F128>>(
        batch: &MemoryReadBatchSumchecks<F128>,
        proof: &BatchProof<ReadCheckingValues>,
        transcript: &mut T,
        inputs: &MemoryReadBatchInputClaims<F128>,
        input_points: &MemoryReadBatchInputPoints<F128>,
    ) -> Result<
        (
            MemoryReadBatchOutputClaims<F128>,
            MemoryReadBatchOutputPoints<F128>,
        ),
        BinaryJoltVerifierError,
    > {
        let challenges = batch.draw_challenges(transcript)?;
        let points = batch.verify(inputs, input_points, &challenges, proof, transcript)?;
        Ok((
            MemoryReadBatchOutputClaims::from_wire(&proof.values),
            points,
        ))
    }

    impl MemoryReadBatchSumchecks<F128> {
        /// Runs the batch driver with no hosted member and absorbs the native
        /// output values, without the port openings.
        pub fn verify<T: FieldTranscript<F128>>(
            &self,
            inputs: &MemoryReadBatchInputClaims<F128>,
            input_points: &MemoryReadBatchInputPoints<F128>,
            challenges: &MemoryReadBatchChallenges<F128>,
            proof: &BatchProof<ReadCheckingValues>,
            transcript: &mut T,
        ) -> Result<MemoryReadBatchOutputPoints<F128>, BinaryJoltVerifierError> {
            let outputs = MemoryReadBatchOutputClaims::from_wire(&proof.values);
            self.verify_hosted(
                inputs,
                input_points,
                challenges,
                &outputs,
                &proof.rounds,
                &[],
                transcript,
                &outputs.native_values(),
            )
            .map(|(points, _)| points)
        }
    }
}

impl MemoryReadBatchOutputClaims<F128> {
    pub fn into_wire(self) -> ReadCheckingValues {
        ReadCheckingValues {
            rs1_ra: self.registers_read_checking.rs1_ra,
            rs2_ra: self.registers_read_checking.rs2_ra,
            rd_wa: self.registers_read_checking.rd_wa,
            registers_val: self.registers_read_checking.registers_val,
            ram_ra: self.ram_read_checking.ram_ra,
            ram_val: self.ram_read_checking.ram_val,
            ram_final: self.ram_output_check.map(|output| output.ram_final),
            pair: self
                .registers_read_checking
                .pair
                .zip(self.registers_read_checking.rs1_reflected)
                .zip(self.registers_read_checking.rs2_reflected)
                .zip(self.registers_read_checking.rd_reflected)
                .map(|(((pair, rs1), rs2), rd)| [pair, rs1, rs2, rd]),
            ports: ReadPortValues {
                ra: self.ram_read_checking.port_ra,
                wa: self.ram_read_checking.port_wa,
            },
        }
    }
    pub fn from_wire(values: &ReadCheckingValues) -> Self {
        let (pair, rs1_reflected, rs2_reflected, rd_reflected) = values
            .pair
            .map_or((None, None, None, None), |[pair, rs1, rs2, rd]| {
                (Some(pair), Some(rs1), Some(rs2), Some(rd))
            });
        Self {
            registers_read_checking: RegistersReadCheckingOutputClaims {
                pair,
                rs1_reflected,
                rs2_reflected,
                rd_reflected,
                rs1_ra: values.rs1_ra,
                rs2_ra: values.rs2_ra,
                rd_wa: values.rd_wa,
                registers_val: values.registers_val,
            },
            ram_read_checking: RamReadCheckingOutputClaims {
                port_ra: values.ports.ra.clone(),
                port_wa: values.ports.wa.clone(),
                ..RamReadCheckingOutputClaims::native(values.ram_ra, values.ram_val)
            },
            ram_output_check: values
                .ram_final
                .map(|ram_final| RamOutputCheckOutputClaims { ram_final }),
        }
    }
}

pub(super) fn term_error(error: PointsError) -> VerifierError {
    VerifierError::StageClaimSumcheckFailed {
        stage: "memory.read".to_owned(),
        reason: error.to_string(),
    }
}

pub(super) fn check_read_points<F>(r_bit: &[F], r_3: &[F]) -> Result<(), PointsError> {
    if r_bit.len() != 6 {
        return Err(PointsError::Dimension {
            expected: 6,
            actual: r_bit.len(),
        });
    }
    if r_3.is_empty() || r_3.len() > usize::from(LOG_T_MAX) {
        return Err(PointsError::Dimension {
            expected: usize::from(LOG_T_MAX),
            actual: r_3.len(),
        });
    }
    Ok(())
}

/// Evaluates `expression` with each distinct derived leaf computed once.
pub(crate) fn evaluate_output<F: JoltField>(
    expression: &FamilyExpr<F>,
    values: &impl OutputClaims<F, OpeningId>,
    challenges: &impl SumcheckChallenges<F, ChallengeId>,
    mut derive: impl FnMut(&DerivedId) -> Result<F, VerifierError>,
) -> Result<F, VerifierError> {
    let mut terms = BTreeMap::new();
    evaluate_with(expression, values, challenges, |id| {
        if let Some(term) = terms.get(id) {
            return Ok(*term);
        }
        let value = derive(id)?;
        let _ = terms.insert(*id, value);
        Ok(value)
    })
}

/// Evaluates `expression`, calling `derive` at every derived leaf. Suits
/// relations whose derived leaves are lookups into precomputed weights.
pub(crate) fn evaluate_with<F: JoltField>(
    expression: &FamilyExpr<F>,
    values: &impl OutputClaims<F, OpeningId>,
    challenges: &impl SumcheckChallenges<F, ChallengeId>,
    derive: impl FnMut(&DerivedId) -> Result<F, VerifierError>,
) -> Result<F, VerifierError> {
    expression.try_evaluate(
        |id| {
            values
                .resolve_output(id)
                .ok_or(VerifierError::MissingOpeningClaim { id: (*id).into() })
        },
        |id| {
            challenges
                .resolve_challenge(id)
                .ok_or(VerifierError::MissingStageClaimChallenge { id: (*id).into() })
        },
        derive,
    )
}
