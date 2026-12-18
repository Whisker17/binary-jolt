//! Verifies the address batch and computes the five public folds for batch `reduce.cycles`.

use crate::continuation::Continuation;
use jolt_field::F128;
use jolt_transcript::FieldTranscript;
use jolt_verifier::VerifierError;
#[cfg(feature = "test-utils")]
use std::borrow::Cow;

use super::{
    BytecodeReadAddress, BytecodeReadAddressInputClaims, BytecodeReadAddressOutputClaims,
    BytecodeReadPoints, MemoryBytecodeBatchChallenges, MemoryBytecodeBatchInputClaims,
    MemoryBytecodeBatchInputPoints, MemoryBytecodeBatchOutputClaims,
    MemoryBytecodeBatchOutputPoints, MemoryBytecodeBatchSumchecks,
};
use crate::claims::bytecode_read::FamilyOccupancy;
use crate::commitment::{BitsCommitmentScheme, Face, FaceClaim};
use crate::error::{BinaryJoltVerifierError, ProofDecodeError};
use crate::points::PointsError;
use crate::program::Program;
#[cfg(feature = "test-utils")]
use crate::proof::BytecodeAddressValues;
use crate::public::bytecode::{packed_bytecode_columns, HaltSuccessor};
use crate::stages::hosted::{HostedEndpoint, HostedMember};
#[cfg(feature = "test-utils")]
use crate::stages::link::keccak_port::link::LinkCheck;
use crate::stages::memory::read::Output as MemoryReadBatchOutput;
use crate::stages::memory::value::Output as MemoryValueBatchOutput;
use crate::stages::router::cycles::Output as RouterCyclesBatchOutput;
use crate::stages::router::slots::Output as RouterSlotsBatchOutput;
use crate::statement::CheckedInputs;
#[cfg(feature = "test-utils")]
use crate::sumcheck::RoundEvidence;
use crate::transcript::static_columns;

/// Verified address cells consumed by batch `reduce.cycles` at a low-variable-first bytecode point.
pub struct Output {
    /// The address claim consumed by batch `reduce.cycles`.
    pub claims: MemoryBytecodeBatchOutputClaims<F128>,
    /// The bytecode address point consumed by batch `reduce.cycles`.
    pub points: MemoryBytecodeBatchOutputPoints<F128>,
    /// Public bytecode folds in cycle-weight order, consumed by batch `reduce.cycles`.
    pub bytecode_folds: [F128; 5],
    /// The static column point of a committed program's bytecode face.
    pub column_point: Option<Vec<F128>>,
}

impl Output {
    /// Borrows a committed program's checked bytecode face for the joint opening request.
    pub fn face_claim(&self) -> Option<FaceClaim<'_>> {
        self.column_point.as_ref().map(|column_point| FaceClaim {
            row_point: &self.points.bytecode_read_address.address_claim,
            column_point,
            columns: &self.claims.bytecode_read_address.columns,
        })
    }
}

/// Concrete address member and consumed cells at their earlier low-variable-first points.
pub struct Inputs {
    pub batch: MemoryBytecodeBatchSumchecks<F128>,
    pub claims: MemoryBytecodeBatchInputClaims<F128>,
    pub points: MemoryBytecodeBatchInputPoints<F128>,
}

/// Bigint's lane evaluation at the router cycle point and its tag when it owns the wire.
#[derive(Clone, Copy)]
pub struct BigintLaneClaims {
    pub lane: F128,
    pub owned_tag: Option<F128>,
}

/// Converts the upstream outputs and optional bigint lane claims into checked bytecode inputs.
pub fn from_upstream<S: BitsCommitmentScheme>(
    checked: &CheckedInputs<'_, S>,
    router_slots: &RouterSlotsBatchOutput,
    router_cycles: &RouterCyclesBatchOutput,
    memory_read: &MemoryReadBatchOutput,
    memory_value: &MemoryValueBatchOutput,
    bigint_lanes: Option<BigintLaneClaims>,
) -> Result<Inputs, BinaryJoltVerifierError> {
    let configuration = checked.bytecode_view()?.configuration();
    let points = BytecodeReadPoints::configured(
        configuration,
        &router_slots.x,
        memory_read
            .a_reg(configuration)
            .map_err(term_error)?
            .to_vec(),
        router_cycles.r_3().to_vec(),
        memory_read.r_4().map_err(term_error)?.to_vec(),
        memory_value.r_5().to_vec(),
    )
    .map_err(term_error)?;
    let variant = &router_cycles.claims.variant;
    let read = &memory_read.claims.registers_read_checking;
    let update = &memory_value.claims.registers_val_evaluation;
    let occupancy = FamilyOccupancy {
        advice: variant.advice.is_some(),
        bigint: checked.families().occupied_bigint().is_some(),
        pair: read.pair.is_some(),
    };
    let tag_from_bigint = bigint_lanes.and_then(|claims| claims.owned_tag);
    if bigint_lanes.is_some() != occupancy.bigint || tag_from_bigint.is_some() != occupancy.bigint {
        return Err(ProofDecodeError::ProofShape.into());
    }
    let claims = MemoryBytecodeBatchInputClaims {
        bytecode_read_address: BytecodeReadAddressInputClaims {
            imm: variant.imm,
            fall_through_pc: variant.fall_through_pc,
            pc_plus_imm: variant.pc_plus_imm,
            pc: variant.pc,
            next_pc: variant.next_pc,
            variant: variant.variant,
            shift_kind: router_cycles.claims.shift.shift_kind,
            access_kind: router_cycles.claims.memory.access_kind,
            key_kind: router_cycles.claims.compare.key_kind,
            branch: router_cycles.claims.branch.branch,
            rs1_ra: read.rs1_ra,
            rs2_ra: read.rs2_ra,
            rd_wa_read: read.rd_wa,
            rd_wa_write: update.rd_wa,
            store: update.store,
            exit: router_cycles.claims.branch.exit,
            advice: variant.advice,
            pair: read.pair,
            rs1_reflected: read.rs1_reflected,
            rs2_reflected: read.rs2_reflected,
            rd_read_reflected: read.rd_reflected,
            rd_write_reflected: update.rd_reflected,
        },
    };
    let mut batch = batch_from_points(checked, points, occupancy)?;
    if let Some([kind, _]) = router_cycles
        .straddle
        .as_ref()
        .and_then(|(_, values)| values.cells)
    {
        batch.bytecode_read_address = batch.bytecode_read_address.with_straddle(kind);
    }
    Ok(Inputs::assemble(batch, claims))
}

impl Inputs {
    fn assemble(
        batch: MemoryBytecodeBatchSumchecks<F128>,
        claims: MemoryBytecodeBatchInputClaims<F128>,
    ) -> Self {
        let points = MemoryBytecodeBatchInputPoints {
            bytecode_read_address: batch.bytecode_read_address.input_points(),
        };
        Self {
            batch,
            claims,
            points,
        }
    }
}

/// Constructs the same address member for independently evaluated batch-local inputs.
/// Points use bit, kind or address variables before cycle variables; malformed dimensions fail.
pub fn from_points<S: BitsCommitmentScheme>(
    checked: &CheckedInputs<'_, S>,
    points: BytecodeReadPoints<F128>,
    claims: MemoryBytecodeBatchInputClaims<F128>,
) -> Result<Inputs, BinaryJoltVerifierError> {
    let batch = batch_from_points(checked, points, FamilyOccupancy::EMPTY)?;
    Ok(Inputs::assemble(batch, claims))
}

fn batch_from_points<S: BitsCommitmentScheme>(
    checked: &CheckedInputs<'_, S>,
    points: BytecodeReadPoints<F128>,
    occupancy: FamilyOccupancy,
) -> Result<MemoryBytecodeBatchSumchecks<F128>, BinaryJoltVerifierError> {
    if points.r_3.len() != checked.log_T() {
        return Err(term_error(PointsError::Dimension {
            expected: checked.log_T(),
            actual: points.r_3.len(),
        })
        .into());
    }
    let view = checked.bytecode_view()?;
    let mut batch = MemoryBytecodeBatchSumchecks {
        bytecode_read_address: BytecodeReadAddress::new(
            view.pc_base(),
            view.log_K(),
            points,
            checked.entry_pc(),
            checked
                .continuation()
                .and_then(Continuation::pc_out)
                .unwrap_or(checked.final_pc()),
            view.configuration(),
            view.extent(),
        )?
        .with_occupancy(occupancy),
    };
    if !checked.role().has_output()
        && matches!(checked.preprocessing().program(), Program::Committed(_))
    {
        batch.bytecode_read_address = batch
            .bytecode_read_address
            .with_halt_check(checked.statement().device.panic);
    }
    if let Some(block) = checked.continuation() {
        if let (Some(t_c), Some(pc_out)) = (block.t_c(), block.pc_out()) {
            if t_c < (1_u64 << checked.log_T()) {
                batch.bytecode_read_address =
                    batch
                        .bytecode_read_address
                        .with_cut(checked.final_pc(), t_c, pc_out)?;
            }
        }
    }
    Ok(batch)
}

/// Checks that the terminal successor of a public-program proof is the halt its
/// panic bit claims.
pub fn check_public_halt<S: BitsCommitmentScheme>(
    checked: &CheckedInputs<'_, S>,
    inputs: &MemoryBytecodeBatchSumchecks<F128>,
) -> Result<(), BinaryJoltVerifierError> {
    let view = checked.bytecode_view()?;
    let Some(rows) = view.rows() else {
        return Ok(());
    };
    if !checked.role().has_output()
        && !rows
            .get(inputs.bytecode_read_address.final_index()?)
            .is_some_and(|row| {
                HaltSuccessor::matches_encoded(
                    view.configuration(),
                    checked.statement().device.panic,
                    row,
                )
            })
    {
        return Err(BinaryJoltVerifierError::FinalPcNotHalt {
            final_pc: checked.final_pc(),
        });
    }
    Ok(())
}

/// Replays the bytecode batch alone or with Keccak record checks.
#[cfg(feature = "test-utils")]
pub fn verify_hosting_with_rounds<S: BitsCommitmentScheme, T: FieldTranscript<F128>>(
    checked: &CheckedInputs<'_, S>,
    wire: &BytecodeAddressValues,
    rounds: RoundEvidence<'_>,
    transcript: &mut T,
    prepared: Inputs,
    host: impl FnOnce(&mut T) -> Result<Vec<LinkCheck>, BinaryJoltVerifierError>,
) -> Result<(Output, Vec<HostedEndpoint>), BinaryJoltVerifierError> {
    let challenges = draw_host_challenges(checked, &prepared, transcript)?;
    let checks = host(transcript)?;
    let members: Vec<_> = checks
        .iter()
        .map(|check| check as &dyn HostedMember)
        .collect();
    let Inputs {
        batch,
        claims: inputs,
        points: input_points,
    } = prepared;
    let view = checked.bytecode_view()?;
    let mut values = None;
    record!(bytecode(&challenges.bytecode_read_address));
    let (output_points, endpoints) = batch.verify_hosted_deriving_with_rounds(
        &inputs,
        &input_points,
        &challenges,
        |points| {
            let columns = match (view.rows(), &wire.columns) {
                (None, Some(columns)) => columns.0.clone(),
                (Some(rows), None) => packed_bytecode_columns(
                    rows,
                    &points.bytecode_read_address.address_claim,
                    view.configuration(),
                )
                .map_err(term_error)?,
                (None, None) | (Some(_), Some(_)) => {
                    return Err(VerifierError::StageClaimSumcheckFailed {
                        stage: "BytecodeReadAddress".to_owned(),
                        reason: "static columns differ from the program mode".to_owned(),
                    });
                }
            };
            Ok(&*values.insert(MemoryBytecodeBatchOutputClaims {
                bytecode_read_address: BytecodeReadAddressOutputClaims {
                    address_claim: wire.address_claim,
                    columns,
                },
            }))
        },
        rounds,
        &members,
        transcript,
        |values| {
            Cow::Owned(transcript_outputs(
                values,
                checked.preprocessing().key().is_some(),
            ))
        },
    )?;
    let output_values = values.ok_or(VerifierError::StageClaimSumcheckFailed {
        stage: "memory.bytecode".to_owned(),
        reason: "the hosted batch derived no output values".to_owned(),
    })?;
    let column_point = (checked.preprocessing().program())
        .key()
        .map(|_| static_columns(transcript, Face::Bytecode))
        .transpose()?;
    let output = finish(
        checked,
        &batch,
        output_values,
        output_points,
        &challenges,
        column_point,
    )?;
    Ok((output, endpoints))
}

pub(crate) fn draw_host_challenges<S: BitsCommitmentScheme>(
    checked: &CheckedInputs<'_, S>,
    prepared: &Inputs,
    transcript: &mut impl FieldTranscript<F128>,
) -> Result<MemoryBytecodeBatchChallenges<F128>, BinaryJoltVerifierError> {
    check_public_halt(checked, &prepared.batch)?;
    Ok(prepared.batch.draw_challenges(transcript)?)
}

/// Computes the public folds after an accepted address batch. The verifier and
/// the prover's batch `memory.bytecode` both call it, under every prover registry.
pub fn finish<S: BitsCommitmentScheme>(
    checked: &CheckedInputs<'_, S>,
    batch: &MemoryBytecodeBatchSumchecks<F128>,
    claims: MemoryBytecodeBatchOutputClaims<F128>,
    points: MemoryBytecodeBatchOutputPoints<F128>,
    challenges: &MemoryBytecodeBatchChallenges<F128>,
    column_point: Option<Vec<F128>>,
) -> Result<Output, BinaryJoltVerifierError> {
    let view = checked.bytecode_view()?;
    let address = &points.bytecode_read_address.address_claim;
    let columns = &claims.bytecode_read_address.columns;
    let bytecode_folds = batch
        .bytecode_read_address
        .public_weights(&challenges.bytecode_read_address)
        .and_then(|weights| weights.from_columns(columns, view.codec(), address))
        .map_err(term_error)?;
    record!(fields("bytecode_folds", &bytecode_folds));
    Ok(Output {
        claims,
        points,
        bytecode_folds,
        column_point,
    })
}

pub(super) fn term_error(error: PointsError) -> VerifierError {
    VerifierError::StageClaimSumcheckFailed {
        stage: "BytecodeReadAddress".to_owned(),
        reason: error.to_string(),
    }
}

use crate::proof::stream::ProofChannel;
use crate::stages::hosted::{self, HostInput, HostedRounds};
use binary_jolt_arith::SHEET_COLUMNS;

const STAGE: &str = "memory.bytecode";

fn transcript_outputs(
    values: &MemoryBytecodeBatchOutputClaims<F128>,
    committed: bool,
) -> Vec<F128> {
    let claims = &values.bytecode_read_address;
    if committed {
        claims.value_refs().copied().collect()
    } else {
        vec![claims.address_claim]
    }
}

pub(crate) struct Reduced {
    rounds: HostedRounds,
    points: MemoryBytecodeBatchOutputPoints<F128>,
    values: MemoryBytecodeBatchOutputClaims<F128>,
}

impl Inputs {
    /// Replays an unhosted bytecode batch for static-column transcript tests.
    #[cfg(feature = "test-utils")]
    pub fn verify_native_stream<S: BitsCommitmentScheme, T: FieldTranscript<F128>>(
        &self,
        checked: &CheckedInputs<'_, S>,
        channel: &mut ProofChannel<'_, T>,
    ) -> Result<Output, BinaryJoltVerifierError> {
        let challenges = draw_host_challenges(checked, self, &mut channel.transcript)?;
        let reduced = self.reduce_stream(checked, &challenges, &[], channel)?;
        self.finish_stream(checked, &challenges, reduced, &[], &mut channel.transcript)
            .map(|(output, _)| output)
    }

    pub(crate) fn reduce_stream<S: BitsCommitmentScheme, T: FieldTranscript<F128>>(
        &self,
        checked: &CheckedInputs<'_, S>,
        challenges: &MemoryBytecodeBatchChallenges<F128>,
        members: &[HostInput<'_>],
        channel: &mut ProofChannel<'_, T>,
    ) -> Result<Reduced, BinaryJoltVerifierError> {
        let batch = &self.batch;
        record!(bytecode(&challenges.bytecode_read_address));
        let inputs = batch.native_claims(&self.claims, challenges)?;
        let rounds = hosted::reduce_stream(STAGE, &batch.geometry()?, &inputs, members, channel)?;
        let points = batch.derive_opening_points(rounds.native_point(), &self.points)?;
        let [address_claim] = channel.stream.values()?;
        let view = checked.bytecode_view()?;
        let columns = match view.rows() {
            Some(rows) => packed_bytecode_columns(
                rows,
                &points.bytecode_read_address.address_claim,
                view.configuration(),
            )
            .map_err(term_error)?,
            None => channel.stream.vector(SHEET_COLUMNS)?,
        };
        let values = MemoryBytecodeBatchOutputClaims {
            bytecode_read_address: BytecodeReadAddressOutputClaims {
                address_claim,
                columns,
            },
        };
        batch.validate_output_claims(&values)?;
        Ok(Reduced {
            rounds,
            points,
            values,
        })
    }

    pub(crate) fn finish_stream<S: BitsCommitmentScheme, T: FieldTranscript<F128>>(
        &self,
        checked: &CheckedInputs<'_, S>,
        challenges: &MemoryBytecodeBatchChallenges<F128>,
        Reduced {
            rounds,
            points,
            values,
        }: Reduced,
        members: &[&dyn HostedMember],
        transcript: &mut T,
    ) -> Result<(Output, Vec<HostedEndpoint>), BinaryJoltVerifierError> {
        let endpoints = self.batch.check_outputs(
            &self.points,
            &values,
            &points,
            challenges,
            &rounds,
            members,
        )?;
        let native = transcript_outputs(&values, checked.preprocessing().key().is_some());
        hosted::append_outputs(transcript, &native, members);
        let column_point = checked
            .preprocessing()
            .program()
            .key()
            .map(|_| static_columns(transcript, Face::Bytecode))
            .transpose()?;
        let output = finish(
            checked,
            &self.batch,
            values,
            points,
            challenges,
            column_point,
        )?;
        Ok((output, endpoints))
    }
}
