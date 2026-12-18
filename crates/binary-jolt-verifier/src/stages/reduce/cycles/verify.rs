//! Terminal verification: project columns, check the batch and absorb columns.
use super::bits_reduction::BitsColumnClaim;
use super::{
    BitsReduction, BitsReductionInputClaims, BytecodeReadCycle, BytecodeReadCycleInputClaims,
    ChunkMirror, ChunkMirrorInputClaims, RamRaProduct, RamRaProductInputClaims,
    ReduceCyclesBatchChallenges, ReduceCyclesBatchInputClaims, ReduceCyclesBatchInputPoints,
    ReduceCyclesBatchOutputPoints, ReduceCyclesBatchSumchecks,
};
use crate::commitment::BitsCommitmentScheme;
use crate::error::{BinaryJoltVerifierError, ProofDecodeError};
use crate::grinding::StreamPhases;
use crate::proof::stream::ProofChannel;
#[cfg(any(test, feature = "test-utils"))]
use crate::proof::{BatchProof, BitsColumns};
use crate::stages::hosted::{self, HostInput, HostedEndpoint, HostedMember};
use crate::stages::memory::bytecode::Output as MemoryBytecodeBatchOutput;
use crate::stages::memory::read::Output as MemoryReadBatchOutput;
use crate::stages::memory::value::Output as MemoryValueBatchOutput;
use crate::stages::reduce::cycles::family::{Closure, FamilyClaims, FamilyMember};
use crate::stages::router::cycles::Output as RouterCyclesBatchOutput;
use crate::stages::router::slots::Output as RouterSlotsBatchOutput;
use crate::statement::CheckedInputs;
#[cfg(feature = "test-utils")]
use crate::test_utils::transcript_inventory::record_family_claim_count;
use jolt_field::F128;
use jolt_transcript::FieldTranscript;
use std::borrow::Cow;
use std::sync::Arc;

/// The terminal cycle point consumed by the shared commitment opening.
pub struct Output {
    /// Low-variable-first cycle coordinates shared by all column evaluations.
    pub point: Vec<F128>,
}

/// Terminal members and the nine consumed cells at their earlier points.
pub struct Inputs {
    pub batch: ReduceCyclesBatchSumchecks<F128>,
    pub claims: ReduceCyclesBatchInputClaims<F128>,
    pub points: ReduceCyclesBatchInputPoints<F128>,
}

impl Inputs {
    /// Adds a BitZ bridge's column reads to `BitsReduction`.
    #[must_use]
    pub fn with_bridge(mut self, claim: Option<BitsColumnClaim<F128>>) -> Self {
        if let Some(BitsColumnClaim { support, value }) = claim {
            self.batch.bits_reduction = self.batch.bits_reduction.with_bridge(support);
            self.points.bits_reduction.bridge = Some(self.batch.bits_reduction.r_3().to_vec());
            self.claims.bits_reduction.bridge = Some(value);
        }
        self
    }
}

/// Converts the five earlier outputs it reads to the terminal relations and their consumed cells.
/// Member constructors establish matching cycle dimensions and bounded chunk and short points.
pub fn from_upstream<S: BitsCommitmentScheme>(
    checked: &CheckedInputs<'_, S>,
    router_slots: &RouterSlotsBatchOutput,
    router_cycles: &RouterCyclesBatchOutput,
    memory_read: &MemoryReadBatchOutput,
    memory_value: &MemoryValueBatchOutput,
    memory_bytecode: &MemoryBytecodeBatchOutput,
) -> Result<Inputs, BinaryJoltVerifierError> {
    let fail = BytecodeReadCycle::<F128>::term_error;
    let r_3 = Arc::new(router_cycles.r_3().to_vec());
    let r_4 = Arc::new(memory_read.r_4().map_err(fail)?.to_vec());
    let r_5 = Arc::new(memory_value.r_5().to_vec());
    let bytecode_read_cycle = BytecodeReadCycle::new_shared(
        checked.layout(),
        memory_bytecode.bytecode_folds,
        memory_bytecode
            .points
            .bytecode_read_address
            .address_claim
            .clone(),
        Arc::clone(&r_3),
        Arc::clone(&r_4),
        Arc::clone(&r_5),
    )
    .map_err(fail)?;
    let chunk_mirror = ChunkMirror::new_shared(
        checked.layout(),
        &memory_bytecode.points.bytecode_read_address.address_claim,
        memory_read.a_ram().map_err(fail)?,
        &router_slots.x,
        Arc::clone(&r_3),
    )
    .map_err(fail)?;
    let ram_ra_product = RamRaProduct::new_shared(
        checked.layout(),
        memory_read.a_ram().map_err(fail)?.to_vec(),
        r_4,
        Arc::clone(&r_5),
    )
    .map_err(fail)?;
    let bits_reduction =
        BitsReduction::new_shared(checked.layout(), r_3, r_5, router_slots.x.clone())
            .map_err(fail)?;
    let bits_reduction = if let Some((_, values)) = &router_cycles.straddle {
        let r_bit = router_slots
            .x
            .get(..6)
            .ok_or(ProofDecodeError::ProofShape)?;
        bits_reduction.with_straddle(values.column_claims(checked.layout(), r_bit)?)
    } else {
        bits_reduction
    };
    let inc_link = router_cycles
        .claims
        .memory
        .inc
        .or(router_cycles.port_inc_link);
    let bits_reduction = if inc_link.is_some() {
        bits_reduction.with_inc_link()
    } else {
        bits_reduction
    };
    let points = ReduceCyclesBatchInputPoints {
        bytecode_read_cycle: bytecode_read_cycle.input_points(),
        ram_ra_product: ram_ra_product.input_points(),
        bits_reduction: bits_reduction.input_points(),
        chunk_mirror: chunk_mirror.input_points(),
    };
    let claims = ReduceCyclesBatchInputClaims {
        bytecode_read_cycle: BytecodeReadCycleInputClaims {
            address_claim: memory_bytecode.claims.bytecode_read_address.address_claim,
        },
        ram_ra_product: RamRaProductInputClaims {
            ram_ra_read: memory_read.claims.ram_read_checking.ram_ra,
            ram_ra_val: memory_value.claims.ram_val_evaluation.ram_ra,
        },
        bits_reduction: BitsReductionInputClaims {
            variant_bits: router_cycles.claims.variant.variant_bits,
            pos_ra_0: router_cycles.claims.shift.pos_ra_0,
            pos_ra_1: router_cycles.claims.shift.pos_ra_1,
            should_branch: router_cycles.claims.branch.should_branch,
            inc: memory_value.claims.registers_val_evaluation.inc,
            inc_link,
            bridge: None,
        },
        chunk_mirror: ChunkMirrorInputClaims::default(),
    };
    Ok(Inputs {
        batch: ReduceCyclesBatchSumchecks {
            bytecode_read_cycle,
            ram_ra_product,
            bits_reduction,
            chunk_mirror,
        },
        claims,
        points,
    })
}

/// Verifies the terminal batch from the five upstream outputs it reads and absorbs its columns.
#[expect(
    clippy::too_many_arguments,
    reason = "the terminal batch consumes five earlier outputs"
)]
#[cfg(any(test, feature = "test-utils"))]
pub fn verify<S: BitsCommitmentScheme, T: FieldTranscript<F128>>(
    checked: &CheckedInputs<'_, S>,
    proof: &BatchProof<BitsColumns>,
    transcript: &mut T,
    router_slots: &RouterSlotsBatchOutput,
    router_cycles: &RouterCyclesBatchOutput,
    memory_read: &MemoryReadBatchOutput,
    memory_value: &MemoryValueBatchOutput,
    memory_bytecode: &MemoryBytecodeBatchOutput,
) -> Result<Output, BinaryJoltVerifierError> {
    let inputs = from_upstream(
        checked,
        router_slots,
        router_cycles,
        memory_read,
        memory_value,
        memory_bytecode,
    )?;
    verify_inputs(proof, transcript, inputs)
}

/// The family member `reduce.cycles` hosted and what it leaves for the opening:
/// under T its terminal was checked from `C`; under growth the residual goes
/// to `open.columns`.
pub struct FamilyClosure {
    pub member: FamilyMember,
    pub closure: Closure,
}

type Drawn = Option<(ReduceCyclesBatchChallenges<F128>, FamilyMember)>;

fn draw_family<S: BitsCommitmentScheme, T: FieldTranscript<F128>>(
    checked: &CheckedInputs<'_, S>,
    batch: &ReduceCyclesBatchSumchecks<F128>,
    transcript: &mut T,
    families: impl FnOnce(&mut T) -> Result<Option<FamilyClaims>, BinaryJoltVerifierError>,
) -> Result<Drawn, BinaryJoltVerifierError> {
    if !checked.families().has_live_records() {
        return Ok(None);
    }
    let family_claims = families(transcript)?;
    let challenges = batch.draw_challenges(transcript)?;
    #[cfg(feature = "test-utils")]
    if let Some(claims) = &family_claims {
        record_family_claim_count(claims.len());
    }
    let member = FamilyMember::draw_admitted(
        family_claims.ok_or(BinaryJoltVerifierError::ProofShape(
            ProofDecodeError::ProofShape,
        ))?,
        checked.family_terminal.as_deref(),
        (
            checked.log_T(),
            checked.families().placement().log_committed_sheets(),
            checked.layout().log_sheets(),
        ),
        transcript,
    )?;
    Ok(Some((challenges, member)))
}

#[expect(
    clippy::too_many_arguments,
    reason = "the terminal batch consumes five earlier outputs and the family claims"
)]
pub(crate) fn verify_stream<S: BitsCommitmentScheme, T: FieldTranscript<F128>>(
    checked: &CheckedInputs<'_, S>,
    channel: &mut ProofChannel<'_, T>,
    _phases: &mut StreamPhases,
    router_slots: &RouterSlotsBatchOutput,
    router_cycles: &RouterCyclesBatchOutput,
    memory_read: &MemoryReadBatchOutput,
    memory_value: &MemoryValueBatchOutput,
    memory_bytecode: &MemoryBytecodeBatchOutput,
    bridge: Option<BitsColumnClaim<F128>>,
    families: impl FnOnce(&mut T) -> Result<Option<FamilyClaims>, BinaryJoltVerifierError>,
) -> Result<(Output, Option<FamilyClosure>, Vec<F128>), BinaryJoltVerifierError> {
    let Inputs {
        batch,
        claims,
        points,
    } = from_upstream(
        checked,
        router_slots,
        router_cycles,
        memory_read,
        memory_value,
        memory_bytecode,
    )?
    .with_bridge(bridge);
    let (challenges, member) =
        match draw_family(checked, &batch, &mut channel.transcript, families)? {
            Some((challenges, member)) => (challenges, Some(member)),
            None => (batch.draw_challenges(&mut channel.transcript)?, None),
        };
    record!(reduce(&challenges));
    let degrees = member.as_ref().map(FamilyMember::degrees);
    let input = member
        .as_ref()
        .zip(degrees.as_deref())
        .map(|(member, degrees)| HostInput::derived(degrees, member.input_claim()));
    let rounds = hosted::reduce_stream(
        "reduce.cycles",
        &batch.geometry()?,
        &batch.native_claims(&claims, &challenges)?,
        input.as_slice(),
        channel,
    )?;
    let output_points = batch.derive_opening_points(rounds.native_point(), &points)?;
    let columns = channel.stream.vector(batch.bits_reduction.columns())?;
    let outputs = batch.expand_columns(Cow::Owned(columns))?;
    let columns = &outputs.bits_reduction.columns;
    let hosted = member.as_ref().map(|member| member.hosted(columns));
    let members = hosted.as_ref().map(|hosted| hosted as &dyn HostedMember);
    let endpoints = batch.check_outputs(
        &points,
        &outputs,
        &output_points,
        &challenges,
        &rounds,
        members.as_slice(),
    )?;
    hosted::append_outputs(&mut channel.transcript, columns, members.as_slice());
    let (output, closure) = finish(output_points, member, endpoints)?;
    Ok((output, closure, outputs.bits_reduction.columns))
}

fn finish(
    points: ReduceCyclesBatchOutputPoints<F128>,
    member: Option<FamilyMember>,
    endpoints: Vec<HostedEndpoint>,
) -> Result<(Output, Option<FamilyClosure>), BinaryJoltVerifierError> {
    let shape = || BinaryJoltVerifierError::ProofShape(ProofDecodeError::ProofShape);
    let point = points
        .bits_reduction
        .columns
        .into_iter()
        .next()
        .ok_or_else(shape)?;
    let family = match (member, <[_; 1]>::try_from(endpoints)) {
        (Some(member), Ok([endpoint])) => Some(FamilyClosure {
            closure: member.closure(&endpoint)?,
            member,
        }),
        (None, Err(endpoints)) if endpoints.is_empty() => None,
        _ => return Err(shape()),
    };
    Ok((Output { point }, family))
}

#[cfg(any(test, feature = "test-utils"))]
pub use converted::verify_inputs;

#[cfg(any(test, feature = "test-utils"))]
mod converted {
    use super::*;

    /// Verifies the same constructed terminal members for batch-local independently evaluated inputs.
    pub fn verify_inputs<T: FieldTranscript<F128>>(
        proof: &BatchProof<BitsColumns>,
        transcript: &mut T,
        inputs: Inputs,
    ) -> Result<Output, BinaryJoltVerifierError> {
        if proof.values.0.len() != inputs.batch.bits_reduction.columns() {
            return Err(BinaryJoltVerifierError::ProofShape(
                ProofDecodeError::ProofShape,
            ));
        }
        let Inputs {
            batch,
            claims: inputs,
            points: input_points,
        } = inputs;
        let outputs = batch.expand(&proof.values.0)?;
        let challenges = batch.draw_challenges(transcript)?;
        let (points, endpoints) = batch.verify_hosted(
            &inputs,
            &input_points,
            &challenges,
            &outputs,
            &proof.rounds,
            &[],
            transcript,
            &outputs.bits_reduction.columns,
        )?;
        finish(points, None, endpoints).map(|(output, _)| output)
    }
}
