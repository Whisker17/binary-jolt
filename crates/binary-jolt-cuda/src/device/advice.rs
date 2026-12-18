//! Genesis advice from an arena-owned packed source and WHIR opening oracle.

use std::ptr;

use binary_jolt_arith::{LOG_ROW_WORDS, ROW_WORDS};
use binary_jolt_pcs::backend::{CheckedCommitShape, PcsExecutionError};
use binary_jolt_prover::prover::backend::AdviceReductionRequest;
use binary_jolt_transcript::schedule::{
    replay_stream, BatchClaim, Channel, EndState, Error as TranscriptScheduleError, Failure,
    FieldSource, Op, Output, RoundEncoding, RoundForm, Schedule, ValueRange, Values,
};
use binary_jolt_verifier::advice::reduction::{
    aligned_variables, finish, instance, validate_points, AdviceReductionError,
    AdviceReductionProof, DEGREE,
};
use binary_jolt_verifier::advice::AdviceRegion;
use binary_jolt_verifier::points::{eq_index, equality_table, PointsError, WordLift};
use binary_jolt_verifier::stages::reduce::cycles::columns::ColumnsClaim;
use binary_jolt_verifier::transcript::{BinaryJoltTranscript, PreparedTranscript};
use binary_jolt_verifier::whir::wire::WhirCommitment;
use jolt_field::F128;
use jolt_sumcheck::{round_pow_bits, verify_single, SingleSumcheckProof};
use thiserror::Error;

use crate::device::ffi::{
    bjg_advice_factors, bjg_advice_first, bjg_advice_round, AdviceFactorArgs, AdviceRound, Handle,
};
use crate::device::image::ImageGeometry;
use crate::device::plan::SCRATCH_PARTIALS;
use crate::device::schedule::{Producer, ProducerStep, ScheduleError, SchedulePlan, TailMode};
use crate::device::whir::snapshot::{ContinuationSlots, FoldedContinuationOracle};
use crate::device::whir::FoldedWhirError;
use crate::device::{DeviceTable, GpuError, ProofContext, Refusal, Shape, TableId, MEMORY_VALUE};

const BYTE_LIFT_FIELDS: usize = 8 * 256;
const CLAIM: ValueRange = ValueRange { start: 0, len: 1 };
const ONE: ValueRange = ValueRange { start: 1, len: 1 };

#[derive(Debug, Error)]
pub(crate) enum AdviceDeviceError {
    #[error("the advice region or device transcript does not match the declared shape")]
    Binding,
    #[error("the advice sumcheck receipt differs from host replay")]
    Replay,
    #[error(transparent)]
    Points(#[from] PointsError),
    #[error(transparent)]
    Reduction(#[from] AdviceReductionError),
    #[error(transparent)]
    Schedule(#[from] ScheduleError),
    #[error(transparent)]
    Gpu(#[from] GpuError),
    #[error(transparent)]
    Oracle(#[from] FoldedWhirError),
    #[error(transparent)]
    Commit(#[from] PcsExecutionError<FoldedWhirError>),
}

fn schedule(rounds: u32, pow: u32) -> Result<Schedule, TranscriptScheduleError> {
    let mut builder = Schedule::builder(2 + rounds, 0, rounds);
    builder.push(Op::Absorb {
        channel: Channel::Public,
        values: CLAIM,
        source: FieldSource::Computed,
    })?;
    for round in 0..rounds {
        builder.push(Op::AbsorbRound {
            round,
            form: RoundForm::Plain { degree: DEGREE },
            encoding: RoundEncoding::Private,
        })?;
        builder.push(Op::Grind {
            bits: pow,
            nonce: round,
        })?;
        builder.push(Op::Squeeze {
            into: ValueRange {
                start: 2 + round,
                len: 1,
            },
        })?;
    }
    builder.build(Some(BatchClaim {
        inputs: CLAIM,
        coefficients: ONE,
    }))
}

fn schedule_values(rounds: usize) -> Values {
    let mut fields = vec![None, Some(F128::from_raw(1))];
    fields.resize(2 + rounds, None);
    Values::new(fields, Vec::new())
}

/// A genesis oracle slot and scratch for its shape's one advice reduction.
#[derive(Debug)]
pub(crate) struct AdviceLayout {
    geometry: ImageGeometry,
    pow: u32,
    slots: ContinuationSlots,
    schedule: SchedulePlan,
    factors: TableId<F128>,
    banks: [TableId<F128>; 2],
    first: TableId<F128>,
}

fn oracle_shape(region: AdviceRegion) -> Result<CheckedCommitShape, FoldedWhirError> {
    let parameters = region.parameters().map_err(|_| FoldedWhirError::Geometry)?;
    CheckedCommitShape::trace(region.geometry(), parameters, AdviceRegion::OPENING)
        .map_err(|_| FoldedWhirError::Geometry)
}

/// Device-resident inputs for one genesis advice reduction on `AdviceLayout`.
pub(crate) struct ResidentAdviceReduction<'a> {
    pub region: AdviceRegion,
    pub address: &'a [F128],
    pub bit: &'a [F128],
    pub address_device: &'a DeviceTable<F128>,
    pub bit_device: &'a DeviceTable<F128>,
}

impl AdviceLayout {
    pub(crate) fn declare(shape: &mut Shape, region: AdviceRegion) -> Result<Self, Refusal> {
        let geometry =
            ImageGeometry::new(usize::from(region.log_words())).ok_or(Refusal::AdviceWhirShape)?;
        let pow = round_pow_bits::<F128, BinaryJoltTranscript>(DEGREE)
            .map_err(|_| Refusal::AdviceWhirShape)?;
        let rounds =
            schedule(u32::from(region.log_words()), pow).map_err(|_| Refusal::AdviceWhirShape)?;
        let schedule = SchedulePlan::new(shape, rounds).map_err(|_| Refusal::Overflow)?;
        let lifetime = MEMORY_VALUE..=MEMORY_VALUE;
        let mut table = |words| {
            shape
                .table(words, lifetime.clone())
                .map_err(|_| Refusal::Overflow)
        };
        Ok(Self {
            geometry,
            pow,
            schedule,
            factors: table(geometry.factor_fields())?,
            banks: [table(2 * geometry.words())?, table(geometry.words())?],
            first: table(DEGREE + 1)?,
            slots: ContinuationSlots::declare(
                shape,
                &oracle_shape(region).map_err(|_| Refusal::AdviceWhirShape)?,
                1,
            )?,
        })
    }

    /// Packs device-staged framed advice bytes directly into the reserved
    /// genesis advice slot and commits once without host packing or row upload.
    pub(crate) fn pack_and_commit_resident<T: PreparedTranscript>(
        &self,
        ctx: &ProofContext,
        region: AdviceRegion,
        framed_bytes: &DeviceTable<u64>,
        failure_latch: &DeviceTable<u32>,
        transcript: &mut T,
    ) -> Result<(WhirCommitment, FoldedContinuationOracle, usize), AdviceDeviceError> {
        if usize::from(region.log_words()) != self.geometry.log_words() {
            return Err(AdviceDeviceError::Binding);
        }
        let shape = oracle_shape(region)?;
        let identity_bytes = WhirCommitment::canonical_length(shape.plan().schedule());
        let populated = self.slots.reserve(ctx, shape)?.pack_from_advice_bytes(
            framed_bytes,
            region.byte_length(),
            failure_latch,
        )?;
        let (commitment, oracle) = populated.commit_advice(transcript)?;
        Ok((commitment, oracle, identity_bytes))
    }

    /// Computes split address equality tables and the 8x256 byte-lift table
    /// directly on device from resident `(address, bit)` challenge tables.
    pub(crate) fn build_factors_resident(
        &self,
        ctx: &ProofContext,
        region: AdviceRegion,
        address: &DeviceTable<F128>,
        bit: &DeviceTable<F128>,
    ) -> Result<DeviceTable<F128>, AdviceDeviceError> {
        let log_words = usize::from(region.log_words());
        if log_words != self.geometry.log_words()
            || bit.len() != 6
            || !(log_words..=61).contains(&address.len())
            || !ctx.same_context(&address.ctx)
            || !ctx.same_context(&bit.ctx)
        {
            return Err(AdviceDeviceError::Binding);
        }
        let low_bits = aligned_variables(&region);
        if address.len() < low_bits {
            return Err(AdviceDeviceError::Binding);
        }
        let split = low_bits.div_ceil(2);
        let full_words = region.byte_length() / 8;
        let has_partial = u32::from(!region.byte_length().is_multiple_of(8));
        let factors = ctx.reserve(self.factors, self.geometry.factor_fields())?;
        let args = AdviceFactorArgs {
            address: address.device(),
            bit: bit.device(),
            out: factors.device_mut(),
            start_word: region.start_word(),
            full_words,
            address_bits: address.len() as u32,
            low_bits: low_bits as u32,
            split: split as u32,
            has_partial,
        };
        ctx.launch(
            "bjg_advice_factors",
            [address, bit, &factors].into_iter(),
            |stream| {
                // SAFETY: address, bit, and factors are bound to `ctx` with checked dimensions.
                unsafe { bjg_advice_factors(&raw const args, stream) }
            },
        )?;
        Ok(factors.into_read_only())
    }

    /// Runs the resident advice reduction on device using device-built factors,
    /// derives the column evaluation point from the actual squeezed transcript
    /// challenges, and performs the verifier's masked terminal check and column
    /// transcript transition via `finish`.
    pub(crate) fn reduce_resident<T: PreparedTranscript>(
        &self,
        ctx: &ProofContext,
        oracle: &FoldedContinuationOracle,
        input: ResidentAdviceReduction<'_>,
        transcript: &mut T,
    ) -> Result<(AdviceReductionProof, ColumnsClaim), AdviceDeviceError> {
        let ResidentAdviceReduction {
            region,
            address,
            bit,
            address_device,
            bit_device,
        } = input;
        validate_points(&region, address, bit)?;
        if address_device.len() != address.len() || bit_device.len() != bit.len() {
            return Err(AdviceDeviceError::Binding);
        }
        let factors = self.build_factors_resident(ctx, region, address_device, bit_device)?;
        self.reduce_with_factors(ctx, oracle, region, address, bit, factors, transcript, None)
    }

    #[cfg(all(test, not(feature = "cuda")))]
    pub(crate) fn commit_model<T: PreparedTranscript>(
        &self,
        ctx: &ProofContext,
        region: AdviceRegion,
        rows: &[[u64; ROW_WORDS]],
        transcript: &mut T,
    ) -> Result<(WhirCommitment, FoldedContinuationOracle), AdviceDeviceError> {
        let shape = oracle_shape(region)?;
        let slot = self.slots.reserve(ctx, shape)?;
        Ok(slot.commit_model_advice(rows.as_flattened(), transcript)?)
    }

    pub(crate) fn commit<T: PreparedTranscript>(
        &self,
        ctx: &ProofContext,
        region: AdviceRegion,
        rows: &[[u64; ROW_WORDS]],
        transcript: &mut T,
    ) -> Result<(WhirCommitment, FoldedContinuationOracle), AdviceDeviceError> {
        if usize::from(region.log_words()) != self.geometry.log_words() {
            return Err(AdviceDeviceError::Binding);
        }
        let rows = self
            .slots
            .reserve(ctx, oracle_shape(region)?)?
            .upload(rows)?;
        Ok(rows.commit_advice(transcript)?)
    }

    pub(crate) fn reduce<T: PreparedTranscript>(
        &self,
        ctx: &ProofContext,
        oracle: &FoldedContinuationOracle,
        request: AdviceReductionRequest<'_>,
        transcript: &mut T,
        output: Option<&mut Output>,
    ) -> Result<(AdviceReductionProof, ColumnsClaim), AdviceDeviceError> {
        let AdviceReductionRequest {
            region,
            address,
            bit,
            ..
        } = request;
        validate_points(&region, address, bit)?;
        let low_bits = aligned_variables(&region);
        let split = low_bits.div_ceil(2);
        let full_words = region.byte_length() / 8;
        let mask = (1_u64 << (region.byte_length() % 8 * 8)) - 1;
        let factors = reduction_factors(region, address, bit, low_bits, split, full_words, mask)?;
        let factors = DeviceTable::from_host(ctx, self.factors, &factors)?;
        self.reduce_with_factors(
            ctx, oracle, region, address, bit, factors, transcript, output,
        )
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "shared advice sumcheck kernel inputs"
    )]
    fn reduce_with_factors<T: PreparedTranscript>(
        &self,
        ctx: &ProofContext,
        oracle: &FoldedContinuationOracle,
        region: AdviceRegion,
        address: &[F128],
        bit: &[F128],
        factors: DeviceTable<F128>,
        transcript: &mut T,
        mut output: Option<&mut Output>,
    ) -> Result<(AdviceReductionProof, ColumnsClaim), AdviceDeviceError> {
        let rows = oracle.rows();
        if !ctx.same_context(&rows.ctx)
            || rows.len() != self.geometry.rows()
            || usize::from(region.log_words()) != self.geometry.log_words()
            || transcript
                .device_duplex()
                .map_err(AdviceReductionError::from)?
                .is_none()
            || round_pow_bits::<F128, T>(DEGREE).ok() != Some(self.pow)
        {
            return Err(AdviceDeviceError::Binding);
        }
        let low_bits = aligned_variables(&region);
        let split = low_bits.div_ceil(2);
        let full_words = region.byte_length() / 8;
        let mask = (1_u64 << (region.byte_length() % 8 * 8)) - 1;
        let start = capture(transcript)?;
        let width = if mask == 0 { 2 } else { 4 };
        let run = {
            let [even, odd] = self.banks;
            let even = ctx.reserve(even, width * (self.geometry.words() / 2))?;
            let odd = ctx.reserve(odd, width * (self.geometry.words() / 4))?;
            let first = ctx.reserve(self.first, DEGREE + 1)?;
            let producer = AdviceRounds {
                words: self.geometry.words(),
                packed: rows,
                tables: [&factors, &even, &odd, &first],
                scratch: ctx.scratch(),
                low_bits: low_bits as u32,
                split: split as u32,
                full_words,
                mask,
            };
            let values = schedule_values(self.geometry.log_words());
            self.schedule
                .prepare(ctx)?
                .run(&start, &values, &producer, TailMode::Graph)?
        };
        let [evaluation] = run.records.computed.as_slice() else {
            return Err(AdviceDeviceError::Replay);
        };
        let replay = if let Some(out) = output.as_deref_mut() {
            let coefficients = run
                .records
                .rounds
                .iter()
                .flat_map(|round| round.compressed.iter().copied())
                .collect::<Vec<_>>();
            let plan = schedule(u32::from(region.log_words()), self.pow)
                .map_err(|_| AdviceDeviceError::Binding)?;
            let reduced = replay_stream(
                &plan,
                transcript.integer_prover_transcript(),
                &mut schedule_values(self.geometry.log_words()),
                &run,
                &coefficients,
                |_, _| Ok(*evaluation),
                out,
            )
            .map_err(|_| AdviceDeviceError::Replay)?
            .ok_or(AdviceDeviceError::Replay)?;
            Some((reduced.point, reduced.value))
        } else {
            None
        };
        let wire = SingleSumcheckProof {
            rounds: run
                .records
                .rounds
                .into_iter()
                .map(|wire| wire.compressed)
                .collect(),
            pow_nonces: run.records.nonces.into_iter().flatten().collect(),
        };
        let (challenges, terminal) = if let Some(result) = replay {
            result
        } else {
            let reduction = verify_single(&instance(&region, *evaluation), &wire, transcript)
                .map_err(AdviceReductionError::from)?;
            (reduction.challenges, reduction.output_claim)
        };
        if challenges != run.records.squeezed || capture(transcript)? != run.end_state {
            return Err(AdviceDeviceError::Replay);
        }
        let row_point = challenges
            .get(LOG_ROW_WORDS..)
            .ok_or(AdviceDeviceError::Binding)?;
        let columns = oracle.evaluate_columns(row_point)?;
        if let Some(out) = output {
            out.fields("advice.columns", columns.as_ref());
        }
        let claim = finish(
            &region,
            address,
            bit,
            &challenges,
            terminal,
            &columns,
            transcript,
        )?;
        Ok((
            AdviceReductionProof {
                evaluation: *evaluation,
                rounds: wire,
                columns: *columns,
            },
            claim,
        ))
    }
}

fn capture(transcript: &mut impl PreparedTranscript) -> Result<EndState, ScheduleError> {
    EndState::capture(transcript.integer_prover_transcript())
        .map_err(|kind| ScheduleError::Op { op_index: 0, kind })
}

fn reduction_factors(
    region: AdviceRegion,
    address: &[F128],
    bit: &[F128],
    low_bits: usize,
    split: usize,
    full_words: u64,
    mask: u64,
) -> Result<Vec<F128>, AdviceDeviceError> {
    let (low, high) = address
        .split_at_checked(low_bits)
        .ok_or(AdviceDeviceError::Binding)?;
    let (left, right) = low
        .split_at_checked(split)
        .ok_or(AdviceDeviceError::Binding)?;
    let high = eq_index(high, (region.start_word() >> low_bits) as usize)?;
    let mut factors = equality_table(left)?;
    factors.extend(
        equality_table(right)?
            .into_iter()
            .map(|factor| factor * high),
    );
    factors.push(if mask == 0 {
        F128::from_raw(0)
    } else {
        eq_index(address, (region.start_word() + full_words) as usize)?
    });
    let lift = WordLift::new(bit)?;
    let byte_fields = (0..8).flat_map(|byte| (0..256).map(move |value| (byte, value)));
    factors.reserve(BYTE_LIFT_FIELDS);
    factors.extend(byte_fields.map(|(byte, value)| lift.evaluate(value << (8 * byte))));
    Ok(factors)
}

struct AdviceRounds<'a> {
    words: usize,
    packed: &'a DeviceTable<[u64; ROW_WORDS]>,
    tables: [&'a DeviceTable<F128>; 4],
    scratch: Handle,
    low_bits: u32,
    split: u32,
    full_words: u64,
    mask: u64,
}

impl Producer for AdviceRounds<'_> {
    fn inputs(&self) -> &[&DeviceTable<F128>] {
        &self.tables
    }

    fn enqueue(&self, step: ProducerStep<'_>) -> Result<(i32, u8), Failure> {
        let [factors, even, odd, first] = self.tables;
        let (out, stream) = step.destination();
        let first = step.input(first)?;
        let mut args = AdviceRound {
            packed: self.packed.device(),
            factors: step.input(factors)?,
            source: ptr::null(),
            target: ptr::null_mut(),
            challenge: ptr::null(),
            first: first.cast_mut(),
            words: self.words as u64,
            full_words: self.full_words,
            mask: self.mask,
            split: self.split,
            low_bits: self.low_bits,
        };
        let width = match step.op() {
            Op::Absorb {
                values: CLAIM,
                source: FieldSource::Computed,
                ..
            } => 0,
            Op::AbsorbRound { round: 0, .. } => {
                // SAFETY: the claim producer initialized three fields on this stream.
                return Ok((
                    unsafe { bjg_advice_first(first, out, stream) },
                    DEGREE as u8,
                ));
            }
            Op::AbsorbRound { round, .. } if round < self.words.ilog2() => {
                let (input, output) = if round % 2 == 1 {
                    (odd, even)
                } else {
                    (even, odd)
                };
                if round > 1 {
                    args.source = step.input(input)?;
                }
                args.target = step.input(output)?.cast_mut();
                let challenge = step
                    .challenge((round - 1) as usize)
                    .ok_or(Failure::UnsetValue)?;
                args.challenge = step.scalar(challenge)?.0;
                args.words >>= round - 1;
                DEGREE as u8
            }
            _ => return Err(Failure::Sink),
        };
        // SAFETY: the packed lease holds `words` original words. Factor indices
        // follow the checked region. Each round halves the live bank and writes
        // at most three message fields after its challenge is ready.
        let status = unsafe {
            bjg_advice_round(&raw const args, out, self.scratch, SCRATCH_PARTIALS, stream)
        };
        Ok((status, width))
    }
}

#[cfg(test)]
mod tests;
