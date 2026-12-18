//! Batch `memory.image` on a session's arena.
//!
//! The batch proves the committed image's RAM evaluation `sum_j h_j r_j`:
//! `h` holds the shifted address weights and `r` the lifted image words, and
//! its `m` rounds pair them as the dense round kernel does (see
//! [`ImageRounds`](crate::device::image::ImageRounds)). The CPU batch absorbs that claim, squeezes one batching coefficient
//! `c`, sends the rounds of `c * h * r`, and absorbs the 256 image columns at
//! the row point. The device run splits it in two:
//!
//! 1. The prepare kernel builds `h` and `r` once, with the partial sums of
//!    the claim.
//! 2. One device schedule runs from the transcript's state at the batch: it
//!    reduces and absorbs the claim, squeezes `c`, and sends the `m` rounds,
//!    multiplying each staged message by `c`. The host replays its receipt,
//!    which holds the claim, into the transcript.
//! 3. The packed-column kernel evaluates the 256 columns at the replayed row
//!    point. The host checks the reduced claim against them and absorbs them.
//!
//! The host squeezes no challenge before the receipt and reads nothing back
//! before it.
//!
//! [`ImageDriver`] is the seam between this flow and the device, so a host
//! emulation of the kernels runs the same flow in tests.

use std::slice::Iter;
use std::sync::OnceLock;

use binary_jolt_prover::commitment::BitsCommitmentProver;
use binary_jolt_prover::error::BinaryJoltProverError;
use binary_jolt_prover::plane::{BinaryWitnessView, DigitWord};
use binary_jolt_prover::prover::{CpuBackend, CpuKernels, ProverPreprocessing, ProvingBackend};
use binary_jolt_prover::recorder::ClaimRecorder;
use binary_jolt_transcript::schedule::{
    extract, replay_stream, run_host_transcript_stream, Channel, ClaimChannels, EndState,
    Error as RunError, Failure, FieldSource, Op, OpSink, Output as WireOutput, ProducerInputs,
    RoundMessage, Run, Schedule, Values,
};
use binary_jolt_transcript::LaneKeccak;
use binary_jolt_verifier::commitment::BitsCommitmentScheme;
use binary_jolt_verifier::error::BinaryJoltVerifierError;
use binary_jolt_verifier::points::PointsError;
use binary_jolt_verifier::program::ProgramMode;
use binary_jolt_verifier::proof::{BatchProof, ImageBatchProof, StaticColumns};
use binary_jolt_verifier::public::image_init::{shift_eq, word_weights};
use binary_jolt_verifier::stages::memory::image::verify::{self, Inputs};
use binary_jolt_verifier::stages::memory::image::{
    ImageInitEval, ImageInitEvalOutputClaims, MemoryImageBatchInputPoints,
    MemoryImageBatchOutputClaims, MemoryImageBatchOutputPoints, MemoryImageBatchSumchecks, Output,
};
use binary_jolt_verifier::stages::memory::read::Output as MemoryReadBatchOutput;
use binary_jolt_verifier::stages::router::slots::Output as RouterSlotsBatchOutput;
use binary_jolt_verifier::statement::CheckedInputs;
use binary_jolt_verifier::transcript::PreparedTranscript;
use jolt_field::{Zero, F128};
use jolt_poly::CompressedPoly;
use jolt_sumcheck::CompressedSumcheckProof;
use jolt_transcript::{protocol_tag, ProverState};
use thiserror::Error;

use crate::device::image::{DeviceImage, ImageGeometry, ImageTables, LANES};
use crate::device::schedule::{PreparedSchedule, ScheduleError, SchedulePlan, TailMode};
use crate::device::whir::{FoldedWhirError, StaticRows};
use crate::device::{GpuError, ProofContext, Shape, MEMORY_VALUE};
mod request;
use request::{host_factors, ImageRequest};

/// A device image run that failed after it may have advanced the transcript.
#[derive(Debug, Error)]
pub(crate) enum ImageError {
    #[error(transparent)]
    Schedule(#[from] ScheduleError),
    #[error(transparent)]
    Gpu(#[from] GpuError),
    #[error(transparent)]
    Static(#[from] FoldedWhirError),
    #[error("the host transcript refused schedule op {op_index}: {kind:?}")]
    Host { op_index: usize, kind: Failure },
    #[error("the device receipt fails replay at schedule op {0}")]
    Replay(usize),
    #[error("the replayed claim differs from the device's image columns")]
    Relation,
    #[error(transparent)]
    Points(#[from] PointsError),
    #[error(transparent)]
    Verifier(#[from] BinaryJoltVerifierError),
}

fn shape_error() -> ScheduleError {
    ScheduleError::Op {
        op_index: 0,
        kind: Failure::TableShape,
    }
}

#[derive(Debug)]
enum ImageSource {
    Standalone(Vec<F128>),
    Whir(StaticRows, OnceLock<Vec<F128>>),
}

fn pack(words: &[u64]) -> Vec<F128> {
    words
        .as_chunks::<2>()
        .0
        .iter()
        .map(|&[low, high]| F128::from_raw(u128::from(high) << 64 | u128::from(low)))
        .collect()
}

/// WHIR shares the immutable program rows. Only a standalone batch needs
/// the packed host copy of its image face.
#[derive(Debug)]
pub(crate) struct StagedImage {
    digest: [u8; 32],
    start: u64,
    geometry: ImageGeometry,
    source: ImageSource,
}

impl StagedImage {
    /// The committed image of `preprocessing`, or `None` for a public program.
    pub(crate) fn new<S: BitsCommitmentProver>(
        preprocessing: &ProverPreprocessing<S>,
    ) -> Option<Self> {
        let program = preprocessing.verifier().program();
        if program.mode() != ProgramMode::Committed {
            return None;
        }
        let metadata = program.metadata();
        let geometry = ImageGeometry::new(metadata.geometry.log_image_words())?;
        let start = metadata.image_start;
        let source = if let Some(types) = S::whir() {
            let statics = preprocessing.statics();
            let state = (types.static_state)(statics.state.as_ref()?);
            let rows = StaticRows::new(metadata.geometry, &statics.rows, state)?;
            ImageSource::Whir(rows, OnceLock::new())
        } else {
            let mut words = vec![0_u64; geometry.words()];
            for (index, value) in preprocessing.image() {
                let word = index
                    .checked_sub(start)
                    .and_then(|word| usize::try_from(word).ok())?;
                *words.get_mut(word)? = value;
            }
            ImageSource::Standalone(pack(&words))
        };
        Some(Self {
            digest: *program.binding_digest(),
            start,
            geometry,
            source,
        })
    }

    pub(crate) fn words(&self) -> &[F128] {
        match &self.source {
            ImageSource::Standalone(words) => words,
            ImageSource::Whir(rows, packed) => packed.get_or_init(|| pack(rows.image())),
        }
    }

    /// Whether this is the image of the program `checked` proves.
    fn holds<S: BitsCommitmentScheme>(&self, checked: &CheckedInputs<'_, S>) -> bool {
        let program = checked.preprocessing().program();
        let metadata = program.metadata();
        program.mode() == ProgramMode::Committed
            && *program.binding_digest() == self.digest
            && metadata.image_start == self.start
            && metadata.geometry.log_image_words() == self.geometry.log_words()
    }
}

/// The device side of a run; see the module documentation for the order of
/// calls. Every method may enqueue work, and only [`Self::rounds`] and
/// [`Self::columns`] wait for it.
pub(crate) trait ImageDriver {
    /// Builds `h` and `r` from the prepare `factors`.
    fn prepare(&mut self, factors: &[F128]) -> Result<(), ImageError>;

    /// Runs the device schedule on the prepared tables from `start`: the
    /// claim `sum_j h_j r_j` it absorbs as a computed field, the coefficient
    /// `c` it squeezes, and the rounds of `c * h * r`. `host` is the proof's
    /// transcript at `start`; only a host emulation reads it.
    fn rounds(
        &mut self,
        start: &EndState,
        values: &Values,
        host: &ProverState<LaneKeccak>,
    ) -> Result<Run, ImageError>;

    /// The 256 columns at the row point whose split equality table is `factors`.
    fn columns(&mut self, factors: &[F128]) -> Result<[F128; LANES], ImageError>;
}

/// The batch's tables and schedule, which a [`Shape`] declares for one image size.
#[derive(Debug)]
pub(crate) struct ImageLayout {
    tables: ImageTables,
    /// The CPU batch's schedule for this image size.
    schedule: Schedule,
    /// Its claim absorb, coefficient squeeze and rounds, which run on the
    /// device. The claim is a computed field there.
    device: Schedule,
    /// Its column absorbs, which run on the host.
    outputs: Schedule,
    lowered: SchedulePlan,
}

/// The batch inputs a run needs, checked before it touches the transcript.
pub(crate) struct Admitted {
    relation: ImageInitEval<F128>,
    points: MemoryImageBatchInputPoints<F128>,
    /// The prepare factors.
    factors: Vec<F128>,
    /// The image start within its address block.
    offset: u64,
}

impl ImageLayout {
    pub(crate) fn declare(
        shape: &mut Shape,
        log_image_words: usize,
    ) -> Result<Self, ScheduleError> {
        let geometry = ImageGeometry::new(log_image_words).ok_or_else(shape_error)?;
        let relation = ImageInitEval::new(
            vec![F128::zero(); log_image_words],
            vec![F128::zero(); 6],
            0,
            log_image_words,
        )
        .map_err(|_| shape_error())?;
        let schedule = schedule(&MemoryImageBatchSumchecks {
            image_init_eval: relation,
        })?;
        let [device, outputs] = split(&schedule, log_image_words)?;
        let tables = ImageTables::declare(shape, geometry, MEMORY_VALUE..=MEMORY_VALUE)?;
        let lowered = SchedulePlan::new(shape, device.clone())?;
        Ok(Self {
            tables,
            schedule,
            device,
            outputs,
            lowered,
        })
    }

    /// The bytes of the batch's tables, which are all live together at MEMORY_VALUE.
    #[cfg(any(test, feature = "test-utils"))]
    pub(crate) fn bytes(&self) -> u64 {
        self.tables.bytes()
    }

    pub(crate) fn geometry(&self) -> ImageGeometry {
        self.tables.geometry()
    }

    #[cfg(test)]
    pub(crate) fn device(&self) -> &Schedule {
        &self.device
    }

    /// The batch of `checked` when this layout holds it: its image size and
    /// schedule match. `None` leaves the batch to the CPU, which also reports
    /// any upstream refusal.
    pub(crate) fn admit<S: BitsCommitmentScheme>(
        &self,
        checked: &CheckedInputs<'_, S>,
        slots: &RouterSlotsBatchOutput,
        read: &MemoryReadBatchOutput,
    ) -> Result<Option<Admitted>, ImageError> {
        let inputs = tracing::info_span!("cuda.memory.image.admit.from_upstream")
            .in_scope(|| verify::from_upstream(checked, slots, read));
        let Ok(Inputs { batch, points }) = inputs else {
            return Ok(None);
        };
        tracing::info_span!("cuda.memory.image.admit.admit_batch")
            .in_scope(|| self.admit_batch(batch, points))
    }

    fn admit_batch(
        &self,
        batch: MemoryImageBatchSumchecks<F128>,
        points: MemoryImageBatchInputPoints<F128>,
    ) -> Result<Option<Admitted>, ImageError> {
        let geometry = self.geometry();
        // The typed image batch fixes the claim and opening channels. Only
        // the image exponent changes the schedule, which declaration extracts.
        if batch
            .degree_schedule()
            .map_err(|_| shape_error())?
            .num_rounds()
            != geometry.log_words()
        {
            return Ok(None);
        }
        let relation = batch.image_init_eval;
        let Ok(request) = ImageRequest::new(
            geometry.log_words(),
            relation.start(),
            relation.a_ram(),
            relation.r_bit(),
        ) else {
            return Ok(None);
        };
        if request.factors.len() != geometry.factor_fields() || request.split != geometry.split() {
            return Ok(None);
        }
        Ok(Some(Admitted {
            factors: request.factors.into_iter().map(F128::from_raw).collect(),
            offset: request.offset as u64,
            relation,
            points,
        }))
    }

    /// Proves the admitted batch through `driver`, advancing `transcript`
    /// past the batch and its column point exactly as the CPU batch does.
    pub(crate) fn run(
        &self,
        admitted: Admitted,
        driver: &mut impl ImageDriver,
        transcript: &mut ProverState<LaneKeccak>,
        out: &mut WireOutput,
    ) -> Result<(ImageBatchProof, Output), ImageError> {
        let geometry = self.geometry();
        let claim = self.device.batch_claim().ok_or_else(shape_error)?;
        let (fields, _, _) = self.device.slot_counts();
        let (claim_slot, coefficient_slot) = (claim.inputs.start, claim.coefficients.start);
        let mut values = Values::new(vec![None; fields as usize], Vec::new());
        let run = {
            let _span = tracing::info_span!("cuda.memory.image.run").entered();
            let start = EndState::capture(transcript)
                .map_err(|kind| ScheduleError::Op { op_index: 0, kind })?;
            driver.prepare(&admitted.factors)?;
            driver.rounds(&start, &values, transcript)?
        };
        let _span = tracing::info_span!("cuda.memory.image.replay").entered();
        // The receipt's one computed field is the device's claim. The final
        // relation check below binds it, as it binds every round.
        let device_claim = (run.records.computed.first().copied()).ok_or(ImageError::Replay(0))?;
        let wire: Vec<F128> = (run.records.rounds.iter())
            .flat_map(|message| message.compressed.iter().copied())
            .collect();
        let reduced = replay_stream(
            &self.device,
            transcript,
            &mut values,
            &run,
            &wire,
            |slot, _| {
                (slot == claim_slot)
                    .then_some(device_claim)
                    .ok_or(Failure::UnsetValue)
            },
            out,
        )
        .map_err(|mismatch| ImageError::Replay(mismatch.0.op_index))?
        .ok_or(ImageError::Relation)?;
        let read = |slot| {
            values
                .read_field(slot)
                .map_err(|kind| ImageError::Host { op_index: 0, kind })
        };
        let (ram_initial_image, coefficient) = (read(claim_slot)?, read(coefficient_slot)?);
        let point = reduced.point;
        let (low, row_point) = point.split_at_checked(2).ok_or(ImageError::Relation)?;
        if point.len() != geometry.log_words() {
            return Err(ImageError::Relation);
        }
        let factors: Vec<F128> = host_factors(row_point, geometry.column_split())
            .into_iter()
            .map(F128::from_raw)
            .collect();
        let columns = tracing::info_span!("cuda.memory.image.columns")
            .in_scope(|| driver.columns(&factors))?;
        let relation = &admitted.relation;
        let shift = shift_eq(relation.a_ram(), relation.start(), &point)?;
        let lifted: F128 = word_weights(low, relation.r_bit())?
            .iter()
            .zip(&columns)
            .map(|(weight, column)| *weight * *column)
            .sum();
        if reduced.value != coefficient * shift * lifted {
            return Err(ImageError::Relation);
        }
        let mut absorbed = Values::new(
            vec![None; self.schedule.slot_counts().0 as usize],
            Vec::new(),
        );
        let _ = run_host_transcript_stream(
            &self.outputs,
            transcript,
            &mut absorbed,
            &mut Columns(columns.iter()),
            out,
        )
        .map_err(|error: RunError| ImageError::Host {
            op_index: error.op_index,
            kind: error.kind,
        })?;
        let proof = ImageBatchProof {
            ram_initial_image,
            batch: BatchProof {
                rounds: CompressedSumcheckProof {
                    round_polynomials: (run.records.rounds.iter())
                        .map(|message| CompressedPoly::new(message.compressed.clone()))
                        .collect(),
                    pow_nonces: run.records.nonces.iter().flatten().copied().collect(),
                },
                values: StaticColumns(columns.to_vec()),
            },
        };
        let output = verify::finish(
            transcript,
            ram_initial_image,
            admitted.points,
            MemoryImageBatchOutputClaims {
                image_init_eval: ImageInitEvalOutputClaims {
                    columns: columns.to_vec(),
                },
            },
            MemoryImageBatchOutputPoints {
                image_init_eval: ImageInitEvalOutputClaims {
                    columns: vec![point],
                },
            },
        )?;
        Ok((proof, output))
    }
}

/// Answers the output absorbs with the device's columns in order.
struct Columns<'a>(Iter<'a, F128>);

impl OpSink for Columns<'_> {
    fn round_message(&mut self, _: u32, _: ProducerInputs<'_>) -> Result<RoundMessage, Failure> {
        Err(Failure::Sink)
    }

    fn computed_field(&mut self, _: u32, _: ProducerInputs<'_>) -> Result<F128, Failure> {
        self.0.next().copied().ok_or(Failure::Sink)
    }
}

/// The schedule of batch `memory.image` as the CPU prover absorbs it: the
/// claim privately, the columns publicly.
fn schedule(batch: &MemoryImageBatchSumchecks<F128>) -> Result<Schedule, ScheduleError> {
    let inputs = verify::input_claims(F128::zero());
    let tag = protocol_tag(b"memory.image geometry");
    let challenges = batch
        .draw_challenges(&mut ProverState::<LaneKeccak>::new_with_seed(
            &tag.into(),
            &0_u64,
            [0; 32],
        ))
        .map_err(|_| shape_error())?;
    let degrees = batch.degree_schedule().map_err(|_| shape_error())?;
    let channels = ClaimChannels {
        inputs: Channel::Private,
        outputs: Channel::Public,
    };
    extract(
        ClaimRecorder::default(),
        channels,
        &degrees,
        &[F128::zero(); LANES],
        |recorder, tape| {
            batch
                .begin_batch(&inputs, &challenges, recorder, tape)
                .map(|(head, _)| head)
        },
    )
    .map_err(|error| ScheduleError::Op {
        op_index: error.op_index,
        kind: error.kind,
    })
}

/// The slots after the last one `op` writes or reads.
fn slot_end(op: &Op) -> u32 {
    match *op {
        Op::Absorb { values, .. } | Op::Squeeze { into: values } => values.start + values.len,
        Op::SqueezeIndices { count, into, .. } => into + count,
        _ => 0,
    }
}

/// Splits the batch's schedule into its device part (the claim absorb, the
/// coefficient squeeze and the `m` rounds through the last round challenge)
/// and its 256 column absorbs. The device part absorbs the claim as a
/// computed field, which the device writes, and keeps only the slots it
/// uses, so its receipt holds no column slots.
fn split(schedule: &Schedule, m: usize) -> Result<[Schedule; 2], ScheduleError> {
    let ops = schedule.ops();
    let claim = schedule.batch_claim().ok_or_else(shape_error)?;
    let first = ops
        .iter()
        .position(|op| matches!(op, Op::AbsorbRound { .. }))
        .ok_or_else(shape_error)?;
    let last = ops
        .iter()
        .rposition(|op| matches!(op, Op::Squeeze { .. }))
        .ok_or_else(shape_error)?;
    let (device, outputs) = ops.split_at(last + 1);
    let head = match device.get(..first) {
        Some(
            &[Op::Absorb {
                channel,
                values,
                source: FieldSource::Slots,
            }, Op::Squeeze { into }],
        ) if values == claim.inputs && values.len == 1 && into == claim.coefficients => [
            Op::Absorb {
                channel,
                values,
                source: FieldSource::Computed,
            },
            Op::Squeeze { into },
        ],
        _ => return Err(shape_error()),
    };
    let round_count = device
        .iter()
        .filter(|op| matches!(op, Op::AbsorbRound { .. }))
        .count();
    let columns = outputs.iter().try_fold(0, |sum, op| match op {
        Op::Absorb {
            values,
            source: FieldSource::Computed,
            ..
        } => Some(sum + values.len as usize),
        _ => None,
    });
    if round_count != m || columns != Some(LANES) {
        return Err(shape_error());
    }
    let (fields, digests, nonces) = schedule.slot_counts();
    let used = device.iter().map(slot_end).max().unwrap_or(0);
    let build = |ops: &mut dyn Iterator<Item = &Op>, fields, claim| {
        let mut builder = Schedule::builder(fields, digests, nonces);
        for op in ops {
            builder.push(*op)?;
        }
        builder.build(claim)
    };
    let error = |error: RunError| ScheduleError::Op {
        op_index: error.op_index,
        kind: error.kind,
    };
    Ok([
        build(&mut head.iter().chain(&device[first..]), used, Some(claim)).map_err(error)?,
        build(&mut outputs.iter(), fields, None).map_err(error)?,
    ])
}

/// Proves batch `memory.image` through a driver that `open` uploads for an
/// admitted batch, and returns whether it did. The batch runs on the CPU,
/// leaving the transcript untouched until then, without a declared layout,
/// a staged image of the proof's program, a transcript the device can
/// continue, or a batch the layout holds.
#[expect(clippy::too_many_arguments, reason = "the backend method's arguments")]
pub(crate) fn prove_image<'l, S, T, D, I>(
    layout: Option<&'l ImageLayout>,
    staged: Option<&StagedImage>,
    checked: &CheckedInputs<'_, S>,
    kernels: &mut CpuKernels<'_, D>,
    witness: BinaryWitnessView<'_>,
    (transcript, out): (&mut T, &mut WireOutput),
    slots: &RouterSlotsBatchOutput,
    read: &MemoryReadBatchOutput,
    allow_host: impl FnOnce() -> Result<(), BinaryJoltProverError>,
    open: impl FnOnce(&'l ImageLayout, &StagedImage, u64) -> Result<I, ImageError>,
) -> Result<(Output, bool), BinaryJoltProverError>
where
    S: BitsCommitmentScheme,
    T: PreparedTranscript,
    D: DigitWord,
    I: ImageDriver,
{
    let device = |error: ImageError| BinaryJoltProverError::Device(Box::new(error));
    let admitted = {
        let _span = tracing::info_span!("cuda.memory.image.admit").entered();
        let duplex = tracing::info_span!("cuda.memory.image.admit.device_duplex")
            .in_scope(|| transcript.device_duplex())
            .map_err(|error| BinaryJoltProverError::Device(Box::new(error)))?;
        match (layout, staged, duplex) {
            (Some(layout), Some(staged), Some(_)) => {
                let holds = tracing::info_span!("cuda.memory.image.admit.staged_holds")
                    .in_scope(|| staged.holds(checked) && staged.geometry == layout.geometry());
                if holds {
                    layout
                        .admit(checked, slots, read)
                        .map_err(device)?
                        .map(|admitted| (layout, staged, admitted))
                } else {
                    None
                }
            }
            _ => None,
        }
    };
    let Some((layout, staged, admitted)) = admitted else {
        allow_host()?;
        let _span = tracing::info_span!("cuda.memory.image.cpu").entered();
        let proved = CpuBackend.memory_image_stream(
            checked,
            kernels,
            witness,
            (transcript, out),
            slots,
            read,
        )?;
        return Ok((proved, false));
    };
    layout
        .run_device(
            admitted,
            transcript.integer_prover_transcript(),
            out,
            |offset| open(layout, staged, offset),
        )
        .map(|(_, output)| (output, true))
        .map_err(device)
}

impl ImageLayout {
    fn run_device<I: ImageDriver>(
        &self,
        admitted: Admitted,
        transcript: &mut ProverState<LaneKeccak>,
        out: &mut WireOutput,
        open: impl FnOnce(u64) -> Result<I, ImageError>,
    ) -> Result<(ImageBatchProof, Output), ImageError> {
        let mut driver =
            tracing::info_span!("cuda.memory.image.upload").in_scope(|| open(admitted.offset))?;
        let proved = self.run(admitted, &mut driver, transcript, out);
        tracing::info_span!("cuda.memory.image.drop").in_scope(|| drop(driver));
        proved
    }
}

/// The CUDA driver: the batch's resident tables and its prepared round schedule.
pub(crate) struct OnDevice<'a> {
    image: DeviceImage<'a>,
    prepared: PreparedSchedule<'a>,
}

impl<'a> OnDevice<'a> {
    pub(crate) fn open(
        ctx: &'a ProofContext,
        layout: &'a ImageLayout,
        staged: &StagedImage,
        offset: u64,
    ) -> Result<Self, ImageError> {
        let face = match &staged.source {
            ImageSource::Whir(rows, _) => rows.borrow_image(ctx, staged.digest)?,
            ImageSource::Standalone(_) => None,
        };
        let image = match face {
            Some(face) => DeviceImage::borrow(ctx, &layout.tables, &face, offset)?,
            None => DeviceImage::upload(ctx, &layout.tables, staged.words(), offset)?,
        };
        Ok(Self {
            image,
            prepared: layout.lowered.prepare(ctx)?,
        })
    }
}

impl ImageDriver for OnDevice<'_> {
    fn prepare(&mut self, factors: &[F128]) -> Result<(), ImageError> {
        Ok(self.image.prepare(factors)?)
    }

    fn rounds(
        &mut self,
        start: &EndState,
        values: &Values,
        _: &ProverState<LaneKeccak>,
    ) -> Result<Run, ImageError> {
        Ok(self
            .prepared
            .run(start, values, &self.image.rounds(), TailMode::Auto)?)
    }

    fn columns(&mut self, factors: &[F128]) -> Result<[F128; LANES], ImageError> {
        Ok(self.image.columns(factors)?)
    }
}

#[cfg(all(test, feature = "cuda"))]
mod tests;
