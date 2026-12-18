//! Batch `spartan.outer` on a session's arena. A lane-only batch replays its
//! receipt through [`replay_outer`]. Placed members and products use the device
//! schedule. Other hosted members run through [`HostedRecorder`].

mod hosted;
mod resident;
pub(crate) mod sparse;

use std::sync::Arc;

use binary_jolt_arith::bytecode::BytecodeRow;
use binary_jolt_arith::rows::LaneValues as LaneWords;
use binary_jolt_arith::Layout;
use binary_jolt_kernels::outer::lane_rows::{LaneSplit, LaneSplitError};
use binary_jolt_prover::error::BinaryJoltProverError;
use binary_jolt_prover::recorder::ClaimRecorder;
use binary_jolt_prover::stages::hosted::{HostedOutcome, HostedProver, HostedRecorder};
use binary_jolt_transcript::schedule::{
    extract, Channel, ClaimChannels, EndState, Failure, Output as WireOutput, Run, Schedule, Values,
};
use binary_jolt_transcript::LaneKeccak;
use binary_jolt_verifier::proof::BatchProof;
use binary_jolt_verifier::stages::spartan::lane::verify::{expand, LaneValues};
use binary_jolt_verifier::stages::spartan::lane::{
    Output, SpartanLaneBatchChallenges, SpartanLaneBatchInputClaims, SpartanLaneBatchOutputPoints,
    SpartanLaneBatchSumchecks, SpartanOuterOutputClaims, LANE_ROW_VARIABLES,
};
use jolt_field::{One, Zero, F128};
use jolt_poly::CompressedPoly;
use jolt_sumcheck::{CompressedSumcheckProof, SumcheckError};
use jolt_transcript::{protocol_tag, ProverState};
use thiserror::Error;

use self::hosted::Layout as HostedLayout;
pub(crate) use self::hosted::ResidentOuterAdapter;
use self::resident::{Buffers, Descriptor};
use self::sparse::{JointBatch, SparseWriter};
use crate::device::schedule::outer::{
    bank_fields, replay_outer, row_fields, FoldedOuter, OuterPlan, OuterTables, RowPatches,
    RowTables, ROW_PATCH_FIELDS, SCRATCH_FIELDS,
};
use crate::device::schedule::router_slots::CrossingMaps;
use crate::device::schedule::{ScheduleError, SchedulePlan, TailMode};
use crate::device::whir;
use crate::device::{
    DeviceTable, ExpandedTrace, GpuError, PlanError, ProofContext, Shape, StreamInputs, TableId,
    OUTER,
};

const OUTPUTS: usize = 3;

#[derive(Debug)]
pub(crate) struct ResidentOuterLayout {
    descriptor: TableId<F128>,
    descriptor_fields: usize,
    status: TableId<F128>,
}

impl ResidentOuterLayout {
    pub(crate) fn declare(shape: &mut Shape, bytecode_rows: usize) -> Result<Self, PlanError> {
        let descriptor_fields = Descriptor::capacity(bytecode_rows)
            .ok_or(PlanError::Overflow)?
            .div_ceil(2);
        let live = if shape.requires_device() {
            0..=u32::MAX
        } else {
            OUTER..=OUTER
        };
        let descriptor = shape.table(descriptor_fields, live)?;
        let status = shape.table(1, OUTER..=OUTER)?;
        Ok(Self {
            descriptor,
            descriptor_fields,
            status,
        })
    }

    pub(crate) fn bytes(&self) -> u64 {
        (self.descriptor_fields as u64 + 1).saturating_mul(size_of::<F128>() as u64)
    }
}

pub(super) struct ResidentOuter<'a> {
    pub(super) required: bool,
    pub(super) stream: Option<&'a StreamInputs>,
    pub(super) trace: &'a ExpandedTrace,
    pub(super) planned: &'a ResidentOuterLayout,
    pub(super) layout: &'a Layout,
    pub(super) bytecode: &'a [BytecodeRow],
    pub(super) crossings: Option<(CrossingMaps, u64)>,
}

pub(super) fn prepare_descriptor(cache: &StreamInputs, layout: &Layout, bytecode: &[BytecodeRow]) {
    if let Ok(origin) = cache.origin(layout, bytecode) {
        let _ = cache.prepared(&origin, || descriptor(layout, bytecode));
    }
}

fn descriptor(layout: &Layout, bytecode: &[BytecodeRow]) -> Option<Descriptor> {
    tracing::info_span!(
        "cuda.outer.resident.descriptor",
        bytecode_rows = bytecode.len() as u64
    )
    .in_scope(|| Descriptor::new(layout, bytecode))
}

impl ResidentOuter<'_> {
    #[expect(
        unsafe_code,
        reason = "launch over leased tables and admission of device flags"
    )]
    fn prepare(
        self,
        ctx: &ProofContext,
        cycles: usize,
        words: &DeviceTable<F128>,
        [flag_id, patch_id]: [TableId<F128>; 2],
        (flag_fields, patch_capacity): (usize, usize),
    ) -> Result<Option<(RowPatches, usize)>, OuterError> {
        if !cfg!(feature = "cuda") {
            return Ok(None);
        }
        let _span = tracing::info_span!("cuda.outer.resident").entered();
        let plan = &ctx.device().plan;
        let Some(rows) = self
            .trace
            .rows()
            .filter(|rows| rows.claim.belongs_to(ctx.whir_workspace()))
        else {
            return Ok(None);
        };
        let Some(offset) = whir::rows_offset(plan, rows.claim.rows()) else {
            return Ok(None);
        };
        let Some(address) = (ctx.device().arena.addr() as u64).checked_add(offset) else {
            return Err(OuterError::Relation);
        };
        let trace_words = if self.layout.configuration().zicclsm() {
            if self.crossings.is_none() {
                return Ok(None);
            }
            8
        } else {
            6
        };
        if rows.origin.layout != *self.layout
            || rows.native < cycles
            || self.trace.index().len() < cycles
            || self.trace.words().len() != trace_words
            || self.trace.words().iter().any(|table| table.len() < cycles)
            || u32::try_from(cycles).is_err()
            || words.len() < cycles + cycles.div_ceil(2)
        {
            return Err(OuterError::Relation);
        }
        let build = || descriptor(self.layout, self.bytecode);
        let descriptor = match self.stream {
            Some(cache) => cache.prepared(&rows.origin, build),
            None => build().map(Arc::new),
        };
        let Some(descriptor) = descriptor else {
            return Ok(None);
        };
        let cycles = self
            .trace
            .repeated_inputs()
            .and_then(|suffix| descriptor.zero_suffix(suffix))
            .map_or(cycles, |prefix| prefix.min(cycles));
        let patch_capacity = patch_capacity.min(cycles);
        let fields = descriptor.words().len().div_ceil(2);
        if fields > self.planned.descriptor_fields {
            return Ok(None);
        }
        let (input, status) = {
            let _span = tracing::info_span!("cuda.outer.resident.upload").entered();
            let upload = |id| {
                let input = ctx.reserve(id, fields)?;
                ctx.stage_table(&input, descriptor.words())?;
                Ok::<_, GpuError>(input)
            };
            let id = self.planned.descriptor;
            let input = match self.stream {
                Some(cache) => cache.fields(ctx, id, fields, descriptor.words())?,
                None => upload(id)?,
            };
            let status = ctx.reserve(self.planned.status, 1)?;
            (input, status)
        };
        let flags = ctx.reserve(flag_id, flag_fields)?;
        let fields = patch_capacity
            .checked_mul(ROW_PATCH_FIELDS)
            .ok_or(OuterError::Relation)?;
        let patches = ctx.reserve(patch_id, fields)?;
        let mut trace = [0; 8];
        for (address, table) in trace.iter_mut().zip(self.trace.words()) {
            *address = table.device().addr() as u64;
        }
        let mut args = descriptor.args(
            Buffers {
                rows: address,
                trace,
                index: self.trace.index().device().addr() as u64,
                descriptor: input.device().addr() as u64,
                words: words.device().addr() as u64,
                flags: flags.device().addr() as u64,
                status: status.device().addr() as u64,
                patches: patches.device().addr() as u64,
            },
            cycles,
            patch_capacity,
        );
        let crossing_leases = if let Some((ref maps, expected_invocation)) = self.crossings {
            args.bind_crossing_maps(ctx, maps, self.trace, expected_invocation)?
        } else {
            Vec::new()
        };
        {
            let _span =
                tracing::info_span!("cuda.outer.resident.submit", cycles = cycles as u64).entered();
            ctx.launch(
                "bj_outer_resident",
                [&input, words, &flags, &status, &patches]
                    .into_iter()
                    .chain(&crossing_leases),
                |stream| {
                    // SAFETY: the expanded columns, committed rows, and crossing
                    // bitmap/fault tables stay leased here. The planned outer
                    // tables hold the descriptor, outputs and status.
                    unsafe { resident::launch(&args, stream) }
                },
            )?;
        }
        let receipt =
            tracing::info_span!("cuda.outer.resident.status").in_scope(|| status.to_host())?;
        let count = resident::count(&receipt).ok_or(OuterError::Relation)?;
        if count > patch_capacity {
            return Ok(None);
        }
        // SAFETY: the receipt waits for patch emission. Tile and block offsets
        // plus in-block ranks enumerate the flagged cycles exactly once.
        let patches = unsafe { RowPatches::on_device(flags, patches, cycles, count) }?;
        Ok(Some((patches, cycles)))
    }
}

/// A device outer run that failed after it may have advanced the transcript.
#[derive(Debug, Error)]
pub(crate) enum OuterError {
    #[error(transparent)]
    Schedule(#[from] ScheduleError),
    #[error(transparent)]
    Sumcheck(#[from] SumcheckError<F128>),
    #[error(transparent)]
    Gpu(#[from] GpuError),
    #[error("the device receipt fails replay at schedule op {0}")]
    Replay(usize),
    #[error("the replayed claim differs from the device's output claims")]
    Relation,
    #[error(transparent)]
    Lane(Box<BinaryJoltProverError>),
}

/// The folded `spartan.outer` tables and schedule that a [`Shape`] declares.
#[derive(Debug)]
pub(crate) struct OuterLayout {
    log_t: usize,
    patches: usize,
    schedule: Schedule,
    plan: OuterPlan,
    lowered: SchedulePlan,
    /// Banks `a` then `b`, at [`bank_fields`] per column: half and a quarter
    /// of the cycles, so no full-length F128 column is ever planned.
    banks: [TableId<F128>; 6],
    /// `tau`, the cycle equality table, the scratch, the packed words, the
    /// flags, the patches and the row equality table.
    inputs: [TableId<F128>; 7],
    hosted: HostedLayout,
    /// The fields of every table above, banks first.
    #[cfg(any(test, feature = "test-utils"))]
    fields: usize,
}

impl OuterLayout {
    pub(crate) fn declare(
        shape: &mut Shape,
        log_t: usize,
        patches: usize,
    ) -> Result<Self, ScheduleError> {
        let shape_error = || ScheduleError::Op {
            op_index: 0,
            kind: Failure::TableShape,
        };
        let geometry = SpartanLaneBatchSumchecks::for_geometry(log_t).map_err(|_| shape_error())?;
        let tag = protocol_tag(b"spartan.outer geometry");
        let challenges = geometry
            .draw_challenges(&mut ProverState::<LaneKeccak>::new_with_seed(
                &tag.into(),
                &0_u64,
                [0; 32],
            ))
            .map_err(|_| shape_error())?;
        let schedule = schedule(&geometry, &challenges)?;
        let plan = OuterPlan::new(&schedule, log_t)?;
        let zero = vec![F128::zero(); LANE_ROW_VARIABLES + log_t];
        let eq = plan.cycle_equality(&zero).ok_or_else(shape_error)?.0.len();
        let row_eq = plan.row_equality(&zero).ok_or_else(shape_error)?.0.len();
        let [_, words, flags, patch] = row_fields(log_t, patches).ok_or_else(shape_error)?;
        let [a, b] = bank_fields(log_t).ok_or_else(shape_error)?;
        let lens = [a, a, a, b, b, b];
        let inputs = [zero.len(), eq, SCRATCH_FIELDS, words, flags, patch, row_eq];
        let hosted = HostedLayout::declare(shape, zero.len())?;
        let _fields = (lens.iter().chain(&inputs))
            .try_fold(hosted.fields(), |sum, &len| sum.checked_add(len))
            .ok_or_else(shape_error)?;
        let mut table = |len: usize| shape.table::<F128>(len, OUTER..=OUTER);
        let banks = lens.map(&mut table);
        let banks = [
            banks[0]?, banks[1]?, banks[2]?, banks[3]?, banks[4]?, banks[5]?,
        ];
        let inputs = inputs.map(&mut table);
        let lowered = SchedulePlan::new(shape, schedule.clone())?;
        Ok(Self {
            log_t,
            patches,
            schedule,
            plan,
            lowered,
            hosted,
            banks,
            inputs: [
                inputs[0]?, inputs[1]?, inputs[2]?, inputs[3]?, inputs[4]?, inputs[5]?, inputs[6]?,
            ],
            #[cfg(any(test, feature = "test-utils"))]
            fields: _fields,
        })
    }

    /// The bytes of the folded tables, which are all live together at OUTER.
    #[cfg(any(test, feature = "test-utils"))]
    pub(crate) fn bytes(&self) -> u64 {
        (self.fields as u64).saturating_mul(size_of::<F128>() as u64)
    }

    pub(super) fn holds(
        &self,
        batch: &SpartanLaneBatchSumchecks<F128>,
        challenges: &SpartanLaneBatchChallenges<F128>,
        cycles: usize,
    ) -> Result<bool, OuterError> {
        Ok(
            batch.spartan_outer.tau().len() == LANE_ROW_VARIABLES + self.log_t
                && cycles == 1_usize << self.log_t
                && schedule(batch, challenges)? == self.schedule,
        )
    }

    /// Proves batch `spartan.outer` after its draws on `ctx`, advancing
    /// `transcript` past the batch. `lane(cycle)` reads the lane of each of
    /// `cycles` cycles; the regular cycles' words go straight into the pinned
    /// upload slots while the copy engine sends the slot before. Returns `None`
    /// without touching the transcript when this layout does not hold the
    /// batch or its lanes.
    #[expect(
        clippy::too_many_arguments,
        reason = "the resident lane and hosted members share one transcript"
    )]
    pub(super) fn prove(
        &self,
        ctx: &ProofContext,
        batch: &SpartanLaneBatchSumchecks<F128>,
        challenges: &SpartanLaneBatchChallenges<F128>,
        (cycles, lane): (
            usize,
            impl Fn(usize) -> Result<LaneWords, BinaryJoltProverError> + Sync,
        ),
        transcript: &mut ProverState<LaneKeccak>,
        resident: Option<ResidentOuter<'_>>,
        members: &mut Vec<Box<dyn HostedProver>>,
        sparse: Option<SparseWriter<'_>>,
        products: Option<&JointBatch>,
        out: &mut WireOutput,
    ) -> Result<Option<DeviceOuterProof>, OuterError> {
        let tau = batch.spartan_outer.tau();
        let held = {
            let _span = tracing::info_span!("cuda.outer.schedule").entered();
            self.holds(batch, challenges, cycles)?
        };
        let eq_span = tracing::info_span!("cuda.outer.eq_prep").entered();
        let (Some((eq, windows)), Some((row_eq, window)), true) = (
            self.plan.cycle_equality(tau),
            self.plan.row_equality(tau),
            held,
        ) else {
            return Ok(None);
        };
        drop(eq_span);
        let [tau_id, eq_id, scratch_id, words_id, flags_id, patch_id, row_eq_id] = self.inputs;
        let [_, word_fields, flag_fields, _] =
            row_fields(self.log_t, 0).ok_or(OuterError::Relation)?;
        let required = sparse.is_some() || resident.as_ref().is_some_and(|input| input.required);
        let patches = resident
            .map(|resident| {
                // Crossing counts in the suffix are uncertified and bind the full cycle log.
                let full_cycles = required
                    || resident.layout.configuration().zicclsm()
                    || resident.crossings.is_some();
                let suffix = resident.trace.constant_suffix().filter(|_| !full_cycles);
                let active = suffix.map_or(Ok::<_, OuterError>(cycles), |first| {
                    let values = lane(first).map_err(|error| OuterError::Lane(Box::new(error)))?;
                    let zero = [&values.a, &values.b, &values.c]
                        .into_iter()
                        .flatten()
                        .all(|&word| word == 0);
                    Ok(if zero { first } else { cycles })
                })?;
                // The resident producer uses the third word per cycle for its scan.
                let words = ctx.reserve(words_id, word_fields)?;
                let patches = resident.prepare(
                    ctx,
                    active,
                    &words,
                    [flags_id, patch_id],
                    (flag_fields, self.patches.min(active)),
                )?;
                Ok::<_, OuterError>(patches.map(|(patches, prefix)| (words, patches, prefix)))
            })
            .transpose()?
            .flatten();
        let used_resident = patches.is_some();
        let (words, patches, active) = if let Some(prepared) = patches {
            prepared
        } else {
            if required {
                return Ok(None);
            }
            let _span = tracing::info_span!("cuda.outer.split").entered();
            let words = ctx.reserve(words_id, word_fields)?;
            let mut flags = vec![0_u8; cycles];
            let mut irregular = Vec::new();
            // The lane words `[A, B′, C″]` of a cycle, two to a field low first,
            // are the bytes of the words in cycle order, so each slot takes the
            // split's output as it is.
            ctx.stage_with(&words, cycles, |first, slot: &mut [[u64; 3]]| {
                let flags =
                    (flags.get_mut(first..first + slot.len())).ok_or(OuterError::Relation)?;
                let rows =
                    LaneSplit::split_into(first, slot, flags, &lane).map_err(
                        |error| match error {
                            LaneSplitError::Range { .. } => OuterError::Relation,
                            LaneSplitError::Lane(error) => OuterError::Lane(Box::new(error)),
                        },
                    )?;
                irregular.extend(rows);
                Ok::<_, OuterError>(())
            })?;
            if irregular.len() > self.patches {
                return Ok(None);
            }
            (
                words,
                RowPatches::upload(ctx, [flags_id, patch_id], &flags, &irregular)?,
                cycles,
            )
        };
        let upload_span = tracing::info_span!("cuda.outer.upload").entered();
        let upload = |id, values: &[F128]| DeviceTable::from_host(ctx, id, values);
        let [a, b] = bank_fields(active.ilog2() as usize).ok_or(OuterError::Relation)?;
        let lens = [a, a, a, b, b, b];
        let banks = std::array::from_fn::<_, 6, _>(|k| ctx.reserve(self.banks[k], lens[k]));
        let [a0, a1, a2, b0, b1, b2] = banks;
        let [a0, a1, a2, b0, b1, b2] = [a0?, a1?, a2?, b0?, b1?, b2?];
        let (tau_table, eq) = (upload(tau_id, tau)?, upload(eq_id, &eq)?);
        let scratch = upload(scratch_id, &vec![F128::zero(); SCRATCH_FIELDS])?;
        let row_eq = upload(row_eq_id, &row_eq)?;
        let tables = OuterTables {
            a: [&a0, &a1, &a2],
            b: [&b0, &b1, &b2],
            tau: &tau_table,
            eq: &eq,
            scratch: &scratch,
        };
        let rows = RowTables {
            words: &words,
            patches: &patches,
            eq: &row_eq,
            window,
        };
        let producer = FoldedOuter::with_rows_prefix(&self.plan, tables, windows, rows, active)?;
        drop(upload_span);
        let products = match products {
            Some(plan) if sparse.is_none() && plan.lower_hosted(ctx, members)? => None,
            other => other,
        };
        if let Some(joint) = sparse.as_ref().map(SparseWriter::joint).or(products) {
            return joint
                .prove(
                    ctx,
                    (&producer, used_resident),
                    sparse,
                    std::mem::take(members),
                    batch,
                    challenges,
                    transcript,
                    out,
                )
                .map(Some);
        }
        if !members.is_empty() {
            let _span = tracing::info_span!("cuda.outer.run").entered();
            return self
                .hosted
                .prove(
                    ctx,
                    &producer,
                    batch,
                    challenges,
                    transcript,
                    std::mem::take(members),
                    used_resident,
                    out,
                )
                .map(Some);
        }
        let values = self.values().ok_or(OuterError::Relation)?;
        let start = EndState::capture(transcript)
            .map_err(|kind| ScheduleError::Op { op_index: 0, kind })?;
        let run = {
            let _span = tracing::info_span!("cuda.outer.run").entered();
            let prepared = self.lowered.prepare(ctx)?;
            prepared.run(&start, &values, &producer, TailMode::Auto)?
        };
        let _span = tracing::info_span!("cuda.outer.replay").entered();
        finish_and_replay(self, &values, &run, tau, transcript, out).map(|proof| {
            Some(DeviceOuterProof {
                proof,
                outcomes: Vec::new(),
                used_resident,
            })
        })
    }
}

pub(super) struct DeviceOuterProof {
    pub(super) proof: (BatchProof<LaneValues>, Output),
    pub(super) used_resident: bool,
    pub(super) outcomes: Vec<HostedOutcome>,
}

impl OuterLayout {
    /// The schedule's values: the batch's input claim, which is zero.
    fn values(&self) -> Option<Values> {
        let mut fields = vec![None; self.schedule.slot_counts().0 as usize];
        let input = self.schedule.batch_claim()?.inputs.start;
        *fields.get_mut(input as usize)? = Some(F128::zero());
        let mut values = Values::new(fields, Vec::new());
        values
            .mark_derived(self.schedule.batch_claim()?.inputs)
            .ok()?;
        Some(values)
    }
}

/// The schedule of batch `spartan.outer` as the CPU prover absorbs it.
fn schedule(
    batch: &SpartanLaneBatchSumchecks<F128>,
    challenges: &SpartanLaneBatchChallenges<F128>,
) -> Result<Schedule, ScheduleError> {
    let inputs = SpartanLaneBatchInputClaims {
        spartan_outer: Default::default(),
    };
    let channels = ClaimChannels {
        inputs: Channel::Private,
        outputs: Channel::Public,
    };
    let degrees = batch.degree_schedule().map_err(|_| ScheduleError::Op {
        op_index: 0,
        kind: Failure::TableShape,
    })?;
    let recorder = HostedRecorder::new(ClaimRecorder::default(), Vec::new());
    extract(
        recorder,
        channels,
        &degrees,
        &[F128::one(); OUTPUTS],
        |rec, tape| {
            batch
                .begin_batch(&inputs, challenges, rec, tape)
                .map(|(head, _)| head)
        },
    )
    .map_err(|error| ScheduleError::Op {
        op_index: error.op_index,
        kind: error.kind,
    })
}

/// Replays `run` into `transcript`, checks the reduced claim against the output
/// claims, and returns the batch's wire and output.
fn finish_and_replay(
    layout: &OuterLayout,
    values: &Values,
    run: &Run,
    tau: &[F128],
    transcript: &mut ProverState<LaneKeccak>,
    out: &mut WireOutput,
) -> Result<(BatchProof<LaneValues>, Output), OuterError> {
    let rounds = &run.records.rounds;
    let wire: Vec<_> = rounds.iter().flat_map(|m| m.compressed.clone()).collect();
    let outputs: [F128; OUTPUTS] = run
        .records
        .computed
        .clone()
        .try_into()
        .map_err(|_| OuterError::Relation)?;
    let reduced = replay_outer(
        &layout.plan,
        &layout.schedule,
        transcript,
        &mut values.clone(),
        run,
        (&wire, &outputs),
        out,
    )
    .map_err(|mismatch| OuterError::Replay(mismatch.0.op_index))?
    .ok_or(OuterError::Relation)?;
    let eq: F128 = (tau.iter().zip(&reduced.point))
        .map(|(t, r)| F128::one() + *t + *r)
        .product();
    let [az, bz, cz] = outputs;
    let coefficient = run.records.squeezed.first().ok_or(OuterError::Relation)?;
    if reduced.point.len() != tau.len() || reduced.value != *coefficient * eq * (az * bz + cz) {
        return Err(OuterError::Relation);
    }
    let values = SpartanOuterOutputClaims { az, bz, cz };
    let point = reduced.point;
    let proof = BatchProof {
        rounds: CompressedSumcheckProof {
            round_polynomials: (rounds.iter())
                .map(|m| CompressedPoly::new(m.compressed.clone()))
                .collect(),
            pow_nonces: run.records.nonces.iter().flatten().copied().collect(),
        },
        values: values.clone(),
    };
    let output = Output {
        claims: expand(&values),
        points: SpartanLaneBatchOutputPoints {
            spartan_outer: SpartanOuterOutputClaims {
                az: point.clone(),
                bz: point.clone(),
                cz: point,
            },
        },
    };
    Ok((proof, output))
}

#[cfg(test)]
pub(super) mod tests;
