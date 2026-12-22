use std::error::Error;
use std::ops::{Range, RangeInclusive};

use binary_jolt_arith::{BitLinearMap, Layout};
use binary_jolt_kernels::source::layout::TraceLayout;
use binary_jolt_prover::error::BinaryJoltProverError;
use binary_jolt_prover::plane::{BinaryWitnessView, DigitWord};
use binary_jolt_prover::prover::CpuKernels;
use binary_jolt_prover::recorder::ClaimRecorder;
use binary_jolt_transcript::schedule::{
    extract, replay_filtered, Channel, ClaimChannels, EndState, ExtractionTranscript, Failure,
    FieldSource, Op, Output, ReducedClaim, Schedule, ScheduleRecorder, Values,
};
use binary_jolt_verifier::points::{equality_table, WordLift};
use binary_jolt_verifier::statement::FamilyDescriptor;
use binary_jolt_verifier::transcript::BinaryJoltTranscript;
use jolt_field::{Zero, F128};
use jolt_poly::CompressedPoly;
use jolt_sumcheck::{BatchPrelude, CompressedSumcheckProof, DegreeSchedule};
use tracing::Span;

use super::registers::{gf_capacity, PairLayout, PairSource};
use super::CudaSession;
use crate::device::schedule::ram::batch::{Batch, BoundMember};
use crate::device::schedule::ram::{RamTrace, MAX_POINT_BITS};
use crate::device::schedule::registers::{
    gather_operands, lift_inc, pack_operands, pack_paired_operands, INC_MAP_FIELDS,
};
use crate::device::schedule::ScheduleError;
use crate::device::{
    DeviceTable, ExpandedTrace, GpuError, ProofContext, Shape, StaticInput, TableId,
};

pub(super) fn shape_error() -> ScheduleError {
    ScheduleError::Op {
        op_index: 0,
        kind: Failure::TableShape,
    }
}

pub(super) fn device_error(error: impl Error + Send + Sync + 'static) -> BinaryJoltProverError {
    BinaryJoltProverError::Device(Box::new(error))
}

pub(super) fn capture<E>(
    degrees: &DegreeSchedule,
    outputs: usize,
    begin: impl FnOnce(
        &mut ScheduleRecorder<ClaimRecorder>,
        &mut ExtractionTranscript,
    ) -> Result<BatchPrelude<F128>, E>,
    head: &BatchPrelude<F128>,
) -> Result<(Schedule, Values), ScheduleError> {
    let schedule = extract(
        ClaimRecorder::default(),
        ClaimChannels {
            inputs: Channel::Private,
            outputs: Channel::Public,
        },
        degrees,
        &vec![F128::zero(); outputs],
        begin,
    )
    .map_err(|error| ScheduleError::Op {
        op_index: error.op_index,
        kind: error.kind,
    })?;
    let claim = schedule.batch_claim().ok_or_else(shape_error)?;
    let total = schedule.slot_counts().0 as usize;
    let mut slots = vec![None; total];
    let start = claim.inputs.start as usize;
    let len = claim.inputs.len as usize;
    let inputs = slots.get_mut(start..start + len).ok_or_else(shape_error)?;
    if inputs.len() != head.members.len() {
        return Err(shape_error());
    }
    for (slot, member) in inputs.iter_mut().zip(&head.members) {
        *slot = Some(member.input_claim);
    }
    let mut values = Values::new(slots, Vec::new());
    values
        .mark_derived(claim.inputs)
        .map_err(|_| shape_error())?;
    Ok((schedule, values))
}

type Receipt = (CompressedSumcheckProof<F128>, ReducedClaim, Vec<F128>);

pub(in crate::backend) fn run_batch(
    batch: &Batch,
    ctx: &ProofContext,
    (transcript, out, derived): (&mut BinaryJoltTranscript, &mut Output, Range<usize>),
    values: &mut Values,
    members: &[BoundMember<'_>],
    run_span: Span,
    replay_span: Span,
) -> Result<Receipt, BinaryJoltProverError> {
    let start = EndState::capture(transcript)
        .map_err(|kind| device_error(ScheduleError::Op { op_index: 0, kind }))?;
    let run = run_span
        .in_scope(|| batch.run(ctx, &start, values, members))
        .map_err(device_error)?;
    let _replay = replay_span.entered();
    let wire = run
        .records
        .rounds
        .iter()
        .flat_map(|round| round.compressed.iter().copied())
        .collect::<Vec<_>>();
    let slots = (batch.schedule().ops().iter())
        .filter_map(|op| match op {
            Op::Absorb {
                values,
                source: FieldSource::Computed,
                ..
            } => Some(values.start..values.start + values.len),
            _ => None,
        })
        .flatten();
    let mut computed = slots.zip(run.records.computed.iter().copied());
    let mut index = 0;
    let reduced = replay_filtered(
        batch.schedule(),
        transcript,
        values,
        &run,
        &wire,
        |slot, _| {
            let (at, value) = computed.next().ok_or(Failure::UnsetValue)?;
            (slot == at).then_some(value).ok_or(Failure::UnsetValue)
        },
        (out, |source, _| {
            if source != FieldSource::Computed {
                return false;
            }
            let send = !derived.contains(&index);
            index += 1;
            send
        }),
    )
    .map_err(|error| {
        device_error(ScheduleError::Op {
            op_index: error.0.op_index,
            kind: error.0.kind,
        })
    })?
    .ok_or_else(|| device_error(shape_error()))?;
    let proof = CompressedSumcheckProof {
        round_polynomials: run
            .records
            .rounds
            .into_iter()
            .map(|round| CompressedPoly::new(round.compressed))
            .collect(),
        pow_nonces: run.records.nonces.into_iter().flatten().collect(),
    };
    Ok((proof, reduced, run.records.computed))
}

#[derive(Debug)]
pub(super) struct SourceLayout {
    pair: Option<PairLayout>,
    operands: TableId<F128>,
    static_operands: TableId<F128>,
    inc: TableId<F128>,
    inc_map: TableId<F128>,
    trace: TableId<F128>,
    log_t: usize,
    ram_bits: usize,
    log_bytecode: usize,
}

pub(super) struct SourceTables {
    pub(super) pair: Option<PairSource>,
    pub(super) operands: DeviceTable<F128>,
    pub(super) inc: DeviceTable<F128>,
    pub(super) trace: RamTrace,
}

impl SourceLayout {
    pub(super) fn declare(
        shape: &mut Shape,
        layout: &Layout,
        capacity: Option<usize>,
        live: RangeInclusive<u32>,
    ) -> Result<Self, ScheduleError> {
        let ram_bits = layout.log_K_ram();
        let log_t = shape.log_t() as usize;
        if !(1..=32).contains(&log_t) || !(1..=MAX_POINT_BITS).contains(&ram_bits) {
            return Err(shape_error());
        }
        let cycles = 1_usize << log_t;
        let bytecode_capacity = 1_usize
            .checked_shl(layout.log_K_bytecode() as u32)
            .ok_or_else(shape_error)?;
        Ok(Self {
            pair: capacity
                .map(|cap| PairLayout::declare(shape, cap, live.clone()))
                .transpose()?,
            operands: shape.table(cycles.div_ceil(4), live.clone())?,
            static_operands: shape.static_input(
                StaticInput::Operands,
                bytecode_capacity.div_ceil(4),
                live.clone(),
            )?,
            inc: shape.table(cycles, live.clone())?,
            inc_map: shape.table(INC_MAP_FIELDS, live)?,
            trace: shape.declare_memory_trace()?,
            log_t,
            ram_bits,
            log_bytecode: layout.log_K_bytecode(),
        })
    }

    pub(super) fn capacity(&self) -> Option<usize> {
        self.pair.as_ref().map(PairLayout::capacity)
    }

    pub(super) fn holds(&self, families: &FamilyDescriptor) -> bool {
        let layout = families.layout();
        self.capacity() == gf_capacity(families)
            && self.ram_bits == layout.log_K_ram()
            && self.log_bytecode == layout.log_K_bytecode()
    }

    pub(super) fn prepare<D: DigitWord>(
        &self,
        session: &CudaSession<'_>,
        kernels: &CpuKernels<'_, D>,
        witness: BinaryWitnessView<'_>,
        r_bit: &[F128],
        expanded: Option<&ExpandedTrace>,
    ) -> Result<SourceTables, BinaryJoltProverError> {
        let ctx = session.context();
        let cycles = 1usize << self.log_t;
        if witness.cycle_count() > cycles {
            return Err(device_error(shape_error()));
        }
        if let Some(expanded) = expanded {
            let trace = expanded
                .ram_trace()
                .filter(|trace| {
                    trace.address_bits() == self.ram_bits && trace.log_t() == self.log_t
                })
                .ok_or_else(|| device_error(shape_error()))?;
            let raw = expanded
                .words()
                .get(TraceLayout::inc_word())
                .filter(|table| table.len() == cycles)
                .ok_or_else(|| device_error(shape_error()))?;
            let index = expanded.index();
            if index.len() != cycles || witness.cycle_count() != cycles {
                return Err(device_error(shape_error()));
            }
            let static_words = witness.bytecode().rows();
            let pack = || {
                pack_paired_operands(static_words.iter().map(|row| {
                    (
                        [row.rs1.into(), row.rs2.into(), row.rd.into()],
                        row.variant.is_some_and(|variant| variant.is_store()),
                        row.pair,
                    )
                }))
            };
            let statics = match expanded.rows().and_then(|rows| rows.stream.as_ref()) {
                Some(cache) => cache.source_fields(
                    ctx,
                    self.static_operands,
                    static_words.len().div_ceil(4),
                    static_words,
                    pack,
                ),
                None => upload(ctx, self.static_operands, &pack()),
            }
            .map_err(device_error)?;
            let map = self.inc_map(ctx, r_bit)?;
            let inc = lift_inc(ctx, raw, &map, self.inc).map_err(device_error)?;
            let pair = self
                .pair
                .as_ref()
                .map(|layout| layout.prepare(ctx, witness, map))
                .transpose()
                .map_err(device_error)?;
            let operands = gather_operands(
                ctx,
                index,
                &statics,
                static_words.len(),
                witness.cycle_count(),
                self.operands,
            )
            .map_err(device_error)?;
            return Ok(SourceTables {
                pair,
                operands,
                inc,
                trace: trace.clone(),
            });
        }
        if self.pair.is_some() {
            return Err(device_error(shape_error()));
        }
        session.allow_host("memory.source")?;
        let lift = WordLift::new(r_bit)?;
        let reader = kernels
            .session()
            .cycle_reader(witness)
            .map_err(device_error)?;
        let mut operands = Vec::with_capacity(cycles);
        let mut inc = Vec::with_capacity(cycles);
        let mut addresses = Vec::with_capacity(cycles);
        let mut stores = Vec::with_capacity(cycles);
        for cycle in 0..witness.cycle_count() {
            let parts = reader.parts(cycle)?;
            let store = parts.variant.is_store();
            let row = parts.fetched;
            operands.push(([row.rs1.into(), row.rs2.into(), row.rd.into()], store));
            inc.push(lift.evaluate(parts.sources.inc));
            addresses.push(parts.sources.ram_index);
            stores.push(store);
        }
        addresses.resize(cycles, 0);
        stores.resize(cycles, false);
        inc.resize(cycles, F128::zero());
        operands.resize(cycles, ([0; 3], false));
        Ok(SourceTables {
            pair: None,
            operands: upload(ctx, self.operands, &pack_operands(operands)).map_err(device_error)?,
            inc: upload(ctx, self.inc, &inc).map_err(device_error)?,
            trace: RamTrace::upload(
                ctx,
                self.trace,
                &addresses,
                &stores,
                self.ram_bits,
                self.log_t,
            )
            .map_err(device_error)?,
        })
    }

    // The admission audit reserves the destinations of the two CUDA-only
    // kernels. It can check the real source uploads and bind both G2 producers.
    #[cfg(all(test, not(feature = "cuda")))]
    pub(super) fn audit_registers<D: DigitWord>(
        &self,
        session: &CudaSession<'_>,
        kernels: &CpuKernels<'_, D>,
        witness: BinaryWitnessView<'_>,
        r_bit: &[F128],
    ) -> Result<SourceTables, BinaryJoltProverError> {
        let ctx = session.context();
        let cycles = 1usize << self.log_t;
        let map = self.inc_map(ctx, r_bit)?;
        let pair = self
            .pair
            .as_ref()
            .ok_or_else(|| device_error(shape_error()))?
            .prepare(ctx, witness, map)
            .map_err(device_error)?;
        let trace = session.with_proof_expansion(kernels.session().proof_scope(), |expanded| {
            expanded
                .and_then(ExpandedTrace::ram_trace)
                .cloned()
                .ok_or_else(|| device_error(shape_error()))
        })?;
        Ok(SourceTables {
            pair: Some(pair),
            operands: ctx
                .reserve(self.operands, cycles.div_ceil(4))
                .map_err(device_error)?,
            inc: ctx.reserve(self.inc, cycles).map_err(device_error)?,
            trace,
        })
    }

    fn inc_map(
        &self,
        ctx: &ProofContext,
        r_bit: &[F128],
    ) -> Result<DeviceTable<F128>, BinaryJoltProverError> {
        let weights: [F128; 64] = equality_table(r_bit)?
            .try_into()
            .map_err(|_| device_error(shape_error()))?;
        let map = BitLinearMap::new(&weights);
        upload(ctx, self.inc_map, map.tables().as_flattened()).map_err(device_error)
    }
}

pub(super) fn bank_ids<const N: usize>(
    shape: &mut Shape,
    len: usize,
    live: RangeInclusive<u32>,
) -> Result<[TableId<F128>; N], ScheduleError> {
    (0..N)
        .map(|_| shape.table(len.max(1), live.clone()))
        .collect::<Result<Vec<_>, _>>()?
        .try_into()
        .map_err(|_| shape_error())
}

pub(super) fn reserve_banks<const N: usize>(
    ctx: &ProofContext,
    ids: [TableId<F128>; N],
    len: usize,
) -> Result<[DeviceTable<F128>; N], ScheduleError> {
    ids.into_iter()
        .map(|id| ctx.reserve(id, len.max(1)))
        .collect::<Result<Vec<_>, _>>()?
        .try_into()
        .map_err(|_| shape_error())
}

pub(super) fn upload(
    ctx: &ProofContext,
    id: TableId<F128>,
    values: &[F128],
) -> Result<DeviceTable<F128>, GpuError> {
    DeviceTable::from_host(ctx, id, values).map(DeviceTable::into_read_only)
}
