//! One checked folded bytecode job. A job takes its schedule, public weights,
//! static rows, scalars and geometry from one batch and one program, tags each
//! table it stages with its own identity and role, and runs on the device only
//! through the schedule it lowered itself.

use std::ops::RangeInclusive;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

use binary_jolt_arith::{BitsRow, Bytecode};
use binary_jolt_transcript::schedule::{EndState, Failure, Run, ValueRange, Values};
use binary_jolt_verifier::stages::memory::bytecode::{
    MemoryBytecodeBatchChallenges, MemoryBytecodeBatchInputClaims, MemoryBytecodeBatchSumchecks,
};
use jolt_field::F128;

use super::super::ram::batch::{BoundMember, LocalStep};
use super::super::{PreparedSchedule, Producer, ProducerStep, SchedulePlan, TailMode};
use super::host_public::{CompactPublic, COMPACT_THRESHOLD};
use super::{
    BytecodeCore, BytecodeInputs, BytecodePlan, BytecodeRegions, BytecodeSchedule, Cuda, Geometry,
    Scalars, ScheduleError, Tagged, INDEX_ROLE, OUTPUTS,
};
use crate::device::expand::TraceOrigin;
use crate::device::{
    DeviceTable, ExpandedTrace, ProofContext, Shape, StaticInput, StreamInputs, TableId,
};

const BANK_A_ROLE: usize = 2;
pub(super) const STATIC_ROWS_ROLE: usize = 6;

/// Source of job identities; each job takes the next one.
static JOBS: AtomicU64 = AtomicU64::new(0);

/// A folded `memory.bytecode` job. [`Self::new`] derives every table, scalar
/// and the schedule from one batch and one program, so nothing in a job can
/// come from another job.
#[derive(Debug)]
pub struct BytecodeJob {
    id: u64,
    plan: BytecodePlan,
    inputs: BytecodeInputs,
    input_claim: F128,
    claims: Values,
    compact: Option<CompactPublic>,
}

impl BytecodeJob {
    /// Records the batch's schedule and checks it against the canonical
    /// one-member batch, then builds the public weights and static rows from
    /// `bytecode` and the scatter tables from `cycles`, each cycle's bytecode
    /// row. Refuses a cycle or row count that is not the relation's and a row
    /// index or final index outside the bytecode.
    pub fn new(
        batch: &MemoryBytecodeBatchSumchecks<F128>,
        claims: &MemoryBytecodeBatchInputClaims<F128>,
        challenges: &MemoryBytecodeBatchChallenges<F128>,
        bytecode: &Bytecode,
        cycles: &[u32],
    ) -> Result<Self, ScheduleError> {
        let schedule = BytecodeSchedule::new(batch, claims, challenges)?;
        let inputs = BytecodeInputs::new(batch, challenges, bytecode, Some(cycles), false)?;
        let plan = BytecodePlan::new(&schedule.schedule, inputs.geometry.log_k())?;
        Self::assemble(plan, inputs, schedule.input_claim, None)
    }

    /// Uses the session's expanded indices and the prover's pre-encoded static rows.
    pub(crate) fn new_resident(
        batch: &MemoryBytecodeBatchSumchecks<F128>,
        claims: &MemoryBytecodeBatchInputClaims<F128>,
        challenges: &MemoryBytecodeBatchChallenges<F128>,
        bytecode: &Bytecode,
        cache: Option<(&StreamInputs, &TraceOrigin)>,
    ) -> Result<Self, ScheduleError> {
        let schedule = BytecodeSchedule::new(batch, claims, challenges)?;
        let compact = CompactPublic::build(
            bytecode,
            &batch.bytecode_read_address,
            &challenges.bytecode_read_address,
            cache,
        )?;
        let inputs = BytecodeInputs::new(batch, challenges, bytecode, None, compact.is_some())?;
        let plan = BytecodePlan::new(&schedule.schedule, inputs.geometry.log_k())?;
        Self::assemble(plan, inputs, schedule.input_claim, compact)
    }

    /// A job over host-built `inputs`, with a fresh identity.
    pub(super) fn assemble(
        plan: BytecodePlan,
        inputs: BytecodeInputs,
        input_claim: F128,
        compact: Option<CompactPublic>,
    ) -> Result<Self, ScheduleError> {
        let geometry = inputs.geometry;
        let valid = plan.log_k() == geometry.log_k()
            && inputs.scalars.final_index < geometry.rows()
            && inputs.eq.len() == geometry.eq_fields()
            && match &compact {
                Some(compact) => {
                    inputs.indices.is_none()
                        && inputs.public.is_empty()
                        && compact.fits(geometry.rows(), geometry.fields()[BANK_A_ROLE])
                }
                None => inputs.public.len() == geometry.fields()[0],
            }
            && if inputs.indices.is_none() {
                inputs.rows.is_empty()
            } else {
                inputs.rows.len() == geometry.fields()[6]
            }
            && inputs
                .indices
                .as_ref()
                .is_none_or(|indices| indices.len() == geometry.index_fields());
        let slots = plan.lowered().slot_counts().0;
        let mut claims = Values::new(
            (0..slots).map(|slot| (slot == 0).then_some(input_claim)),
            Vec::new(),
        );
        let input_range = plan
            .lowered()
            .batch_claim()
            .ok_or(ScheduleError::at(0, Failure::ClaimShape))?
            .inputs;
        claims
            .mark_derived(input_range)
            .map_err(|kind| ScheduleError::at(0, kind))?;
        valid
            .then(|| Self {
                id: JOBS.fetch_add(1, Ordering::Relaxed),
                plan,
                inputs,
                input_claim,
                claims,
                compact,
            })
            .ok_or(ScheduleError::at(0, Failure::TableShape))
    }

    /// A job whose host tables are left unchecked, so a test can count the
    /// launches of a geometry too large to fill.
    #[cfg(test)]
    pub(super) fn unfilled(plan: BytecodePlan, inputs: BytecodeInputs) -> Self {
        Self {
            id: JOBS.fetch_add(1, Ordering::Relaxed),
            plan,
            inputs,
            input_claim: F128::from_raw(0),
            claims: Values::new([], Vec::new()),
            compact: None,
        }
    }

    pub(super) fn compact_public(&self) -> Option<&CompactPublic> {
        self.compact.as_ref()
    }

    pub(crate) fn id(&self) -> u64 {
        self.id
    }

    pub fn plan(&self) -> &BytecodePlan {
        &self.plan
    }

    pub fn geometry(&self) -> Geometry {
        self.inputs.geometry
    }

    pub(super) fn scalars(&self) -> Scalars {
        self.inputs.scalars
    }

    /// The schedule's values: the input claim in the batch claim's slot 0.
    pub fn values(&self) -> Values {
        self.claims.clone()
    }

    pub(crate) fn for_program(mut self, committed: bool) -> Result<Self, ScheduleError> {
        if !committed {
            let slots = self.plan.lowered().slot_counts().0;
            let len = (OUTPUTS - 1) as u32;
            self.claims
                .mark_derived(ValueRange {
                    start: slots - len,
                    len,
                })
                .map_err(|kind| ScheduleError::at(0, kind))?;
        }
        Ok(self)
    }

    pub(crate) fn input_claim(&self) -> F128 {
        self.input_claim
    }

    /// Stages each table through `make`, which gets the table's role in
    /// [`BytecodeRegions`] order, its length, and its contents, or `None` for a
    /// table the run writes before it reads or gets from the expanded trace.
    pub(super) fn stage<T, E>(
        &self,
        mut make: impl FnMut(usize, usize, Option<&[F128]>) -> Result<T, E>,
    ) -> Result<BytecodeRegions<Tagged<T>>, E> {
        let inputs = &self.inputs;
        let fields = inputs.geometry.fields();
        let contents = [
            self.compact.is_none().then_some(inputs.public.as_slice()),
            None,
            None,
            None,
            inputs.indices.as_deref(),
            Some(inputs.eq.as_slice()),
            inputs.indices.as_ref().map(|_| inputs.rows.as_slice()),
            None,
        ];
        let [a, b, c, d, e, f, g, h] = std::array::from_fn(|role| {
            let table = make(role, fields[role], contents[role])?;
            Ok(Tagged {
                table,
                job: self.id,
                role,
            })
        });
        Ok(BytecodeRegions::from_array([
            a?, b?, c?, d?, e?, f?, g?, h?,
        ]))
    }
}

/// The device tables and lowered schedule of a plan at one geometry, declared
/// in the shape before the context exists.
#[derive(Debug)]
pub struct BytecodeLayout {
    plan: BytecodePlan,
    geometry: Geometry,
    ids: [Option<TableId<F128>>; 8],
    compact_rows: Option<TableId<F128>>,
    lowered: SchedulePlan,
}

impl BytecodeLayout {
    pub(crate) fn log_k(&self) -> usize {
        self.geometry.log_k()
    }

    /// Declares the tables live over `live` and lowers [`BytecodePlan::lowered`].
    pub fn declare(
        shape: &mut Shape,
        plan: &BytecodePlan,
        geometry: Geometry,
        live: RangeInclusive<u32>,
    ) -> Result<Self, ScheduleError> {
        Self::declare_tables(shape, plan, geometry, live, false)
    }

    /// Declares the native batch with its indices supplied by trace expansion.
    pub(crate) fn declare_resident(
        shape: &mut Shape,
        log_k: usize,
        live: RangeInclusive<u32>,
    ) -> Result<Self, ScheduleError> {
        let geometry = Geometry::new(shape.log_t() as usize, log_k)
            .filter(|g| g.cycles().is_multiple_of(4))
            .ok_or(ScheduleError::at(0, Failure::TableShape))?;
        let plan = BytecodePlan::new(&super::batch_schedule(log_k, 1)?, log_k)?;
        Self::declare_tables(shape, &plan, geometry, live, true)
    }

    fn declare_tables(
        shape: &mut Shape,
        plan: &BytecodePlan,
        geometry: Geometry,
        live: RangeInclusive<u32>,
        resident: bool,
    ) -> Result<Self, ScheduleError> {
        if plan.log_k() != geometry.log_k() {
            return Err(ScheduleError::at(0, Failure::TableShape));
        }
        let (ids, compact_rows, lowered) = shape.declare_or_withdraw(|shape| {
            let compact_rows = (resident && geometry.rows() >= COMPACT_THRESHOLD)
                .then(|| {
                    shape.static_input(StaticInput::CompactRows, 2 * geometry.rows(), live.clone())
                })
                .transpose()?;
            let ids = geometry.declare(shape, live, resident)?;
            let lowered = SchedulePlan::new(shape, plan.lowered().clone())?;
            Ok::<_, ScheduleError>((ids, compact_rows, lowered))
        })?;
        Ok(Self {
            plan: plan.clone(),
            geometry,
            ids,
            compact_rows,
            lowered,
        })
    }

    /// Uploads `job`'s inputs, reserves the tables its run writes and uploads
    /// the lowered commands. Refuses a job of another plan or geometry before
    /// any upload.
    pub fn upload<'a>(
        &'a self,
        job: &'a BytecodeJob,
        ctx: &ProofContext,
    ) -> Result<DeviceBytecode<'a>, ScheduleError> {
        self.upload_tables(job, ctx, None, true)
    }

    pub(crate) fn holds_geometry(&self, log_t: usize, bytecode_rows: usize) -> bool {
        self.geometry.log_t() == log_t && self.geometry.rows() == bytecode_rows
    }

    pub(crate) fn holds_trace(&self, ctx: &ProofContext, trace: &ExpandedTrace) -> bool {
        let index = trace.index();
        self.ids[INDEX_ROLE].is_none()
            && index.len() == self.geometry.cycles()
            && ctx.same_context(&index.ctx)
    }

    pub(crate) fn upload_resident<'a>(
        &'a self,
        job: &'a BytecodeJob,
        ctx: &ProofContext,
        trace: &'a ExpandedTrace,
        rows: &[BitsRow],
        hosted: bool,
    ) -> Result<DeviceBytecode<'a>, ScheduleError> {
        if !self.holds_trace(ctx, trace) || rows.len() != self.geometry.rows() {
            return Err(ScheduleError::at(0, Failure::TableShape));
        }
        let index = trace.index();
        // Four adjacent indices occupy one field-sized slot. The read-only
        // view retains the trace table's lease and compute dependencies.
        let packed = DeviceTable::new(
            index.ctx.clone(),
            index.lease.clone(),
            self.geometry.index_fields(),
        )
        .into_read_only();
        self.upload_tables(job, ctx, Some((packed, rows, trace)), !hosted)
    }

    fn upload_tables<'a>(
        &'a self,
        job: &'a BytecodeJob,
        ctx: &ProofContext,
        resident: Option<(DeviceTable<F128>, &[BitsRow], &ExpandedTrace)>,
        standalone: bool,
    ) -> Result<DeviceBytecode<'a>, ScheduleError> {
        if job.plan != self.plan
            || job.geometry() != self.geometry
            || self.ids[INDEX_ROLE].is_none() != resident.is_some()
            || job.inputs.indices.is_none() != resident.is_some()
        {
            return Err(ScheduleError::at(0, Failure::TableShape));
        }
        let (mut index, statics) = resident
            .map(|(index, rows, trace)| (index, (rows, trace)))
            .unzip();
        let cache = statics.and_then(|(_, trace)| trace.rows()?.stream.as_deref());
        let compact_rows = job
            .compact_public()
            .map(|compact| {
                let id = self
                    .compact_rows
                    .ok_or(ScheduleError::at(0, Failure::TableShape))?;
                let fields = &compact.rows.fields;
                if let Some(cache) = cache {
                    return Ok::<_, ScheduleError>(cache.fields(ctx, id, fields.len(), fields)?);
                }
                let table = ctx.reserve(id, fields.len())?;
                ctx.stage_table(&table, fields)?;
                Ok(table.into_read_only())
            })
            .transpose()?;
        let tables = job.stage(|role, len, values| match (self.ids[role], values) {
            (Some(id), Some(values)) => {
                Ok(DeviceTable::from_host(ctx, id, values)?.into_read_only())
            }
            (Some(id), None) if role == STATIC_ROWS_ROLE => {
                let (rows, _) = statics.ok_or(ScheduleError::at(0, Failure::TableShape))?;
                if let Some(cache) = cache {
                    return Ok(cache.fields(ctx, id, len, rows)?);
                }
                let table = ctx.reserve(id, len)?;
                ctx.stage_table(&table, rows)?;
                Ok(table.into_read_only())
            }
            (Some(id), None) if role != INDEX_ROLE => {
                let table = ctx.reserve(id, len)?;
                if role == BANK_A_ROLE {
                    if let Some(compact) = job.compact_public() {
                        // Round 0 reads the fresh LUTs before round 1 writes bank A.
                        ctx.write_host(&table, &compact.lut)?;
                    }
                }
                Ok(table)
            }
            (None, None) if role == INDEX_ROLE => index
                .take()
                .ok_or(ScheduleError::at(0, Failure::TableShape)),
            _ => Err(ScheduleError::at(0, Failure::TableShape)),
        })?;
        let prepared = standalone.then(|| self.lowered.prepare(ctx)).transpose()?;
        Ok(DeviceBytecode {
            job,
            tables,
            compact_rows,
            prepared,
            compact_used: AtomicBool::new(false),
        })
    }
}

/// A job's uploaded tables and lowered commands in one context.
pub struct DeviceBytecode<'a> {
    job: &'a BytecodeJob,
    tables: BytecodeRegions<Tagged<DeviceTable<F128>>>,
    compact_rows: Option<DeviceTable<F128>>,
    prepared: Option<PreparedSchedule<'a>>,
    compact_used: AtomicBool,
}

impl DeviceBytecode<'_> {
    fn producer(&self) -> Result<FoldedBytecode<'_>, ScheduleError> {
        let tables = BytecodeRegions::from_array(self.tables.each_ref().map(|tagged| Tagged {
            table: &tagged.table,
            job: tagged.job,
            role: tagged.role,
        }));
        let mut inputs = tables.into_array().map(|tagged| tagged.table).to_vec();
        let mut core = BytecodeCore::new(self.job, tables, self.job.plan.lowered())?;
        if let Some(rows) = &self.compact_rows {
            inputs.push(rows);
            core.compact_rows = Some(rows);
        }
        Ok(FoldedBytecode { core, inputs })
    }

    /// Compute launches the host submits for a run, counting a captured tail once.
    pub fn launches(&self) -> Result<usize, ScheduleError> {
        self.standalone()?
            .launches(&self.producer()?, TailMode::Auto)
    }

    /// Runs the job's lowered schedule from `start` and returns its receipt.
    pub fn run(&self, start: &EndState) -> Result<Run, ScheduleError> {
        let producer = self.producer()?;
        let prepared = self.standalone()?;
        self.claim_compact()
            .map_err(|kind| ScheduleError::at(0, kind))?;
        prepared.run(start, &self.job.values(), &producer, TailMode::Auto)
    }

    fn standalone(&self) -> Result<&PreparedSchedule<'_>, ScheduleError> {
        self.prepared.as_ref().ok_or(ScheduleError::ForeignSchedule)
    }

    // The first bind overwrites the fresh LUTs in bank A.
    fn claim_compact(&self) -> Result<(), Failure> {
        if self.job.compact.is_some() && self.compact_used.swap(true, Ordering::Relaxed) {
            return Err(Failure::TableShape);
        }
        Ok(())
    }

    pub(crate) fn member(&self) -> Result<BoundMember<'_>, ScheduleError> {
        let FoldedBytecode { core, inputs } = self.producer()?;
        Ok(BoundMember {
            inputs,
            emit: Box::new(move |slots, step| match step {
                LocalStep::Round(round) if round < core.job.plan().log_k() => {
                    if round == 0 {
                        self.claim_compact()?;
                    }
                    core.round(slots, &Cuda, round)
                }
                LocalStep::Outputs {
                    first: 0,
                    len: OUTPUTS,
                } => core.output(slots, &Cuda),
                _ => Err(Failure::TableShape),
            }),
        })
    }
}

/// The folded `memory.bytecode` producer over `cuda/device/bytecode.cu`, which
/// only [`DeviceBytecode`] builds over its own tables and schedule.
struct FoldedBytecode<'a> {
    core: BytecodeCore<'a, &'a DeviceTable<F128>>,
    inputs: Vec<&'a DeviceTable<F128>>,
}

impl Producer for FoldedBytecode<'_> {
    fn inputs(&self) -> &[&DeviceTable<F128>] {
        &self.inputs
    }

    fn enqueue(&self, step: ProducerStep<'_>) -> Result<(i32, u8), Failure> {
        self.core.enqueue(&step, &Cuda)
    }
}
