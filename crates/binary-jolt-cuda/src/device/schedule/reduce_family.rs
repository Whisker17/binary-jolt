//! The device producer of a hosted family reduction
//! (`HostedDeviceSpec::FamilyReduction`, `mext.reduce_cycles`), over
//! `cuda/device/reduce_family.cu`.
//!
//! The declaration caches a [`FamilyProgram`] for each active geometry. Before
//! the first bind, one launch expands the drawn member's factored reads into
//! slot coefficients and row points in the work arena. Each round then
//! enqueues at most four launches (bind, rows,
//! tables, finish) that read the round's challenge and the batching coefficient
//! from their device slots, so a run needs no host wait and reads back only at
//! the batch boundary. [`FamilySchedule`] checks a batch's schedule against the
//! [`FamilyPlan`] and lowers that same schedule, and [`ReduceFamily`] runs no
//! other. Every round's polynomial is the unique degree-2 polynomial of the
//! member, so the device message equals the CPU `FamilyProver`'s byte for byte.

use crate::device::whir::WhirWorkspace;
use crate::device::{StaticInput, StreamInputs};
use binary_jolt_prover::stages::hosted::device::FamilyBankRecipe;
use binary_jolt_verifier::stages::reduce::cycles::family::FamilyMember;
use std::ffi::c_void;
use std::ops::RangeInclusive;
use std::ptr;
use std::sync::{Arc, Mutex, PoisonError, Weak};

mod ffi;
#[cfg(test)]
pub(crate) mod model;
pub mod program;
mod recipes;

pub use program::{
    row_fields, Bank, BankInput, FamilyProgram, Footprint, JobRange, Kernel, Kind, ProgramError,
    Source, CHUNK, JOB_WORDS, KERNELS, ROW_WORDS,
};

use program::EQ_LO_BITS;
use recipes::RecipeLayout;

use binary_jolt_transcript::schedule::{
    replay, EndState, Failure, FieldSource, Mismatch, Op, ReducedClaim, RoundForm, Run, Schedule,
    ValueRange, Values,
};
use binary_jolt_transcript::LaneKeccak;
use jolt_field::F128;
use jolt_transcript::ProverState;

use super::compile::Step;
use super::outer::{disjoint, Region, Slots, Table};
use super::{PreparedSchedule, Producer, ProducerStep, ScheduleError, SchedulePlan, TailMode};
use crate::device::ffi::{Handle, Status, SUCCESS};
use crate::device::{DeviceTable, GpuError, PlanError, ProofContext, Shape, TableId};

/// The degree of every family round.
pub const DEGREE: usize = 2;
/// Fields a round writes: the wire `[c0, c2]`, then the omitted `c1`.
pub const OUTPUTS: usize = 3;

/// The value-independent map from family schedule ops to rounds.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FamilyPlan {
    log_t: usize,
    /// The op index of each round, in round order.
    rounds: Vec<usize>,
    ops: Vec<Op>,
}

impl FamilyPlan {
    /// Checks that `schedule` is a standalone family batch over `log_t` rounds:
    /// its batch claim has one coefficient, read from the slot that holds draw 0
    /// at round 0, round `k` has degree 2 and follows draw `k`, and no op
    /// absorbs a computed field.
    pub fn new(schedule: &Schedule, log_t: usize) -> Result<Self, ScheduleError> {
        let (mut draws, mut rounds, mut ops) = (0, Vec::new(), Vec::new());
        // The slot that holds draw 0, until another draw overwrites it.
        let mut drawn = None;
        for (index, op) in schedule.ops().iter().copied().enumerate() {
            let refuse = || ScheduleError::at(index, Failure::TableShape);
            match op {
                Op::Squeeze { into } => {
                    if draws == 0 && into.len != 0 {
                        drawn = Some(into.start);
                    }
                    draws += into.len as usize;
                }
                Op::SqueezeIndices { count, into, .. } => {
                    drawn = drawn.filter(|&slot| slot < into || slot - into >= count);
                }
                Op::AbsorbRound { round, form, .. } => {
                    let next = rounds.len();
                    // Replay reads the batch claim at round 0.
                    let batched = next != 0
                        || drawn
                            .zip(schedule.batch_claim())
                            .is_some_and(|(start, claim)| {
                                claim.coefficients == ValueRange { start, len: 1 }
                            });
                    let valid = matches!(form, RoundForm::Plain { degree: DEGREE })
                        && round as usize == next
                        && draws == next + 1
                        && batched;
                    if !valid {
                        return Err(refuse());
                    }
                    rounds.push(index);
                    ops.push(op);
                }
                Op::Absorb {
                    values,
                    source: FieldSource::Computed,
                    ..
                } if values.len != 0 => return Err(refuse()),
                _ => {}
            }
        }
        let end = schedule.ops().len();
        (log_t != 0 && rounds.len() == log_t)
            .then_some(Self { log_t, rounds, ops })
            .ok_or(ScheduleError::at(end, Failure::TableShape))
    }

    pub fn log_t(&self) -> usize {
        self.log_t
    }

    /// The op index of each round.
    pub fn rounds(&self) -> &[usize] {
        &self.rounds
    }

    /// The round at op `index`, provided the lowered schedule holds the same op there.
    pub fn round_for(&self, index: usize, op: Op) -> Result<usize, Failure> {
        let round = self
            .rounds
            .binary_search(&index)
            .map_err(|_| Failure::Sink)?;
        (self.ops.get(round) == Some(&op))
            .then_some(round)
            .ok_or(Failure::TableShape)
    }

    /// Checks that a lowered schedule produces exactly this plan's rounds: round
    /// `k` is the same op at the same index, after exactly `k + 1` draws, and no
    /// other op asks a producer for fields. So draw 0 is the batching
    /// coefficient, draw `k` is the challenge that binds round `k - 1`, and every
    /// round runs after the one that initializes its work. Refuses at the first
    /// op where the schedules differ.
    pub fn check(&self, schedule: &SchedulePlan) -> Result<(), ScheduleError> {
        let mut produced = schedule.spans.iter().filter_map(|span| match span.step {
            Step::Produce { op, draws } => Some((span.ops.start as usize, op, draws)),
            Step::Interpret(_) | Step::Grind(_) => None,
        });
        for (round, (&index, &op)) in self.rounds.iter().zip(&self.ops).enumerate() {
            match produced.next() {
                Some(step) if step == (index, op, round + 1) => {}
                Some((at, ..)) => {
                    return Err(ScheduleError::at(at.min(index), Failure::TableShape))
                }
                None => return Err(ScheduleError::at(index, Failure::TableShape)),
            }
        }
        match produced.next() {
            Some((at, ..)) => Err(ScheduleError::at(at, Failure::TableShape)),
            None => Ok(()),
        }
    }
}

/// A family batch's [`FamilyPlan`] and lowered commands, both from one
/// [`Schedule`]. The lowered commands do not record the batch claim, so only
/// this pairing ties the coefficient the kernels scale by to the one replay
/// reads.
#[derive(Debug)]
pub struct FamilySchedule {
    plan: FamilyPlan,
    lowered: SchedulePlan,
}

impl FamilySchedule {
    /// Checks `schedule` with [`FamilyPlan::new`], then lowers it and declares
    /// its regions in `shape`.
    pub fn new(
        shape: &mut Shape,
        schedule: &Schedule,
        log_t: usize,
    ) -> Result<Self, ScheduleError> {
        let plan = FamilyPlan::new(schedule, log_t)?;
        let lowered = SchedulePlan::new(shape, schedule.clone())?;
        Ok(Self { plan, lowered })
    }

    pub fn plan(&self) -> &FamilyPlan {
        &self.plan
    }
}

/// `FamilyArgs` in `cuda/device/reduce_family.cu`.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub(crate) struct FamilyArgs {
    pub(crate) rows: *const c_void,
    pub(crate) jobs: *const c_void,
    pub(crate) consts: *const c_void,
    pub(crate) work: *const c_void,
    /// Draw `j`, the previous round's challenge; null in round 0.
    pub(crate) challenge: *const c_void,
    pub(crate) coefficient: *const c_void,
    pub(crate) out: *const c_void,
    pub(crate) first: u64,
    pub(crate) end: u64,
    pub(crate) chunks: u64,
    /// The first field of the high prefix-equality table in `work`.
    pub(crate) eq_hi: u64,
    pub(crate) generated: u64,
    pub(crate) dense_at: u64,
}

const _: () = assert!(size_of::<FamilyArgs>() == 13 * 8);

/// The only device calls a family step makes: kernel launches. None waits.
pub(crate) trait Kernels {
    /// Enqueues `kernel` with `args` on `stream` and returns its launch status.
    ///
    /// # Safety
    /// Every address in `args` is live device memory of the length the program
    /// reads or writes there, and stays so until the kernel completes.
    unsafe fn launch(&self, kernel: Kernel, args: &FamilyArgs, stream: Handle) -> Status;
}

/// The launchers of `cuda/device/reduce_family.cu`.
pub(crate) struct Cuda;

impl Kernels for Cuda {
    unsafe fn launch(&self, kernel: Kernel, args: &FamilyArgs, stream: Handle) -> Status {
        // SAFETY: forwarded from this function's contract; the launcher copies
        // the arguments by value.
        unsafe { ffi::bjg_reduce_family(args, kernel as u32, stream) }
    }
}

/// A program's job and constant tables, uploaded from that program and
/// read-only from then on. A run takes its jobs only from here, so no other
/// job table, such as another placement's of the same length, can stand in for
/// the program's, and nothing can write the uploaded jobs.
pub struct PreparedFamily<'a> {
    program: &'a FamilyProgram,
    jobs: DeviceTable<F128>,
    consts: DeviceTable<F128>,
}

/// Maximum sizes, in F128 fields, of the family tables used by a session.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FamilyCapacity {
    pub job_fields: usize,
    pub const_fields: usize,
    pub work_fields: usize,
}

impl FamilyCapacity {
    fn recipe_fields(self) -> Result<usize, PlanError> {
        self.const_fields
            .checked_add(self.job_fields)
            .ok_or(PlanError::Overflow)
    }

    fn fits_recipes(self, fields: usize) -> bool {
        self.recipe_fields()
            .is_ok_and(|capacity| fields <= capacity)
    }

    /// Jobs reserve an equal number of extra fields in the recipe table.
    /// Only the excess over that allowance competes with the dense footprint.
    pub fn for_program(program: &FamilyProgram) -> Self {
        let job_fields = program.jobs().len() / 2;
        Self {
            job_fields,
            const_fields: program
                .dense_fields
                .max(program.consts().len().saturating_sub(job_fields)),
            work_fields: program
                .generated_at()
                .unwrap_or_else(|| program.work_fields()),
        }
    }
}

#[derive(Debug)]
struct ResidentJobs {
    workspace: Weak<WhirWorkspace>,
    jobs: Arc<[u64]>,
}

/// Arena capacity declared before the member's proof-specific program exists.
#[derive(Debug)]
pub(crate) struct FamilyDeclaration {
    capacity: FamilyCapacity,
    plan: Mutex<Option<FamilyProgram>>,
    resident: Mutex<Option<ResidentJobs>>,
    jobs: TableId<F128>,
    consts: TableId<F128>,
    work: TableId<F128>,
}

impl FamilyDeclaration {
    pub(crate) fn new(
        shape: &mut Shape,
        capacity: FamilyCapacity,
        live: RangeInclusive<u32>,
    ) -> Result<Self, PlanError> {
        Ok(Self {
            capacity,
            plan: Mutex::default(),
            resident: Mutex::default(),
            jobs: shape.static_input(
                StaticInput::ReduceFamily,
                capacity.job_fields,
                0..=u32::MAX,
            )?,
            consts: shape.table(capacity.recipe_fields()?, live.clone())?,
            work: shape.table(
                capacity
                    .work_fields
                    .checked_add(capacity.const_fields)
                    .ok_or(PlanError::Overflow)?,
                live,
            )?,
        })
    }

    pub(crate) fn admits(&self, program: &FamilyProgram, row_fields: usize) -> bool {
        let needed = FamilyCapacity::for_program(program);
        program.row_fields() <= row_fields
            && needed.job_fields <= self.capacity.job_fields
            && program.dense_fields <= self.capacity.const_fields
            && self.capacity.fits_recipes(program.consts().len())
            && needed.work_fields <= self.capacity.work_fields
    }

    pub(crate) fn program(
        &self,
        member: &FamilyMember,
        recipes: &[FamilyBankRecipe],
        row_fields: usize,
    ) -> Option<FamilyProgram> {
        let mut cached = self.plan.lock().unwrap_or_else(PoisonError::into_inner);
        if !cached
            .as_ref()
            .is_some_and(|plan| plan.matches(member, recipes))
        {
            let plan = FamilyProgram::plan(member, recipes).ok()?;
            if !self.admits(&plan, row_fields) {
                return None;
            }
            *cached = Some(plan);
        }
        let plan = cached.as_ref()?;
        if plan.row_fields() > row_fields {
            return None;
        }
        let layout = RecipeLayout::new(member, recipes).ok()?;
        if !self.capacity.fits_recipes(layout.fields) {
            return None;
        }
        let program = plan.bind_recipes(member, recipes, layout).ok()?;
        self.admits(&program, row_fields).then_some(program)
    }

    pub(crate) fn prepare<'a>(
        &self,
        ctx: &ProofContext,
        program: &'a FamilyProgram,
        stream: Option<&StreamInputs>,
    ) -> Result<(PreparedFamily<'a>, DeviceTable<F128>), GpuError> {
        let work = ctx.reserve(self.work, program.work_fields())?;
        let len = program.jobs().len() / 2;
        let jobs = if let Some(cache) = stream {
            cache.fields(ctx, self.jobs, len, program.jobs())?
        } else {
            let table = ctx.reserve(self.jobs, len)?;
            // A shape can outlive the session. Keep neither its context nor a
            // lease alive, and only reuse bytes in a non-aliased placement.
            let mut prior = self.resident.lock().unwrap_or_else(PoisonError::into_inner);
            let owner = Arc::downgrade(ctx.whir_workspace());
            if !prior.as_ref().is_some_and(|prior| {
                prior.workspace.ptr_eq(&owner) && Arc::ptr_eq(&prior.jobs, &program.jobs)
            }) {
                *prior = None;
                ctx.write_host(&table, &program.job_fields())?;
                if ctx.device().plan.tables[self.jobs.index].shares.is_empty() {
                    *prior = Some(ResidentJobs {
                        workspace: owner,
                        jobs: Arc::clone(&program.jobs),
                    });
                }
            }
            table.into_read_only()
        };
        let consts = DeviceTable::from_host(ctx, self.consts, program.consts())?.into_read_only();
        Ok((
            PreparedFamily {
                program,
                jobs,
                consts,
            },
            work,
        ))
    }
}

impl<'a> PreparedFamily<'a> {
    /// Uploads `program`'s jobs into the planned region `jobs` and its
    /// constants into `consts`, and seals both.
    pub fn new(
        ctx: &ProofContext,
        program: &'a FamilyProgram,
        jobs: TableId<F128>,
        consts: TableId<F128>,
    ) -> Result<Self, GpuError> {
        Ok(Self {
            program,
            jobs: DeviceTable::from_host(ctx, jobs, &program.job_fields())?.into_read_only(),
            consts: DeviceTable::from_host(ctx, consts, program.consts())?.into_read_only(),
        })
    }

    pub fn program(&self) -> &'a FamilyProgram {
        self.program
    }

    pub(crate) fn uploaded(&self) -> Uploaded<'a, &DeviceTable<F128>> {
        Uploaded {
            program: self.program,
            jobs: &self.jobs,
            consts: &self.consts,
        }
    }
}

/// A program with the handles of its own uploaded jobs and constants. Only
/// [`PreparedFamily`] (and the fake arena of the tests) builds one.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Uploaded<'a, T> {
    program: &'a FamilyProgram,
    jobs: T,
    consts: T,
}

impl<'a, T> Uploaded<'a, T> {
    pub(crate) fn map<U>(self, table: impl Fn(T) -> U) -> Uploaded<'a, U> {
        Uploaded {
            program: self.program,
            jobs: table(self.jobs),
            consts: table(self.consts),
        }
    }
}

/// The caller's device tables of a family run.
#[derive(Clone, Copy, Debug)]
pub struct FamilyTables<'a> {
    /// The committed rows, packed by [`row_fields`]: at least
    /// [`FamilyProgram::row_fields`] fields.
    pub rows: &'a DeviceTable<F128>,
    /// At least [`FamilyProgram::work_fields`] writable fields; the run
    /// initializes every field it reads.
    pub work: &'a DeviceTable<F128>,
}

/// The handles of a run's four tables.
#[derive(Clone, Copy, Debug)]
pub(crate) struct FamilyRegions<T = Region> {
    pub(crate) rows: T,
    pub(crate) jobs: T,
    pub(crate) consts: T,
    pub(crate) work: T,
}

impl<T: Table> FamilyRegions<T> {
    fn all(&self) -> [T; 4] {
        [self.rows, self.jobs, self.consts, self.work]
    }
}

/// The checked launches of a program over fixed tables.
pub(crate) struct FamilyCore<'a, T> {
    plan: Option<&'a FamilyPlan>,
    program: &'a FamilyProgram,
    tables: FamilyRegions<T>,
}

impl<'a, T: Table> FamilyCore<'a, T> {
    /// Takes the jobs and constants from the program's own upload. Refuses a
    /// program at another `log T`, a read-only work table, a table shorter than
    /// the program reads, and overlapping tables.
    pub(crate) fn new(
        plan: &'a FamilyPlan,
        uploaded: Uploaded<'a, T>,
        rows: T,
        work: T,
    ) -> Result<Self, ScheduleError> {
        let mut core = Self::for_batch(plan.log_t, uploaded, rows, work)?;
        core.plan = Some(plan);
        Ok(core)
    }

    pub(crate) fn for_batch(
        log_t: usize,
        uploaded: Uploaded<'a, T>,
        rows: T,
        work: T,
    ) -> Result<Self, ScheduleError> {
        let Uploaded {
            program,
            jobs,
            consts,
        } = uploaded;
        let tables = FamilyRegions {
            rows,
            jobs,
            consts,
            work,
        };
        let fields = |table: T| table.region().fields;
        let valid = program.log_t() == log_t
            && !tables.work.region().read_only
            && fields(tables.rows) >= program.row_fields()
            && fields(tables.jobs) >= program.jobs().len() / 2
            && fields(tables.consts) >= program.consts().len()
            && fields(tables.work) >= program.work_fields()
            && disjoint(tables.all().map(Table::region));
        valid
            .then_some(Self {
                plan: None,
                program,
                tables,
            })
            .ok_or(ScheduleError::at(0, Failure::TableShape))
    }

    pub(crate) fn inputs(&self) -> [T; 4] {
        self.tables.all()
    }

    /// Checks `schedule` against the plan, then calls `run`, which enqueues
    /// the batch. A refused schedule reaches no producer step.
    pub(crate) fn preflight<R>(
        &self,
        schedule: &SchedulePlan,
        run: impl FnOnce() -> R,
    ) -> Result<R, ScheduleError> {
        self.plan
            .ok_or(ScheduleError::at(0, Failure::TableShape))?
            .check(schedule)?;
        Ok(run())
    }

    /// Matches the step's op against the plan and enqueues the round's launches.
    pub(crate) fn enqueue(
        &self,
        step: &impl Slots<T>,
        kernels: &impl Kernels,
    ) -> Result<(i32, u8), Failure> {
        let round = self
            .plan
            .ok_or(Failure::Sink)?
            .round_for(step.index(), step.op())?;
        self.emit(step, kernels, round)
    }

    /// Emits the member's contribution to a checked batch round. The batch
    /// supplies the coefficient as draw 0 and the previous challenge as draw
    /// `round`. It runs all preceding member rounds on the same stream.
    pub(crate) fn emit(
        &self,
        step: &impl Slots<T>,
        kernels: &impl Kernels,
        round: usize,
    ) -> Result<(i32, u8), Failure> {
        let _span = tracing::info_span!("cuda.reduce_cycles.round", round).entered();
        let ranges = self.program.round(round).ok_or(Failure::TableShape)?;
        let tables = &self.tables;
        let (out, stream) = step.destination();
        let challenge = if round == 0 {
            ptr::null()
        } else {
            step.draw(round)?
        };
        let base = FamilyArgs {
            rows: step.input(tables.rows)?,
            jobs: step.input(tables.jobs)?,
            consts: step.input(tables.consts)?,
            work: step.input(tables.work)?,
            challenge,
            coefficient: step.draw(0)?,
            out: out.cast_const(),
            first: 0,
            end: 0,
            chunks: 0,
            eq_hi: 1 << self.program.log_t().min(EQ_LO_BITS),
            generated: u64::from(self.program.generated_at().is_some()),
            dense_at: self.program.generated_at().unwrap_or_default() as u64,
        };
        let prepare = (round == 0 && self.program.generated_at().is_some()).then_some((
            Kernel::Prepare,
            JobRange {
                first: 0,
                end: self.program.banks().len() as u64,
                chunks: self.program.dense_fields as u64,
            },
        ));
        for (kernel, range) in prepare.into_iter().chain(KERNELS.into_iter().zip(*ranges)) {
            if !FamilyProgram::launches(kernel, &range) {
                continue;
            }
            let args = FamilyArgs {
                first: range.first,
                end: range.end,
                chunks: range.chunks,
                ..base
            };
            // SAFETY: every address is a leased table or one of this step's
            // draw slots, sized and disjoint as `new` checked. The jobs are
            // the program's own upload, which keeps every job inside those
            // sizes, and the batch ran every earlier round first.
            let status = unsafe { kernels.launch(kernel, &args, stream) };
            if status != SUCCESS {
                return Ok((status, DEGREE as u8));
            }
        }
        Ok((SUCCESS, DEGREE as u8))
    }
}

/// The family reduction of one [`FamilySchedule`] over one prepared program's
/// tables.
pub struct ReduceFamily<'a> {
    core: FamilyCore<'a, &'a DeviceTable<F128>>,
    schedule: PreparedSchedule<'a>,
    inputs: Vec<&'a DeviceTable<F128>>,
}

impl<'a> ReduceFamily<'a> {
    /// Uploads `schedule`'s commands. The rows, the prepared tables and the
    /// work must occupy pairwise disjoint device ranges, and the work table
    /// must be writable.
    pub fn new(
        ctx: &ProofContext,
        schedule: &'a FamilySchedule,
        prepared: &'a PreparedFamily<'a>,
        tables: FamilyTables<'a>,
    ) -> Result<Self, ScheduleError> {
        let core = FamilyCore::new(
            &schedule.plan,
            prepared.uploaded(),
            tables.rows,
            tables.work,
        )?;
        let inputs = core.inputs().to_vec();
        Ok(Self {
            core,
            schedule: schedule.lowered.prepare(ctx)?,
            inputs,
        })
    }

    /// Runs the batch on the compute stream. Only the batch boundary reads back.
    pub fn run(
        &self,
        start: &EndState,
        values: &Values,
        mode: TailMode,
    ) -> Result<Run, ScheduleError> {
        self.core.preflight(self.schedule.plan, || {
            self.schedule.run(start, values, &Checked(self), mode)
        })?
    }

    /// The compute launches the host submits for the batch.
    pub fn launches(&self, mode: TailMode) -> Result<usize, ScheduleError> {
        self.core.preflight(self.schedule.plan, || {
            self.schedule.launches(&Checked(self), mode)
        })?
    }
}

/// The producer of a run whose schedule [`ReduceFamily`] has checked. Nothing
/// outside this module can hand it to another schedule.
struct Checked<'r, 'a>(&'r ReduceFamily<'a>);

impl Producer for Checked<'_, '_> {
    fn inputs(&self) -> &[&DeviceTable<F128>] {
        &self.0.inputs
    }

    fn enqueue(&self, step: ProducerStep<'_>) -> Result<(i32, u8), Failure> {
        self.0.core.enqueue(&step, &Cuda)
    }
}

/// Replays a family receipt against the proof's compressed round fields, in
/// round order. The member absorbs no computed field.
pub fn replay_family(
    schedule: &Schedule,
    transcript: &mut ProverState<LaneKeccak>,
    values: &mut Values,
    run: &Run,
    wire: &[F128],
) -> Result<Option<ReducedClaim>, Mismatch> {
    replay(schedule, transcript, values, run, wire, |_, _| {
        Err(Failure::UnsetValue)
    })
}

#[cfg(test)]
pub(in crate::device::schedule) mod tests;
