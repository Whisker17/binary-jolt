//! Device producers for hosted Keccak links, binary record checks and
//! bigint indicators over `cuda/device/hosted_records.cu`.
//!
//! [`RecordImage::lower`] flattens the member's descriptor once, before its
//! first bind, into uploaded fields and `u32` metadata. [`RecordProgram`]
//! binds that image to its validated standalone schedule and arena tables, and
//! [`HostedRecords::new`] uploads all three together, so a launch only ever
//! reads the metadata of its own image. Every bound challenge
//! is then a device read of the schedule's own draw, so a run enqueues the
//! whole standalone batch without a host wait or synchronization: a round
//! folds the levels its predecessor bound, sums its product terms into block
//! partials and reduces them into the scheduled wire. The terminal binds the
//! last round and computes the output claims, endpoint columns for binary and
//! Keccak links and the indicators' multilinear extensions for the bigint record.

pub mod binary;
mod lower;
pub mod ports;
pub mod projection;

pub use lower::{RecordCaps, RecordImage, RecordOutputs, MAX_ROUNDS, MAX_WIDTH};

use std::ffi::c_void;
use std::mem::size_of;
use std::ops::RangeInclusive;

use binary_jolt_prover::recorder::ClaimRecorder;
use binary_jolt_prover::stages::hosted::device::{DeviceCompletion, DeviceMemberTerminal};
use binary_jolt_prover::stages::hosted::HostedRecorder;
use binary_jolt_transcript::schedule::{
    extract, Channel, ClaimChannels, EndState, Failure, FieldSource, Op, RoundForm, Run, Schedule,
    Values,
};
use binary_jolt_transcript::sumcheck::BINARY_ROUND_ENCODING;
use binary_jolt_verifier::sumcheck::degree_schedule;
use jolt_field::{Field, F128};
use jolt_sumcheck::{BatchMember, BatchPrelude, SumcheckRecorder};
use thiserror::Error;

use super::outer::{disjoint, Region, Slots, Table};
use super::{PreparedSchedule, Producer, ProducerStep, ScheduleError, SchedulePlan, TailMode};
#[cfg(not(feature = "cuda"))]
use crate::device::ffi::ERROR_NO_DEVICE;
use crate::device::ffi::{Handle, Status, SUCCESS};
#[cfg(feature = "cuda")]
use crate::device::telemetry;
use crate::device::{DeviceTable, GpuError, PinnedUpload, PlanError, ProofContext, Shape, TableId};
use crate::error::CapabilityMiss;

/// Block partials a round writes, [`MAX_WIDTH`] fields each.
pub const MAX_BLOCKS: usize = 1024;
/// Record blocks per indicator group; each writes eight partials.
pub const INDICATOR_BLOCKS: usize = 64;
const THREADS: usize = 256;
const GROUP: usize = 8;

/// Why a hosted member has no device image.
#[derive(Debug, Error, PartialEq, Eq)]
pub enum HostedRecordError {
    #[error(transparent)]
    Capability(#[from] CapabilityMiss),
    #[error("the hosted member is not a record member")]
    Unsupported,
    #[error("hosted record shape: {0}")]
    Shape(&'static str),
    #[error("round {round} needs degree {needed} but declares {degree}")]
    Degree {
        round: usize,
        needed: usize,
        degree: usize,
    },
    #[error("the run misses the hosted record rounds or outputs")]
    Run,
}

/// The schedule of a standalone batch with one hosted member of these round
/// degrees and `outputs` output claims, as `prove_standalone` absorbs it:
/// the input claim, the batching coefficient as draw 0, then round `k`'s
/// message followed by draw `k + 1`, then the output claims.
pub fn standalone_schedule(degrees: &[usize], outputs: usize) -> Result<Schedule, ScheduleError> {
    let shape = |_| ScheduleError::at(0, Failure::TableShape);
    let rounds = degree_schedule(degrees).map_err(shape)?;
    let recorder = HostedRecorder::new(ClaimRecorder::default(), Vec::new());
    let channels = ClaimChannels {
        inputs: Channel::Public,
        outputs: Channel::Public,
    };
    let placeholder = vec![F128::from_raw(1); outputs];
    let claim = F128::from_raw(1);
    // `standalone_prelude` appends the claim; for one field that is the
    // recorder's private absorb.
    extract(recorder, channels, &rounds, &placeholder, |rec, tape| {
        rec.absorb_input_claims(&[claim], tape);
        let coefficient = rec.draw_batching_coefficient(tape).map_err(drop)?;
        let member = BatchMember {
            input_claim: claim,
            coefficient,
            windows: vec![(0, degrees.len())],
        };
        let encoded = rounds.clone().with_round_encoding(BINARY_ROUND_ENCODING);
        BatchPrelude::try_new_scheduled(vec![member], encoded).map_err(drop)
    })
    .map_err(|error| ScheduleError::at(error.op_index, error.kind))
}

/// What the record producer does at one scheduled op.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RecordStep {
    /// Round `round` at its scheduled degree. A later round first binds its
    /// predecessor with draw `round`.
    Round { round: usize, degree: usize },
    /// Outputs `first..first + len`. The first terminal binds the last round
    /// with draw `rounds`.
    Terminal { first: usize, len: usize },
}

/// The value-independent map from a standalone record batch's ops to steps,
/// bound to the image's declared degrees and output count.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RecordPlan {
    rounds: usize,
    degrees: Vec<usize>,
    outputs: usize,
    steps: Vec<(usize, RecordStep)>,
    ops: Vec<Op>,
}

impl RecordPlan {
    /// Checks that `schedule` is exactly the batch [`standalone_schedule`]
    /// records for `image`'s declared degrees and outputs, the one source of
    /// truth for its ops, slots and widths, and maps its producer ops to
    /// steps. In that schedule the one input claim is absorbed first, draw 0
    /// fills the batch claim's one coefficient slot, round `k` at its declared
    /// degree is followed by its grind and draw `k + 1`, and the
    /// computed absorbs after the last draw carry exactly the image's outputs.
    /// Any other op, including a query-index squeeze, is refused.
    pub fn new(schedule: &Schedule, image: &RecordImage) -> Result<Self, ScheduleError> {
        let outputs = image.outputs.len();
        let recorded = standalone_schedule(&image.degrees, outputs)?;
        if let Some(index) = first_difference(schedule, &recorded) {
            return Err(ScheduleError::at(index, Failure::TableShape));
        }
        let claim = (schedule.batch_claim())
            .filter(|claim| claim.inputs.len == 1 && claim.coefficients.len == 1)
            .ok_or(ScheduleError::at(0, Failure::ClaimShape))?;
        let (mut draws, mut rounds, mut written, mut absorbed) = (0, 0, 0, false);
        let (mut steps, mut ops) = (Vec::new(), Vec::new());
        for (index, op) in schedule.ops().iter().copied().enumerate() {
            let shape = |ok: bool| {
                ok.then_some(())
                    .ok_or(ScheduleError::at(index, Failure::TableShape))
            };
            match op {
                Op::Absorb {
                    values,
                    source: FieldSource::Slots,
                    ..
                } => {
                    shape(!absorbed && draws == 0 && values == claim.inputs)?;
                    absorbed = true;
                }
                Op::Squeeze { into } => {
                    let coefficient = draws != 0 || into == claim.coefficients;
                    shape(absorbed && into.len == 1 && draws == rounds && coefficient)?;
                    draws += 1;
                }
                Op::Grind { nonce, .. } => {
                    shape(nonce as usize + 1 == rounds && draws == rounds)?;
                }
                Op::AbsorbRound {
                    round,
                    form: RoundForm::Plain { degree },
                    ..
                } => {
                    shape(
                        round as usize == rounds
                            && draws == rounds + 1
                            && image.degrees.get(rounds) == Some(&degree)
                            && degree <= usize::from(u8::MAX),
                    )?;
                    steps.push((
                        index,
                        RecordStep::Round {
                            round: rounds,
                            degree,
                        },
                    ));
                    ops.push(op);
                    rounds += 1;
                }
                Op::Absorb {
                    values,
                    source: FieldSource::Computed,
                    ..
                } => {
                    let len = values.len as usize;
                    shape(
                        len != 0
                            && rounds == image.rounds
                            && draws == rounds + 1
                            && written + len <= outputs,
                    )?;
                    let first = written;
                    steps.push((index, RecordStep::Terminal { first, len }));
                    ops.push(op);
                    written += len;
                }
                _ => shape(false)?,
            }
        }
        let end = schedule.ops().len();
        (rounds == image.rounds && draws == rounds + 1 && written == outputs)
            .then(|| Self {
                rounds,
                degrees: image.degrees.clone(),
                outputs,
                steps,
                ops,
            })
            .ok_or(ScheduleError::at(end, Failure::TableShape))
    }

    /// The step at schedule op `index`, provided the lowered schedule holds the
    /// same op there, which bounds every write by the op's own width.
    pub fn step_for(&self, index: usize, op: Op) -> Result<RecordStep, Failure> {
        let at = (self.steps)
            .binary_search_by_key(&index, |(op, _)| *op)
            .map_err(|_| Failure::Sink)?;
        match (self.steps.get(at), self.ops.get(at)) {
            (Some(&(_, step)), Some(&planned)) if planned == op => Ok(step),
            _ => Err(Failure::TableShape),
        }
    }

    /// Each scheduled op with its step, in op order.
    pub fn steps(&self) -> &[(usize, RecordStep)] {
        &self.steps
    }

    /// Whether this plan was checked against `image`'s rounds, degrees and
    /// output count.
    fn binds(&self, image: &RecordImage) -> bool {
        self.rounds == image.rounds
            && self.degrees == image.degrees
            && self.outputs == image.outputs.len()
    }
}

/// The first op at which `schedule` departs from `recorded`, or 0 when only
/// the batch claim or slot counts differ.
fn first_difference(schedule: &Schedule, recorded: &Schedule) -> Option<usize> {
    if schedule == recorded {
        return None;
    }
    let (ops, expected) = (schedule.ops(), recorded.ops());
    let differs = ops.iter().zip(expected).position(|(op, want)| op != want);
    Some(differs.unwrap_or(if ops.len() == expected.len() {
        0
    } else {
        ops.len().min(expected.len())
    }))
}

/// The plan ids of a record run's four tables.
#[derive(Clone, Copy, Debug)]
pub(crate) struct RecordIds {
    inputs: TableId<F128>,
    meta: TableId<F128>,
    levels: TableId<F128>,
    scratch: TableId<F128>,
}

impl RecordIds {
    pub(crate) fn outer_product(
        shape: &mut Shape,
        rounds: usize,
        capacity: usize,
        live: RangeInclusive<u32>,
    ) -> Result<Self, ScheduleError> {
        let caps = RecordImage::outer_product_caps(rounds, capacity)
            .map_err(|_| ScheduleError::at(0, Failure::TableShape))?;
        Ok(Self::from_fields(
            shape,
            [caps.inputs, caps.meta, caps.levels, caps.scratch],
            live,
        )?)
    }

    /// Declares the tables `image` needs, live over `live`.
    pub(crate) fn declare(
        shape: &mut Shape,
        image: &RecordImage,
        live: RangeInclusive<u32>,
    ) -> Result<Self, PlanError> {
        Self::from_fields(shape, image.fields(), live)
    }

    fn from_fields(
        shape: &mut Shape,
        [inputs, meta, levels, scratch]: [usize; 4],
        live: RangeInclusive<u32>,
    ) -> Result<Self, PlanError> {
        Ok(Self {
            inputs: shape.table(inputs, live.clone())?,
            meta: shape.table(meta, live.clone())?,
            levels: shape.table(levels, live.clone())?,
            scratch: shape.table(scratch, live)?,
        })
    }
}

/// A record run's device tables: the uploaded inputs and metadata, which the
/// kernels only read, and the reserved levels and scratch.
pub(crate) struct RecordBuffers {
    inputs: DeviceTable<F128>,
    meta: DeviceTable<F128>,
    levels: DeviceTable<F128>,
    scratch: DeviceTable<F128>,
}

impl RecordBuffers {
    /// Uploads `image` and reserves the rest.
    pub(crate) fn upload(
        ctx: &ProofContext,
        image: &RecordImage,
        ids: &RecordIds,
    ) -> Result<Self, GpuError> {
        let _span = tracing::info_span!(
            "cuda.hosted_records.upload",
            inputs = image.inputs.len(),
            meta = image.meta.len()
        )
        .entered();
        let [_, _, levels, scratch] = image.fields();
        Ok(Self {
            inputs: upload(ctx, ids.inputs, &image.inputs)?,
            meta: upload(ctx, ids.meta, &image.meta)?,
            levels: ctx.reserve(ids.levels, levels)?,
            scratch: ctx.reserve(ids.scratch, scratch)?,
        })
    }

    pub(crate) fn regions(&self) -> RecordRegions<&DeviceTable<F128>> {
        RecordRegions {
            inputs: &self.inputs,
            meta: &self.meta,
            levels: &self.levels,
            scratch: &self.scratch,
        }
    }
}

/// Uploads `values` as a read-only table: through one pinned staging slot when
/// they fit it, and otherwise by a direct copy that the context orders after
/// earlier work on the region. An image larger than a slot therefore uploads
/// instead of failing the staging capacity check.
fn upload(
    ctx: &ProofContext,
    id: TableId<F128>,
    values: &[F128],
) -> Result<DeviceTable<F128>, GpuError> {
    let slot = ctx.device().plan.upload_bytes() / size_of::<F128>();
    let table = if values.len() <= slot {
        PinnedUpload::new(ctx, values.len())?.upload(id, values)?
    } else {
        DeviceTable::from_host(ctx, id, values)?
    };
    Ok(table.into_read_only())
}

/// The handles of a record run's four tables.
#[derive(Clone, Copy, Debug)]
pub(crate) struct RecordRegions<T = Region> {
    pub(crate) inputs: T,
    pub(crate) meta: T,
    pub(crate) levels: T,
    pub(crate) scratch: T,
}

impl<T: Table> RecordRegions<T> {
    pub(crate) fn all(&self) -> [T; 4] {
        [self.inputs, self.meta, self.levels, self.scratch]
    }

    /// Whether each table holds `image`'s fields, the written ones allow it
    /// and no two overlap.
    fn fit(&self, image: &RecordImage) -> bool {
        let sized = (self.all().iter().zip(image.fields())).all(|(t, n)| t.region().fields >= n);
        let written = [self.levels, self.scratch]
            .iter()
            .all(|t| !t.region().read_only);
        sized && written && disjoint(self.all().map(Table::region))
    }
}

/// `HostedFoldArgs` in `cuda/device/hosted_records.cu`.
#[repr(C)]
pub(crate) struct FoldArgs {
    pub(crate) inputs: *const c_void,
    pub(crate) meta: *const c_void,
    pub(crate) levels: *const c_void,
    pub(crate) challenge: *const c_void,
    pub(crate) jobs_at: u32,
    pub(crate) jobs: u32,
    pub(crate) widest: u32,
    pub(crate) level_at: u32,
}

/// `HostedRoundArgs` in `cuda/device/hosted_records.cu`.
#[repr(C)]
pub(crate) struct RoundArgs {
    pub(crate) inputs: *const c_void,
    pub(crate) meta: *const c_void,
    pub(crate) levels: *const c_void,
    pub(crate) partials: *const c_void,
    pub(crate) pairs: u64,
    pub(crate) level_at: u32,
    pub(crate) view_at: u32,
    pub(crate) terms_at: u32,
    pub(crate) terms: u32,
    pub(crate) width: u32,
    pub(crate) blocks: u32,
}

/// `HostedReplyArgs` in `cuda/device/hosted_records.cu`.
#[repr(C)]
pub(crate) struct ReplyArgs {
    pub(crate) partials: *const c_void,
    pub(crate) coefficient: *const c_void,
    pub(crate) out: *const c_void,
    pub(crate) blocks: u32,
    pub(crate) width: u32,
    pub(crate) degree: u32,
    pub(crate) reserved: u32,
}

/// `HostedEndpointArgs` in `cuda/device/hosted_records.cu`.
#[repr(C)]
pub(crate) struct EndpointArgs {
    pub(crate) inputs: *const c_void,
    pub(crate) meta: *const c_void,
    pub(crate) levels: *const c_void,
    pub(crate) out: *const c_void,
    pub(crate) level_at: u32,
    pub(crate) view_at: u32,
    pub(crate) columns_at: u32,
    pub(crate) len: u32,
}

/// `HostedIndicatorArgs` in `cuda/device/hosted_records.cu`.
#[repr(C)]
pub(crate) struct IndicatorArgs {
    pub(crate) meta: *const c_void,
    pub(crate) partials: *const c_void,
    pub(crate) point: [*const c_void; MAX_ROUNDS],
    pub(crate) records: u64,
    pub(crate) bank_at: u32,
    pub(crate) words: u32,
    pub(crate) count: u32,
    pub(crate) rounds: u32,
    pub(crate) blocks: u32,
    pub(crate) groups: u32,
}

/// `HostedCollectArgs` in `cuda/device/hosted_records.cu`.
#[repr(C)]
pub(crate) struct CollectArgs {
    pub(crate) partials: *const c_void,
    pub(crate) out: *const c_void,
    pub(crate) blocks: u32,
    pub(crate) first: u32,
    pub(crate) len: u32,
    pub(crate) reserved: u32,
}

const _: () = assert!(size_of::<FoldArgs>() == 4 * 8 + 4 * 4);
const _: () = assert!(size_of::<RoundArgs>() == 5 * 8 + 6 * 4);
const _: () = assert!(size_of::<ReplyArgs>() == 3 * 8 + 4 * 4);
const _: () = assert!(size_of::<EndpointArgs>() == 4 * 8 + 4 * 4);
const _: () = assert!(size_of::<IndicatorArgs>() == (3 + MAX_ROUNDS) * 8 + 6 * 4);
const _: () = assert!(size_of::<CollectArgs>() == 2 * 8 + 4 * 4);

/// One kernel launch of a record step.
#[derive(Clone, Copy)]
pub(crate) enum Launch<'a> {
    Fold(&'a FoldArgs),
    Round(&'a RoundArgs),
    Reply(&'a ReplyArgs),
    Endpoint(&'a EndpointArgs),
    Indicators(&'a IndicatorArgs),
    Collect(&'a CollectArgs),
}

/// The only device calls a record step makes: kernel launches. None waits.
pub(crate) trait Kernels {
    /// Enqueues `launch` on `stream` and returns its launch status.
    ///
    /// # Safety
    /// Every address in the arguments is live device memory of the length the
    /// kernel reads or writes, and stays so until the kernel completes.
    unsafe fn launch(&self, launch: Launch<'_>, stream: Handle) -> Status;
}

macro_rules! launchers {
    ($($symbol:literal => fn $name:ident($args:ty);)*) => {
        #[cfg(feature = "cuda")]
        mod raw {
            use super::*;
            extern "C" {
                $(#[link_name = $symbol] pub(super) fn $name(args: *const $args, stream: Handle) -> Status;)*
            }
        }
        $(
            /// The launcher in `cuda/device/hosted_records.cu`, counted in the
            /// device telemetry.
            #[cfg(feature = "cuda")]
            unsafe fn $name(args: *const $args, stream: Handle) -> Status {
                telemetry::called($symbol);
                // SAFETY: forwarded from the caller; the launcher copies `args`.
                unsafe { raw::$name(args, stream) }
            }
            /// Without a device the launcher reports `cudaErrorNoDevice`.
            #[cfg(not(feature = "cuda"))]
            unsafe fn $name(_: *const $args, _: Handle) -> Status {
                ERROR_NO_DEVICE
            }
        )*
    };
}

launchers! {
    "bjg_hosted_records_fold" => fn bjg_hosted_records_fold(FoldArgs);
    "bjg_hosted_records_round" => fn bjg_hosted_records_round(RoundArgs);
    "bjg_hosted_records_reply" => fn bjg_hosted_records_reply(ReplyArgs);
    "bjg_hosted_records_endpoint" => fn bjg_hosted_records_endpoint(EndpointArgs);
    "bjg_hosted_records_indicators" => fn bjg_hosted_records_indicators(IndicatorArgs);
    "bjg_hosted_records_collect" => fn bjg_hosted_records_collect(CollectArgs);
}

/// The CUDA launchers of `cuda/device/hosted_records.cu`.
pub(crate) struct Cuda;

impl Kernels for Cuda {
    unsafe fn launch(&self, launch: Launch<'_>, stream: Handle) -> Status {
        // SAFETY: forwarded from this function's contract.
        unsafe {
            match launch {
                Launch::Fold(args) => bjg_hosted_records_fold(args, stream),
                Launch::Round(args) => bjg_hosted_records_round(args, stream),
                Launch::Reply(args) => bjg_hosted_records_reply(args, stream),
                Launch::Endpoint(args) => bjg_hosted_records_endpoint(args, stream),
                Launch::Indicators(args) => bjg_hosted_records_indicators(args, stream),
                Launch::Collect(args) => bjg_hosted_records_collect(args, stream),
            }
        }
    }
}

/// The device addresses one step reads and writes.
struct Leased {
    inputs: *const c_void,
    meta: *const c_void,
    levels: *const c_void,
    scratch: *const c_void,
}

/// The checked launches of one image over fixed tables.
pub(crate) struct RecordCore<'a, T> {
    plan: Option<&'a RecordPlan>,
    image: &'a RecordImage,
    tables: RecordRegions<T>,
}

impl<'a, T: Table> RecordCore<'a, T> {
    /// Refuses a plan checked against another image shape and short,
    /// read-only or overlapping tables.
    pub(crate) fn new(
        plan: &'a RecordPlan,
        image: &'a RecordImage,
        tables: RecordRegions<T>,
    ) -> Result<Self, ScheduleError> {
        if !plan.binds(image) {
            return Err(ScheduleError::at(0, Failure::TableShape));
        }
        let mut core = Self::for_batch(image, tables)?;
        core.plan = Some(plan);
        Ok(core)
    }

    pub(crate) fn for_batch(
        image: &'a RecordImage,
        tables: RecordRegions<T>,
    ) -> Result<Self, ScheduleError> {
        tables
            .fit(image)
            .then_some(Self {
                plan: None,
                image,
                tables,
            })
            .ok_or(ScheduleError::at(0, Failure::TableShape))
    }

    /// Matches the step's op against the plan and enqueues its launches.
    pub(crate) fn enqueue(
        &self,
        step: &impl Slots<T>,
        kernels: &impl Kernels,
    ) -> Result<(i32, u8), Failure> {
        let planned = self
            .plan
            .ok_or(Failure::Sink)?
            .step_for(step.index(), step.op())?;
        self.emit(step, kernels, planned)
    }

    /// Emits a round or terminal for a checked batch. Draws are relative to
    /// this member, beginning with its coefficient at draw 0.
    pub(crate) fn emit(
        &self,
        step: &impl Slots<T>,
        kernels: &impl Kernels,
        planned: RecordStep,
    ) -> Result<(i32, u8), Failure> {
        let t = &self.tables;
        let leased = Leased {
            inputs: step.input(t.inputs)?,
            meta: step.input(t.meta)?,
            levels: step.input(t.levels)?,
            scratch: step.input(t.scratch)?,
        };
        match planned {
            RecordStep::Round { round, degree } => {
                if self.image.degrees.get(round) != Some(&degree) {
                    return Err(Failure::TableShape);
                }
                self.round(step, kernels, &leased, round, degree)
            }
            RecordStep::Terminal { first, len } => {
                if len == 0
                    || first
                        .checked_add(len)
                        .is_none_or(|end| end > self.image.outputs.len())
                {
                    return Err(Failure::TableShape);
                }
                let status = match self.image.outputs {
                    RecordOutputs::Columns(_) => self.endpoint(step, kernels, &leased, first, len),
                    RecordOutputs::Indicators { count, words } => {
                        self.indicators(step, kernels, &leased, (first, len), (count, words))
                    }
                }?;
                Ok((status, 0))
            }
        }
    }

    /// The fold that binds round `bound` with draw `bound + 1`, if any level
    /// binds there.
    fn fold(
        &self,
        step: &impl Slots<T>,
        leased: &Leased,
        bound: usize,
    ) -> Result<Option<FoldArgs>, Failure> {
        let jobs = *self.image.jobs.get(bound).ok_or(Failure::TableShape)?;
        if jobs.count == 0 {
            return Ok(None);
        }
        Ok(Some(FoldArgs {
            inputs: leased.inputs,
            meta: leased.meta,
            levels: leased.levels,
            challenge: step.draw(bound + 1)?,
            jobs_at: jobs.at,
            jobs: jobs.count,
            widest: jobs.widest,
            level_at: self.image.level_at,
        }))
    }

    fn round(
        &self,
        step: &impl Slots<T>,
        kernels: &impl Kernels,
        leased: &Leased,
        round: usize,
        degree: usize,
    ) -> Result<(i32, u8), Failure> {
        let image = self.image;
        let fold = match round.checked_sub(1) {
            Some(bound) => self.fold(step, leased, bound)?,
            None => None,
        };
        let pairs = 1u64 << (image.rounds - round - 1);
        let blocks = pairs.div_ceil(THREADS as u64).min(MAX_BLOCKS as u64) as u32;
        let width = image.width.min(degree + 1) as u32;
        let args = RoundArgs {
            inputs: leased.inputs,
            meta: leased.meta,
            levels: leased.levels,
            partials: leased.scratch,
            pairs,
            level_at: image.level_at,
            view_at: image.views[round],
            terms_at: image.terms_at,
            terms: image.terms,
            width: image.width as u32,
            blocks,
        };
        let (out, stream) = step.destination();
        let reply = ReplyArgs {
            partials: leased.scratch,
            coefficient: step.draw(0)?,
            out: out.cast_const(),
            blocks,
            width,
            degree: degree as u32,
            reserved: 0,
        };
        let launches = fold.as_ref().map(Launch::Fold).into_iter();
        let launches: Vec<_> = launches
            .chain([Launch::Round(&args), Launch::Reply(&reply)])
            .collect();
        let _span =
            tracing::info_span!("cuda.hosted_records.round", round, pairs, blocks).entered();
        // SAFETY: every address is a leased table or this step's draw slot, sized
        // and disjoint as `new` checked, and the reply writes `degree + 1` fields.
        let status = unsafe { launch_all(kernels, stream, &launches) };
        Ok((
            status,
            u8::try_from(degree).map_err(|_| Failure::TableShape)?,
        ))
    }

    fn endpoint(
        &self,
        step: &impl Slots<T>,
        kernels: &impl Kernels,
        leased: &Leased,
        first: usize,
        len: usize,
    ) -> Result<Status, Failure> {
        let image = self.image;
        let fold = match (first, image.rounds.checked_sub(1)) {
            (0, Some(bound)) => self.fold(step, leased, bound)?,
            _ => None,
        };
        let (out, stream) = step.destination();
        let args = EndpointArgs {
            inputs: leased.inputs,
            meta: leased.meta,
            levels: leased.levels,
            out: out.cast_const(),
            level_at: image.level_at,
            view_at: image.views[image.rounds],
            columns_at: image.outputs_at + first as u32,
            len: len as u32,
        };
        let launches = fold.as_ref().map(Launch::Fold).into_iter();
        let launches: Vec<_> = launches.chain([Launch::Endpoint(&args)]).collect();
        let _span = tracing::info_span!("cuda.hosted_records.endpoint", first, len).entered();
        // SAFETY: as for `round`; the op's destination holds its `len` slots.
        Ok(unsafe { launch_all(kernels, stream, &launches) })
    }

    fn indicators(
        &self,
        step: &impl Slots<T>,
        kernels: &impl Kernels,
        leased: &Leased,
        (first, len): (usize, usize),
        (count, words): (usize, usize),
    ) -> Result<Status, Failure> {
        let rounds = self.image.rounds;
        let records = 1u64 << rounds;
        let blocks = records
            .div_ceil(THREADS as u64)
            .min(INDICATOR_BLOCKS as u64) as u32;
        let mut point = [std::ptr::null(); MAX_ROUNDS];
        for (k, pointer) in point.iter_mut().take(rounds).enumerate() {
            *pointer = step.draw(k + 1)?;
        }
        let sums = IndicatorArgs {
            meta: leased.meta,
            partials: leased.scratch,
            point,
            records,
            bank_at: self.image.outputs_at,
            words: words as u32,
            count: count as u32,
            rounds: rounds as u32,
            blocks,
            groups: count.div_ceil(GROUP) as u32,
        };
        let (out, stream) = step.destination();
        let collect = CollectArgs {
            partials: leased.scratch,
            out: out.cast_const(),
            blocks,
            first: first as u32,
            len: len as u32,
            reserved: 0,
        };
        let launches = match first {
            0 => vec![Launch::Indicators(&sums), Launch::Collect(&collect)],
            _ => vec![Launch::Collect(&collect)],
        };
        let _span =
            tracing::info_span!("cuda.hosted_records.indicators", first, len, count).entered();
        // SAFETY: as for `round`; the scratch holds every group's partials.
        Ok(unsafe { launch_all(kernels, stream, &launches) })
    }
}

/// Enqueues `launches` in order and returns the first failing status.
///
/// # Safety
/// As for [`Kernels::launch`], for every launch.
unsafe fn launch_all(kernels: &impl Kernels, stream: Handle, launches: &[Launch<'_>]) -> Status {
    for &launch in launches {
        // SAFETY: forwarded from this function's contract.
        let status = unsafe { kernels.launch(launch, stream) };
        if status != SUCCESS {
            return status;
        }
    }
    SUCCESS
}

/// A hosted record member compiled against one device shape: its lowered
/// image, its validated standalone schedule, compiled for the device, and the
/// arena tables they share. Only [`HostedRecords::new`] uploads it, so a
/// producer launches the plan of its own image, schedule and tables.
pub struct RecordProgram {
    image: RecordImage,
    plan: RecordPlan,
    schedule: SchedulePlan,
    ids: RecordIds,
    /// The input claim's slot and the schedule's field slot count.
    claim: (usize, usize),
}

impl RecordProgram {
    /// Checks `schedule` against `image` with [`RecordPlan::new`], then
    /// compiles it and declares the image's tables in `shape`, live over
    /// `live`.
    pub fn new(
        shape: &mut Shape,
        image: RecordImage,
        schedule: Schedule,
        live: RangeInclusive<u32>,
    ) -> Result<Self, ScheduleError> {
        let plan = RecordPlan::new(&schedule, &image)?;
        let slot = (schedule.batch_claim())
            .map(|claim| claim.inputs.start as usize)
            .ok_or(ScheduleError::at(0, Failure::ClaimShape))?;
        let claim = (slot, schedule.slot_counts().0 as usize);
        let ids = RecordIds::declare(shape, &image, live)?;
        let schedule = SchedulePlan::new(shape, schedule)?;
        Ok(Self {
            image,
            plan,
            schedule,
            ids,
            claim,
        })
    }

    pub fn image(&self) -> &RecordImage {
        &self.image
    }

    pub fn plan(&self) -> &RecordPlan {
        &self.plan
    }

    /// The schedule's host values: the member's input claim in its slot.
    pub fn values(&self, input_claim: F128) -> Values {
        let (slot, slots) = self.claim;
        let mut fields = vec![None; slots];
        fields[slot] = Some(input_claim);
        Values::new(fields, Vec::new())
    }

    /// The batch point of a run of this program: draws `1..=rounds`.
    pub fn batch_point<'r>(&self, run: &'r Run) -> Result<&'r [F128], HostedRecordError> {
        self.receipt(run)?;
        run.records.squeezed.get(1..).ok_or(HostedRecordError::Run)
    }

    /// A singleton keeps its input claim. Other members evaluate their last
    /// weighted message at the final challenge and remove the batch coefficient.
    pub fn terminal(&self, run: &Run) -> Result<DeviceMemberTerminal, HostedRecordError> {
        self.receipt(run)?;
        let records = &run.records;
        let (&coefficient, point) =
            (records.squeezed.split_first()).ok_or(HostedRecordError::Run)?;
        let final_claim = if let Some(claim) = self.image.singleton_claim {
            claim
        } else {
            let challenge = *point.last().ok_or(HostedRecordError::Run)?;
            let last = records.rounds.last().ok_or(HostedRecordError::Run)?;
            let (&c0, rest) = (last.compressed.split_first()).ok_or(HostedRecordError::Run)?;
            let high = rest
                .iter()
                .rev()
                .fold(F128::from_raw(0), |sum, &c| sum * challenge + c);
            let weighted = c0 + challenge * (last.omitted + challenge * high);
            let inverse = coefficient.inverse().ok_or(HostedRecordError::Run)?;
            weighted * inverse
        };
        Ok(DeviceMemberTerminal {
            coefficient,
            final_claim,
            output_claims: records.computed.clone(),
            completion: DeviceCompletion::Wire,
        })
    }

    /// Checks that `run` has exactly this program's receipt: one message per
    /// round at its degree, the coefficient and one draw per round, one grind
    /// per round and one field per output.
    fn receipt(&self, run: &Run) -> Result<(), HostedRecordError> {
        let records = &run.records;
        let rounds = self.image.rounds;
        let messages = records.rounds.len() == rounds
            && (records.rounds.iter().zip(&self.image.degrees))
                .all(|(message, &degree)| message.compressed.len() == degree);
        let exact = messages
            && records.squeezed.len() == rounds + 1
            && records.nonces.len() == rounds
            && records.digests.is_empty()
            && records.computed.len() == self.image.outputs.len();
        exact.then_some(()).ok_or(HostedRecordError::Run)
    }
}

/// The standalone producer of one hosted record member: a [`RecordProgram`]
/// with its image uploaded, its levels and scratch reserved and its schedule
/// prepared, all in one context. The device tables are private, so every
/// launch reads the metadata of the program's own image, and the producer
/// only runs the program's own compiled schedule.
pub struct HostedRecords<'a> {
    program: &'a RecordProgram,
    prepared: PreparedSchedule<'a>,
    buffers: RecordBuffers,
}

impl<'a> HostedRecords<'a> {
    /// Uploads `program`'s image and commands to `ctx` and reserves its
    /// levels and scratch.
    pub fn new(ctx: &ProofContext, program: &'a RecordProgram) -> Result<Self, ScheduleError> {
        let buffers = RecordBuffers::upload(ctx, &program.image, &program.ids)?;
        let prepared = program.schedule.prepare(ctx)?;
        let records = Self {
            program,
            prepared,
            buffers,
        };
        let _ = records.producer()?;
        Ok(records)
    }

    pub fn program(&self) -> &'a RecordProgram {
        self.program
    }

    /// The compute launches the host submits for one run.
    pub fn launches(&self, mode: TailMode) -> Result<usize, ScheduleError> {
        self.prepared.launches(&self.producer()?, mode)
    }

    /// Runs the program's schedule from `start` with `values`.
    pub fn run(
        &self,
        start: &EndState,
        values: &Values,
        mode: TailMode,
    ) -> Result<Run, ScheduleError> {
        self.prepared.run(start, values, &self.producer()?, mode)
    }

    fn producer(&self) -> Result<Bound<'_>, ScheduleError> {
        let regions = self.buffers.regions();
        Ok(Bound {
            core: RecordCore::new(&self.program.plan, &self.program.image, regions)?,
            inputs: regions.all(),
        })
    }
}

/// The schedule producer over a [`HostedRecords`]' own tables.
struct Bound<'a> {
    core: RecordCore<'a, &'a DeviceTable<F128>>,
    inputs: [&'a DeviceTable<F128>; 4],
}

impl Producer for Bound<'_> {
    fn inputs(&self) -> &[&DeviceTable<F128>] {
        &self.inputs
    }

    fn enqueue(&self, step: ProducerStep<'_>) -> Result<(i32, u8), Failure> {
        self.core.enqueue(&step, &Cuda)
    }
}

#[cfg(test)]
pub(in crate::device::schedule) mod tests;
