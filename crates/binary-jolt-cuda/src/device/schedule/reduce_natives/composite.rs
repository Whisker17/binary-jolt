use std::ffi::c_void;
use std::mem::size_of;
use std::ops::RangeInclusive;
use std::ptr;
#[cfg(feature = "cuda")]
use std::sync::Mutex;

use binary_jolt_arith::{Layout, SHEET_COLUMNS};
#[cfg(feature = "cuda")]
use binary_jolt_transcript::schedule::{
    run_host_segment, OpSink, ProducerInputs, Reduction, RoundMessage, RunRecords,
};
use binary_jolt_transcript::schedule::{
    EndState, Failure, FieldSource, Op, RoundEncoding, RoundForm, Run, Schedule, Values,
};
#[cfg(feature = "cuda")]
use binary_jolt_transcript::LaneKeccak;
#[cfg(feature = "cuda")]
use binary_jolt_verifier::transcript::BinaryJoltTranscript;
use jolt_field::F128;
#[cfg(feature = "cuda")]
use jolt_transcript::{protocol_tag, ProverState};

use super::super::hosted_records::{
    Cuda as HostedCuda, Kernels as HostedKernels, RecordBuffers, RecordCore, RecordIds,
    RecordImage, RecordRegions, RecordStep,
};
use super::super::outer::{Region, Slots, Table};
use super::super::reduce_family::{
    Cuda as FamilyCuda, FamilyCore, Kernels as FamilyKernels, PreparedFamily,
    DEGREE as FAMILY_DEGREE,
};
use super::super::{
    coalesce_outputs, PreparedSchedule, Producer, ProducerStep, ScheduleError, SchedulePlan,
    TailMode,
};
use super::{
    constants, Cuda, Kernels, NativesBufferIds, NativesBuffers, NativesCore, NativesInputs,
    NativesLayout, NativesPlan, NativesRegions, NativesStep, COEFFICIENTS, MEMBERS,
    SCRATCH_COLUMNS,
};
use crate::device::budget::REDUCE_CYCLES;
#[cfg(feature = "cuda")]
use crate::device::context::lock;
#[cfg(not(feature = "cuda"))]
use crate::device::ffi::ERROR_NO_DEVICE;
#[cfg(feature = "cuda")]
use crate::device::ffi::{cuda_memcpy_async, MEMCPY_DEVICE_TO_DEVICE};
use crate::device::ffi::{Handle, Status, SUCCESS};
use crate::device::whir::ResidentTraceRows;
use crate::device::{DeviceTable, PlanError, ProofContext, Shape, TableId};

// Pre-launched native round 0 reuses `scratch[SCRATCH_COLUMNS..]` for the four
// batching coefficients and its staged round-0 polynomial before `point_kernel`.
const _: () = assert!(MEMBERS + COEFFICIENTS <= SHEET_COLUMNS);

/// Member indices relative to the input and coefficient ranges of the batch
/// claim. The schedule records those ranges and the draw order. The caller
/// supplies the correspondence between the claims and the relation kernels.
#[derive(Clone, Debug)]
pub struct CompositeMembers {
    /// Bytecode, RAM, Bits and mirror, in the order the native kernel expects.
    pub natives: [usize; MEMBERS],
    pub family: Option<CompositeFamily>,
    /// Claim indices for the record images, in recorder output order.
    pub hosted: Vec<usize>,
}

#[derive(Clone, Copy, Debug)]
pub struct CompositeFamily {
    pub claim: usize,
    pub rounds: usize,
}

#[derive(Debug)]
struct CompositePlan {
    schedule: Schedule,
    members: Vec<Member>,
    native_draws: [usize; MEMBERS],
    coefficients: Vec<usize>,
    input_start: u32,
    challenges: Vec<usize>,
    steps: Vec<Option<CompositeStep>>,
    native_degree: usize,
    round_fields: usize,
    scale_fields: usize,
}

#[derive(Clone, Copy, Debug)]
enum Relation {
    Family,
    Record(usize),
}

#[derive(Debug)]
struct Member {
    relation: Relation,
    claim: usize,
    offset: usize,
    degrees: Vec<usize>,
    outputs: usize,
    scale: Option<usize>,
}

impl Member {
    fn degree(&self, round: usize) -> usize {
        round
            .checked_sub(self.offset)
            .map_or(1, |local| self.degrees[local])
    }
}

#[derive(Clone, Copy, Debug)]
enum CompositeStep {
    Round {
        round: usize,
        degree: usize,
        primary: usize,
    },
    Terminal {
        first: usize,
        len: usize,
        slot: u32,
    },
}

impl CompositePlan {
    fn new(
        schedule: Schedule,
        layout: &NativesLayout,
        members: CompositeMembers,
        hosted: &[RecordImage],
    ) -> Result<Self, ScheduleError> {
        let shape = |index| ScheduleError::at(index, Failure::TableShape);
        let log_t = layout.log_t();
        if members.hosted.len() != hosted.len()
            || members
                .family
                .is_some_and(|family| !(1..=log_t).contains(&family.rounds))
            || hosted
                .iter()
                .any(|image| image.rounds() > log_t || image.degrees().contains(&0))
        {
            return Err(shape(0));
        }
        let claim = schedule
            .batch_claim()
            .ok_or(ScheduleError::at(0, Failure::ClaimShape))?;
        let mut indices: Vec<_> = members
            .natives
            .into_iter()
            .chain(members.family.map(|family| family.claim))
            .chain(members.hosted.iter().copied())
            .collect();
        indices.sort_unstable();
        if indices.len() != claim.inputs.len as usize
            || indices.into_iter().ne(0..claim.inputs.len as usize)
        {
            return Err(ScheduleError::at(0, Failure::ClaimShape));
        }

        let schedule = coalesce_outputs(schedule)?;
        let mut coefficients = vec![None; claim.coefficients.len as usize];
        let mut challenges = Vec::with_capacity(log_t);
        let mut steps = vec![None; schedule.ops().len()];
        let native_degree = layout.degree();
        let mut scale_fields = 0;
        let mut member = |relation, index: usize, degrees: Vec<usize>, outputs| {
            let offset = log_t - degrees.len();
            let scale = (offset != 0).then(|| {
                let field = scale_fields;
                scale_fields += 1;
                field
            });
            Member {
                relation,
                claim: index,
                offset,
                degrees,
                outputs,
                scale,
            }
        };
        let mut extra = Vec::new();
        if let Some(family) = members.family {
            extra.push(member(
                Relation::Family,
                family.claim,
                vec![FAMILY_DEGREE; family.rounds],
                0,
            ));
        }
        for (i, (&index, image)) in members.hosted.iter().zip(hosted).enumerate() {
            extra.push(member(
                Relation::Record(i),
                index,
                image.degrees().to_vec(),
                image.outputs().len(),
            ));
        }
        let output_count = SHEET_COLUMNS + extra.iter().map(|member| member.outputs).sum::<usize>();
        let (mut draws, mut rounds, mut outputs, mut absorbed) = (0, 0, 0, 0);
        let mut round_fields = 0;
        for (index, &op) in schedule.ops().iter().enumerate() {
            match op {
                Op::Absorb {
                    values,
                    source: FieldSource::Slots,
                    ..
                } if rounds == 0 => {
                    if values.start != claim.inputs.start + absorbed
                        || values.len > claim.inputs.len - absorbed
                        || coefficients.iter().any(Option::is_some)
                    {
                        return Err(ScheduleError::at(index, Failure::ClaimShape));
                    }
                    absorbed += values.len;
                }
                Op::Squeeze { into } => {
                    for slot in into.start..into.start + into.len {
                        if (claim.inputs.start..claim.inputs.start + claim.inputs.len)
                            .contains(&slot)
                        {
                            return Err(ScheduleError::at(index, Failure::ClaimShape));
                        }
                        if let Some(coefficient) = slot
                            .checked_sub(claim.coefficients.start)
                            .and_then(|offset| coefficients.get_mut(offset as usize))
                        {
                            if absorbed != claim.inputs.len
                                || rounds != 0
                                || coefficient.replace(draws).is_some()
                            {
                                return Err(ScheduleError::at(index, Failure::ClaimShape));
                            }
                        }
                        if challenges.len() < rounds {
                            challenges.push(draws);
                        }
                        draws += 1;
                    }
                }
                Op::AbsorbRound {
                    round,
                    form: RoundForm::Plain { degree },
                    encoding: RoundEncoding::Private,
                } => {
                    if round as usize != rounds
                        || rounds >= log_t
                        || challenges.len() != rounds
                        || coefficients.iter().any(Option::is_none)
                    {
                        return Err(shape(index));
                    }
                    let (mut primary, mut widest) = (0, native_degree);
                    for (i, member) in extra.iter().enumerate() {
                        let width = member.degree(rounds);
                        round_fields = round_fields.max(widest.min(width) + 1);
                        if width > widest {
                            (primary, widest) = (i + 1, width);
                        }
                    }
                    if degree != widest {
                        return Err(shape(index));
                    }
                    steps[index] = Some(CompositeStep::Round {
                        round: rounds,
                        degree,
                        primary,
                    });
                    rounds += 1;
                }
                Op::Absorb {
                    values,
                    source: FieldSource::Computed,
                    ..
                } if values.len != 0 => {
                    let len = values.len as usize;
                    if challenges.len() != log_t || len > output_count - outputs {
                        return Err(shape(index));
                    }
                    steps[index] = Some(CompositeStep::Terminal {
                        first: outputs,
                        len,
                        slot: values.start,
                    });
                    outputs += len;
                }
                Op::Label(_) | Op::AbsorbDigest { .. } | Op::Grind { .. } => {}
                _ => return Err(shape(index)),
            }
        }
        let end = schedule.ops().len();
        if rounds != log_t || challenges.len() != rounds || outputs != output_count {
            return Err(shape(end));
        }
        let coefficients = coefficients
            .into_iter()
            .collect::<Option<Vec<_>>>()
            .ok_or(ScheduleError::at(end, Failure::ClaimShape))?;
        Ok(Self {
            schedule,
            members: extra,
            native_draws: members.natives.map(|index| coefficients[index]),
            coefficients,
            input_start: claim.inputs.start,
            challenges,
            steps,
            native_degree,
            round_fields,
            scale_fields,
        })
    }

    fn family(&self) -> Option<&Member> {
        self.members
            .first()
            .filter(|member| matches!(member.relation, Relation::Family))
    }

    fn temporary_fields(&self) -> usize {
        self.round_fields + self.scale_fields
    }
}

/// A member's projection of a shared producer step. Logical draws begin with
/// its own coefficients and continue with the batch point.
struct MemberSlots<'a, S> {
    step: &'a S,
    coefficients: &'a [usize],
    challenges: &'a [usize],
    out: *mut c_void,
    scaled: Option<*const c_void>,
}

impl<T, S: Slots<T>> Slots<T> for MemberSlots<'_, S> {
    fn index(&self) -> usize {
        self.step.index()
    }

    fn op(&self) -> Op {
        self.step.op()
    }

    fn draw(&self, index: usize) -> Result<*const c_void, Failure> {
        if let (0, Some(scaled)) = (index, self.scaled) {
            return Ok(scaled);
        }
        let global = self
            .coefficients
            .get(index)
            .or_else(|| self.challenges.get(index - self.coefficients.len()))
            .ok_or(Failure::UnsetValue)?;
        self.step.draw(*global)
    }

    fn input(&self, table: T) -> Result<*const c_void, Failure> {
        self.step.input(table)
    }

    fn destination(&self) -> (*mut c_void, Handle) {
        (self.out, self.step.destination().1)
    }
}

struct AddRound {
    out: *mut c_void,
    source: *const c_void,
    degree: usize,
    source_degree: usize,
}

#[repr(C)]
struct ScaleRound {
    coefficient: *const c_void,
    challenge: *const c_void,
    weight: *mut c_void,
    out: *mut c_void,
    claim: [u64; 2],
}

trait RoundKernels {
    fn add(&self, args: AddRound, stream: Handle) -> Status;
    fn scale(&self, args: ScaleRound, stream: Handle) -> Status;
    fn copy(
        &self,
        out: *mut c_void,
        source: *const c_void,
        fields: usize,
        stream: Handle,
    ) -> Status;
}

impl RoundKernels for Cuda {
    fn add(&self, args: AddRound, stream: Handle) -> Status {
        add_round(args, stream)
    }

    fn scale(&self, args: ScaleRound, stream: Handle) -> Status {
        scale_round(args, stream)
    }

    fn copy(
        &self,
        out: *mut c_void,
        source: *const c_void,
        fields: usize,
        stream: Handle,
    ) -> Status {
        copy_round(out, source, fields, stream)
    }
}

#[cfg(feature = "cuda")]
fn add_round(args: AddRound, stream: Handle) -> Status {
    extern "C" {
        fn bjg_reduce_add_round(
            out: *mut c_void,
            source: *const c_void,
            degree: u32,
            source_degree: u32,
            stream: Handle,
        ) -> Status;
    }
    crate::device::telemetry::called("bjg_reduce_add_round");
    // SAFETY: enqueue validates the round widths. Each pointer refers to
    // leased staging of the corresponding width plus its linear coefficient.
    unsafe {
        bjg_reduce_add_round(
            args.out,
            args.source,
            args.degree as u32,
            args.source_degree as u32,
            stream,
        )
    }
}

#[cfg(not(feature = "cuda"))]
fn add_round(args: AddRound, _: Handle) -> Status {
    let _ = (args.out, args.source, args.degree, args.source_degree);
    ERROR_NO_DEVICE
}

#[cfg(feature = "cuda")]
fn scale_round(args: ScaleRound, stream: Handle) -> Status {
    extern "C" {
        fn bjg_reduce_scale_round(args: *const ScaleRound, stream: Handle) -> Status;
    }
    crate::device::telemetry::called("bjg_reduce_scale_round");
    // SAFETY: the pointers name checked draw slots, a leased weight, and
    // either two writable round fields or a null output at activation.
    unsafe { bjg_reduce_scale_round(&raw const args, stream) }
}

#[cfg(not(feature = "cuda"))]
fn scale_round(_: ScaleRound, _: Handle) -> Status {
    ERROR_NO_DEVICE
}

#[cfg(feature = "cuda")]
fn copy_round(out: *mut c_void, source: *const c_void, fields: usize, stream: Handle) -> Status {
    // SAFETY: `source` holds `fields` staged round-0 coefficients in leased
    // native scratch written on `stream` before this graph launched, and `out`
    // is this step's writable round-staging destination on the same stream.
    unsafe {
        cuda_memcpy_async(
            out,
            source,
            fields * size_of::<F128>(),
            MEMCPY_DEVICE_TO_DEVICE,
            stream,
        )
    }
}

#[cfg(not(feature = "cuda"))]
fn copy_round(_: *mut c_void, _: *const c_void, _: usize, _: Handle) -> Status {
    ERROR_NO_DEVICE
}

struct Emitters<'a, N, F, H, R> {
    natives: &'a N,
    family: &'a F,
    hosted: &'a H,
    round: &'a R,
}

struct CompositeCore<'a, T> {
    plan: &'a CompositePlan,
    natives: NativesCore<'a, T>,
    family: Option<&'a FamilyCore<'a, T>>,
    hosted: Vec<RecordCore<'a, T>>,
    temporary: Option<T>,
    values: Option<&'a Values>,
    prelaunched_round0: bool,
}

impl<T: Table> CompositeCore<'_, T> {
    fn enqueue(
        &self,
        step: &impl Slots<T>,
        emitters: &Emitters<
            '_,
            impl Kernels,
            impl FamilyKernels,
            impl HostedKernels,
            impl RoundKernels,
        >,
    ) -> Result<(Status, u8), Failure> {
        let plan = self.plan;
        let planned = plan
            .steps
            .get(step.index())
            .copied()
            .flatten()
            .filter(|_| plan.schedule.ops().get(step.index()) == Some(&step.op()))
            .ok_or(Failure::TableShape)?;
        let (out, stream) = step.destination();
        let native_slots = |out| MemberSlots {
            step,
            coefficients: &plan.native_draws,
            challenges: &plan.challenges,
            out,
            scaled: None,
        };
        match planned {
            CompositeStep::Round {
                round,
                degree,
                primary,
            } => {
                let temporary = self.temporary.map(|table| step.input(table)).transpose()?;
                let order = std::iter::once(primary)
                    .chain((0..=plan.members.len()).filter(|&i| i != primary));
                for i in order {
                    if i == 0 && round == 0 && self.prelaunched_round0 {
                        let source = step
                            .input(self.natives.scratch())?
                            .wrapping_byte_add((SCRATCH_COLUMNS + MEMBERS) * size_of::<F128>());
                        let status = if i == primary {
                            emitters
                                .round
                                .copy(out, source, plan.native_degree + 1, stream)
                        } else {
                            emitters.round.add(
                                AddRound {
                                    out,
                                    source,
                                    degree,
                                    source_degree: plan.native_degree,
                                },
                                stream,
                            )
                        };
                        if status != SUCCESS {
                            return Ok((status, degree as u8));
                        }
                        continue;
                    }
                    let destination = if i == primary {
                        out
                    } else {
                        temporary.ok_or(Failure::TableShape)?.cast_mut()
                    };
                    let (status, width) = if let Some(index) = i.checked_sub(1) {
                        self.emit_member(
                            step,
                            emitters,
                            &plan.members[index],
                            round,
                            destination,
                            temporary,
                        )?
                    } else {
                        self.natives.emit(
                            &native_slots(destination),
                            emitters.natives,
                            NativesStep::Round {
                                round,
                                degree: plan.native_degree,
                            },
                        )?
                    };
                    if status != SUCCESS {
                        return Ok((status, degree as u8));
                    }
                    if i != primary {
                        let status = emitters.round.add(
                            AddRound {
                                out,
                                source: destination.cast_const(),
                                degree,
                                source_degree: usize::from(width),
                            },
                            stream,
                        );
                        if status != SUCCESS {
                            return Ok((status, degree as u8));
                        }
                    }
                }
                Ok((SUCCESS, degree as u8))
            }
            CompositeStep::Terminal { first, len, slot } => {
                let columns = SHEET_COLUMNS.saturating_sub(first).min(len);
                if columns != 0 {
                    let (status, _) = self.natives.emit(
                        &native_slots(out),
                        emitters.natives,
                        NativesStep::Terminal {
                            first,
                            len: columns,
                            slot,
                        },
                    )?;
                    if status != SUCCESS {
                        return Ok((status, 0));
                    }
                }
                let mut start = SHEET_COLUMNS;
                for member in &plan.members {
                    let Relation::Record(index) = member.relation else {
                        continue;
                    };
                    let end = start + member.outputs;
                    let lo = first.max(start);
                    let hi = (first + len).min(end);
                    if lo < hi {
                        let slots = MemberSlots {
                            step,
                            coefficients: &[plan.coefficients[member.claim]],
                            challenges: &plan.challenges[member.offset..],
                            out: out.wrapping_byte_add((lo - first) * size_of::<F128>()),
                            scaled: None,
                        };
                        let (status, _) = self.hosted[index].emit(
                            &slots,
                            emitters.hosted,
                            RecordStep::Terminal {
                                first: lo - start,
                                len: hi - lo,
                            },
                        )?;
                        if status != SUCCESS {
                            return Ok((status, 0));
                        }
                    }
                    start = end;
                }
                Ok((SUCCESS, 0))
            }
        }
    }

    fn emit_member(
        &self,
        step: &impl Slots<T>,
        emitters: &Emitters<
            '_,
            impl Kernels,
            impl FamilyKernels,
            impl HostedKernels,
            impl RoundKernels,
        >,
        member: &Member,
        round: usize,
        out: *mut c_void,
        temporary: Option<*const c_void>,
    ) -> Result<(Status, u8), Failure> {
        let plan = self.plan;
        let degree = member.degree(round);
        let scaled = member
            .scale
            .map(|scale| {
                let scratch = temporary.ok_or(Failure::TableShape)?;
                Ok(scratch.wrapping_byte_add((plan.round_fields + scale) * size_of::<F128>()))
            })
            .transpose()?;
        // The last idle challenge updates the weight before the first active round.
        if let Some(weight) = scaled.filter(|_| round <= member.offset) {
            let status =
                self.scale_member(step, emitters.round, member, round, weight.cast_mut(), out)?;
            if status != SUCCESS || round < member.offset {
                return Ok((status, degree as u8));
            }
        }
        let local = round - member.offset;
        let slots = MemberSlots {
            step,
            coefficients: &[plan.coefficients[member.claim]],
            challenges: &plan.challenges[member.offset..],
            out,
            scaled,
        };
        match member.relation {
            Relation::Family => {
                self.family
                    .ok_or(Failure::TableShape)?
                    .emit(&slots, emitters.family, local)
            }
            Relation::Record(index) => self.hosted[index].emit(
                &slots,
                emitters.hosted,
                RecordStep::Round {
                    round: local,
                    degree,
                },
            ),
        }
    }

    fn scale_member(
        &self,
        step: &impl Slots<T>,
        kernels: &impl RoundKernels,
        member: &Member,
        round: usize,
        weight: *mut c_void,
        out: *mut c_void,
    ) -> Result<Status, Failure> {
        let (coefficient, challenge) = if let Some(previous) = round.checked_sub(1) {
            (
                weight.cast_const(),
                step.draw(self.plan.challenges[previous])?,
            )
        } else {
            (
                step.draw(self.plan.coefficients[member.claim])?,
                ptr::null(),
            )
        };
        let (out, claim) = if round < member.offset {
            let claim = self
                .values
                .ok_or(Failure::UnsetValue)?
                .read_field(self.plan.input_start + member.claim as u32)?;
            (out, claim.to_raw())
        } else {
            (ptr::null_mut(), 0)
        };
        Ok(kernels.scale(
            ScaleRound {
                coefficient,
                challenge,
                weight,
                out,
                claim: [claim as u64, (claim >> 64) as u64],
            },
            step.destination().1,
        ))
    }
}

/// Arena declarations for one shared reduction schedule. Family jobs and work
/// are declared by their caller. The committed rows must already be resident.
#[derive(Debug)]
pub struct CompositeDeclaration {
    plan: CompositePlan,
    schedule: SchedulePlan,
    natives: NativesPlan,
    native_ids: NativesBufferIds,
    hosted: Vec<(RecordImage, RecordIds)>,
    temporary: Option<TableId<F128>>,
    live_at_reduce: bool,
}

impl CompositeDeclaration {
    /// Compiles the batch over the native cycle variables. Shorter windows
    /// align to its final round. Computed fields are native columns followed
    /// by hosted record outputs in recorder order.
    pub fn new(
        shape: &mut Shape,
        schedule: Schedule,
        layout: &Layout,
        members: CompositeMembers,
        hosted: Vec<RecordImage>,
        live: RangeInclusive<u32>,
    ) -> Result<Self, ScheduleError> {
        if live.is_empty() {
            return Err(PlanError::Lifetime {
                first: *live.start(),
                last: *live.end(),
            }
            .into());
        }
        let layout = NativesLayout::for_arena(layout, shape.log_t() as usize)?;
        let plan = CompositePlan::new(schedule, &layout, members, &hosted)?;
        let schedule = SchedulePlan::with_fused_grinds(shape, plan.schedule.clone())?;
        let native_ids = NativesBufferIds::declare(shape, &layout, live.clone())?;
        let natives = NativesPlan::for_layout(layout)?;
        let hosted = hosted
            .into_iter()
            .map(|image| {
                let ids = RecordIds::declare(shape, &image, live.clone())?;
                Ok::<_, ScheduleError>((image, ids))
            })
            .collect::<Result<Vec<_>, _>>()?;
        let live_at_reduce = live.contains(&REDUCE_CYCLES);
        let temporary = (plan.temporary_fields() != 0)
            .then(|| shape.table(plan.temporary_fields(), live))
            .transpose()?;
        Ok(Self {
            plan,
            schedule,
            natives,
            native_ids,
            hosted,
            temporary,
            live_at_reduce,
        })
    }

    /// Declares another schedule for the same native kernels and live stage.
    /// Only one variant runs, so both can lease the same native banks.
    pub(crate) fn with_family_schedule(
        &self,
        shape: &mut Shape,
        schedule: Schedule,
        members: CompositeMembers,
    ) -> Result<Self, ScheduleError> {
        let plan = CompositePlan::new(schedule, self.natives.layout(), members, &[])?;
        let schedule = SchedulePlan::with_fused_grinds(shape, plan.schedule.clone())?;
        let temporary = shape.table(plan.temporary_fields(), REDUCE_CYCLES..=REDUCE_CYCLES)?;
        let native_ids = &self.native_ids;
        Ok(Self {
            plan,
            schedule,
            natives: self.natives.clone(),
            native_ids: NativesBufferIds {
                consts: native_ids.consts,
                a: native_ids.a,
                b: native_ids.b,
                scratch: native_ids.scratch,
            },
            hosted: Vec::new(),
            temporary: Some(temporary),
            live_at_reduce: self.live_at_reduce,
        })
    }

    /// The coalesced schedule. Its computed fields and transcript are
    /// identical to those of the supplied schedule.
    pub fn lowered(&self) -> &Schedule {
        &self.plan.schedule
    }

    pub(crate) fn admits_inputs(&self, inputs: &NativesInputs<'_>) -> bool {
        inputs.checked_points(self.natives.layout()).is_some() && inputs.column_weights().is_some()
    }
}

#[cfg(feature = "cuda")]
struct PrologueSink;

#[cfg(feature = "cuda")]
impl OpSink for PrologueSink {
    fn round_message(&mut self, _: u32, _: ProducerInputs<'_>) -> Result<RoundMessage, Failure> {
        Err(Failure::Sink)
    }
}

#[cfg(feature = "cuda")]
struct PrelaunchSlots {
    index: usize,
    op: Op,
    scratch: *const c_void,
    out: *mut c_void,
    stream: Handle,
}

#[cfg(feature = "cuda")]
impl Slots<CompositeTable<'_>> for PrelaunchSlots {
    fn index(&self) -> usize {
        self.index
    }

    fn op(&self) -> Op {
        self.op
    }

    fn draw(&self, index: usize) -> Result<*const c_void, Failure> {
        (index < MEMBERS)
            .then(|| {
                self.scratch
                    .wrapping_byte_add((SCRATCH_COLUMNS + index) * size_of::<F128>())
            })
            .ok_or(Failure::UnsetValue)
    }

    fn input(&self, table: CompositeTable<'_>) -> Result<*const c_void, Failure> {
        Ok(table.device())
    }

    fn destination(&self) -> (*mut c_void, Handle) {
        (self.out, self.stream)
    }
}

/// Device buffers carrying an asynchronously pre-launched native round 0.
///
/// Dropping without handing ownership into a [`PreparedComposite`] synchronizes
/// the compute stream before releasing the underlying arena leases.
#[cfg(feature = "cuda")]
pub(crate) struct PrelaunchedRound0 {
    buffers: Option<NativesBuffers>,
    declaration: usize,
    rows_address: usize,
    rows_fields: usize,
    start: EndState,
    values: Values,
}

#[cfg(feature = "cuda")]
impl PrelaunchedRound0 {
    /// Synchronizes the compute stream before releasing the pre-launched
    /// leases and reports any device fault observed on that stream.
    pub(crate) fn discard(mut self) -> Result<(), ScheduleError> {
        if let Some(buffers) = self.buffers.take() {
            let result = buffers.scratch.ctx.sync();
            drop(buffers);
            result?;
        }
        Ok(())
    }
}

#[cfg(feature = "cuda")]
impl Drop for PrelaunchedRound0 {
    fn drop(&mut self) {
        if let Some(buffers) = self.buffers.take() {
            let _ = buffers.scratch.ctx.sync();
            drop(buffers);
        }
    }
}

#[cfg(feature = "cuda")]
struct PrelaunchedMatch {
    start: EndState,
    values: Values,
    rows_address: usize,
}

#[cfg(feature = "cuda")]
struct SyncOnDrop<'a>(&'a ProofContext, bool);

#[cfg(feature = "cuda")]
impl Drop for SyncOnDrop<'_> {
    fn drop(&mut self) {
        if self.1 {
            let _ = self.0.sync();
        }
    }
}

enum NativesSource<'a> {
    Upload(&'a NativesInputs<'a>),
    #[cfg(feature = "cuda")]
    Prelaunched(Box<PrelaunchedRound0>),
}

impl CompositeDeclaration {
    /// Borrows the committed rows and family tables for the prepared run.
    pub fn prepare<'a>(
        &'a self,
        ctx: &ProofContext,
        inputs: &NativesInputs<'_>,
        rows: &'a DeviceTable<F128>,
        family: Option<(&'a PreparedFamily<'a>, &'a DeviceTable<F128>)>,
    ) -> Result<PreparedComposite<'a>, ScheduleError> {
        self.prepare_rows(
            ctx,
            NativesSource::Upload(inputs),
            CompositeTable::Arena(rows),
            family,
        )
    }

    /// Runs on the rows still leased by the trace commitment.
    pub(crate) fn prepare_resident<'a>(
        &'a self,
        ctx: &ProofContext,
        inputs: &NativesInputs<'_>,
        rows: &'a ResidentTraceRows<'a>,
        family: Option<(&'a PreparedFamily<'a>, &'a DeviceTable<F128>)>,
    ) -> Result<PreparedComposite<'a>, ScheduleError> {
        // The planner keeps the WHIR rows disjoint from all tables live at reduction.
        if !self.live_at_reduce {
            return Err(ScheduleError::at(0, Failure::TableShape));
        }
        self.prepare_rows(
            ctx,
            NativesSource::Upload(inputs),
            CompositeTable::Resident(rows),
            family,
        )
    }

    /// Queues native round 0 (`Setup`, `Equality`, `Round(0)`) asynchronously on
    /// the compute stream using resident rows before family planning finishes.
    #[cfg(feature = "cuda")]
    pub(crate) fn prelaunch_round0(
        &self,
        ctx: &ProofContext,
        inputs: &NativesInputs<'_>,
        rows: &ResidentTraceRows<'_>,
        transcript: &BinaryJoltTranscript,
        values: &Values,
    ) -> Result<PrelaunchedRound0, ScheduleError> {
        if !self.live_at_reduce {
            return Err(ScheduleError::at(0, Failure::TableShape));
        }
        self.prelaunch_round0_rows(
            ctx,
            inputs,
            CompositeTable::Resident(rows),
            transcript,
            values,
        )
    }

    #[cfg(all(test, feature = "cuda"))]
    fn prelaunch_round0_table(
        &self,
        ctx: &ProofContext,
        inputs: &NativesInputs<'_>,
        rows: &DeviceTable<F128>,
        transcript: &BinaryJoltTranscript,
        values: &Values,
    ) -> Result<PrelaunchedRound0, ScheduleError> {
        self.prelaunch_round0_rows(ctx, inputs, CompositeTable::Arena(rows), transcript, values)
    }

    #[cfg(feature = "cuda")]
    fn prelaunch_round0_rows(
        &self,
        ctx: &ProofContext,
        inputs: &NativesInputs<'_>,
        rows: CompositeTable<'_>,
        transcript: &BinaryJoltTranscript,
        values: &Values,
    ) -> Result<PrelaunchedRound0, ScheduleError> {
        let layout = self.natives.layout();
        if !rows.belongs_to(ctx) || !layout.rows_fit(rows.region().fields) {
            return Err(ScheduleError::at(0, Failure::TableShape));
        }
        let round0_op = self
            .plan
            .steps
            .iter()
            .position(|step| matches!(step, Some(CompositeStep::Round { round: 0, .. })))
            .ok_or(ScheduleError::at(0, Failure::TableShape))?;
        if self.plan.schedule.ops()[..round0_op]
            .iter()
            .any(|op| matches!(op, Op::Grind { .. } | Op::AbsorbRound { .. }))
        {
            return Err(ScheduleError::at(0, Failure::TableShape));
        }
        let start = EndState::capture(transcript).map_err(|kind| ScheduleError::at(0, kind))?;
        let mut trial = ProverState::<LaneKeccak>::new_with_seed(
            &protocol_tag(b"reduce.cycles prelaunch").into(),
            &0_u64,
            [0; 32],
        );
        trial.duplex_sponge_state = transcript.duplex_sponge_state.clone();
        let mut trial_values = values.clone();
        let mut reduction = Reduction::default();
        let mut records = RunRecords::default();
        run_host_segment(
            &self.plan.schedule,
            0..round0_op,
            &mut trial,
            &mut trial_values,
            &mut PrologueSink,
            (&mut reduction, &mut records),
            None,
        )
        .map_err(|error| ScheduleError::at(error.op_index, error.kind))?;
        let mut betas = [F128::from_raw(0); MEMBERS];
        for (beta, &draw) in betas.iter_mut().zip(&self.plan.native_draws) {
            *beta = *records
                .squeezed
                .get(draw)
                .ok_or(ScheduleError::at(0, Failure::UnsetValue))?;
        }
        let buffers = self
            .native_ids
            .upload_constants(ctx, layout, &constants(layout, inputs)?)?;
        ctx.write_host_at(&buffers.scratch, SCRATCH_COLUMNS, &betas)?;
        let prelaunched = PrelaunchedRound0 {
            buffers: Some(buffers),
            declaration: ptr::from_ref(self).addr(),
            rows_address: rows.region().address,
            rows_fields: rows.region().fields,
            start,
            values: values.clone(),
        };
        {
            let buffers = prelaunched
                .buffers
                .as_ref()
                .ok_or(ScheduleError::at(0, Failure::TableShape))?;
            let native_tables = NativesRegions {
                rows,
                consts: CompositeTable::Arena(&buffers.consts),
                a: CompositeTable::Arena(&buffers.a),
                b: CompositeTable::Arena(&buffers.b),
                scratch: CompositeTable::Arena(&buffers.scratch),
            };
            let natives = NativesCore::new(&self.natives, native_tables)?;
            let tables = native_tables
                .all()
                .into_iter()
                .filter_map(CompositeTable::arena)
                .collect::<Vec<_>>();
            let scratch = buffers.scratch.device();
            let out = buffers
                .scratch
                .device_mut()
                .wrapping_byte_add((SCRATCH_COLUMNS + MEMBERS) * size_of::<F128>());
            let mut outcome = Ok(SUCCESS);
            ctx.launch(
                "bjg_natives_round0_prelaunch",
                tables.iter().copied(),
                |stream| {
                    let slots = PrelaunchSlots {
                        index: round0_op,
                        op: self.plan.schedule.ops()[round0_op],
                        scratch,
                        out,
                        stream,
                    };
                    outcome = natives
                        .emit(
                            &slots,
                            &Cuda,
                            NativesStep::Round {
                                round: 0,
                                degree: self.plan.native_degree,
                            },
                        )
                        .map(|(status, _)| status);
                    outcome.unwrap_or(SUCCESS)
                },
            )?;
            let _ = outcome.map_err(|kind| ScheduleError::at(0, kind))?;
        }
        Ok(prelaunched)
    }

    /// Consumes a pre-launched native round 0 on resident rows.
    #[cfg(feature = "cuda")]
    pub(crate) fn prepare_resident_prelaunched<'a>(
        &'a self,
        ctx: &ProofContext,
        rows: &'a ResidentTraceRows<'a>,
        family: Option<(&'a PreparedFamily<'a>, &'a DeviceTable<F128>)>,
        prelaunched: PrelaunchedRound0,
    ) -> Result<PreparedComposite<'a>, ScheduleError> {
        if !self.live_at_reduce {
            return Err(ScheduleError::at(0, Failure::TableShape));
        }
        self.prepare_rows(
            ctx,
            NativesSource::Prelaunched(Box::new(prelaunched)),
            CompositeTable::Resident(rows),
            family,
        )
    }

    #[cfg(all(test, feature = "cuda"))]
    fn prepare_with_prelaunched<'a>(
        &'a self,
        ctx: &ProofContext,
        rows: &'a DeviceTable<F128>,
        family: Option<(&'a PreparedFamily<'a>, &'a DeviceTable<F128>)>,
        prelaunched: PrelaunchedRound0,
    ) -> Result<PreparedComposite<'a>, ScheduleError> {
        self.prepare_rows(
            ctx,
            NativesSource::Prelaunched(Box::new(prelaunched)),
            CompositeTable::Arena(rows),
            family,
        )
    }

    fn prepare_rows<'a>(
        &'a self,
        ctx: &ProofContext,
        source: NativesSource<'_>,
        rows: CompositeTable<'a>,
        family: Option<(&'a PreparedFamily<'a>, &'a DeviceTable<F128>)>,
    ) -> Result<PreparedComposite<'a>, ScheduleError> {
        let family_rounds = self.plan.family().map(|member| member.degrees.len());
        if family_rounds != family.map(|(prepared, _)| prepared.program().log_t()) {
            return Err(ScheduleError::at(0, Failure::ClaimShape));
        }
        let layout = self.natives.layout();
        if !rows.belongs_to(ctx) || !layout.rows_fit(rows.region().fields) {
            return Err(ScheduleError::at(0, Failure::TableShape));
        }
        #[cfg(feature = "cuda")]
        if let NativesSource::Prelaunched(pre) = &source {
            let same_ctx = pre
                .buffers
                .as_ref()
                .is_some_and(|buffers| ctx.same_context(&buffers.scratch.ctx));
            if pre.declaration != ptr::from_ref(self).addr()
                || pre.rows_address != rows.region().address
                || pre.rows_fields != rows.region().fields
                || !same_ctx
            {
                return Err(ScheduleError::at(0, Failure::TableShape));
            }
        }
        let family = family
            .map(|(prepared, work)| {
                FamilyCore::for_batch(
                    prepared.program().log_t(),
                    prepared.uploaded().map(CompositeTable::Arena),
                    rows,
                    CompositeTable::Arena(work),
                )
            })
            .transpose()?;
        if family
            .iter()
            .flat_map(FamilyCore::inputs)
            .any(|table| !table.belongs_to(ctx))
        {
            return Err(ScheduleError::at(0, Failure::TableShape));
        }
        let hosted = self
            .hosted
            .iter()
            .map(|(image, ids)| RecordBuffers::upload(ctx, image, ids))
            .collect::<Result<Vec<_>, _>>()?;
        let temporary = self
            .temporary
            .map(|id| ctx.reserve(id, self.plan.temporary_fields()))
            .transpose()?;
        let schedule = self.schedule.prepare(ctx)?;
        #[cfg(feature = "cuda")]
        let (natives, prelaunched) = match source {
            NativesSource::Upload(inputs) => (
                self.native_ids
                    .upload_constants(ctx, layout, &constants(layout, inputs)?)?,
                None,
            ),
            NativesSource::Prelaunched(mut pre) => {
                let buffers = pre
                    .buffers
                    .take()
                    .ok_or(ScheduleError::at(0, Failure::TableShape))?;
                let matched = PrelaunchedMatch {
                    start: pre.start.clone(),
                    values: pre.values.clone(),
                    rows_address: pre.rows_address,
                };
                (buffers, Some(matched))
            }
        };
        #[cfg(not(feature = "cuda"))]
        let natives = {
            let NativesSource::Upload(inputs) = source;
            self.native_ids
                .upload_constants(ctx, layout, &constants(layout, inputs)?)?
        };
        let prepared = PreparedComposite {
            declaration: self,
            schedule,
            rows,
            natives,
            family,
            hosted,
            temporary,
            #[cfg(feature = "cuda")]
            prelaunched: Mutex::new(prelaunched),
        };
        let _ = prepared.producer(None, false)?;
        Ok(prepared)
    }
}

#[derive(Clone, Copy)]
enum CompositeTable<'a> {
    Arena(&'a DeviceTable<F128>),
    Resident(&'a ResidentTraceRows<'a>),
}

impl<'a> CompositeTable<'a> {
    fn belongs_to(self, ctx: &ProofContext) -> bool {
        match self {
            Self::Arena(table) => ctx.same_context(&table.ctx),
            Self::Resident(rows) => rows.belongs_to(ctx),
        }
    }

    fn arena(self) -> Option<&'a DeviceTable<F128>> {
        match self {
            Self::Arena(table) => Some(table),
            Self::Resident(_) => None,
        }
    }

    #[cfg(feature = "cuda")]
    fn device(self) -> *const c_void {
        match self {
            Self::Arena(table) => table.device(),
            Self::Resident(rows) => rows.device(),
        }
    }
}

impl Table for CompositeTable<'_> {
    fn region(self) -> Region {
        match self {
            Self::Arena(table) => table.region(),
            Self::Resident(rows) => Region {
                address: rows.device().addr(),
                fields: rows.len(),
                read_only: true,
            },
        }
    }
}

impl Slots<CompositeTable<'_>> for ProducerStep<'_> {
    fn index(&self) -> usize {
        ProducerStep::index(self)
    }

    fn op(&self) -> Op {
        ProducerStep::op(self)
    }

    fn draw(&self, draw: usize) -> Result<*const c_void, Failure> {
        Slots::<&DeviceTable<F128>>::draw(self, draw)
    }

    fn input(&self, table: CompositeTable<'_>) -> Result<*const c_void, Failure> {
        match table {
            CompositeTable::Arena(table) => ProducerStep::input(self, table),
            CompositeTable::Resident(rows) => Ok(rows.device()),
        }
    }

    fn destination(&self) -> (*mut c_void, Handle) {
        ProducerStep::destination(self)
    }
}

/// The shared commands and the leases for a prepared composite reduction.
pub struct PreparedComposite<'a> {
    declaration: &'a CompositeDeclaration,
    schedule: PreparedSchedule<'a>,
    rows: CompositeTable<'a>,
    natives: NativesBuffers,
    family: Option<FamilyCore<'a, CompositeTable<'a>>>,
    hosted: Vec<RecordBuffers>,
    temporary: Option<DeviceTable<F128>>,
    #[cfg(feature = "cuda")]
    prelaunched: Mutex<Option<PrelaunchedMatch>>,
}

#[cfg(feature = "cuda")]
impl Drop for PreparedComposite<'_> {
    fn drop(&mut self) {
        if lock(&self.prelaunched).take().is_some() {
            let _ = self.natives.scratch.ctx.sync();
        }
    }
}

impl PreparedComposite<'_> {
    fn producer<'a>(
        &'a self,
        values: Option<&'a Values>,
        prelaunched_round0: bool,
    ) -> Result<ReduceComposite<'a>, ScheduleError> {
        let declaration = self.declaration;
        let native_tables = NativesRegions {
            rows: self.rows,
            consts: CompositeTable::Arena(&self.natives.consts),
            a: CompositeTable::Arena(&self.natives.a),
            b: CompositeTable::Arena(&self.natives.b),
            scratch: CompositeTable::Arena(&self.natives.scratch),
        };
        let natives = NativesCore::new(&declaration.natives, native_tables)?;
        let mut inputs = native_tables
            .all()
            .into_iter()
            .filter_map(CompositeTable::arena)
            .collect::<Vec<_>>();
        inputs.extend(
            self.family
                .iter()
                .flat_map(FamilyCore::inputs)
                .filter_map(CompositeTable::arena),
        );
        let hosted = declaration
            .hosted
            .iter()
            .zip(&self.hosted)
            .map(|((image, _), buffers)| {
                let tables = buffers.regions();
                inputs.extend(tables.all());
                let tables = RecordRegions {
                    inputs: CompositeTable::Arena(tables.inputs),
                    meta: CompositeTable::Arena(tables.meta),
                    levels: CompositeTable::Arena(tables.levels),
                    scratch: CompositeTable::Arena(tables.scratch),
                };
                RecordCore::for_batch(image, tables)
            })
            .collect::<Result<Vec<_>, _>>()?;
        inputs.extend(self.temporary.as_ref());
        Ok(ReduceComposite {
            core: CompositeCore {
                plan: &declaration.plan,
                natives,
                family: self.family.as_ref(),
                hosted,
                temporary: self.temporary.as_ref().map(CompositeTable::Arena),
                values,
                prelaunched_round0,
            },
            inputs,
        })
    }

    pub fn launches(&self) -> Result<usize, ScheduleError> {
        self.schedule
            .launches(&self.producer(None, false)?, TailMode::Graph)
    }

    /// Runs one graph. The schedule executor reads back at the batch boundary.
    pub fn run(&self, start: &EndState, values: &Values) -> Result<Run, ScheduleError> {
        let _span = tracing::info_span!("cuda.reduce_cycles.composite").entered();
        #[cfg(feature = "cuda")]
        {
            let prelaunched = lock(&self.prelaunched).take();
            let mut guard = SyncOnDrop(&self.natives.scratch.ctx, prelaunched.is_some());
            let use_prelaunched = match prelaunched {
                Some(pre)
                    if pre.start == *start
                        && pre.values == *values
                        && pre.rows_address == self.rows.region().address =>
                {
                    true
                }
                Some(_) => {
                    self.natives.scratch.ctx.sync()?;
                    guard.1 = false;
                    false
                }
                None => false,
            };
            let run = self.schedule.run(
                start,
                values,
                &self.producer(Some(values), use_prelaunched)?,
                TailMode::Graph,
            )?;
            guard.1 = false;
            Ok(run)
        }
        #[cfg(not(feature = "cuda"))]
        self.schedule.run(
            start,
            values,
            &self.producer(Some(values), false)?,
            TailMode::Graph,
        )
    }
}

/// The producer for the shared reduction graph, over the prepared batch's
/// fixed leases.
pub struct ReduceComposite<'a> {
    core: CompositeCore<'a, CompositeTable<'a>>,
    inputs: Vec<&'a DeviceTable<F128>>,
}

impl Producer for ReduceComposite<'_> {
    fn inputs(&self) -> &[&DeviceTable<F128>] {
        &self.inputs
    }

    fn check_schedule(&self, schedule: &Schedule) -> Result<(), ScheduleError> {
        (schedule == &self.core.plan.schedule)
            .then_some(())
            .ok_or(ScheduleError::ForeignSchedule)
    }

    fn enqueue(&self, step: ProducerStep<'_>) -> Result<(i32, u8), Failure> {
        self.core.enqueue(
            &step,
            &Emitters {
                natives: &Cuda,
                family: &FamilyCuda,
                hosted: &HostedCuda,
                round: &Cuda,
            },
        )
    }
}

#[cfg(test)]
mod tests;
