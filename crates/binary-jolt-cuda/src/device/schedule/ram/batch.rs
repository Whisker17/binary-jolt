use std::ffi::c_void;
use std::ops::RangeInclusive;
use std::ptr;

use binary_jolt_transcript::schedule::{
    EndState, Failure, FieldSource, Op, RoundEncoding, RoundForm, Run, Schedule, Values,
};
use jolt_field::F128;

use super::super::outer::Slots;
use super::super::{Producer, ProducerStep, ScheduleError, SchedulePlan, TailMode};
#[cfg(not(feature = "cuda"))]
use crate::device::ffi::ERROR_NO_DEVICE;
use crate::device::ffi::{cuda_memset_async, Handle, Status, SUCCESS};
use crate::device::{DeviceTable, ProofContext, Shape, TableId};

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct Member {
    pub(crate) offset: usize,
    pub(crate) degrees: Vec<u8>,
    pub(crate) outputs: usize,
}

impl Member {
    fn end(&self) -> usize {
        self.offset + self.degrees.len()
    }
}

#[derive(Debug)]
pub(crate) struct Batch {
    pub(super) members: Vec<Member>,
    schedule: Schedule,
    executor: SchedulePlan,
    work: TableId<F128>,
    stride: usize,
    pub(super) coefficients: Vec<usize>,
    pub(super) challenges: Vec<usize>,
    pub(super) squeezes: Vec<usize>,
    pub(super) steps: Vec<Option<Step>>,
}

#[derive(Clone, Copy, Debug)]
pub(super) enum Step {
    Round { round: usize, degree: u8 },
    Outputs { first: usize, len: usize },
}

impl Batch {
    pub(crate) fn declare(
        shape: &mut Shape,
        schedule: Schedule,
        members: Vec<Member>,
        live: RangeInclusive<u32>,
    ) -> Result<Self, ScheduleError> {
        let refuse = |op| ScheduleError::at(op, Failure::ClaimShape);
        let claim = schedule.batch_claim().ok_or_else(|| refuse(0))?;
        if members.is_empty()
            || members.len() != claim.inputs.len as usize
            || claim.inputs.len != claim.coefficients.len
            || members.iter().any(|member| member.degrees.contains(&0))
        {
            return Err(refuse(0));
        }
        let mut coefficients = vec![None; members.len()];
        let mut challenges = Vec::new();
        let mut squeezes = Vec::new();
        let mut steps = vec![None; schedule.ops().len()];
        let (mut drawn, mut rounds, mut outputs, mut widest) = (0, 0, 0, 1);
        let end = members
            .iter()
            .map(Member::end)
            .max()
            .ok_or_else(|| refuse(0))?;
        // A scalar contributes its idle polynomial in every round and emits only outputs.
        if members
            .iter()
            .any(|member| member.degrees.is_empty() && member.offset != end)
        {
            return Err(refuse(0));
        }
        for (index, &op) in schedule.ops().iter().enumerate() {
            match op {
                Op::Squeeze { into } => {
                    for slot in into.start..into.start + into.len {
                        if let Some(coefficient) = slot
                            .checked_sub(claim.coefficients.start)
                            .and_then(|local| coefficients.get_mut(local as usize))
                        {
                            if rounds != 0 || coefficient.replace(drawn).is_some() {
                                return Err(refuse(index));
                            }
                        }
                        if challenges.len() < rounds {
                            squeezes.push(index);
                            challenges.push(drawn);
                        }
                        drawn += 1;
                    }
                }
                Op::AbsorbRound {
                    round,
                    form: RoundForm::Plain { degree },
                    encoding: RoundEncoding::Private,
                } => {
                    let expected = members
                        .iter()
                        .map(|member| {
                            rounds
                                .checked_sub(member.offset)
                                .and_then(|local| member.degrees.get(local).copied())
                                .unwrap_or(1)
                        })
                        .max()
                        .unwrap_or(1);
                    let degree = u8::try_from(degree).map_err(|_| refuse(index))?;
                    if round as usize != rounds
                        || challenges.len() != rounds
                        || expected > degree
                        || coefficients.iter().any(Option::is_none)
                    {
                        return Err(refuse(index));
                    }
                    widest = widest.max(degree);
                    steps[index] = Some(Step::Round {
                        round: rounds,
                        degree,
                    });
                    rounds += 1;
                }
                Op::Absorb {
                    values,
                    source: FieldSource::Computed,
                    ..
                } if values.len != 0 => {
                    if challenges.len() != rounds || end != rounds {
                        return Err(refuse(index));
                    }
                    let len = values.len as usize;
                    steps[index] = Some(Step::Outputs {
                        first: outputs,
                        len,
                    });
                    outputs += len;
                }
                Op::Absorb { .. } | Op::Label(_) | Op::Grind { .. } => {}
                _ => return Err(refuse(index)),
            }
        }
        if challenges.len() != rounds
            || end != rounds
            || outputs != members.iter().map(|member| member.outputs).sum::<usize>()
        {
            return Err(refuse(schedule.ops().len()));
        }
        let coefficients = coefficients
            .into_iter()
            .collect::<Option<Vec<_>>>()
            .ok_or_else(|| refuse(0))?;
        // The last emitted polynomial feeds trailing padding. The final field is
        // the coefficient after leading padding.
        let stride = usize::from(widest) + 2;
        let work = shape.table(stride * members.len(), live)?;
        let executor = SchedulePlan::with_fused_grinds(shape, schedule.clone())?;
        Ok(Self {
            members,
            schedule,
            executor,
            work,
            stride,
            coefficients,
            challenges,
            squeezes,
            steps,
        })
    }

    pub(crate) fn fits(&self, schedule: &Schedule, members: &[Member]) -> bool {
        self.schedule == *schedule && self.members == members
    }

    pub(crate) fn schedule(&self) -> &Schedule {
        &self.schedule
    }

    pub(crate) fn run<'a>(
        &'a self,
        ctx: &ProofContext,
        start: &EndState,
        values: &Values,
        members: &[BoundMember<'a>],
    ) -> Result<Run, ScheduleError> {
        let claim = self
            .schedule
            .batch_claim()
            .ok_or(ScheduleError::at(0, Failure::ClaimShape))?;
        let claims = values
            .read(claim.inputs)
            .map_err(|kind| ScheduleError::at(0, kind))?;
        if members.len() != self.members.len() {
            return Err(ScheduleError::at(0, Failure::ClaimShape));
        }
        let work = ctx.reserve(self.work, self.stride * members.len())?;
        let mut inputs = Vec::from([&work]);
        for member in members {
            inputs.extend_from_slice(&member.inputs);
        }
        let producer = Composite {
            batch: self,
            claims,
            members,
            work: &work,
            inputs,
        };
        self.executor
            .prepare(ctx)?
            .run(start, values, &producer, TailMode::Auto)
    }
}

pub(crate) enum LocalStep {
    Round(usize),
    Outputs { first: usize, len: usize },
}

type Emit<'a> = dyn Fn(&Projection<'_, '_>, LocalStep) -> Result<(Status, u8), Failure> + 'a;

pub(crate) struct BoundMember<'a> {
    pub(crate) inputs: Vec<&'a DeviceTable<F128>>,
    pub(crate) emit: Box<Emit<'a>>,
}

pub(crate) struct Projection<'s, 'p> {
    step: &'s ProducerStep<'p>,
    coefficient: *const c_void,
    challenges: &'s [usize],
    previous: Option<*const c_void>,
    out: *mut c_void,
}

impl Projection<'_, '_> {
    pub(super) fn status(&self) -> *mut c_void {
        self.step.status()
    }

    pub(crate) fn previous_challenge(&self) -> Option<*const c_void> {
        self.previous
    }
}

impl Slots<&DeviceTable<F128>> for Projection<'_, '_> {
    fn index(&self) -> usize {
        self.step.index()
    }
    fn op(&self) -> Op {
        self.step.op()
    }
    fn draw(&self, draw: usize) -> Result<*const c_void, Failure> {
        if draw == 0 {
            return Ok(self.coefficient);
        }
        let challenge = *self.challenges.get(draw - 1).ok_or(Failure::UnsetValue)?;
        Slots::<&DeviceTable<F128>>::draw(self.step, challenge)
    }
    fn input(&self, table: &DeviceTable<F128>) -> Result<*const c_void, Failure> {
        self.step.input(table)
    }
    fn destination(&self) -> (*mut c_void, Handle) {
        (self.out, self.step.destination().1)
    }
}

struct Composite<'a, 'b> {
    batch: &'a Batch,
    claims: &'b [F128],
    members: &'b [BoundMember<'a>],
    work: &'b DeviceTable<F128>,
    inputs: Vec<&'b DeviceTable<F128>>,
}

impl Producer for Composite<'_, '_> {
    fn inputs(&self) -> &[&DeviceTable<F128>] {
        &self.inputs
    }

    fn check_schedule(&self, schedule: &Schedule) -> Result<(), ScheduleError> {
        if self.batch.schedule != *schedule {
            return Err(ScheduleError::ForeignSchedule);
        }
        Ok(())
    }

    fn enqueue(&self, step: ProducerStep<'_>) -> Result<(Status, u8), Failure> {
        let batch = self.batch;
        let planned = batch
            .steps
            .get(step.index())
            .copied()
            .flatten()
            .ok_or(Failure::Sink)?;
        let (out, stream) = step.destination();
        let work = step.input(self.work)?.cast_mut();
        let bytes = size_of::<F128>();
        let round = match planned {
            Step::Round { round, degree } => {
                // SAFETY: staging holds the compressed terms and omitted linear term.
                let status =
                    unsafe { cuda_memset_async(out, 0, (usize::from(degree) + 1) * bytes, stream) };
                if status != SUCCESS {
                    return Ok((status, degree));
                }
                Some((round, degree))
            }
            Step::Outputs { .. } => None,
        };
        let final_challenge = match planned {
            Step::Outputs { .. } => batch
                .challenges
                .last()
                .map(|&draw| Slots::<&DeviceTable<F128>>::draw(&step, draw))
                .transpose()?,
            Step::Round { .. } => None,
        };
        let mut output_start = 0;
        for (index, ((geometry, member), claim)) in batch
            .members
            .iter()
            .zip(self.members)
            .zip(self.claims)
            .enumerate()
        {
            let base = work.wrapping_byte_add(index * batch.stride * bytes);
            let weight = base.wrapping_byte_add((batch.stride - 1) * bytes);
            let coefficient = Slots::<&DeviceTable<F128>>::draw(&step, batch.coefficients[index])?;
            let projection = |destination, previous| Projection {
                step: &step,
                coefficient: if geometry.offset == 0 {
                    coefficient
                } else {
                    weight.cast_const()
                },
                challenges: &batch.challenges[geometry.offset..geometry.end()],
                previous,
                out: destination,
            };
            if let Some((round, degree)) = round {
                let previous_opt = round
                    .checked_sub(1)
                    .map(|index| Slots::<&DeviceTable<F128>>::draw(&step, batch.challenges[index]))
                    .transpose()?;
                let previous = previous_opt.unwrap_or(ptr::null());
                if geometry.offset != 0 && round <= geometry.offset {
                    let raw = claim.to_raw();
                    let status = scale(
                        ScaleRound {
                            coefficient: if round == 0 {
                                coefficient
                            } else {
                                weight.cast_const()
                            },
                            challenge: previous,
                            weight,
                            out: if round == geometry.offset {
                                ptr::null_mut()
                            } else {
                                base
                            },
                            claim: [raw as u64, (raw >> 64) as u64],
                        },
                        stream,
                    );
                    if status != SUCCESS {
                        return Ok((status, degree));
                    }
                }
                let width = if round < geometry.offset {
                    1
                } else if round >= geometry.end() {
                    let previous_degree = if round == geometry.end() {
                        *geometry.degrees.last().ok_or(Failure::TableShape)?
                    } else {
                        1
                    };
                    let status = pad_tail(base, previous, previous_degree, stream);
                    if status != SUCCESS {
                        return Ok((status, degree));
                    }
                    1
                } else {
                    let local = round - geometry.offset;
                    let (status, width) =
                        (member.emit)(&projection(base, previous_opt), LocalStep::Round(local))?;
                    if status != SUCCESS {
                        return Ok((status, degree));
                    }
                    if width != geometry.degrees[local] {
                        return Err(Failure::RoundWidth);
                    }
                    width
                };
                let status = add_round(out, base, degree, width, stream);
                if status != SUCCESS {
                    return Ok((status, degree));
                }
            } else if let Step::Outputs { first, len } = planned {
                let start = first.max(output_start);
                let end = (first + len).min(output_start + geometry.outputs);
                if start < end {
                    let destination = out.wrapping_byte_add((start - first) * bytes);
                    let local = LocalStep::Outputs {
                        first: start - output_start,
                        len: end - start,
                    };
                    let (status, _) =
                        (member.emit)(&projection(destination, final_challenge), local)?;
                    if status != SUCCESS {
                        return Ok((status, 0));
                    }
                }
            }
            output_start += geometry.outputs;
        }
        Ok((SUCCESS, round.map_or(0, |(_, degree)| degree)))
    }
}

#[repr(C)]
struct ScaleRound {
    coefficient: *const c_void,
    challenge: *const c_void,
    weight: *mut c_void,
    out: *mut c_void,
    claim: [u64; 2],
}

#[cfg(feature = "cuda")]
extern "C" {
    fn bjg_reduce_add_round(
        out: *mut c_void,
        source: *const c_void,
        degree: u32,
        source_degree: u32,
        stream: Handle,
    ) -> Status;
    fn bjg_reduce_scale_round(args: *const ScaleRound, stream: Handle) -> Status;
    fn bjg_memory_pad_tail(
        wire: *mut c_void,
        challenge: *const c_void,
        degree: u32,
        stream: Handle,
    ) -> Status;
}

fn add_round(
    out: *mut c_void,
    source: *const c_void,
    degree: u8,
    source_degree: u8,
    stream: Handle,
) -> Status {
    #[cfg(feature = "cuda")]
    {
        crate::device::telemetry::called("bjg_reduce_add_round");
        // SAFETY: the composite leases scratch and bounds native widths against the schedule.
        unsafe { bjg_reduce_add_round(out, source, degree.into(), source_degree.into(), stream) }
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = (out, source, degree, source_degree, stream);
        ERROR_NO_DEVICE
    }
}

fn scale(args: ScaleRound, stream: Handle) -> Status {
    #[cfg(feature = "cuda")]
    {
        crate::device::telemetry::called("bjg_reduce_scale_round");
        // SAFETY: the composite leases the weight and resolves the challenge through the schedule.
        unsafe { bjg_reduce_scale_round(&raw const args, stream) }
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = (args, stream);
        ERROR_NO_DEVICE
    }
}

fn pad_tail(wire: *mut c_void, challenge: *const c_void, degree: u8, stream: Handle) -> Status {
    #[cfg(feature = "cuda")]
    {
        crate::device::telemetry::called("bjg_memory_pad_tail");
        // SAFETY: the wire holds the previous round's terms and the challenge is its device draw.
        unsafe { bjg_memory_pad_tail(wire, challenge, degree.into(), stream) }
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = (wire, challenge, degree, stream);
        ERROR_NO_DEVICE
    }
}
