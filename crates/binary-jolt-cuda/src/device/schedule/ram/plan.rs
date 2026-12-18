//! The value-independent map from a standalone RAM member's schedule ops to
//! the steps its producer runs.

use std::ops::Range;

use binary_jolt_transcript::schedule::{
    Failure, FieldSource, Op, RoundEncoding, RoundForm, Schedule,
};

use super::MAX_POINT_BITS;
use crate::device::schedule::ScheduleError;

/// The RAM relation a member proves. The kind fixes the round degree and the
/// native terminal fields, in their canonical order.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    /// `ram_output_check`: cubic rounds and one output, the final word.
    Output,
    /// The cycle rounds of `ram_read_checking`: cubic rounds and `[ra, Val]`.
    Cycle,
    /// The RAM relation of `ram_val_evaluation`: quartic rounds and `[Ra, S, U]`.
    Value,
}

impl Kind {
    /// The round degree.
    pub const fn degree(self) -> usize {
        match self {
            Self::Output | Self::Cycle => 3,
            Self::Value => 4,
        }
    }

    /// The native terminal fields.
    pub const fn outputs(self) -> usize {
        match self {
            Self::Output => 1,
            Self::Cycle => 2,
            Self::Value => 3,
        }
    }
}

/// A member's place in a standalone schedule: the draws it reads and the
/// rounds it answers.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Member {
    pub kind: Kind,
    /// The draw of the batching coefficient that scales every round message.
    pub coefficient: usize,
    /// The first draw of the cycle rounds' address point `a_ram`, low bit
    /// first. Other kinds draw no point and must leave it 0.
    pub point: usize,
    /// The bits of `a_ram`, in `1..=MAX_POINT_BITS` for the cycle rounds and
    /// 0 for other kinds.
    pub address_bits: usize,
    /// The schedule round of the member's first round.
    pub first: usize,
    /// The member's rounds.
    pub rounds: usize,
}

impl Member {
    /// The address point's draws, provided the geometry fits the kind: a
    /// cycle member draws a point of `1..=MAX_POINT_BITS` bits that excludes
    /// the coefficient, other members draw none, and an output member's
    /// rounds fit the point table its terminal builds from their challenges.
    fn point_draws(&self) -> Option<Range<usize>> {
        let point = self.point..self.point.checked_add(self.address_bits)?;
        let rounds = 1..usize::BITS as usize;
        let fits = match self.kind {
            Kind::Cycle => {
                (1..=MAX_POINT_BITS).contains(&self.address_bits)
                    && !point.contains(&self.coefficient)
            }
            Kind::Output => self.point == 0 && point.is_empty() && self.rounds <= MAX_POINT_BITS,
            Kind::Value => self.point == 0 && point.is_empty(),
        };
        let fits =
            fits && rounds.contains(&self.rounds) && self.first.checked_add(self.rounds).is_some();
        fits.then_some(point)
    }
}

/// What a RAM producer does at one scheduled op.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RamStep {
    /// Member round `round`. From round 1 it first binds the previous
    /// variable with draw `bind`, the previous round's challenge.
    Round { round: usize, bind: Option<usize> },
    /// Native outputs `first..first + len` at slots from `slot`, bound with
    /// draw `bind`, the last round's challenge.
    Terminal {
        first: usize,
        len: usize,
        slot: u32,
        bind: usize,
    },
}

/// One scheduled op a RAM producer answers.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PlannedStep {
    /// The op's index in the schedule.
    pub index: usize,
    /// The op the lowered schedule must hold at `index`.
    pub op: Op,
    pub step: RamStep,
}

/// The value-independent map from a member's schedule ops to its steps.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RamPlan {
    /// The checked schedule, whose scalar squeezes the draw ordinals count.
    schedule: Schedule,
    member: Member,
    /// The address point's draws, checked against the member's geometry.
    point: Range<usize>,
    steps: Vec<PlannedStep>,
    /// Each member round's challenge draw.
    challenges: Vec<usize>,
}

impl RamPlan {
    /// Checks that `schedule` runs `member` alone. Every round of the schedule
    /// is a private plain round of the kind's degree, numbered from
    /// `member.first`, and is followed by a squeeze whose first draw is its
    /// challenge. The batch claim has one input, and at round 0 its coefficient
    /// slot holds draw `member.coefficient`. The address point draws precede
    /// round 0. The nonempty computed absorbs follow the last challenge and
    /// split the kind's native outputs in order, so a scalar absorb per output
    /// is accepted. Refuses `InitClaim` and `RestartClaim`, which would replace
    /// the claim the producer keeps folding, and any other computed op, since no
    /// RAM producer answers it.
    pub fn new(schedule: &Schedule, member: Member) -> Result<Self, ScheduleError> {
        let ops = schedule.ops();
        let point = member
            .point_draws()
            .ok_or(ScheduleError::at(0, Failure::TableShape))?;
        let (degree, outputs) = (member.kind.degree(), member.kind.outputs());
        let scale = (schedule.batch_claim())
            .filter(|claim| claim.inputs.len == 1)
            .map(|claim| claim.coefficients.start);
        // The offset of the coefficient slot in the `len` slots from `start`.
        let scale_in = |start: u32, len: u32| {
            scale
                .and_then(|slot| slot.checked_sub(start))
                .filter(|&at| at < len)
        };
        // The draw the coefficient slot holds.
        let mut held = None;
        let (mut draws, mut filled, mut pending) = (0usize, 0usize, false);
        let (mut steps, mut challenges) = (Vec::new(), Vec::new());
        for (index, op) in ops.iter().copied().enumerate() {
            let check =
                |ok: bool, kind: Failure| ok.then_some(()).ok_or(ScheduleError::at(index, kind));
            let step = match op {
                Op::Squeeze { into } => {
                    if into.len != 0 && std::mem::take(&mut pending) {
                        challenges.push(draws);
                    }
                    let next = (draws.checked_add(into.len as usize))
                        .ok_or(ScheduleError::at(index, Failure::TableShape))?;
                    if let Some(at) = scale_in(into.start, into.len) {
                        held = Some(draws + at as usize);
                    }
                    draws = next;
                    continue;
                }
                // Neither overwrite of the slot is a scalar draw.
                Op::SqueezeIndices { count, into, .. } => {
                    held = held.filter(|_| scale_in(into, count).is_none());
                    continue;
                }
                Op::SqueezeFiltered { into, .. } => {
                    held = held.filter(|_| scale_in(into, 1).is_none());
                    continue;
                }
                Op::AbsorbRound {
                    round,
                    form,
                    encoding,
                } => {
                    let k = challenges.len();
                    check(!pending, Failure::RoundChallenge)?;
                    check(
                        form == RoundForm::Plain { degree }
                            && encoding == RoundEncoding::Private
                            && k < member.rounds
                            && round as usize == member.first + k
                            && point.end <= draws,
                        Failure::TableShape,
                    )?;
                    check(
                        k != 0 || held == Some(member.coefficient),
                        Failure::ClaimShape,
                    )?;
                    pending = true;
                    let bind = k.checked_sub(1).map(|previous| challenges[previous]);
                    RamStep::Round { round: k, bind }
                }
                Op::Absorb {
                    values,
                    source: FieldSource::Computed,
                    ..
                } => {
                    let len = values.len as usize;
                    let done = !pending && challenges.len() == member.rounds;
                    let end = (filled.checked_add(len))
                        .filter(|&end| len != 0 && done && end <= outputs)
                        .ok_or(ScheduleError::at(index, Failure::TableShape))?;
                    let first = std::mem::replace(&mut filled, end);
                    RamStep::Terminal {
                        first,
                        len,
                        slot: values.start,
                        bind: challenges[member.rounds - 1],
                    }
                }
                Op::InitClaim { .. } | Op::RestartClaim { .. } | Op::Compute { .. } => {
                    return Err(ScheduleError::at(index, Failure::Sink))
                }
                _ => continue,
            };
            steps.push(PlannedStep { index, op, step });
        }
        let complete = challenges.len() == member.rounds && filled == outputs;
        complete
            .then(|| Self {
                schedule: schedule.clone(),
                member,
                point,
                steps,
                challenges,
            })
            .ok_or(ScheduleError::at(ops.len(), Failure::TableShape))
    }

    /// The member-local draw order for a checked composite projection.
    pub(crate) fn for_batch(member: Member) -> Result<Self, ScheduleError> {
        let point = member
            .point_draws()
            .ok_or(ScheduleError::at(0, Failure::TableShape))?;
        let start = member
            .coefficient
            .checked_add(1)
            .ok_or(ScheduleError::at(0, Failure::TableShape))?
            .max(point.end);
        let end = start
            .checked_add(member.rounds)
            .ok_or(ScheduleError::at(0, Failure::TableShape))?;
        let schedule = Schedule::builder(0, 0, 0)
            .build(None)
            .map_err(|error| ScheduleError::at(error.op_index, error.kind))?;
        Ok(Self {
            schedule,
            member,
            point,
            steps: Vec::new(),
            challenges: (start..end).collect(),
        })
    }

    /// Refuses any schedule but the one [`Self::new`] checked: in another, the
    /// same producer ops can follow squeezes that move every later draw.
    pub fn check_schedule(&self, schedule: &Schedule) -> Result<(), ScheduleError> {
        (self.schedule == *schedule)
            .then_some(())
            .ok_or(ScheduleError::ForeignSchedule)
    }

    /// The step at schedule op `index`, provided the lowered schedule holds the
    /// same op there, so the destination holds the planned fields.
    pub fn step_for(&self, index: usize, op: Op) -> Result<RamStep, Failure> {
        let at = self
            .steps
            .binary_search_by_key(&index, |planned| planned.index)
            .map_err(|_| Failure::Sink)?;
        let planned = self.steps[at];
        (planned.op == op)
            .then_some(planned.step)
            .ok_or(Failure::TableShape)
    }

    /// Each scheduled op with its step, in op order.
    pub fn steps(&self) -> &[PlannedStep] {
        &self.steps
    }

    /// Each member round's challenge draw, in round order.
    pub fn challenges(&self) -> &[usize] {
        &self.challenges
    }

    /// The draws of the cycle rounds' address point, low bit first; empty for
    /// other kinds.
    pub fn point(&self) -> Range<usize> {
        self.point.clone()
    }

    /// The member this plan runs.
    pub fn member(&self) -> Member {
        self.member
    }
}
