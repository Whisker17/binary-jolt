use super::power;
use binary_jolt_transcript::schedule::{
    Channel, FieldSource, Op, Schedule as TranscriptSchedule, ValueRange,
};
use binary_jolt_verifier::{
    grinding::GrindBits,
    whir::{
        error::{WhirError, WhirPart, WhirPhase},
        fold::FoldForm,
        join_schedule::Selection,
        params::{Level, Queries, Schedule},
    },
};
use std::ops::Range;

#[derive(Clone, Copy)]
pub(super) struct Grind {
    pub(super) phase: WhirPhase,
    pub(super) level: usize,
    pub(super) round: usize,
    pub(super) bits: Option<GrindBits>,
}

pub(super) type Nonce = Option<u32>;

#[derive(Clone, Copy)]
pub(super) struct BridgeDraws {
    pub(super) alpha: u32,
    pub(super) other: Option<(u32, u32)>,
    pub(super) gamma: Option<u32>,
    pub(super) nonce: Nonce,
}

#[derive(Clone, Copy)]
pub(super) enum Task {
    Bridge {
        draws: BridgeDraws,
        prepare_static: Option<BridgeDraws>,
    },
    Begin(usize, Option<(u32, Option<u32>, Nonce)>),
    Round,
    Bind(ValueRange, Nonce),
    FinishFolds,
    Encode(usize),
    Overflow,
    Samples(ValueRange),
    FinalValues,
    Query(ValueRange, Nonce),
    Entrance,
    Closing,
    ClosingRound,
    ClosingBind(u32, Nonce),
    Complete,
    BeforeGrind(Grind),
    AfterGrind,
    JoinEncode,
    JoinSamples(ValueRange),
    JoinQuery(ValueRange, Nonce),
    JoinTail(ValueRange, u32, Option<u32>, Nonce),
}

#[derive(Default)]
pub(super) struct Program {
    ops: Vec<Op>,
    pub(super) windows: Vec<FoldWindow>,
    pub(super) tasks: Vec<(Task, Option<usize>)>,
    pub(super) grinds: Vec<(usize, Grind)>,
    values: u32,
    digests: u32,
    nonces: u32,
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum WindowKind {
    Level(FoldForm),
    Closing,
}

pub(super) struct FoldWindow {
    pub(super) kind: WindowKind,
    pub(super) ops: Range<usize>,
    fields: Range<u32>,
    nonces: Range<u32>,
}

impl Program {
    pub(super) fn trace(schedule: &Schedule) -> Result<Self, WhirError> {
        let mut program = Self::default();
        let nonce = program.bridge(schedule.parameters().bridge_grind_bits)?;
        let draws = program.trace_draws(schedule, nonce)?;
        program.bridge_task(draws)?;
        program.walk(schedule, None)?;
        Ok(program)
    }

    pub(super) fn statics(schedule: &Schedule, image: bool) -> Result<Self, WhirError> {
        let mut program = Self::default();
        let nonce = program.bridge(schedule.parameters().bridge_grind_bits)?;
        let draws = program.static_draws(image, nonce)?;
        program.bridge_task(draws)?;
        program.walk(schedule, None)?;
        Ok(program)
    }

    pub(super) fn snapshot(schedule: &Schedule) -> Result<Self, WhirError> {
        let mut program = Self::default();
        let nonce = program.bridge(schedule.parameters().bridge_grind_bits)?;
        let alpha = program.scalar()?;
        let alpha_right = program.scalar()?;
        let lambda = program.scalar()?;
        let gamma = program.optional_scalar(schedule.commit_samples() != 0)?;
        program.bridge_task(BridgeDraws {
            alpha,
            other: Some((alpha_right, lambda)),
            gamma,
            nonce,
        })?;
        program.walk(schedule, None)?;
        Ok(program)
    }

    pub(super) fn committed(
        trace: &Schedule,
        statics: &Schedule,
        image: bool,
        selection: &Selection,
    ) -> Result<Self, WhirError> {
        let mut program = Self::default();
        let nonce = program.bridge(selection.bridge_grind_bits(trace))?;
        let trace_draws = program.trace_draws(trace, nonce)?;
        let static_draws = program.static_draws(image, None)?;
        // Both sets of draws are available when the trace bridge starts.
        program.task(Task::Bridge {
            draws: trace_draws,
            prepare_static: Some(static_draws),
        })?;
        match selection {
            Selection::TwoRecursions => {
                program.walk(trace, None)?;
                program.bridge_task(static_draws)?;
                program.walk(statics, None)?;
            }
            Selection::Join(join) => {
                let trace_entrance = entrance_index(trace, join.trace_count)?;
                let static_entrance = entrance_index(statics, join.static_count)?;
                program.walk(trace, Some(trace_entrance))?;
                program.bridge_task(static_draws)?;
                program.walk(statics, Some(static_entrance))?;
                program.task(Task::JoinEncode)?;
                program.digest()?;
                let points = program.squeeze(join.tail.commit_samples())?;
                program.message(
                    Task::JoinSamples(points),
                    points.len as usize,
                    Channel::Public,
                )?;
                let nonce = program.grind(WhirPhase::Positions, 0, 0, join.gq)?;
                let count = if [
                    trace.levels().get(trace_entrance),
                    statics.levels().get(static_entrance),
                ]
                .into_iter()
                .flatten()
                .any(|level| level.queries != Queries::All)
                {
                    join.query_count
                } else {
                    0
                };
                let words = program.indices(count)?;
                program.task(Task::JoinQuery(words, nonce))?;
                let nonce = program.grind(WhirPhase::Batch, 0, 0, join.gb)?;
                let lambda = program.scalar()?;
                let gamma = program.optional_scalar(points.len != 0)?;
                program.task(Task::JoinTail(points, lambda, gamma, nonce))?;
                program.walk(&join.tail, None)?;
            }
        }
        Ok(program)
    }

    fn walk(&mut self, schedule: &Schedule, entrance: Option<usize>) -> Result<(), WhirError> {
        let mut previous: Option<&Level> = None;
        for (index, level) in schedule.levels().iter().enumerate() {
            if level.fold_grind_bits.len() != level.k {
                return Err(WhirError::InvalidSchedule { level: index });
            }
            let affine = level.kind.fold_form() == FoldForm::Affine;
            let batch = if let Some(previous) = previous {
                let nonce =
                    self.grind(WhirPhase::Batch, index, 0, previous.next_batch_grind_bits)?;
                Some((self.scalar()?, self.optional_scalar(affine)?, nonce))
            } else {
                None
            };
            self.task(Task::Begin(index, batch))?;
            let (op_start, field_start, nonce_start) = (self.ops.len(), self.values, self.nonces);
            for (round, &bits) in level.fold_grind_bits.iter().enumerate() {
                self.message(
                    Task::Round,
                    level.kind.fold_form().slots(),
                    Channel::Private,
                )?;
                let nonce = self.grind(WhirPhase::Fold, index, round, bits)?;
                let challenge = self.squeeze(if affine { 2 } else { 1 })?;
                self.task(Task::Bind(challenge, nonce))?;
            }
            if level.k != 0 {
                self.windows.push(FoldWindow {
                    kind: WindowKind::Level(level.kind.fold_form()),
                    ops: op_start..self.ops.len(),
                    fields: field_start..self.values,
                    nonces: nonce_start..self.nonces,
                });
            }
            self.task(Task::FinishFolds)?;
            let overflow = level.overflow_len();
            if Some(index) == entrance {
                self.message(Task::Overflow, overflow, Channel::Public)?;
                return self.task(Task::Entrance);
            }
            let next_index = index.checked_add(1).ok_or(size_error())?;
            if schedule.levels().get(next_index).is_some() {
                self.task(Task::Encode(next_index))?;
                self.digest()?;
                self.message(Task::Overflow, overflow, Channel::Public)?;
                let points = self.squeeze(schedule.samples_after(index))?;
                self.message(Task::Samples(points), points.len as usize, Channel::Public)?;
            } else {
                self.message(
                    Task::FinalValues,
                    power(WhirPart::FinalValues, schedule.res())?,
                    Channel::Public,
                )?;
                self.message(Task::Overflow, overflow, Channel::Public)?;
            }
            let nonce = self.grind(WhirPhase::Positions, index, 0, level.grind_bits)?;
            let count = match level.queries {
                Queries::Count(count) => usize::try_from(count).map_err(|_| size_error())?,
                Queries::All => 0,
            };
            let words = self.indices(count)?;
            self.task(Task::Query(words, nonce))?;
            previous = Some(level);
        }
        self.closing(schedule)
    }

    pub(super) fn closing(&mut self, schedule: &Schedule) -> Result<(), WhirError> {
        self.task(Task::Closing)?;
        let level = schedule.levels().len();
        let (op_start, field_start, nonce_start) = (self.ops.len(), self.values, self.nonces);
        for (round, &bits) in schedule.parameters().closing_grind_bits.iter().enumerate() {
            self.message(Task::ClosingRound, 2, Channel::Private)?;
            let nonce = self.grind(WhirPhase::Closing, level, round, bits)?;
            let challenge = self.scalar()?;
            self.task(Task::ClosingBind(challenge, nonce))?;
        }
        if self.ops.len() != op_start {
            self.windows.push(FoldWindow {
                kind: WindowKind::Closing,
                ops: op_start..self.ops.len(),
                fields: field_start..self.values,
                nonces: nonce_start..self.nonces,
            });
        }
        self.task(Task::Complete)
    }

    fn trace_draws(&mut self, schedule: &Schedule, nonce: Nonce) -> Result<BridgeDraws, WhirError> {
        Ok(BridgeDraws {
            alpha: self.scalar()?,
            other: None,
            gamma: self.optional_scalar(schedule.commit_samples() != 0)?,
            nonce,
        })
    }

    fn static_draws(&mut self, image: bool, nonce: Nonce) -> Result<BridgeDraws, WhirError> {
        Ok(BridgeDraws {
            alpha: self.scalar()?,
            other: if image {
                Some((self.scalar()?, self.scalar()?))
            } else {
                None
            },
            gamma: None,
            nonce,
        })
    }

    fn bridge_task(&mut self, draws: BridgeDraws) -> Result<(), WhirError> {
        self.task(Task::Bridge {
            draws,
            prepare_static: None,
        })
    }

    fn bridge(&mut self, bits: Option<GrindBits>) -> Result<Nonce, WhirError> {
        self.grind(WhirPhase::Bridge, 0, 0, bits)
    }

    fn grind(
        &mut self,
        phase: WhirPhase,
        level: usize,
        round: usize,
        bits: Option<GrindBits>,
    ) -> Result<Nonce, WhirError> {
        let site = Grind {
            phase,
            level,
            round,
            bits,
        };
        self.task(Task::BeforeGrind(site))?;
        let Some(bits) = bits else { return Ok(None) };
        let nonce = next_slots(&mut self.nonces, 1)?.start;
        self.grinds.push((self.ops.len(), site));
        self.ops.push(Op::Grind {
            bits: u32::from(bits.get()),
            nonce,
        });
        self.task(Task::AfterGrind)?;
        Ok(Some(nonce))
    }

    fn message(&mut self, task: Task, len: usize, channel: Channel) -> Result<(), WhirError> {
        self.push_task(task, Some(len))?;
        if len != 0 {
            let values = next_slots(&mut self.values, len)?;
            self.ops.push(Op::Absorb {
                channel,
                values,
                source: FieldSource::Computed,
            });
        }
        Ok(())
    }

    fn digest(&mut self) -> Result<(), WhirError> {
        let digest = next_slots(&mut self.digests, 1)?.start;
        self.ops.push(Op::AbsorbDigest { digest });
        Ok(())
    }

    fn squeeze(&mut self, len: usize) -> Result<ValueRange, WhirError> {
        let into = next_slots(&mut self.values, len)?;
        if len != 0 {
            self.ops.push(Op::Squeeze { into });
        }
        Ok(into)
    }

    fn indices(&mut self, len: usize) -> Result<ValueRange, WhirError> {
        let into = next_slots(&mut self.values, len)?;
        if len != 0 {
            self.ops.push(Op::SqueezeIndices {
                count: into.len,
                bits: u32::BITS,
                into: into.start,
            });
        }
        Ok(into)
    }

    fn scalar(&mut self) -> Result<u32, WhirError> {
        Ok(self.squeeze(1)?.start)
    }

    fn optional_scalar(&mut self, needed: bool) -> Result<Option<u32>, WhirError> {
        needed.then(|| self.scalar()).transpose()
    }

    fn task(&mut self, task: Task) -> Result<(), WhirError> {
        self.push_task(task, None)
    }

    fn push_task(&mut self, task: Task, width: Option<usize>) -> Result<(), WhirError> {
        let index = u32::try_from(self.tasks.len()).map_err(|_| size_error())?;
        self.tasks.push((task, width));
        self.ops.push(Op::Compute { task: index });
        Ok(())
    }

    #[cfg(test)]
    pub(super) fn final_values(&mut self, count: usize) -> Result<(), WhirError> {
        self.message(Task::FinalValues, count, Channel::Public)
    }

    pub(super) fn schedule(&self) -> Result<TranscriptSchedule, WhirError> {
        self.host_segment(0..self.ops.len())
    }

    pub(super) fn end(&self) -> usize {
        self.ops.len()
    }

    pub(super) fn host_segment(&self, ops: Range<usize>) -> Result<TranscriptSchedule, WhirError> {
        let mut builder = TranscriptSchedule::builder(self.values, self.digests, self.nonces);
        for op in self.ops.get(ops).ok_or_else(size_error)? {
            builder.push(*op).map_err(|_| size_error())?;
        }
        builder.build(None).map_err(|_| size_error())
    }

    pub(super) fn fold_schedule(
        &self,
        window: &FoldWindow,
    ) -> Result<TranscriptSchedule, WhirError> {
        let mut builder = TranscriptSchedule::builder(
            window.fields.end - window.fields.start,
            0,
            window.nonces.end - window.nonces.start,
        );
        let local = |values: ValueRange| ValueRange {
            start: values.start - window.fields.start,
            len: values.len,
        };
        for op in self.ops.get(window.ops.clone()).ok_or_else(size_error)? {
            let op = match *op {
                Op::Compute { .. } => continue,
                Op::Absorb {
                    channel,
                    values,
                    source,
                } => Op::Absorb {
                    channel,
                    values: local(values),
                    source,
                },
                Op::Grind { bits, nonce } => Op::Grind {
                    bits,
                    nonce: nonce - window.nonces.start,
                },
                Op::Squeeze { into } => Op::Squeeze { into: local(into) },
                _ => return Err(size_error()),
            };
            builder.push(op).map_err(|_| size_error())?;
        }
        builder.build(None).map_err(|_| size_error())
    }
}

fn size_error() -> WhirError {
    WhirError::LengthOverflow {
        part: WhirPart::Rounds,
    }
}

fn next_slots(next: &mut u32, len: usize) -> Result<ValueRange, WhirError> {
    let len = u32::try_from(len).map_err(|_| size_error())?;
    let start = *next;
    *next = start.checked_add(len).ok_or_else(size_error)?;
    Ok(ValueRange { start, len })
}

fn entrance_index(schedule: &Schedule, count: usize) -> Result<usize, WhirError> {
    count
        .checked_sub(1)
        .filter(|&index| index < schedule.levels().len())
        .ok_or(WhirError::JoinFormatMismatch)
}

#[cfg(test)]
mod tests {
    use super::*;
    use binary_jolt_verifier::{
        commitment::BitsGeometry,
        whir::params::{OpeningSite, ParameterSet},
    };

    // keep: (c) the PCS program's positive nonce sites follow the schedule.
    #[test]
    #[expect(
        clippy::unwrap_used,
        reason = "the geometry and parameter IDs are admitted"
    )]
    fn program_grinds_match_full_and_entrance_schedules() {
        for (rows, id) in [(1, 1), (22, 1), (24, 2), (26, 6)] {
            let geometry = BitsGeometry { log_rows: rows };
            let schedule =
                Schedule::public_trace(geometry, ParameterSet::new(id).unwrap()).unwrap();
            for entrance in [None, Some(0)] {
                let mut program = Program::default();
                let bridge = entrance.is_none();
                if bridge {
                    let _ = program
                        .bridge(schedule.parameters().bridge_grind_bits)
                        .unwrap();
                }
                program.walk(&schedule, entrance).unwrap();
                let actual = program
                    .grinds
                    .iter()
                    .map(|(_, grind)| (grind.phase, grind.level, grind.round, grind.bits));
                let expected =
                    schedule
                        .grind_sites(bridge, entrance)
                        .filter_map(|site| match site {
                            OpeningSite::Grind {
                                phase,
                                level,
                                round,
                                bits: Some(bits),
                            } => Some((phase, level, round, Some(bits))),
                            _ => None,
                        });
                assert!(actual.eq(expected), "{rows}, {id}, {entrance:?}");
            }
        }
    }
}
