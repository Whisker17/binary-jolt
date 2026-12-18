use std::iter::once;
use std::mem::{align_of, offset_of, size_of, take};
use std::ops::Range;

use binary_jolt_integer::Modulus;
use binary_jolt_transcript::schedule::{
    Failure, FieldSource, Op, RoundEncoding, RoundForm, Schedule, ValueRange,
};
use jolt_field::F128;
use jolt_transcript::{MAX_CHALLENGE_BYTES, MAX_POW_BITS, RUNTIME_PRIME_WIDE_BYTES};

use super::{ScheduleError, SchedulePlan, ScheduleStorage};
use crate::device::{DeviceCopy, PlanError, Shape};
use crate::prime_word::PrimeConstants;

pub(super) const END_WORDS: usize = 13;
pub(super) const START: usize = 1;
pub(super) const FIELDS: u32 = (START + END_WORDS) as u32;
pub(super) const ROUND_WORDS: u32 = 256;
pub(super) const NO_SLOT: u32 = u32::MAX;

#[repr(u32)]
pub(super) enum Tag {
    Label,
    Absorb,
    Round,
    Digest,
    Grind,
    Squeeze,
    Indices,
    Skip,
    Finish,
    SqueezeFq,
    Word,
}

// ABI shared with cuda/device/schedule.cuh.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct Command {
    pub(super) tag: u32,
    pub(super) a: u32,
    pub(super) b: u32,
    pub(super) out: u32,
    limit: u64,
    words: [u64; 4],
}

const _: () = assert!(size_of::<Command>() == 56);
const _: () = assert!(align_of::<Command>() == 8);
const _: () = assert!(offset_of!(Command, limit) == 16 && offset_of!(Command, words) == 24);
const _: () = assert!(RUNTIME_PRIME_WIDE_BYTES == 5 * size_of::<u64>());
// SAFETY: four u32 words followed by five u64 words, with no implicit padding.
unsafe impl DeviceCopy for Command {}

#[derive(Clone, Copy, Debug)]
pub(super) enum Step {
    Interpret(Option<u32>),
    Produce { op: Op, draws: usize },
    Grind(u32),
}

#[derive(Debug)]
pub(super) struct Span {
    pub ops: Range<u32>,
    pub step: Step,
}

struct Slots(u32);

impl Slots {
    fn take(&mut self, count: u32, index: usize) -> Result<u32, ScheduleError> {
        let start = self.0;
        self.0 = start
            .checked_add(count)
            .ok_or(ScheduleError::at(index, Failure::TableShape))?;
        Ok(start)
    }
}

impl SchedulePlan {
    /// Lowers a validated schedule and declares the command and receipt regions.
    pub fn new(shape: &mut Shape, schedule: Schedule) -> Result<Self, ScheduleError> {
        Self::lower(schedule, false, false, None, |commands, fields| {
            Ok(ScheduleStorage::declare(shape, commands, fields)?)
        })
    }

    /// Lowers the runtime-prime part of a BitZ transcript after q has been bound.
    /// Scalar and vector squeezes use the supplied modulus. Absorbed fields and
    /// round wires carry canonical residues as little-endian 128-bit words.
    #[cfg(test)]
    pub(crate) fn new_fq(
        shape: &mut Shape,
        schedule: Schedule,
        modulus: Modulus,
    ) -> Result<Self, ScheduleError> {
        Self::lower(schedule, true, true, Some(modulus), |commands, fields| {
            Ok(ScheduleStorage::declare(shape, commands, fields)?)
        })
    }

    /// Declares command and receipt storage before the transcript selects q.
    pub(crate) fn declare_fq(shape: &mut Shape, schedule: Schedule) -> Result<Self, ScheduleError> {
        Self::lower(schedule, true, true, None, |commands, fields| {
            Ok(ScheduleStorage::declare(shape, commands, fields)?)
        })
    }

    /// Binds q and the grind difficulty using the declared schedule storage.
    pub(crate) fn bind_fq(
        &self,
        schedule: Schedule,
        modulus: Modulus,
    ) -> Result<Self, ScheduleError> {
        Self::lower(schedule, true, true, Some(modulus), |commands, fields| {
            if commands > self.commands.len() || fields > self.data_len {
                return Err(ScheduleError::ForeignSchedule);
            }
            Ok(ScheduleStorage {
                commands: self.command_id,
                fields: self.data_id,
            })
        })
    }

    /// Lowers like [`Self::new`], except that each positive grind first runs
    /// the interpreter ops since the previous launch boundary, such as the
    /// round wire it follows. Its one cooperative launch then replaces an
    /// interpreter launch and a grind launch. A grind after a pending dense
    /// challenge binding keeps the separate interpreter launch that carries it.
    pub(super) fn with_fused_grinds(
        shape: &mut Shape,
        schedule: Schedule,
    ) -> Result<Self, ScheduleError> {
        Self::lower(schedule, true, false, None, |commands, fields| {
            Ok(ScheduleStorage::declare(shape, commands, fields)?)
        })
    }

    pub(crate) fn with_storage(
        storage: ScheduleStorage,
        schedule: Schedule,
    ) -> Result<Self, ScheduleError> {
        Self::lower(schedule, true, false, None, |_, _| Ok(storage))
    }

    /// Canonical SpongePow search limit for nonzero `bits` difficulty bits.
    /// Zero-difficulty sites are pruned without searching.
    pub(crate) const fn grind_limit(bits: u32) -> Option<u64> {
        if bits == 0 || bits > MAX_POW_BITS {
            return None;
        }
        Some(u64::MAX >> (MAX_POW_BITS - bits))
    }

    /// Active nonzero grind difficulty bits in schedule order (zero-difficulty
    /// sites are omitted).
    #[cfg_attr(
        any(not(test), feature = "cuda", not(feature = "test-utils")),
        expect(dead_code, reason = "consumed by T2 keyed graph capture")
    )]
    pub(crate) fn grind_bits(&self) -> Vec<u32> {
        self.spans
            .iter()
            .filter_map(|span| match span.step {
                Step::Grind(bits) if bits != 0 => Some(bits),
                _ => None,
            })
            .collect()
    }

    fn lower(
        schedule: Schedule,
        fuse_grinds: bool,
        is_fq: bool,
        fq: Option<Modulus>,
        declare: impl FnOnce(usize, usize) -> Result<ScheduleStorage, ScheduleError>,
    ) -> Result<Self, ScheduleError> {
        for (op_index, &op) in schedule.ops().iter().enumerate() {
            if let Some(op) = unsupported(op, is_fq) {
                return Err(ScheduleError::Unsupported { op_index, op });
            }
        }
        let (fields, digests, _) = schedule.slot_counts();
        let mut slots = Slots(FIELDS);
        let _ = slots.take(fields, 0)?;
        let digests_at = slots.take(
            digests
                .checked_mul(2)
                .ok_or(ScheduleError::at(0, Failure::TableShape))?,
            0,
        )?;
        let end = schedule.ops().len();
        let finish = u32::try_from(end)
            .ok()
            .and_then(|end| end.checked_add(1))
            .ok_or(ScheduleError::at(end, Failure::TableShape))?;
        let (mut commands, mut spans) = (Vec::new(), Vec::new());
        let (mut rounds, mut required, mut written) = (Vec::new(), Vec::new(), Vec::new());
        let mut begin = 0;
        let (mut last_grind, mut last_computed, mut binding) = (None, None, None);
        let mut pending = false;
        let mut challenges = Vec::new();
        let prime = fq.as_ref().map(PrimeConstants::new);
        for (index, op) in schedule.ops().iter().copied().enumerate() {
            let mut command = Command::default();
            let mut boundary = None;
            let tag = match op {
                Op::Label(label) => {
                    for (word, bytes) in command.words.iter_mut().zip(label.as_chunks::<8>().0) {
                        *word = u64::from_le_bytes(*bytes);
                    }
                    Tag::Label
                }
                Op::Absorb { values, source, .. } => {
                    command.a = FIELDS + values.start;
                    command.b = values.len;
                    command.out = NO_SLOT;
                    if source == FieldSource::Computed && values.len != 0 {
                        command.out = slots.take(values.len, index)?;
                        boundary = Some(Step::Produce {
                            op,
                            draws: challenges.len(),
                        });
                        mark(&mut written, values.start..values.start + values.len);
                    } else {
                        require(&written, &mut required, index, values);
                    }
                    Tag::Absorb
                }
                Op::AbsorbRound {
                    form,
                    encoding: RoundEncoding::Private,
                    ..
                } => {
                    let degree = match form {
                        RoundForm::Plain { degree } => degree,
                        RoundForm::EqualityFactored { .. } => 2,
                    };
                    let width = u32::try_from(degree)
                        .map_err(|_| ScheduleError::at(index, Failure::TableShape))?;
                    if is_fq && width >= ROUND_WORDS {
                        return Err(ScheduleError::at(index, Failure::RoundWidth));
                    }
                    let record_len = width
                        .checked_add(1)
                        .ok_or(ScheduleError::at(index, Failure::TableShape))?;
                    command.a = slots.take(record_len, index)?;
                    command.b = width;
                    command.limit = u64::from(is_fq);
                    pending = !is_fq;
                    boundary = Some(Step::Produce {
                        op,
                        draws: challenges.len(),
                    });
                    Tag::Round
                }
                Op::AbsorbDigest { digest } => {
                    command.a = digests_at + 2 * digest;
                    Tag::Digest
                }
                Op::Grind { bits, .. } => {
                    command.a = bits;
                    command.out = slots.take(1, index)?;
                    // SpongePow's canonical search interval, including u64::MAX at maximum difficulty.
                    command.limit = if bits == 0 {
                        0
                    } else {
                        Self::grind_limit(bits).ok_or(ScheduleError::at(index, Failure::Nonce))?
                    };
                    if bits != 0 {
                        boundary = Some(Step::Grind(bits));
                    }
                    Tag::Grind
                }
                Op::Squeeze { into } => {
                    command.a = FIELDS + into.start;
                    command.b = into.len;
                    let mut draw_slots = into.len;
                    if is_fq {
                        if into.len as usize > MAX_CHALLENGE_BYTES / RUNTIME_PRIME_WIDE_BYTES {
                            return Err(ScheduleError::at(index, Failure::Challenge));
                        }
                        draw_slots = into
                            .len
                            .checked_mul(2)
                            .ok_or(ScheduleError::at(index, Failure::TableShape))?;
                        if let Some(prime) = prime {
                            command.limit = prime.neg_q_inv;
                            command.words = [prime.q.lo, prime.q.hi, prime.r2.lo, prime.r2.hi];
                        }
                    }
                    command.out = slots.take(draw_slots, index)?;
                    if into.len != 0 {
                        challenges
                            .try_reserve(into.len as usize)
                            .map_err(|_| ScheduleError::at(index, Failure::TableShape))?;
                        let first = command.out + draw_slots - into.len;
                        challenges.extend(first..command.out + draw_slots);
                        if !is_fq {
                            command.limit = u64::from(take(&mut pending));
                            if command.limit != 0 {
                                binding = Some(command.out);
                            }
                        }
                        mark(&mut written, into.start..into.start + into.len);
                    }
                    if is_fq {
                        Tag::SqueezeFq
                    } else {
                        Tag::Squeeze
                    }
                }
                Op::SqueezeIndices { count, bits, into } => {
                    command.a = FIELDS + into;
                    command.b = count;
                    command.limit = u64::from(bits);
                    command.out = slots.take(count, index)?;
                    mark(&mut written, into..into + count);
                    Tag::Indices
                }
                Op::RestartClaim { from } => {
                    require(&written, &mut required, index, one_slot(from));
                    Tag::Skip
                }
                Op::AbsorbWord(word) if is_fq => {
                    command.words[0] = word;
                    command.out = slots.take(1, index)?;
                    Tag::Word
                }
                Op::AbsorbRound { .. }
                | Op::AbsorbWord(_)
                | Op::AbsorbBytes(_)
                | Op::SqueezeFiltered { .. }
                | Op::InitClaim { .. }
                | Op::Compute { .. } => {
                    return Err(ScheduleError::Unsupported {
                        op_index: index,
                        op: unsupported(op, is_fq).unwrap_or("AbsorbRound"),
                    });
                }
            };
            let index = index as u32;
            if let Some(boundary) = boundary {
                let grind = matches!(boundary, Step::Grind(_));
                if begin < index && !(fuse_grinds && grind && binding.is_none()) {
                    spans.push(Span {
                        ops: begin..index,
                        step: Step::Interpret(binding.take()),
                    });
                    begin = index;
                }
                match boundary {
                    Step::Grind(_) => last_grind = Some(spans.len()),
                    Step::Produce {
                        op: Op::AbsorbRound { .. },
                        ..
                    } => rounds.push(spans.len()),
                    Step::Produce { .. } => last_computed = Some(spans.len()),
                    Step::Interpret(_) => {}
                }
                let ops = begin..index + u32::from(grind);
                begin = ops.end;
                spans.push(Span {
                    ops,
                    step: boundary,
                });
            }
            command.tag = tag as u32;
            commands.push(command);
        }
        spans.push(Span {
            ops: begin..finish,
            step: Step::Interpret(binding),
        });
        let staging = if rounds.is_empty() { 0 } else { ROUND_WORDS };
        let round_at = slots.take(staging, end)?;
        let end_at = slots.take(END_WORDS as u32, commands.len())?;
        // Finish writes this region only after every claim has been processed.
        for command in &mut commands {
            if command.tag == Tag::Absorb as u32 {
                command.limit = u64::from(end_at);
            }
        }
        commands.push(Command {
            tag: Tag::Finish as u32,
            out: end_at,
            ..Command::default()
        });
        let storage = declare(commands.len(), slots.0 as usize)?;
        Ok(Self {
            command_id: storage.commands,
            data_id: storage.fields,
            commands,
            spans,
            required,
            rounds,
            digests,
            last_grind,
            last_computed,
            data_len: slots.0 as usize,
            digests_at,
            round_at,
            challenges,
            schedule,
            fq,
        })
    }
}

impl ScheduleStorage {
    pub(crate) fn declare(
        shape: &mut Shape,
        commands: usize,
        fields: usize,
    ) -> Result<Self, PlanError> {
        shape.declaring(|shape| {
            Ok(Self {
                commands: shape.table(commands, 0..=u32::MAX)?,
                fields: shape.table(fields, 0..=u32::MAX)?,
            })
        })
    }
}

fn unsupported(op: Op, fq: bool) -> Option<&'static str> {
    match op {
        Op::AbsorbRound { form, encoding, .. } => match form {
            RoundForm::EqualityFactored { .. } if !fq => Some("EqualityFactored"),
            _ => match encoding {
                RoundEncoding::PublicWords { .. } => Some("PublicWords"),
                RoundEncoding::Private => None,
            },
        },
        Op::AbsorbWord(_) if !fq => Some("AbsorbWord"),
        Op::SqueezeIndices { .. } if fq => Some("SqueezeIndices in Fq"),
        Op::RestartClaim { .. } if fq => Some("RestartClaim in Fq"),
        Op::AbsorbBytes(_) => Some("AbsorbBytes"),
        Op::SqueezeFiltered { .. } => Some("SqueezeFiltered"),
        Op::InitClaim { .. } => Some("InitClaim"),
        Op::Compute { .. } => Some("Compute"),
        Op::Label(_)
        | Op::AbsorbWord(_)
        | Op::Absorb { .. }
        | Op::AbsorbDigest { .. }
        | Op::Grind { .. }
        | Op::Squeeze { .. }
        | Op::SqueezeIndices { .. }
        | Op::RestartClaim { .. } => None,
    }
}

pub(super) fn slot_bits(lo: u64, hi: u64) -> F128 {
    F128::from_raw(u128::from(lo) | u128::from(hi) << 64)
}

pub(super) fn one_slot(start: u32) -> ValueRange {
    ValueRange { start, len: 1 }
}

// Track only written intervals, since a valid slot count can be much larger than
// the number of values the schedule actually touches.
fn mark(written: &mut Vec<Range<u32>>, mut range: Range<u32>) {
    let first = written.partition_point(|r| r.end < range.start);
    let last = written.partition_point(|r| r.start <= range.end);
    if first < last {
        range.start = range.start.min(written[first].start);
        range.end = range.end.max(written[last - 1].end);
    }
    drop(written.splice(first..last, [range]));
}

fn require(
    written: &[Range<u32>],
    required: &mut Vec<(usize, ValueRange)>,
    index: usize,
    range: ValueRange,
) {
    let mut start = range.start;
    let end = start + range.len;
    let before = written.partition_point(|r| r.end <= start);
    let covered = written[before..].iter().map(|r| r.start..r.end.min(end));
    for range in covered.take_while(|r| r.start < end).chain(once(end..end)) {
        if start < range.start {
            required.push((
                index,
                ValueRange {
                    start,
                    len: range.start - start,
                },
            ));
        }
        start = start.max(range.end);
    }
}
