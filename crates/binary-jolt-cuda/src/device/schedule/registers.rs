//! The register members of `memory.read` and `memory.value` as standalone device
//! producers over `cuda/device/registers.cu`: the read check of [`RegistersRead`]
//! and the value evaluation of [`RegistersValue`]. Every bound challenge is a device
//! read of the schedule's own draw, so a run enqueues the whole member without a host
//! wait.
//!
//! A producer runs only on a [`MemberSchedule`], which checks and lowers one
//! [`Schedule`]. Neither producer implements [`Producer`], so a caller cannot pair
//! one with a lowering of a schedule that was not checked.
//!
//! A member scales its round messages by the schedule's draw 0, the batching
//! coefficient, so a batch producer may add members' messages. No round writes a
//! full-length bank: the read check's decoded cycle rounds read the operands and
//! write bank `a` at half the cycles, and the value evaluation's at a quarter; the
//! fused rounds then alternate `b`, `a`, … at half the previous length. A shape
//! with no fused round allocates no bank: its last decoded round writes the final
//! two-entry level into the scratch, where the terminal binds it.

use std::ffi::c_void;

mod launch;
mod read;
mod source;
mod value;

pub use read::{
    pack_operands, pack_paired_operands, paired_read_constants, read_constants, read_equality,
    PairedReadSizes, PairedReadTables, PairedRegistersRead, ReadSizes, ReadTables, RegistersRead,
};
pub(crate) use source::{
    directory_from, gather_operands, increments_from, lift_inc, INC_MAP_FIELDS,
};
pub use source::{inc_map_table, pack_directory, pack_inc_hi, validate_directory_live_gf};
pub use value::{
    value_constants, value_less_than, PairedRegistersValue, PairedValueSizes, PairedValueTables,
    RegistersValue, ValueSizes, ValueTables,
};

use binary_jolt_transcript::schedule::{
    EndState, Failure, FieldSource, Op, RoundForm, Run, Schedule, Values,
};
use jolt_field::F128;

use super::outer::{disjoint, equality, Slots, Table};
use super::{PreparedSchedule, Producer, ProducerStep, ScheduleError, SchedulePlan, TailMode};
use crate::device::{DeviceTable, ProofContext, Shape};
use launch::{MAX_ADDRESS_BITS, MAX_CYCLE_BITS};

const THREADS: usize = 256;
const WARPS: usize = THREADS / 32;
/// Block partials a reducing launch may write, as `kMaxBlocks` in `launch.cuh`.
pub const MAX_BLOCKS: usize = 4096;
/// Chunks of the read check's address scan, each one warp.
pub const MAX_CHUNKS: usize = 8192;

/// Which register member a [`MemberPlan`] schedules.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Member {
    /// `registers_read_checking`: `bits` address rounds of degree 2, then `log T`
    /// cycle rounds of degree 3, and `[rs1_ra, rs2_ra, rd_wa, registers_val]`, each
    /// opened over all `bits` address coordinates.
    Read,
    /// Paired `registers_read_checking` with occupied GF: `bits` address rounds of
    /// degree 2, then `log T` cycle rounds of degree 4, and 8 openings
    /// `[rs1_ra, rs2_ra, rd_wa, registers_val, pair, rs1_reflected, rs2_reflected, rd_reflected]`.
    ReadPaired,
    /// `registers_val_evaluation`: `log T` cycle rounds of degree 4, and
    /// `[rd_wa, store, inc]`.
    Value,
    /// Paired `registers_val_evaluation` with occupied GF: `log T` cycle rounds of
    /// degree 4, and 5 openings `[rd_wa, store, inc, rd_reflected, inc_hi]`.
    ValuePaired,
}

impl Member {
    pub(crate) fn degree(self, round: usize, bits: usize) -> u8 {
        match self {
            Self::Read | Self::ReadPaired if round < bits => 2,
            Self::Read => 3,
            Self::ReadPaired | Self::Value | Self::ValuePaired => 4,
        }
    }

    pub(crate) fn outputs(self) -> usize {
        match self {
            Self::Read => 4,
            Self::ReadPaired => 8,
            Self::Value => 3,
            Self::ValuePaired => 5,
        }
    }
}

/// What a register producer does at one scheduled op.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MemberStep {
    /// Round `round`; a round after the first binds the previous one by draw `round`.
    Round { round: usize },
    /// Outputs `first..first + len` at slots from `slot`, bound by the last draw.
    Terminal { first: usize, len: usize, slot: u32 },
}

/// The value-independent map from a register member's schedule ops to its steps.
///
/// Equality of two plans is a structural compatibility check. It compares the member,
/// the dimensions, and the producer ops (rounds and computed absorbs) with their
/// indices. It does not identify a protocol schedule. Schedules that differ elsewhere,
/// such as in a label at the same index or in their slot counts, can have equal plans.
/// The caller is responsible for choosing the protocol schedule.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MemberPlan {
    member: Member,
    log_t: usize,
    bits: usize,
    steps: Vec<(usize, MemberStep)>,
    ops: Vec<Op>,
}

impl MemberPlan {
    /// Checks that `schedule` is `member` at `log_t` cycle bits over a file of
    /// `2^bits` registers (`Configuration::log_register_count`, 5 or 6), and that
    /// it draws exactly what the producer reads. Draw 0 is the only draw before
    /// round 0, one field into the batch claim's coefficient slot. Round `k`
    /// follows draw `k` with the member's degree, and one draw follows each round.
    /// Nothing is drawn after the last round's draw. The computed absorbs carry
    /// exactly the outputs after that draw. The schedule may not squeeze indices
    /// or filtered fields, or set or restart a claim.
    pub fn new(
        schedule: &Schedule,
        member: Member,
        log_t: usize,
        bits: usize,
    ) -> Result<Self, ScheduleError> {
        if !(1..=MAX_CYCLE_BITS).contains(&log_t) || !(5..=MAX_ADDRESS_BITS).contains(&bits) {
            return Err(ScheduleError::at(0, Failure::TableShape));
        }
        let address = match member {
            Member::Read | Member::ReadPaired => bits,
            Member::Value | Member::ValuePaired => 0,
        };
        let total = address + log_t;
        let claim = schedule.batch_claim();
        let (mut draws, mut rounds, mut outputs) = (0, 0, 0);
        let (mut steps, mut ops) = (Vec::new(), Vec::new());
        for (index, op) in schedule.ops().iter().copied().enumerate() {
            let shape = |ok: bool| {
                ok.then_some(())
                    .ok_or(ScheduleError::at(index, Failure::TableShape))
            };
            match op {
                Op::Squeeze { into } if into.len == 0 => {}
                Op::Squeeze { into } => {
                    // Draw 0 fills the claim's one coefficient slot, apart from its
                    // input; every later draw binds the round absorbed just before it.
                    let coefficient = claim.is_some_and(|claim| {
                        claim.coefficients == into
                            && claim.inputs.len == 1
                            && claim.inputs.start != into.start
                    });
                    let binds_round = draws != 0 && draws == rounds;
                    shape(into.len == 1 && (if draws == 0 { coefficient } else { binds_round }))?;
                    draws += 1;
                }
                Op::SqueezeIndices { .. }
                | Op::SqueezeFiltered { .. }
                | Op::InitClaim { .. }
                | Op::RestartClaim { .. }
                | Op::Compute { .. } => shape(false)?,
                Op::AbsorbRound { round, form, .. } => {
                    shape(
                        matches!(form, RoundForm::Plain { degree: d } if d == usize::from(member.degree(rounds, bits)))
                            && round as usize == rounds
                            && rounds < total
                            && draws == rounds + 1,
                    )?;
                    steps.push((index, MemberStep::Round { round: rounds }));
                    ops.push(op);
                    rounds += 1;
                }
                Op::Absorb {
                    values,
                    source: FieldSource::Computed,
                    ..
                } if values.len != 0 => {
                    let len = values.len as usize;
                    shape(
                        rounds == total && draws == rounds + 1 && outputs + len <= member.outputs(),
                    )?;
                    let (first, slot) = (outputs, values.start);
                    steps.push((index, MemberStep::Terminal { first, len, slot }));
                    ops.push(op);
                    outputs += len;
                }
                _ => {}
            }
        }
        let end = schedule.ops().len();
        let complete = rounds == total && draws == total + 1 && outputs == member.outputs();
        complete
            .then_some(Self {
                member,
                log_t,
                bits,
                steps,
                ops,
            })
            .ok_or(ScheduleError::at(end, Failure::TableShape))
    }

    /// The plan's step at `step`'s op, checked against the lowered schedule before
    /// any launch. The lowered schedule must hold the same op at that index, so the
    /// executor, which sizes a computed destination from the op's field count,
    /// bounds every terminal write. The step must also hold exactly the plan's
    /// draws before it: draw 0 and one per earlier round. Draws are positional, so
    /// an extra or missing draw would bind a round to the wrong challenge.
    pub(crate) fn step_for<T>(&self, step: &impl Slots<T>) -> Result<MemberStep, Failure> {
        let at = self
            .steps
            .binary_search_by_key(&step.index(), |(op, _)| *op)
            .map_err(|_| Failure::Sink)?;
        let planned = match (self.steps.get(at), self.ops.get(at)) {
            (Some(&(_, planned)), Some(&op)) if op == step.op() => planned,
            _ => return Err(Failure::TableShape),
        };
        let drawn = match planned {
            MemberStep::Round { round } => round + 1,
            MemberStep::Terminal { .. } => self.rounds() + 1,
        };
        (step.draw(drawn - 1).is_ok() && step.draw(drawn).is_err())
            .then_some(planned)
            .ok_or(Failure::RoundChallenge)
    }

    /// Each scheduled op with its step, in op order.
    pub fn steps(&self) -> &[(usize, MemberStep)] {
        &self.steps
    }

    pub fn member(&self) -> Member {
        self.member
    }

    pub fn log_t(&self) -> usize {
        self.log_t
    }

    pub fn bits(&self) -> usize {
        self.bits
    }

    /// The address rounds, if any, then the cycle rounds.
    fn rounds(&self) -> usize {
        match self.member {
            Member::Read | Member::ReadPaired => self.bits + self.log_t,
            Member::Value | Member::ValuePaired => self.log_t,
        }
    }

    fn registers(&self) -> usize {
        1 << self.bits
    }

    fn cycles(&self) -> usize {
        1 << self.log_t
    }
}

impl MemberPlan {
    pub(crate) fn for_batch(
        member: Member,
        log_t: usize,
        bits: usize,
    ) -> Result<Self, ScheduleError> {
        if !(1..=MAX_CYCLE_BITS).contains(&log_t) || !(5..=MAX_ADDRESS_BITS).contains(&bits) {
            return Err(ScheduleError::at(0, Failure::TableShape));
        }
        Ok(Self {
            member,
            log_t,
            bits,
            steps: Vec::new(),
            ops: Vec::new(),
        })
    }
}

/// A register member's [`MemberPlan`] and device lowering, both made from one
/// [`Schedule`]. The plan checks the whole schedule, including its batch claim and
/// every draw, which a producer step cannot see.
#[derive(Debug)]
pub struct MemberSchedule {
    plan: MemberPlan,
    lowered: SchedulePlan,
}

impl MemberSchedule {
    /// Checks `schedule` as [`MemberPlan::new`] does, then lowers that schedule
    /// into `shape`. A refused schedule declares nothing in `shape`.
    pub fn new(
        shape: &mut Shape,
        schedule: &Schedule,
        member: Member,
        log_t: usize,
        bits: usize,
    ) -> Result<Self, ScheduleError> {
        let plan = MemberPlan::new(schedule, member, log_t, bits)?;
        let lowered = SchedulePlan::new(shape, schedule.clone())?;
        Ok(Self { plan, lowered })
    }

    /// The plan to build this schedule's producer from.
    pub fn plan(&self) -> &MemberPlan {
        &self.plan
    }

    /// Uploads the commands, for any number of runs in `ctx`.
    pub fn prepare(&self, ctx: &ProofContext) -> Result<PreparedMember<'_>, ScheduleError> {
        Ok(PreparedMember {
            schedule: self,
            lowered: self.lowered.prepare(ctx)?,
        })
    }

    /// Refuses a producer whose plan is not structurally compatible with this
    /// schedule's: its member, dimensions or indexed producer ops differ.
    fn admit(&self, plan: &MemberPlan) -> Result<(), ScheduleError> {
        (*plan == self.plan)
            .then_some(())
            .ok_or(ScheduleError::at(0, Failure::TableShape))
    }
}

/// A [`MemberSchedule`] uploaded to a context. [`RegistersRead::run`] and
/// [`RegistersValue::run`] take it.
pub struct PreparedMember<'a> {
    schedule: &'a MemberSchedule,
    lowered: PreparedSchedule<'a>,
}

impl PreparedMember<'_> {
    /// Runs `producer`, built from `plan`, if `plan` equals this schedule's plan
    /// ([`MemberPlan`] equality is structural). The check comes before any launch.
    fn run(
        &self,
        plan: &MemberPlan,
        producer: &impl Producer,
        start: &EndState,
        values: &Values,
        mode: TailMode,
    ) -> Result<Run, ScheduleError> {
        self.schedule.admit(plan)?;
        self.lowered.run(start, values, producer, mode)
    }
}

/// A register core as a schedule producer. It is private so that a core runs only
/// through [`PreparedMember::run`].
struct Adapter<'a, F> {
    inputs: &'a [&'a DeviceTable<F128>],
    enqueue: F,
}

impl<F> Producer for Adapter<'_, F>
where
    F: Fn(ProducerStep<'_>) -> Result<(i32, u8), Failure>,
{
    fn inputs(&self) -> &[&DeviceTable<F128>] {
        self.inputs
    }

    fn enqueue(&self, step: ProducerStep<'_>) -> Result<(i32, u8), Failure> {
        (self.enqueue)(step)
    }
}

/// The read check's chunking at `log_t`: `chunks` warps of `chunk_len` cycles, at
/// most [`MAX_CHUNKS`], with `chunks * chunk_len = T`.
pub fn chunking(log_t: usize) -> (usize, usize) {
    let cycles = 1usize << log_t;
    let chunk_len = (cycles / MAX_CHUNKS).max(cycles.min(32));
    (cycles / chunk_len, chunk_len)
}

/// Blocks of a launch over `work` items, at most [`MAX_BLOCKS`].
fn grid(work: usize) -> usize {
    work.div_ceil(THREADS).clamp(1, MAX_BLOCKS)
}

/// Whether cycle round `cycle` writes bank `a` when the first `decoded` rounds
/// decode the operands: the last decoded round writes `a`, and the fused rounds
/// after it write `b`, `a`, …
fn writes_a(cycle: usize, decoded: usize) -> bool {
    cycle < decoded || (cycle - decoded) % 2 == 1
}

/// The `(lo_offset, lo_bits, hi_offset, hi_bits)` of each cycle round's split table
/// of `entry` fields an index, from field `start`: round `c` splits the `log_t - c - 1`
/// bits above it, the low half first.
fn round_windows(log_t: usize, entry: usize, start: usize) -> Vec<[usize; 4]> {
    let mut offset = start;
    (0..log_t)
        .map(|cycle| {
            let bits = log_t - cycle - 1;
            let (lo_bits, hi_bits) = (bits / 2, bits - bits / 2);
            let window = [offset, lo_bits, offset + entry * (1 << lo_bits), hi_bits];
            offset += entry * ((1 << lo_bits) + (1 << hi_bits));
            window
        })
        .collect()
}

/// The end of the last of `windows`, whose entries take `entry` fields.
fn windows_end(windows: &[[usize; 4]], entry: usize) -> usize {
    windows
        .last()
        .map_or(0, |&[_, _, hi, hi_bits]| hi + entry * (1 << hi_bits))
}

/// `eq(point, x)` for every `x`, split into its low `lo_bits` coordinates' table
/// followed by the rest's.
fn split_equality(point: &[F128], lo_bits: usize) -> Vec<F128> {
    let (lo, hi) = point.split_at(lo_bits);
    let mut table = equality(lo);
    table.extend(equality(hi));
    table
}

/// Field `index` of a leased table.
fn field(base: *const c_void, index: usize) -> *const c_void {
    base.wrapping_byte_add(index * size_of::<F128>())
}

/// The device slots of draws `from..from + len`, null past `len`.
fn draws<const N: usize, T>(
    step: &impl Slots<T>,
    from: usize,
    len: usize,
) -> Result<[*const c_void; N], Failure> {
    let mut slots = [std::ptr::null(); N];
    for (k, slot) in slots.iter_mut().take(len).enumerate() {
        *slot = step.draw(from + k)?;
    }
    Ok(slots)
}

/// Checks each `(table, minimum fields, written)` and their disjointness.
fn admit<T: Table>(tables: &[(T, usize, bool)]) -> Result<(), ScheduleError> {
    let valid = tables.iter().all(|&(table, len, written)| {
        let region = table.region();
        region.fields >= len && !(written && region.read_only)
    });
    (valid && disjoint(tables.iter().map(|&(table, _, _)| table.region())))
        .then_some(())
        .ok_or(ScheduleError::at(0, Failure::TableShape))
}

#[cfg(test)]
mod tests;
