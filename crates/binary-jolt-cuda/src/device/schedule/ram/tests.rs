#![expect(clippy::unwrap_used, reason = "fixture failures fail the test")]

use std::ops::Range;
use std::sync::Arc;

use super::cycle::{cycle_member, CycleRegions, STORE};
use super::host::{HostArena, LAUNCH_FAILURE};
use super::input::{pack_initial, pack_ranges, pack_trace};
use super::output::{output_member, pack_words};
use super::value::ValueCore;
use super::*;
use crate::device::ffi::SUCCESS;
use crate::device::schedule::outer::Region;
use binary_jolt_arith::{BitLinearMap, Configuration};
use binary_jolt_kernels::memory::MemoryTrace;
use binary_jolt_kernels::ram::{RamCore, RamOptions};
use binary_jolt_kernels::source::{CycleSource, PrepareRequest, ValidatedTrace};
use binary_jolt_kernels::synth::{SynthProfile, SyntheticTrace};
use binary_jolt_transcript::schedule::{
    run_host, BatchClaim, Channel, FieldSource, Op, OpSink, ProducerInputs, RoundEncoding,
    RoundForm, RoundMessage, Run, Schedule, ValueRange, Values,
};
use binary_jolt_transcript::LaneKeccak;
use jolt_field::{One, F128};
use jolt_poly::UnivariatePoly;
use jolt_sumcheck::ProveRounds;
use jolt_transcript::{protocol_tag, ProverState, TAG_BYTES};

const TAG: [u8; TAG_BYTES] = protocol_tag(b"folded ram member");
const ZERO: F128 = F128::from_raw(0);

fn tape() -> ProverState<LaneKeccak> {
    ProverState::new_with_seed(&TAG.into(), &7u64, [0; 32])
}

fn field(seed: u64) -> F128 {
    let mix = |x: u64| x.wrapping_mul(0x9E37_79B9_7F4A_7C15).rotate_left(29) ^ x;
    F128::from_raw(u128::from(mix(seed)) << 64 | u128::from(mix(!seed)))
}

fn word(seed: u64) -> u64 {
    field(seed).to_raw() as u64
}

/// `member` alone: the coefficient, the point draws, each round and its draw,
/// then one computed absorb of the outputs. With `prefix`, only the draws
/// before the first round. Slot 0 is the claim, then the draws, then outputs.
fn schedule(member: Member, prefix: bool) -> Schedule {
    let outputs = member.kind.outputs();
    schedule_with(member, member.kind.degree(), &[outputs], prefix)
}

/// [`schedule`] with rounds of `degree` and computed absorbs of `terminals` fields.
fn schedule_with(member: Member, degree: usize, terminals: &[usize], prefix: bool) -> Schedule {
    let draws = 1 + member.address_bits + member.rounds;
    let outputs: usize = terminals.iter().sum();
    let mut builder = Schedule::builder((1 + draws + outputs) as u32, 0, 0);
    let slot = |start: usize, len: usize| ValueRange {
        start: start as u32,
        len: len as u32,
    };
    let mut ops = vec![Op::Label(&TAG), Op::Squeeze { into: slot(1, 1) }];
    if member.address_bits > 0 {
        ops.push(Op::Squeeze {
            into: slot(2, member.address_bits),
        });
    }
    for round in (0..member.rounds).filter(|_| !prefix) {
        ops.push(Op::AbsorbRound {
            round: round as u32,
            form: RoundForm::Plain { degree },
            encoding: RoundEncoding::Private,
        });
        ops.push(Op::Squeeze {
            into: slot(2 + member.address_bits + round, 1),
        });
    }
    let mut start = 1 + draws;
    for &len in terminals.iter().filter(|_| !prefix) {
        ops.push(Op::Absorb {
            channel: Channel::Public,
            values: slot(start, len),
            source: FieldSource::Computed,
        });
        start += len;
    }
    for op in ops {
        builder.push(op).unwrap();
    }
    let claim = BatchClaim {
        inputs: slot(0, 1),
        coefficients: slot(1, 1),
    };
    builder.build((!prefix).then_some(claim)).unwrap()
}

/// The values of `schedule` with input claim `claim`.
fn values(schedule: &Schedule, claim: F128) -> Values {
    let mut fields = vec![None; schedule.slot_counts().0 as usize];
    fields[0] = Some(claim);
    Values::new(fields, Vec::new())
}

/// The draws the schedule of `member` makes before its first round.
fn prefix_draws(member: Member) -> Vec<F128> {
    let prefix = schedule(member, true);
    let run = run_host(
        &prefix,
        &mut tape(),
        &mut values(&prefix, ZERO),
        &mut Unused,
    )
    .unwrap();
    run.records.squeezed
}

struct Unused;

impl OpSink for Unused {
    fn round_message(&mut self, _: u32, _: ProducerInputs<'_>) -> Result<RoundMessage, Failure> {
        Err(Failure::Sink)
    }
}

/// A schedule step on the host model: draw `k` at field `k` of `draws`, the
/// first `drawn` set, leasing every region but `omitted`.
#[derive(Clone, Copy)]
struct Fake {
    index: usize,
    op: Op,
    draws: Region,
    drawn: usize,
    out: Region,
    omitted: Option<Region>,
}

fn at(region: Region) -> *const c_void {
    ptr::without_provenance(region.address)
}

impl Slots<Region> for Fake {
    fn index(&self) -> usize {
        self.index
    }

    fn op(&self) -> Op {
        self.op
    }

    fn draw(&self, draw: usize) -> Result<*const c_void, Failure> {
        (draw < self.drawn)
            .then(|| at(self.draws).wrapping_byte_add(draw * size_of::<F128>()))
            .ok_or(Failure::UnsetValue)
    }

    fn input(&self, table: Region) -> Result<*const c_void, Failure> {
        (self.omitted != Some(table))
            .then(|| at(table))
            .ok_or(Failure::Sink)
    }

    fn destination(&self) -> (*mut c_void, *mut c_void) {
        (at(self.out).cast_mut(), ptr::null_mut())
    }
}

/// A core the host model runs.
trait Core {
    fn plan(&self) -> &RamPlan;
    fn run(&self, step: &Fake, arena: &HostArena) -> Result<(i32, u8), Failure>;
}

impl Core for PairCore<'_, Region> {
    fn plan(&self) -> &RamPlan {
        self.plan
    }

    fn run(&self, step: &Fake, arena: &HostArena) -> Result<(i32, u8), Failure> {
        self.enqueue(step, arena)
    }
}

impl Core for ValueCore<'_, Region> {
    fn plan(&self) -> &RamPlan {
        self.plan
    }

    fn run(&self, step: &Fake, arena: &HostArena) -> Result<(i32, u8), Failure> {
        self.enqueue(step, arena)
    }
}

/// Allocates `values` on `arena`.
fn alloc(arena: &HostArena, values: &[F128]) -> Region {
    Region {
        address: arena.alloc(values),
        fields: values.len(),
        read_only: false,
    }
}

fn zeros(arena: &HostArena, fields: usize) -> Region {
    alloc(arena, &vec![ZERO; fields])
}

/// A core on the host model: each round and output enqueues its launches,
/// then reads the destination.
struct Device<'a, C> {
    arena: &'a HostArena,
    core: &'a C,
    schedule: &'a Schedule,
    draws: Region,
    out: Region,
    outputs: Vec<F128>,
}

impl<'a, C: Core> Device<'a, C> {
    fn new(arena: &'a HostArena, core: &'a C, schedule: &'a Schedule) -> Self {
        let draws = schedule.slot_counts().0 as usize;
        Self {
            arena,
            core,
            schedule,
            draws: zeros(arena, draws),
            out: zeros(arena, 8),
            outputs: Vec::new(),
        }
    }

    fn run(&self, index: usize, squeezed: &[F128], len: usize) -> Result<Vec<F128>, Failure> {
        for (k, &value) in squeezed.iter().enumerate() {
            self.arena.set(at(self.draws), k, value);
        }
        let step = Fake {
            index,
            op: self.schedule.ops()[index],
            draws: self.draws,
            drawn: squeezed.len(),
            out: self.out,
            omitted: None,
        };
        let (status, _) = self.core.run(&step, self.arena)?;
        (status == SUCCESS).then_some(()).ok_or(Failure::Sink)?;
        Ok((0..len).map(|k| self.arena.get(at(self.out), k)).collect())
    }
}

impl<C: Core> OpSink for Device<'_, C> {
    fn round_message(
        &mut self,
        round: u32,
        inputs: ProducerInputs<'_>,
    ) -> Result<RoundMessage, Failure> {
        let plan = self.core.plan();
        let degree = plan.member().kind.degree();
        let mut rounds = (plan.steps().iter()).filter(|s| matches!(s.step, RamStep::Round { .. }));
        let index = rounds.nth(round as usize).ok_or(Failure::Sink)?.index;
        let reply = self.run(index, inputs.recorded.squeezed, degree + 1)?;
        Ok(RoundMessage {
            compressed: reply[..degree].to_vec(),
            omitted: reply[degree],
        })
    }

    fn computed_field(&mut self, slot: u32, inputs: ProducerInputs<'_>) -> Result<F128, Failure> {
        let (index, offset, len) = (self.core.plan().steps().iter())
            .find_map(|&PlannedStep { index, step, .. }| match step {
                RamStep::Terminal {
                    slot: start, len, ..
                } => {
                    let offset = slot.checked_sub(start).filter(|&k| (k as usize) < len)?;
                    Some((index, offset as usize, len))
                }
                RamStep::Round { .. } => None,
            })
            .ok_or(Failure::Sink)?;
        if offset == 0 {
            self.outputs = self.run(index, inputs.recorded.squeezed, len)?;
        }
        Ok(self.outputs[offset])
    }
}

/// A CPU core's rounds: the polynomial at `round` with the draws so far, and
/// the outputs after the final draw.
trait Reference {
    fn round(&mut self, squeezed: &[F128], round: usize, claim: F128) -> UnivariatePoly<F128>;
    fn finish(&mut self, bind: F128) -> Vec<F128>;
}

/// A CPU core as a schedule sink. A core whose polynomials are unweighted has
/// them scaled by the batching coefficient.
struct Cpu<R> {
    reference: R,
    weighted: bool,
    degree: usize,
    claim: F128,
    last: Option<UnivariatePoly<F128>>,
    outputs: Vec<F128>,
}

impl<R: Reference> OpSink for Cpu<R> {
    fn round_message(
        &mut self,
        round: u32,
        inputs: ProducerInputs<'_>,
    ) -> Result<RoundMessage, Failure> {
        let squeezed = inputs.recorded.squeezed;
        if let Some(last) = &self.last {
            self.claim = last.evaluate(*squeezed.last().unwrap());
        }
        let poly = self.reference.round(squeezed, round as usize, self.claim);
        let scale = if self.weighted {
            F128::one()
        } else {
            squeezed[0]
        };
        let coefficient = |k: usize| poly.coefficients().get(k).copied().unwrap_or(ZERO) * scale;
        let message = RoundMessage {
            compressed: (0..self.degree)
                .map(|k| coefficient(k + usize::from(k > 0)))
                .collect(),
            omitted: coefficient(1),
        };
        self.last = Some(poly);
        Ok(message)
    }

    fn computed_field(&mut self, _: u32, inputs: ProducerInputs<'_>) -> Result<F128, Failure> {
        if inputs.recorded.computed.is_empty() {
            let bind = *inputs.recorded.squeezed.last().unwrap();
            self.outputs = self.reference.finish(bind);
            self.outputs.reverse();
        }
        self.outputs.pop().ok_or(Failure::Sink)
    }
}

/// `eq(point, index)`, coordinate `k` paired with bit `k`.
fn eq(point: &[F128], index: u64) -> F128 {
    (point.iter().enumerate())
        .map(|(k, &r)| {
            if index >> k & 1 == 1 {
                r
            } else {
                F128::one() + r
            }
        })
        .product()
}

fn lift(weights: &[F128; 64], word: u64) -> F128 {
    (0..64)
        .filter(|b| word >> b & 1 == 1)
        .map(|b| weights[b])
        .sum()
}

/// The device and CPU runs of one schedule and the launches the device enqueued.
struct Runs {
    device: Run,
    cpu: Run,
    launches: Vec<&'static str>,
}

/// Runs `core` twice back to back on the same tables, and checks the second
/// run repeats the first. The cases start from a [`dirty_scratch`].
fn compare<C: Core, R: Reference>(
    arena: &HostArena,
    core: &C,
    schedule: &Schedule,
    claim: F128,
    cpu: Cpu<R>,
) -> Runs {
    let mut cpu = cpu;
    let run = |sink: &mut dyn OpSink| {
        run_host(schedule, &mut tape(), &mut values(schedule, claim), sink).unwrap()
    };
    let device_run = run(&mut Device::new(arena, core, schedule));
    let launches = arena.take_log();
    assert_eq!(run(&mut Device::new(arena, core, schedule)), device_run);
    assert_eq!(arena.take_log(), launches);
    Runs {
        device: device_run,
        cpu: run(&mut cpu),
        launches,
    }
}

/// A scratch whose every field, the reduction counter included, is nonzero.
fn dirty_scratch() -> Vec<F128> {
    (0..SCRATCH_FIELDS as u64).map(|k| field(!k)).collect()
}

/// A RAM trace: the synthetic trace's bytecode and registers, with chosen
/// word addresses and store flags.
struct Trace {
    base: SyntheticTrace,
    widths: Vec<usize>,
    addresses: Vec<usize>,
    stores: Vec<bool>,
}

impl Trace {
    /// `2^log_t` cycles over `bits` address bits: address 0 and the top
    /// address recur, a third of the cycles store.
    fn new(bits: usize, log_t: usize, seed: u64) -> Self {
        let base = SyntheticTrace::new(SynthProfile::Local, log_t.max(1), 64, 7103).unwrap();
        let mask = (1u64 << bits) - 1;
        let addresses = (0..1u64 << log_t)
            .map(|j| match j % 5 {
                0 => 0,
                1 => mask,
                _ => word(seed << 40 | j) & mask,
            } as usize)
            .collect();
        let stores = (0..1u64 << log_t)
            .map(|j| word(!seed << 40 | j).is_multiple_of(3))
            .collect();
        let mut widths = vec![4; bits.div_ceil(4)];
        *widths.last_mut().unwrap() = (bits - 1) % 4 + 1;
        Self {
            base,
            widths,
            addresses,
            stores,
        }
    }

    fn memory(self: &Arc<Self>) -> Arc<MemoryTrace> {
        let request = PrepareRequest {
            present: vec![(0..self.widths.len()).collect(), vec![8, 9, 10]],
            optional: vec![vec![11]],
        };
        let (_, groups) = ValidatedTrace::prepare(Arc::clone(self), request).unwrap();
        let mut present = groups.present.into_iter();
        let (ram, registers) = (present.next().unwrap(), present.next().unwrap());
        let store = groups.optional.into_iter().next().unwrap();
        Arc::new(MemoryTrace::new(Configuration::RV64I, ram, registers, store).unwrap())
    }
}

impl CycleSource for Trace {
    fn cycles(&self) -> usize {
        self.addresses.len()
    }
    fn trace_words(&self) -> usize {
        1
    }
    fn trace_word(&self, word: usize, cycle: usize) -> u64 {
        if word == 0 && cycle < self.cycles() {
            self.base.trace_word(5, cycle) | 1
        } else {
            0
        }
    }
    fn bytecode_rows(&self) -> usize {
        self.base.bytecode_rows()
    }
    fn bytecode_words(&self) -> usize {
        1
    }
    fn bytecode_word(&self, word: usize, row: usize) -> u64 {
        if word == 0 {
            self.base.bytecode_word(0, row)
        } else {
            0
        }
    }
    fn bytecode_index(&self, cycle: usize) -> usize {
        if cycle < self.cycles() {
            self.base.bytecode_index(cycle)
        } else {
            0
        }
    }
    fn digit_columns(&self) -> usize {
        12
    }
    fn bits(&self, column: usize) -> usize {
        if (8..=10).contains(&column) {
            5
        } else {
            self.widths.get(column).copied().unwrap_or(0)
        }
    }
    fn by_row(&self, column: usize) -> bool {
        (8..=10).contains(&column)
    }
    fn digit(&self, column: usize, cycle: usize) -> Option<usize> {
        if cycle >= self.cycles() {
            return None;
        }
        if column < self.widths.len() {
            Some((self.addresses[cycle] >> (4 * column)) & ((1 << self.widths[column]) - 1))
        } else if self.by_row(column) {
            self.row_digit(column, self.bytecode_index(cycle))
        } else if column == 11 {
            self.stores[cycle].then_some(0)
        } else if column < self.digit_columns() {
            Some(0)
        } else {
            None
        }
    }
    fn row_digit(&self, column: usize, row: usize) -> Option<usize> {
        (self.by_row(column) && row < self.bytecode_rows())
            .then(|| (self.bytecode_word(0, row) >> (5 * (column - 8))) as usize & 31)
    }
}

/// A RAM statement: the trace, its increments, initial words, lift weights,
/// cycle point and protected ranges with their challenge.
struct Fixture {
    trace: Arc<Trace>,
    memory: Arc<MemoryTrace>,
    inc: Vec<F128>,
    initial: Vec<(u64, u64)>,
    weights: [F128; 64],
    r_cycle: Vec<F128>,
    ranges: Vec<Range<u64>>,
    gamma: F128,
    bits: usize,
    log_t: usize,
}

impl Fixture {
    fn new(bits: usize, log_t: usize, protected: bool, seed: u64) -> Self {
        let trace = Arc::new(Trace::new(bits, log_t, seed));
        let memory = trace.memory();
        let inc = (0..1u64 << log_t)
            .map(|j| {
                if trace.stores[j as usize] {
                    field(seed << 48 | j)
                } else {
                    ZERO
                }
            })
            .collect();
        let top = 1u64 << bits;
        let mut initial: Vec<_> = [0, 1, top / 2, top - 1]
            .into_iter()
            .map(|k| (k, word(seed << 24 | k)))
            .collect();
        initial.dedup_by_key(|pair| pair.0);
        let ranges = match (protected, bits) {
            (false, _) => Vec::new(),
            (true, 1) => vec![Range { start: 1, end: 2 }],
            (true, _) => vec![1..3, top - 2..top],
        };
        Self {
            trace,
            memory,
            inc,
            initial,
            weights: std::array::from_fn(|b| field(seed << 8 | b as u64)),
            r_cycle: (0..log_t as u64).map(|k| field(seed << 20 | k)).collect(),
            ranges,
            gamma: field(seed ^ 0xA5),
            bits,
            log_t,
        }
    }

    /// `Σ_j eq(r_cycle, j) (Val(addr_j, j) + [store_j] gamma mask(addr_j) Inc(j))`.
    fn read_claim(&self) -> F128 {
        let mut cells: Vec<_> = vec![ZERO; 1 << self.bits];
        for &(k, word) in &self.initial {
            cells[k as usize] = lift(&self.weights, word);
        }
        let mut claim = ZERO;
        for (j, (&address, &store)) in self
            .trace
            .addresses
            .iter()
            .zip(&self.trace.stores)
            .enumerate()
        {
            let mut value = cells[address];
            if store
                && self
                    .ranges
                    .iter()
                    .any(|range| range.contains(&(address as u64)))
            {
                value += self.gamma * self.inc[j];
            }
            claim += eq(&self.r_cycle, j as u64) * value;
            if store {
                cells[address] += self.inc[j];
            }
        }
        claim
    }

    fn reference(&self) -> RamCore {
        let protection = Some((self.ranges.as_slice(), self.gamma));
        let lifted = Arc::new(BitLinearMap::new(&self.weights));
        let (memory, inc) = (Arc::clone(&self.memory), Arc::new(self.inc.clone()));
        let options = RamOptions::default();
        RamCore::new_native(
            memory,
            inc,
            &self.initial,
            lifted,
            &self.r_cycle,
            options,
            protection,
            None,
        )
        .unwrap()
    }

    fn addresses(&self) -> Vec<u64> {
        self.trace.addresses.iter().map(|&a| a as u64).collect()
    }

    fn trace_fields(&self) -> Vec<F128> {
        pack_trace(&self.addresses(), &self.trace.stores, self.bits, self.log_t).unwrap()
    }
}

// keep: (e) a plan derives each kind's degree, terminal arity and point draws, binds each round to the previous challenge, accepts scalar terminal absorbs, and refuses other shapes, draws and rounds
#[test]
fn ram_plan_checks_kind_arity_and_draws() {
    let member = cycle_member(3, 4);
    let cycle = schedule(member, false);
    let plan = RamPlan::new(&cycle, member).unwrap();
    let (steps, ops) = (plan.steps(), cycle.ops());
    let round = |round, bind| RamStep::Round { round, bind };
    assert_eq!(
        [steps[0].step, steps[1].step],
        [round(0, None), round(1, Some(4))]
    );
    assert_eq!((plan.challenges(), plan.point()), (&[4, 5, 6, 7][..], 1..4));
    assert_eq!(
        plan.step_for(steps[0].index, ops[steps[4].index]),
        Err(Failure::TableShape)
    );
    assert_eq!(
        plan.step_for(ops.len(), ops[steps[0].index]),
        Err(Failure::Sink)
    );
    let split = RamPlan::new(&schedule_with(member, 3, &[1, 1], false), member).unwrap();
    let terminals: Vec<_> = split.steps()[4..].iter().map(|s| s.step).collect();
    let terminal = |first, slot| RamStep::Terminal {
        first,
        len: 1,
        slot,
        bind: 7,
    };
    assert_eq!(terminals, [terminal(0, 9), terminal(1, 10)]);

    let output = Member {
        kind: Kind::Output,
        point: 0,
        address_bits: 0,
        ..member
    };
    for (terminals, wrong) in [
        (&[2][..], output),
        (&[3], member),
        (&[1], member),
        (&[2, 1], member),
        (&[0, 2], member),
        (
            &[2],
            Member {
                kind: Kind::Value,
                point: 0,
                address_bits: 0,
                ..member
            },
        ),
        (&[2], Member { point: 2, ..member }),
        (
            &[2],
            Member {
                coefficient: 2,
                ..member
            },
        ),
        (
            &[2],
            Member {
                coefficient: 4,
                ..member
            },
        ),
        (
            &[2],
            Member {
                address_bits: 0,
                ..member
            },
        ),
        (
            &[2],
            Member {
                address_bits: 1,
                ..output
            },
        ),
        (
            &[2],
            Member {
                rounds: 3,
                ..member
            },
        ),
        (
            &[2],
            Member {
                rounds: 5,
                ..member
            },
        ),
        (&[2], Member { first: 1, ..member }),
        (&[2], output_member(MAX_POINT_BITS + 1)),
    ] {
        let schedule = schedule_with(member, 3, terminals, false);
        assert!(
            RamPlan::new(&schedule, wrong).is_err(),
            "{terminals:?} {wrong:?}"
        );
    }
}

fn squeeze(start: u32, len: u32) -> Op {
    Op::Squeeze {
        into: ValueRange { start, len },
    }
}

/// A one-bit output schedule: `prefix`, the round, its challenge into slot 3
/// and its output into slot 4, with a batch claim over `members` members.
fn one_bit_output(prefix: &[Op], members: u32) -> Schedule {
    let range = |start, len| ValueRange { start, len };
    let mut builder = Schedule::builder(5, 0, 0);
    let round = Op::AbsorbRound {
        round: 0,
        form: RoundForm::Plain { degree: 3 },
        encoding: RoundEncoding::Private,
    };
    let output = Op::Absorb {
        channel: Channel::Public,
        values: range(4, 1),
        source: FieldSource::Computed,
    };
    for &op in prefix.iter().chain(&[round, squeeze(3, 1), output]) {
        builder.push(op).unwrap();
    }
    let claim = BatchClaim {
        inputs: range(0, members),
        coefficients: range(1, members),
    };
    builder.build(Some(claim)).unwrap()
}

// keep: (e) a plan takes its coefficient from the draw its one-member batch claim reads, and refuses another prefix draw, a claim over two members and a coefficient slot that query indices overwrite
#[test]
fn ram_plan_takes_the_batch_claim_coefficient() {
    let member = output_member(1);
    let widened = one_bit_output(&[squeeze(1, 2)], 1);
    assert!(RamPlan::new(&widened, member).is_ok());
    let indices = Op::SqueezeIndices {
        count: 1,
        bits: 4,
        into: 1,
    };
    for (schedule, coefficient) in [
        (widened, 1),
        (one_bit_output(&[squeeze(1, 2)], 2), 0),
        (one_bit_output(&[squeeze(1, 1), indices], 1), 0),
    ] {
        let member = Member {
            coefficient,
            ..member
        };
        let refused = RamPlan::new(&schedule, member);
        assert!(
            matches!(
                refused,
                Err(ScheduleError::Op {
                    kind: Failure::ClaimShape,
                    ..
                })
            ),
            "{refused:?}"
        );
    }
}

// keep: (e) a plan refuses a restart between two valid rounds, which would replace the running claim while the producer keeps folding its own
#[test]
fn ram_plan_refuses_a_restart_claim() {
    let member = output_member(2);
    let valid = schedule(member, false);
    assert!(RamPlan::new(&valid, member).is_ok());
    let ops = valid.ops();
    // Round 0 and its challenge come before `at`, round 1 is at `at`.
    let at = 2 + ops
        .iter()
        .position(|op| matches!(op, Op::AbsorbRound { round: 0, .. }))
        .unwrap();
    assert!(matches!(ops[at], Op::AbsorbRound { round: 1, .. }));
    let (slots, digests, nonces) = valid.slot_counts();
    let mut builder = Schedule::builder(slots + 1, digests, nonces);
    let restart = Op::RestartClaim { from: slots };
    for &op in ops[..at].iter().chain(&[restart]).chain(&ops[at..]) {
        builder.push(op).unwrap();
    }
    let restarted = builder.build(valid.batch_claim()).unwrap();
    let refused = RamPlan::new(&restarted, member);
    assert!(
        matches!(
            refused,
            Err(ScheduleError::Op {
                op_index,
                kind: Failure::Sink,
            }) if op_index == at
        ),
        "{refused:?}"
    );
}

// keep: (e) the checked inputs refuse a trace of another cardinality or with a wide address, unsorted, repeated or wide initial words, and empty, overlapping or wide protected ranges
#[test]
fn ram_inputs_refuse_unchecked_contents() {
    let (addresses, stores) = ([0, 7, 3, 1], [true, false, false, true]);
    let packed = pack_words(&[STORE, 7, 3, 1 | STORE]);
    assert_eq!(pack_trace(&addresses, &stores, 3, 2).unwrap(), packed);
    for (addresses, stores, bits, log_t) in [
        (&addresses[..3], &stores[..3], 3, 2),
        (&addresses[..], &stores[..3], 3, 2),
        (&addresses[..], &stores[..], 3, 3),
        (&addresses[..], &stores[..], 2, 2),
        (&addresses[..], &stores[..], 0, 2),
        (&addresses[..], &stores[..], MAX_POINT_BITS + 1, 2),
    ] {
        assert!(
            pack_trace(addresses, stores, bits, log_t).is_err(),
            "{bits} {log_t}"
        );
    }
    assert!(pack_initial(&[(0, 5), (3, 1), (7, 2)], 3).is_ok());
    for initial in [&[(0, 5), (0, 1)][..], &[(3, 5), (1, 1)], &[(8, 1)]] {
        assert!(pack_initial(initial, 3).is_err(), "{initial:?}");
    }
    let range = |start, end| Range { start, end };
    assert!(pack_ranges(&[range(0, 1), range(1, 3), range(6, 8)], 3).is_ok());
    for ranges in [[range(2, 2)], [range(3, 2)], [range(6, 9)]] {
        assert!(pack_ranges(&ranges, 3).is_err(), "{ranges:?}");
    }
    assert!(pack_ranges(&[range(0, 3), range(2, 4)], 3).is_err());
}

// keep: (e) the cores refuse a plan of another kind, short banks, read-only written tables, wrong windows and aliased regions; a step that does not lease a table it reads is refused before any launch; round 0 clears a dirty reduction counter that fails a later round
#[test]
fn ram_cores_refuse_bad_tables_and_unleased_steps() {
    let fixture = Fixture::new(3, 4, true, 5);
    let member = cycle_member(3, 4);
    let schedule = schedule(member, false);
    let plan = RamPlan::new(&schedule, member).unwrap();
    let arena = HostArena::default();
    let (equality, windows) = suffix_equality(&fixture.r_cycle);
    let tables = PairRegions {
        a: [(); 2].map(|()| zeros(&arena, 8)),
        b: [(); 2].map(|()| zeros(&arena, 4)),
        point: alloc(&arena, &fixture.r_cycle),
        eq: alloc(&arena, &equality),
        scratch: alloc(&arena, &dirty_scratch()),
    };
    let source = CycleRegions {
        trace: alloc(&arena, &fixture.trace_fields()),
        inc: alloc(&arena, &fixture.inc),
        initial: alloc(&arena, &pack_initial(&fixture.initial, 3).unwrap()),
        lift: alloc(&arena, &fixture.weights),
        ranges: zeros(&arena, 1),
        gamma: zeros(&arena, 1),
        table: zeros(&arena, point_fields(3)),
        chunks: zeros(&arena, 1),
        address_bits: 3,
    };
    let core = |plan: &RamPlan, tables, source: CycleRegions<Region>, windows: Vec<_>| {
        PairCore::new(plan, tables, PairSource::Cycle(source), windows).is_ok()
    };
    assert!(core(&plan, tables, source, windows.clone()));
    let output = output_member(4);
    let output_plan = RamPlan::new(&schedule_with(output, 3, &[1], false), output).unwrap();
    assert!(!core(&output_plan, tables, source, windows.clone()));
    let short = Region {
        fields: 7,
        ..tables.a[1]
    };
    let sealed = Region {
        read_only: true,
        ..tables.scratch
    };
    let aliased = Region {
        address: tables.a[0].address,
        ..source.inc
    };
    let chunks = Region {
        read_only: true,
        ..source.chunks
    };
    let short_bank = PairRegions {
        a: [tables.a[0], short],
        ..tables
    };
    assert!(!core(&plan, short_bank, source, windows.clone()));
    assert!(!core(
        &plan,
        PairRegions {
            scratch: sealed,
            ..tables
        },
        source,
        windows.clone()
    ));
    assert!(!core(
        &plan,
        tables,
        CycleRegions {
            inc: aliased,
            ..source
        },
        windows.clone()
    ));
    assert!(!core(
        &plan,
        tables,
        CycleRegions { chunks, ..source },
        windows.clone()
    ));
    assert!(!core(&plan, tables, source, suffix_windows(3)));

    let core = PairCore::new(&plan, tables, PairSource::Cycle(source), windows).unwrap();
    let draws = alloc(&arena, &(0..8).map(field).collect::<Vec<_>>());
    let out = zeros(&arena, 4);
    let step = |at: usize, drawn, omitted| Fake {
        index: plan.steps()[at].index,
        op: schedule.ops()[plan.steps()[at].index],
        draws,
        drawn,
        out,
        omitted,
    };
    for omitted in [
        tables.a[0],
        tables.eq,
        source.trace,
        source.chunks,
        source.gamma,
    ] {
        let refused = core.enqueue(&step(0, 4, Some(omitted)), &arena);
        assert_eq!(refused, Err(Failure::Sink), "{omitted:?}");
    }
    assert_eq!(
        core.enqueue(&step(0, 3, None), &arena),
        Err(Failure::UnsetValue)
    );
    assert_eq!(arena.take_log(), Vec::<&str>::new());
    assert_eq!(
        core.enqueue(&step(1, 5, None), &arena),
        Ok((LAUNCH_FAILURE, 3))
    );
    assert_eq!(core.enqueue(&step(0, 4, None), &arena), Ok((SUCCESS, 3)));
    assert_eq!(core.enqueue(&step(1, 5, None), &arena), Ok((SUCCESS, 3)));
}

mod members;
