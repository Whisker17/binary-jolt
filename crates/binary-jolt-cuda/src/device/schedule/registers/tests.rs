#![expect(clippy::unwrap_used, reason = "fixture failures fail the test")]

mod driver;

use std::ptr;
use std::sync::Arc;

use binary_jolt_arith::Configuration;
use binary_jolt_kernels::memory::MemoryTrace;
use binary_jolt_kernels::oracle::{mle_at, round_polynomial};
use binary_jolt_kernels::registers::{PairReads, RegistersCore};
use binary_jolt_kernels::source::{CycleSource, PrepareRequest, ValidatedTrace};
use binary_jolt_kernels::synth::{SynthProfile, SyntheticTrace};
use binary_jolt_transcript::schedule::{
    run_host, BatchClaim, Channel, Error, OpSink, ProducerInputs, RoundEncoding, RoundMessage, Run,
    ValueRange, Values,
};
use binary_jolt_transcript::LaneKeccak;
use jolt_field::One;
use jolt_sumcheck::ProveRounds;
use jolt_transcript::{protocol_tag, ProverState, TAG_BYTES};

use super::read::{PairedReadCore, ReadCore};
use super::value::{PairedValueCore, ValueCore};
use super::*;
use crate::device::ffi::{Handle, SUCCESS};
use crate::device::schedule::outer::Region;
use crate::device::Shape;
use binary_jolt_verifier::points::{eq as verify_eq, lt as verify_lt, reflect_register, WordLift};
use driver::Driver;
use jolt_field::Zero;

const PARTITIONS: [&[u32]; 4] = [&[1, 3], &[1, 1, 1, 1], &[2, 2], &[4]];
const TAG: [u8; TAG_BYTES] = protocol_tag(b"registers members");
/// The address bits of the RV64I file, which holds every `rs1`.
const RV64I_BITS: usize = Configuration::RV64I.log_register_count();

type Enqueue<'a> = &'a dyn Fn(&Step) -> Result<(i32, u8), Failure>;

fn tape() -> ProverState<LaneKeccak> {
    ProverState::new_with_seed(&TAG.into(), &7u64, [0; 32])
}

fn field(seed: u64) -> F128 {
    let mix = |x: u64| x.wrapping_mul(0x9E37_79B9_7F4A_7C15).rotate_left(29) ^ x;
    F128::from_raw(u128::from(mix(seed)) << 64 | u128::from(mix(!seed)))
}

fn eq_at(point: &[F128], x: usize) -> F128 {
    let bit = |k: usize| F128::from_raw(((x >> k) & 1) as u128);
    point
        .iter()
        .enumerate()
        .map(|(k, &p)| F128::one() + p + bit(k))
        .product()
}

fn at(region: Region, index: usize) -> *const c_void {
    ptr::without_provenance(region.address + index * size_of::<F128>())
}

/// How a test schedule draws: `prologue` fields from slot 1 before round 0, the
/// batch claim's coefficient at slot `coefficient`, and `epilogue` fields after the
/// outputs.
#[derive(Clone, Copy)]
struct Draws {
    prologue: u32,
    coefficient: u32,
    epilogue: u32,
}

/// Draw 0 alone before round 0, into the coefficient slot, and nothing after.
const CANONICAL: Draws = Draws {
    prologue: 1,
    coefficient: 1,
    epilogue: 0,
};

/// A member's canonical schedule, as [`drawn_schedule`].
fn member_schedule(degrees: &[usize], outputs: &[u32]) -> Schedule {
    drawn_schedule(degrees, outputs, CANONICAL)
}

/// A member's schedule: the prologue draws into slots `1..`, each round of `degrees`
/// with its draw into slot `2 + round`, computed absorbs of `outputs` fields each from
/// slot `2 + rounds`, a spare slot, then the epilogue draws. Slot 0 holds the claim.
fn drawn_schedule(degrees: &[usize], outputs: &[u32], draws: Draws) -> Schedule {
    let rounds = degrees.len() as u32;
    let total: u32 = outputs.iter().sum();
    let spare = 2 + rounds + total;
    let mut builder = Schedule::builder(spare + 1 + draws.epilogue, 0, 0);
    let squeeze = |start, len| Op::Squeeze {
        into: ValueRange { start, len },
    };
    builder.push(squeeze(1, draws.prologue)).unwrap();
    for (round, &degree) in (0..).zip(degrees) {
        let form = RoundForm::Plain { degree };
        let encoding = RoundEncoding::Private;
        builder
            .push(Op::AbsorbRound {
                round,
                form,
                encoding,
            })
            .unwrap();
        builder.push(squeeze(2 + round, 1)).unwrap();
    }
    let mut start = 2 + rounds;
    for &len in outputs {
        let values = ValueRange { start, len };
        let (channel, source) = (Channel::Public, FieldSource::Computed);
        builder
            .push(Op::Absorb {
                channel,
                values,
                source,
            })
            .unwrap();
        start += len;
    }
    if draws.epilogue != 0 {
        builder.push(squeeze(spare + 1, draws.epilogue)).unwrap();
    }
    let single = |start| ValueRange { start, len: 1 };
    let claim = BatchClaim {
        inputs: single(0),
        coefficients: single(draws.coefficient),
    };
    builder.build(Some(claim)).unwrap()
}

/// `coefficients` scaled by `scale` on the wire of a degree-`degree` round.
fn wire(coefficients: &[F128], degree: usize, scale: F128) -> RoundMessage {
    let c = |k: usize| scale * coefficients.get(k).copied().unwrap_or_default();
    RoundMessage {
        compressed: [0].into_iter().chain(2..=degree).map(c).collect(),
        omitted: c(1),
    }
}

/// A schedule step with draw `k` at field `k` of `draws`, the first `drawn` set.
#[derive(Clone, Copy)]
struct Step {
    index: usize,
    op: Op,
    draws: Region,
    drawn: usize,
    out: Region,
}

impl Slots<Region> for Step {
    fn index(&self) -> usize {
        self.index
    }

    fn op(&self) -> Op {
        self.op
    }

    fn draw(&self, draw: usize) -> Result<*const c_void, Failure> {
        (draw < self.drawn)
            .then(|| at(self.draws, draw))
            .ok_or(Failure::UnsetValue)
    }

    fn input(&self, table: Region) -> Result<*const c_void, Failure> {
        Ok(at(table, 0))
    }

    fn destination(&self) -> (*mut c_void, Handle) {
        (at(self.out, 0).cast_mut(), ptr::null_mut())
    }
}

/// A member core on the fake driver as the schedule's sink, counting each step's
/// launches.
struct Host<'a> {
    driver: &'a Driver,
    plan: &'a MemberPlan,
    schedule: &'a Schedule,
    enqueue: Enqueue<'a>,
    draws: Region,
    out: Region,
    outputs: Vec<F128>,
    launches: Vec<usize>,
}

impl Host<'_> {
    fn run(&mut self, index: usize, squeezed: &[F128], len: usize) -> Result<Vec<F128>, Failure> {
        for (k, &value) in squeezed.iter().enumerate() {
            self.driver.set(at(self.draws, 0), k, value);
        }
        let step = Step {
            index,
            op: self.schedule.ops()[index],
            draws: self.draws,
            drawn: squeezed.len(),
            out: self.out,
        };
        let before = self.driver.log.borrow().len();
        let (status, _) = (self.enqueue)(&step)?;
        (status == SUCCESS).then_some(()).ok_or(Failure::Sink)?;
        self.launches.push(self.driver.log.borrow().len() - before);
        Ok((0..len)
            .map(|k| self.driver.get(at(self.out, 0), k))
            .collect())
    }
}

impl OpSink for Host<'_> {
    fn round_message(
        &mut self,
        round: u32,
        inputs: ProducerInputs<'_>,
    ) -> Result<RoundMessage, Failure> {
        let round = MemberStep::Round {
            round: round as usize,
        };
        let mut steps = self.plan.steps().iter();
        let index = steps.find(|(_, s)| *s == round).ok_or(Failure::Sink)?.0;
        let Op::AbsorbRound {
            form: RoundForm::Plain { degree },
            ..
        } = self.schedule.ops()[index]
        else {
            return Err(Failure::Sink);
        };
        let reply = self.run(index, inputs.recorded.squeezed, degree + 1)?;
        Ok(RoundMessage {
            compressed: reply[..degree].to_vec(),
            omitted: reply[degree],
        })
    }

    fn computed_field(&mut self, slot: u32, inputs: ProducerInputs<'_>) -> Result<F128, Failure> {
        let (index, offset, len) = (self.plan.steps().iter())
            .find_map(|&(index, step)| match step {
                MemberStep::Terminal {
                    len, slot: start, ..
                } => {
                    let offset = slot.checked_sub(start).filter(|&k| (k as usize) < len)?;
                    Some((index, offset as usize, len))
                }
                MemberStep::Round { .. } => None,
            })
            .ok_or(Failure::Sink)?;
        if offset == 0 {
            self.outputs = self.run(index, inputs.recorded.squeezed, len)?;
        }
        Ok(self.outputs[offset])
    }
}

/// Runs `schedule` with `claim` at slot 0 through `enqueue` on `driver`: the receipt
/// and each step's launch count.
fn host_run(
    driver: &Driver,
    plan: &MemberPlan,
    schedule: &Schedule,
    claim: F128,
    enqueue: Enqueue<'_>,
) -> (Run, Vec<usize>) {
    try_host_run(driver, plan, schedule, claim, enqueue).unwrap()
}

/// [`host_run`], returning the replay's failure.
fn try_host_run(
    driver: &Driver,
    plan: &MemberPlan,
    schedule: &Schedule,
    claim: F128,
    enqueue: Enqueue<'_>,
) -> Result<(Run, Vec<usize>), Error> {
    let draws = driver.alloc(&vec![F128::default(); schedule.ops().len()]);
    let out = driver.alloc(&[F128::default(); 8]);
    let mut host = Host {
        driver,
        plan,
        schedule,
        enqueue,
        draws,
        out,
        outputs: Vec::new(),
        launches: Vec::new(),
    };
    let mut values = Values::new(claim_slots(schedule, claim), Vec::new());
    let run = run_host(schedule, &mut tape(), &mut values, &mut host)?;
    Ok((run, host.launches))
}

fn claim_slots(schedule: &Schedule, claim: F128) -> Vec<Option<F128>> {
    let mut fields = vec![None; schedule.slot_counts().0 as usize];
    fields[0] = Some(claim);
    fields
}

/// `values` padded with zeros to `len` fields.
fn padded(mut values: Vec<F128>, len: usize) -> Vec<F128> {
    assert!(values.len() <= len, "{} > {len}", values.len());
    values.resize(len, F128::default());
    values
}

fn map_read<'s, A, B>(t: &'s ReadTables<A>, mut f: impl FnMut(&'s A) -> B) -> ReadTables<B> {
    ReadTables {
        operands: f(&t.operands),
        inc: f(&t.inc),
        constants: f(&t.constants),
        eq: f(&t.eq),
        checkpoints: f(&t.checkpoints),
        scratch: f(&t.scratch),
        a: [f(&t.a[0]), f(&t.a[1])],
        b: [f(&t.b[0]), f(&t.b[1])],
    }
}

fn map_value<'s, A, B>(t: &'s ValueTables<A>, mut f: impl FnMut(&'s A) -> B) -> ValueTables<B> {
    ValueTables {
        operands: f(&t.operands),
        inc: f(&t.inc),
        constants: f(&t.constants),
        lt: f(&t.lt),
        scratch: f(&t.scratch),
        a: [f(&t.a[0]), f(&t.a[1]), f(&t.a[2])],
        b: [f(&t.b[0]), f(&t.b[1]), f(&t.b[2])],
    }
}

/// Cycle `j`'s registers and store flag from a hash, `rs1` on the RV64I file.
fn hashed(j: usize, bits: usize) -> ([usize; 3], bool) {
    let h = field(j as u64).to_raw() as usize;
    let mask = (1 << bits) - 1;
    ([h & 31, h >> 8 & mask, h >> 16 & mask], h >> 24 & 3 == 1)
}

/// A register trace at `log_t` over `2^bits` registers, with its draws' points.
struct Case {
    log_t: usize,
    bits: usize,
    ops: Vec<([usize; 3], bool)>,
    inc: Vec<F128>,
    /// The initial registers for the read check; `a_reg` for the value evaluation.
    registers: Vec<F128>,
    r_cycle: Vec<F128>,
    coefficients: [F128; 3],
}

impl Case {
    fn new(log_t: usize, bits: usize, ops: impl Fn(usize) -> ([usize; 3], bool)) -> Self {
        let seed = |tag: u64, k: usize| field((log_t << 8 | bits) as u64 ^ tag << 40 ^ k as u64);
        Self {
            log_t,
            bits,
            ops: (0..1 << log_t).map(ops).collect(),
            inc: (0..1 << log_t).map(|j| seed(1, j)).collect(),
            registers: (0..1 << bits).map(|k| seed(2, k)).collect(),
            r_cycle: (0..log_t).map(|c| seed(3, c)).collect(),
            coefficients: [4, 5, 6].map(|tag| seed(tag, 0)),
        }
    }

    fn hashed(log_t: usize, bits: usize) -> Self {
        Self::new(log_t, bits, |j| hashed(j, bits))
    }

    fn read_plan(&self) -> (Schedule, MemberPlan) {
        self.partition(&[1, 3])
    }

    fn partition(&self, widths: &[u32]) -> (Schedule, MemberPlan) {
        let degrees = [vec![2; self.bits], vec![3; self.log_t]].concat();
        let schedule = member_schedule(&degrees, widths);
        let plan = MemberPlan::new(&schedule, Member::Read, self.log_t, self.bits).unwrap();
        (schedule, plan)
    }

    fn value_plan(&self) -> (Schedule, MemberPlan) {
        let schedule = member_schedule(&vec![4; self.log_t], &[2, 1]);
        let plan = MemberPlan::new(&schedule, Member::Value, self.log_t, self.bits).unwrap();
        (schedule, plan)
    }

    fn read_contents(&self) -> ReadTables<Vec<F128>> {
        let s = ReadSizes::new(self.log_t, self.bits);
        let constants = read_constants(self.coefficients, &self.registers, &self.r_cycle);
        let zero = |len| vec![F128::default(); len];
        ReadTables {
            operands: padded(pack_operands(self.ops.iter().copied()), s.operands),
            inc: padded(self.inc.clone(), s.inc),
            constants: padded(constants, s.constants),
            eq: padded(read_equality(&self.r_cycle), s.eq),
            checkpoints: zero(s.checkpoints),
            scratch: zero(s.scratch),
            a: [zero(s.a), zero(s.a)],
            b: [zero(s.b), zero(s.b)],
        }
    }

    fn value_contents(&self) -> ValueTables<Vec<F128>> {
        let s = ValueSizes::new(self.log_t, self.bits);
        let [c_val, c_final, _] = self.coefficients;
        let constants = value_constants(
            [c_val, c_final],
            &self.registers[..self.bits],
            &self.r_cycle,
        );
        let zero = |len| vec![F128::default(); len];
        ValueTables {
            operands: padded(pack_operands(self.ops.iter().copied()), s.operands),
            inc: padded(self.inc.clone(), s.inc),
            constants: padded(constants, s.constants),
            lt: padded(value_less_than(&self.r_cycle), s.lt),
            scratch: zero(s.scratch),
            a: [zero(s.a), zero(s.a), zero(s.a)],
            b: [zero(s.b), zero(s.b), zero(s.b)],
        }
    }

    /// `Sel`, `Val` and `eq(r_cycle, j)` at `k + 2^bits j`.
    fn read_dense(&self) -> [Vec<F128>; 3] {
        let mut state = self.registers.clone();
        let mut columns: [Vec<F128>; 3] = Default::default();
        for (j, &(regs, store)) in self.ops.iter().enumerate() {
            let e = eq_at(&self.r_cycle, j);
            for (k, &value) in state.iter().enumerate() {
                let operands = regs.iter().zip(self.coefficients);
                columns[0].push(operands.filter(|(&r, _)| r == k).map(|(_, c)| c).sum());
                columns[1].push(value);
                columns[2].push(e);
            }
            if !store {
                state[regs[2]] += self.inc[j];
            }
        }
        columns
    }

    /// `lt(j, r_cycle)`, `eq(a_reg, rd_j)`, the store flag and the increment.
    fn value_dense(&self) -> [Vec<F128>; 4] {
        let a_reg = &self.registers[..self.bits];
        let one = F128::one();
        let mut columns: [Vec<F128>; 4] = Default::default();
        for (j, &([_, _, rd], store)) in self.ops.iter().enumerate() {
            let mut less = F128::default();
            for (c, &y) in self.r_cycle.iter().enumerate() {
                let x = F128::from_raw(((j >> c) & 1) as u128);
                less = (one + x) * y + (one + x + y) * less;
            }
            columns[0].push(less);
            columns[1].push(eq_at(a_reg, rd));
            columns[2].push(F128::from_raw(u128::from(store)));
            columns[3].push(self.inc[j]);
        }
        columns
    }

    fn value_summand(&self) -> impl Fn(&[F128]) -> F128 {
        let [c_val, c_final, _] = self.coefficients;
        move |l| (c_val * l[0] + c_final) * l[1] * (F128::one() + l[2]) * l[3]
    }

    fn read_claim(&self) -> F128 {
        let [sel, val, eq] = self.read_dense();
        (0..sel.len()).map(|i| sel[i] * val[i] * eq[i]).sum()
    }

    fn value_claim(&self) -> F128 {
        let (columns, summand) = (self.value_dense(), self.value_summand());
        let at = |j: usize| summand(&columns.each_ref().map(|c| c[j]));
        (0..1 << self.log_t).map(at).sum()
    }

    /// `[rs1_ra, rs2_ra, rd_wa]` at the address-then-cycle `point`.
    fn read_claims(&self, point: &[F128]) -> Vec<F128> {
        let (address, cycle) = point.split_at(self.bits);
        (0..3)
            .map(|o| {
                let at = |(j, (regs, _)): (usize, &([usize; 3], bool))| {
                    eq_at(cycle, j) * eq_at(address, regs[o])
                };
                self.ops.iter().enumerate().map(at).sum()
            })
            .collect()
    }

    fn run_read(&self, driver: &Driver) -> (Run, Vec<usize>) {
        self.sliced(driver, &[1, 3])
    }

    fn sliced(&self, driver: &Driver, widths: &[u32]) -> (Run, Vec<usize>) {
        let (schedule, plan) = self.partition(widths);
        let tables = map_read(&self.read_contents(), |values| driver.alloc(values));
        let core = ReadCore::new(&plan, tables).unwrap();
        let enqueue = |step: &Step| core.enqueue(step, driver);
        host_run(driver, &plan, &schedule, self.read_claim(), &enqueue)
    }

    fn run_value(&self, driver: &Driver) -> (Run, Vec<usize>) {
        let (schedule, plan) = self.value_plan();
        let tables = map_value(&self.value_contents(), |values| driver.alloc(values));
        let core = ValueCore::new(&plan, tables).unwrap();
        let enqueue = |step: &Step| core.enqueue(step, driver);
        host_run(driver, &plan, &schedule, self.value_claim(), &enqueue)
    }

    /// Checks a read run's wire against `dense` and its outputs against the openings.
    fn check_read_dense(&self, run: &Run) {
        let draws = &run.records.squeezed;
        let columns = self.read_dense();
        let leaves = columns.each_ref().map(Vec::as_slice);
        assert_eq!(run.records.rounds.len(), self.bits + self.log_t);
        for (round, message) in run.records.rounds.iter().enumerate() {
            let degree = if round < self.bits { 2 } else { 3 };
            let bound = &draws[1..=round];
            let expected = round_polynomial(&leaves, bound, degree, |l| l[0] * l[1] * l[2]);
            let expected = wire(expected.unwrap().coefficients(), degree, draws[0]);
            assert_eq!(*message, expected, "bits {} round {round}", self.bits);
        }
        let mut outputs = self.read_claims(&draws[1..]);
        outputs.push(mle_at(&columns[1], &draws[1..]).unwrap());
        assert_eq!(run.records.computed, outputs, "bits {}", self.bits);
    }

    /// Checks that a read run's last message at its draw equals the verifier's
    /// terminal from the outputs: `draw0 eq(r_cycle, point) sum_op c_op ra_op val`.
    fn check_read_closure(&self, run: &Run) {
        let draws = &run.records.squeezed;
        let message = run.records.rounds.last().unwrap();
        let r = *draws.last().unwrap();
        let [c0, c2, c3] = message.compressed[..].try_into().unwrap();
        let closed = c0 + r * (message.omitted + r * (c2 + r * c3));
        let outputs = &run.records.computed;
        let selector: F128 = (0..3).map(|o| self.coefficients[o] * outputs[o]).sum();
        let point = &draws[1 + self.bits..];
        let eq: F128 = (self.r_cycle.iter().zip(point))
            .map(|(&a, &b)| F128::one() + a + b)
            .product();
        let terminal = draws[0] * eq * selector * outputs[3];
        assert_eq!(closed, terminal, "log_t {} bits {}", self.log_t, self.bits);
    }
}

/// An RV64I trace whose cycle `j` runs bytecode row `j % 64`, each row's registers and
/// store flag from [`hashed`].
struct Source {
    base: SyntheticTrace,
    cycles: usize,
}

impl Source {
    fn registers(row: usize) -> ([usize; 3], bool) {
        hashed(row, RV64I_BITS)
    }

    fn memory(self) -> Arc<MemoryTrace> {
        let request = PrepareRequest {
            present: vec![vec![24], vec![21, 22, 23]],
            optional: vec![vec![17]],
        };
        let (_, groups) = ValidatedTrace::prepare(Arc::new(self), request).unwrap();
        let mut present = groups.present.into_iter();
        let (ram, registers) = (present.next().unwrap(), present.next().unwrap());
        let store = groups.optional.into_iter().next().unwrap();
        Arc::new(MemoryTrace::new(Configuration::RV64I, ram, registers, store).unwrap())
    }
}

impl CycleSource for Source {
    fn cycles(&self) -> usize {
        self.cycles
    }
    fn trace_words(&self) -> usize {
        self.base.trace_words()
    }
    fn trace_word(&self, word: usize, cycle: usize) -> u64 {
        self.base.trace_word(word, cycle)
    }
    fn bytecode_rows(&self) -> usize {
        self.base.bytecode_rows()
    }
    fn bytecode_words(&self) -> usize {
        self.base.bytecode_words()
    }
    fn bytecode_word(&self, word: usize, row: usize) -> u64 {
        let value = self.base.bytecode_word(word, row);
        let ([rs1, rs2, rd], _) = Self::registers(row);
        match word {
            0 => (value & !0x7fff) | (rs1 | rs2 << 5 | rd << 10) as u64,
            _ => value,
        }
    }
    fn bytecode_index(&self, cycle: usize) -> usize {
        cycle % 64
    }
    fn digit_columns(&self) -> usize {
        self.base.digit_columns()
    }
    fn bits(&self, column: usize) -> usize {
        match column {
            21..=23 => RV64I_BITS,
            24 => 2,
            _ => self.base.bits(column),
        }
    }
    fn by_row(&self, column: usize) -> bool {
        self.base.by_row(column)
    }
    fn digit(&self, column: usize, cycle: usize) -> Option<usize> {
        match column {
            24 => Some(cycle % 4),
            _ if self.by_row(column) => self.row_digit(column, self.bytecode_index(cycle)),
            _ => self.base.digit(column, cycle),
        }
    }
    fn row_digit(&self, column: usize, row: usize) -> Option<usize> {
        let (registers, store) = Self::registers(row);
        match column {
            21..=23 => (row < 64).then(|| registers[column - 21]),
            17 => (row < 64 && store).then_some(0),
            _ => self.base.row_digit(column, row),
        }
    }
}

// keep: (c) the read check's wire and outputs equal the CPU prover's on RV64I
#[test]
fn read_check_matches_the_cpu_prover() {
    for log_t in [1, 3, 10] {
        let case = Case::new(log_t, 5, |j| Source::registers(j % 64));
        let driver = Driver::default();
        let (run, launches) = case.run_read(&driver);
        let base = SyntheticTrace::new(SynthProfile::AllRows, log_t, 128, 739).unwrap();
        let memory = Source {
            base,
            cycles: 1 << log_t,
        }
        .memory();
        let mut initial = [F128::default(); 64];
        initial[..32].copy_from_slice(&case.registers);
        let (inc, coefficients) = (Arc::new(case.inc.clone()), case.coefficients);
        let mut cpu =
            RegistersCore::with_initial(memory, inc, &case.r_cycle, coefficients, &initial, None)
                .unwrap();
        let draws = &run.records.squeezed;
        let mut claim = case.read_claim();
        assert_eq!(run.records.rounds.len(), 5 + log_t);
        for (round, message) in run.records.rounds.iter().enumerate() {
            let bind = round.checked_sub(1).map(|k| draws[k + 1]);
            let polynomial = cpu.prove_round(bind, round, claim).unwrap();
            let degree = if round < 5 { 2 } else { 3 };
            let expected = wire(polynomial.coefficients(), degree, draws[0]);
            assert_eq!(*message, expected, "log_t {log_t} round {round}");
            claim = polynomial.evaluate(draws[round + 1]);
        }
        cpu.finish_rounds(*draws.last().unwrap()).unwrap();
        let [selector, value] = cpu.final_values();
        let outputs = &run.records.computed;
        assert_eq!(outputs[..3], case.read_claims(&draws[1..]), "log_t {log_t}");
        let weighted: F128 = (0..3).map(|o| coefficients[o] * outputs[o]).sum();
        assert_eq!((weighted, outputs[3]), (selector, value), "log_t {log_t}");
        let terminals = 4;
        assert!(driver
            .log
            .borrow()
            .ends_with(&["point", "claims", "finish", "copy"]));
        assert!(launches.ends_with(&[3, 1]));
        let expected = 4 + 2 * (5 - 1) + 2 * log_t + terminals;
        assert_eq!(driver.log.borrow().len(), expected, "log_t {log_t}");
        assert!(launches.iter().all(|n| (1..6).contains(n)), "{launches:?}");
    }
}

// keep: (c) the read check over a 64-register file equals the dense sumcheck
#[test]
fn read_check_matches_dense_on_64_registers() {
    for log_t in [2, 9] {
        let case = Case::hashed(log_t, 6);
        for widths in PARTITIONS {
            let driver = Driver::default();
            let (run, launches) = case.sliced(&driver, widths);
            case.check_read_dense(&run);
            assert!(launches.iter().all(|n| (1..6).contains(n)), "{launches:?}");
            let log = driver.log.borrow();
            let tail = &log[log.len() - widths.len() - 2..];
            assert_eq!(tail[..3], ["point", "claims", "finish"]);
            assert!(tail[3..].iter().all(|&op| op == "copy"));
        }
    }
}

// keep: (c) each projected prefix matches the oracle and leaves adjacent members untouched
#[test]
fn projected_openings_respect_member_boundaries() {
    let case = Case::hashed(1, 5);
    let (schedule, plan) = case.partition(&[1, 1, 1, 1]);
    let driver = Driver::default();
    let tables = map_read(&case.read_contents(), |v| driver.alloc(v));
    let batch = MemberPlan::for_batch(Member::Read, 1, 5).unwrap();
    let core = ReadCore::new(&batch, tables).unwrap();
    let project = |step: &Step| {
        let local = plan.step_for(step)?;
        let mut view = *step;
        let guard = field(43);
        if let Op::Absorb { values, .. } = &mut view.op {
            if matches!(local, MemberStep::Terminal { first: 3, .. }) {
                values.len += 1;
            }
            driver.set(at(view.out, 1), 0, guard);
        }
        let reply = core.emit(&view, &driver, local)?;
        if matches!(local, MemberStep::Terminal { .. }) {
            assert_eq!(driver.get(at(view.out, 1), 0), guard);
        }
        Ok(reply)
    };
    let (run, _) = host_run(&driver, &plan, &schedule, case.read_claim(), &project);
    case.check_read_dense(&run);
    let (empty, launches) = case.sliced(&Driver::default(), &[0, 1, 0, 3, 0]);
    case.check_read_dense(&empty);
    assert!(launches.ends_with(&[3, 1]));
    for fail in 0..driver.log.borrow().len() {
        let mut broken = Driver::default();
        broken.fail_at = Some(fail);
        let tables = map_read(&case.read_contents(), |v| broken.alloc(v));
        let core = ReadCore::new(&plan, tables).unwrap();
        let enqueue = |step: &Step| core.enqueue(step, &broken);
        let err = try_host_run(&broken, &plan, &schedule, case.read_claim(), &enqueue).unwrap_err();
        assert_eq!(err.kind, Failure::Sink);
        assert_eq!(broken.log.borrow().len(), fail + 1);
    }
}

// keep: (c) the read check's last round closes on its terminal openings, including a
// 64-register file whose `rs1` contributes and whose register 32 is nonzero
#[test]
fn read_check_closes_on_its_openings() {
    let mut cases: Vec<Case> = [(1, 5), (1, 6), (2, 6), (3, 6), (9, 6)]
        .into_iter()
        .map(|(log_t, bits)| Case::hashed(log_t, bits))
        .collect();
    // Only `rs1 = 0` selects, and registers 0 and 32 hold one: a five-bit `rs1_ra`
    // fails to close here unless the last address coordinate is zero.
    let mut witness = Case::new(1, 6, |_| ([0, 40, 33], true));
    let one = F128::one();
    witness.coefficients = [one, F128::default(), F128::default()];
    witness.inc.fill(F128::default());
    witness.registers.fill(F128::default());
    (witness.registers[0], witness.registers[32]) = (one, one);
    cases.push(witness);
    for case in cases {
        assert_ne!(case.registers[32 % (1 << case.bits)], F128::default());
        assert_ne!(case.coefficients[0], F128::default());
        let (run, _) = case.run_read(&Driver::default());
        assert_ne!(run.records.computed[0], F128::default());
        case.check_read_dense(&run);
        case.check_read_closure(&run);
    }
}

// keep: (c) the value evaluation's wire and outputs equal the dense sumcheck
#[test]
fn value_evaluation_matches_dense() {
    for (log_t, bits) in [(1, 5), (2, 5), (4, 6), (9, 5)] {
        let case = Case::hashed(log_t, bits);
        let (run, launches) = case.run_value(&Driver::default());
        let draws = &run.records.squeezed;
        let columns = case.value_dense();
        let leaves = columns.each_ref().map(Vec::as_slice);
        assert_eq!(run.records.rounds.len(), log_t);
        for (round, message) in run.records.rounds.iter().enumerate() {
            let expected = round_polynomial(&leaves, &draws[1..=round], 4, case.value_summand());
            let expected = wire(expected.unwrap().coefficients(), 4, draws[0]);
            assert_eq!(*message, expected, "log_t {log_t} round {round}");
        }
        let point = &draws[1..];
        let outputs: Vec<_> = (1..4)
            .map(|k| mle_at(&columns[k], point).unwrap())
            .collect();
        assert_eq!(run.records.computed, outputs, "log_t {log_t}");
        assert!(launches.iter().all(|n| (1..6).contains(n)), "{launches:?}");
    }
}

// keep: (a) a plan admits only its member's degrees, file width and outputs
#[test]
fn plan_refuses_a_mismatched_member() {
    let case = Case::hashed(4, 5);
    let driver = Driver::default();
    let tables = map_read(&case.read_contents(), |v| driver.alloc(v));
    for (first, len) in [(1, 1), (3, 1), (2, 0), (2, 3), (usize::MAX, 1)] {
        let (_, mut plan) = case.partition(&[1, 1, 1, 1]);
        let at = plan.rounds() + 2;
        plan.steps[at].1 = MemberStep::Terminal {
            first,
            len,
            slot: (at + 2) as u32,
        };
        assert!(ReadCore::new(&plan, tables).is_err());
    }
    let (_, mut reordered) = case.partition(&[2, 2]);
    let start = reordered.rounds();
    reordered.steps.swap(start, start + 1);
    assert!(ReadCore::new(&reordered, tables).is_err());
    let read = case.read_plan().0;
    assert!(MemberPlan::new(&read, Member::Value, 4, 5).is_err());
    assert!(MemberPlan::new(&read, Member::Read, 4, 6).is_err());
    let short = member_schedule(&[4; 4], &[2]);
    assert!(MemberPlan::new(&short, Member::Value, 4, 5).is_err());
    assert!(MemberPlan::new(&short, Member::Value, 4, 7).is_err());
}

// keep: (a) a plan admits only the claim's coefficient slot and the draws its producer reads
#[test]
fn plan_refuses_a_foreign_coefficient_or_extra_draw() {
    let plan = |draws| {
        let schedule = drawn_schedule(&[4], &[2, 1], draws);
        MemberPlan::new(&schedule, Member::Value, 1, 5)
    };
    assert!(plan(CANONICAL).is_ok());
    // Slot 6 is the spare slot after the outputs. It is a valid slot, and these
    // construction-only cases preseed nothing. Slot 2 is round 0's draw.
    for coefficient in [6, 2, 0] {
        assert!(plan(Draws {
            coefficient,
            ..CANONICAL
        })
        .is_err());
    }
    assert!(plan(Draws {
        prologue: 2,
        ..CANONICAL
    })
    .is_err());
    assert!(plan(Draws {
        epilogue: 1,
        ..CANONICAL
    })
    .is_err());
    // The dimensions refuse before any arithmetic on them.
    let read = Case::hashed(1, 5).read_plan().0;
    for (log_t, bits) in [
        (usize::MAX, 5),
        (1, usize::MAX),
        (0, 5),
        (MAX_CYCLE_BITS + 1, 5),
    ] {
        assert!(MemberPlan::new(&read, Member::Read, log_t, bits).is_err());
        assert!(MemberPlan::new(&read, Member::Value, log_t, bits).is_err());
    }
}

// keep: (a) a producer step refuses any draw count but its plan's
#[test]
fn plan_steps_need_their_exact_draws() {
    let (schedule, plan) = Case::hashed(2, 5).read_plan();
    let driver = Driver::default();
    let (draws, out) = (
        driver.alloc(&[F128::default(); 16]),
        driver.alloc(&[F128::default(); 8]),
    );
    for &(index, planned) in plan.steps() {
        let want = match planned {
            MemberStep::Round { round } => round + 1,
            MemberStep::Terminal { .. } => 5 + 2 + 1,
        };
        for drawn in 0..=want + 1 {
            let op = schedule.ops()[index];
            let step = Step {
                index,
                op,
                draws,
                drawn,
                out,
            };
            let got = plan.step_for(&step);
            let expected = (drawn == want).then_some(planned);
            assert_eq!(got.ok(), expected, "op {index} with {drawn} draws");
        }
    }
}

// keep: (a) a producer refuses a schedule whose ops match its plan's but whose draws do not
#[test]
fn canonical_plan_refuses_a_modified_schedule() {
    let modified = |degrees: &[usize], outputs: &[u32], plan: &MemberPlan| {
        let canonical = member_schedule(degrees, outputs);
        let draws = Draws {
            prologue: 2,
            ..CANONICAL
        };
        let modified = drawn_schedule(degrees, outputs, draws);
        for &(index, _) in plan.steps() {
            assert_eq!(modified.ops()[index], canonical.ops()[index]);
        }
        modified
    };
    let refused = |result: Result<(Run, Vec<usize>), Error>| {
        let error = result.err().unwrap();
        assert_eq!((error.op_index, error.kind), (1, Failure::RoundChallenge));
    };

    let case = Case::hashed(1, 5);
    let (_, plan) = case.value_plan();
    let schedule = modified(&[4], &[2, 1], &plan);
    let driver = Driver::default();
    let tables = map_value(&case.value_contents(), |values| driver.alloc(values));
    let core = ValueCore::new(&plan, tables).unwrap();
    let enqueue = |step: &Step| core.enqueue(step, &driver);
    refused(try_host_run(
        &driver,
        &plan,
        &schedule,
        case.value_claim(),
        &enqueue,
    ));

    let (_, plan) = case.read_plan();
    let schedule = modified(&[2, 2, 2, 2, 2, 3], &[1, 3], &plan);
    let driver = Driver::default();
    let tables = map_read(&case.read_contents(), |values| driver.alloc(values));
    let core = ReadCore::new(&plan, tables).unwrap();
    let enqueue = |step: &Step| core.enqueue(step, &driver);
    refused(try_host_run(
        &driver,
        &plan,
        &schedule,
        case.read_claim(),
        &enqueue,
    ));
}

/// Compiles only while neither register producer is a [`Producer`], which
/// `PreparedSchedule::run` would accept on any lowering: a second impl would make
/// the calls ambiguous.
const _: fn() = || {
    trait Unrunnable<A> {
        fn check() {}
    }
    impl<T> Unrunnable<()> for T {}
    impl<T: Producer> Unrunnable<u8> for T {}
    <RegistersRead<'static> as Unrunnable<_>>::check();
    <RegistersValue<'static> as Unrunnable<_>>::check();
};

/// The canonical one-round value schedule and its validated lowering.
fn bound_value() -> (Schedule, MemberSchedule) {
    let canonical = member_schedule(&[4], &[2, 1]);
    let mut shape = Shape::new(1, 1, Vec::new());
    let bound = MemberSchedule::new(&mut shape, &canonical, Member::Value, 1, 5).unwrap();
    (canonical, bound)
}

/// The op at which `schedule` is refused a validated lowering, without which no
/// register producer can run on it, so nothing launches.
fn refused_at(schedule: &Schedule) -> Option<usize> {
    let mut shape = Shape::new(1, 1, Vec::new());
    match MemberSchedule::new(&mut shape, schedule, Member::Value, 1, 5) {
        Err(ScheduleError::Op {
            op_index,
            kind: Failure::TableShape,
        }) => Some(op_index),
        _ => None,
    }
}

// keep: (a) a coefficient slot that no producer step can see is refused before any launch
#[test]
fn foreign_coefficient_never_reaches_a_producer() {
    let (canonical, _) = bound_value();
    let draws = Draws {
        coefficient: 6,
        ..CANONICAL
    };
    let foreign = drawn_schedule(&[4], &[2, 1], draws);
    assert_eq!(foreign.ops(), canonical.ops());
    assert_eq!(foreign.slot_counts(), canonical.slot_counts());
    assert_eq!(refused_at(&foreign), Some(0));
}

// keep: (a) a draw after the last producer step is refused before any launch
#[test]
fn trailing_draw_never_reaches_a_producer() {
    let (canonical, _) = bound_value();
    let draws = Draws {
        epilogue: 1,
        ..CANONICAL
    };
    let foreign = drawn_schedule(&[4], &[2, 1], draws);
    let end = canonical.ops().len();
    assert_eq!(foreign.ops()[..end], *canonical.ops());
    assert!(matches!(foreign.ops()[end..], [Op::Squeeze { into }] if into.len == 1));
    assert_eq!(refused_at(&foreign), Some(end));
}

// keep: (a) a validated lowering runs only a producer built from its own plan
#[test]
fn member_schedule_admits_only_its_plan() {
    let (_, bound) = bound_value();
    assert!(bound.admit(bound.plan()).is_ok());
    for case in [Case::hashed(2, 5), Case::hashed(1, 6)] {
        assert!(bound.admit(&case.value_plan().1).is_err());
    }
    assert!(bound.admit(&Case::hashed(1, 5).read_plan().1).is_err());
}

// keep: (c) the banks take at most 24 bytes a cycle for the read check and 18 for the value
// evaluation at every admitted `log T`, and exactly that once a fused round needs them
#[test]
fn banks_fit_the_budget() {
    for log_t in 1..=MAX_CYCLE_BITS {
        let (read, value) = (ReadSizes::new(log_t, 6), ValueSizes::new(log_t, 6));
        let cycles = 1usize << log_t;
        let bytes = |fields: usize| fields * size_of::<F128>();
        let (read_bytes, value_bytes) =
            (bytes(2 * (read.a + read.b)), bytes(3 * (value.a + value.b)));
        assert!(
            read_bytes <= 24 * cycles,
            "log_t {log_t}: read {read_bytes}"
        );
        assert!(
            value_bytes <= 18 * cycles,
            "log_t {log_t}: value {value_bytes}"
        );
        assert_eq!(read_bytes == 24 * cycles, log_t > 2, "log_t {log_t}");
        assert_eq!(value_bytes == 18 * cycles, log_t > 3, "log_t {log_t}");
    }
}

#[cfg(any(feature = "cuda", clippy))]
mod device {
    use super::super::launch::Cuda;
    use super::*;
    use crate::device::{ffi::*, telemetry, DeviceTelemetry};
    use crate::device::{Device, DeviceTable};
    use binary_jolt_transcript::schedule::EndState;

    /// Runs a member's schedule for `$case` on device 0 from the sponge `$start`, over
    /// its tables, placed by `$map`.
    macro_rules! device_run {
        (
            $case:expr,
            $start:expr,
            $plan:ident,
            $contents:ident,
            $map:ident,
            $producer:ident,
            $claim:ident
        ) => {{
            let case = $case;
            let (schedule, plan) = case.$plan();
            let contents = case.$contents();
            let mut shape = Shape::new(case.log_t as u32, 1, Vec::new());
            let ids = $map(&contents, |values| {
                let id = shape.table::<F128>(values.len(), 0..=0).unwrap();
                (id, values)
            });
            let (member, bits) = (plan.member(), case.bits);
            let lowered =
                MemberSchedule::new(&mut shape, &schedule, member, case.log_t, bits).unwrap();
            let device = Device::new(0, &shape).unwrap();
            let ctx = device.begin().unwrap();
            let placed = $map(&ids, |(id, values)| {
                DeviceTable::from_host(&ctx, *id, values).unwrap()
            });
            let producer = $producer::new(lowered.plan(), $map(&placed, |table| table)).unwrap();
            let prepared = lowered.prepare(&ctx).unwrap();
            let values = Values::new(claim_slots(&schedule, case.$claim()), Vec::new());
            producer
                .run(&prepared, $start, &values, TailMode::PerRound)
                .unwrap()
        }};
    }

    struct Captured<'a> {
        step: Step,
        stream: Handle,
        leases: &'a [&'a DeviceTable<F128>],
    }

    impl Slots<&DeviceTable<F128>> for Captured<'_> {
        fn index(&self) -> usize {
            self.step.index
        }
        fn op(&self) -> Op {
            self.step.op
        }
        fn draw(&self, draw: usize) -> Result<*const c_void, Failure> {
            self.step.draw(draw)
        }
        fn input(&self, table: &DeviceTable<F128>) -> Result<*const c_void, Failure> {
            self.leases
                .iter()
                .any(|t| ptr::eq(*t, table))
                .then(|| table.device())
                .ok_or(Failure::Sink)
        }
        fn destination(&self) -> (Handle, Handle) {
            (self.step.destination().0, self.stream)
        }
    }

    struct Resource(Handle, unsafe extern "C" fn(Handle) -> Status);
    impl Drop for Resource {
        fn drop(&mut self) {
            if !self.0.is_null() {
                // SAFETY: each successful create transfers its handle to exactly one guard.
                let status = unsafe { (self.1)(self.0) };
                assert!(status == SUCCESS || std::thread::panicking());
            }
        }
    }

    fn captured_read(log_t: usize, bits: usize, widths: &[u32], start: &EndState) {
        let a = Case::hashed(log_t, bits);
        let mut b = Case::new(log_t, bits, |j| ([0; 3], j == 0));
        b.inc[0] = field(11);
        b.inc[1] = F128::default();
        *b.inc.last_mut().unwrap() = field(18);
        b.registers[0] = field(12);
        b.r_cycle[0] = field(13);
        let (schedule, plan) = a.partition(widths);
        let rounds = plan.rounds();
        let mut shape = Shape::new(log_t as u32, 1, Vec::new());
        let mut allocate = |len| (shape.table::<F128>(len, 0..=0).unwrap(), len);
        let ids = map_read(&a.read_contents(), |v| allocate(v.len()));
        let draws = allocate(rounds + 1);
        let out = allocate(6 * plan.steps().len());
        let member = MemberSchedule::new(&mut shape, &schedule, Member::Read, log_t, bits).unwrap();
        let device = Device::new(0, &shape).unwrap();
        let ctx = device.begin().unwrap();
        let reserve = |&(id, n)| ctx.reserve(id, n).unwrap();
        let placed = map_read(&ids, reserve);
        let (draws, out) = (reserve(&draws), reserve(&out));
        let tables = map_read(&placed, |t| t);
        let core = ReadCore::new(&plan, tables).unwrap();
        let producer = RegistersRead::new(&plan, tables).unwrap();
        let prepared = member.prepare(&ctx).unwrap();
        let leases = [producer.batch_inputs(), &[&draws, &out]].concat();
        let load = |case: &Case, poison| {
            let data = case.read_contents().sources();
            for (t, v) in tables.sources().into_iter().zip(data) {
                assert_eq!(t.len(), v.len());
                ctx.write_host(t, &v).unwrap();
            }
            for t in tables.workspace(log_t) {
                ctx.write_host(t, &vec![poison; t.len()]).unwrap();
            }
        };
        let [first, second] = [&a, &b].map(|case| {
            let (host, _) = case.sliced(&Driver::default(), widths);
            case.check_read_dense(&host);
            load(case, field(14));
            let values = Values::new(claim_slots(&schedule, case.read_claim()), Vec::new());
            let run = producer
                .run(&prepared, start, &values, TailMode::PerRound)
                .unwrap();
            assert_eq!(run, host);
            host.records
        });
        assert_ne!(first.computed, second.computed);
        assert_ne!(first.squeezed[1..], second.squeezed[1..]);
        let event = || {
            let mut e = Resource(ptr::null_mut(), cuda_event_destroy);
            // SAFETY: device 0 is current and the guard owns the output handle.
            let status = unsafe { cuda_event_create_with_flags(&raw mut e.0, 0) };
            assert_eq!(status, SUCCESS);
            e
        };
        let (begin, end) = (event(), event());
        let mut exec = Resource(ptr::null_mut(), cuda_graph_exec_destroy);
        let mut graph = Resource(ptr::null_mut(), cuda_graph_destroy);
        let mut queued = Ok(());
        let before = DeviceTelemetry::local();
        let mut steps = plan.steps().iter().enumerate();
        ctx.launch("capture read", leases.iter().copied(), |stream| {
            const THREAD_LOCAL: i32 = 1;
            // SAFETY: capture uses this context's stream, live events and leased destinations.
            unsafe {
                let status = cuda_stream_begin_capture(stream, THREAD_LOCAL);
                if status != SUCCESS {
                    return status;
                }
                queued = telemetry::capturing(|| {
                    steps.try_for_each(|(i, &(index, _))| {
                        let record = |e: &Resource| {
                            cuda_event_record_with_flags(e.0, stream, EVENT_RECORD_EXTERNAL)
                        };
                        if i == rounds && record(&begin) != SUCCESS {
                            return Err(Failure::Sink);
                        }
                        let mut dest = (&out).region();
                        dest.address = at(dest, 6 * i + 1).addr();
                        let step = Step {
                            index,
                            op: schedule.ops()[index],
                            draws: (&draws).region(),
                            drawn: i.min(rounds) + 1,
                            out: dest,
                        };
                        let step = Captured {
                            step,
                            stream,
                            leases: &leases,
                        };
                        let (status, _) = core.enqueue(&step, &Cuda)?;
                        (status == SUCCESS).then_some(()).ok_or(Failure::Sink)
                    })
                });
                let stop = cuda_event_record_with_flags(end.0, stream, EVENT_RECORD_EXTERNAL);
                let close = cuda_stream_end_capture(stream, &raw mut graph.0);
                if stop != SUCCESS {
                    stop
                } else {
                    close
                }
            }
        })
        .unwrap();
        queued.unwrap();
        let counts = DeviceTelemetry::local().since(before);
        assert_eq!(counts.graph_nodes as usize, 2 * rounds + 4 + widths.len());
        // SAFETY: capture ended successfully and exec owns the result independently.
        let status = unsafe { cuda_graph_instantiate(&raw mut exec.0, graph.0, 0) };
        assert_eq!(status, SUCCESS);
        drop(graph);
        for (seed, case, oracle) in [(15, &a, &first), (16, &b, &second), (17, &a, &first)] {
            let poison = field(seed);
            load(case, poison);
            ctx.write_host(&draws, &oracle.squeezed).unwrap();
            let mut expected = vec![poison; out.len()];
            ctx.write_host(&out, &expected).unwrap();
            for (slot, (_, local)) in expected.as_chunks_mut::<6>().0.iter_mut().zip(plan.steps()) {
                match *local {
                    MemberStep::Round { round } => {
                        let msg = &oracle.rounds[round];
                        let n = msg.compressed.len();
                        slot[1..=n].copy_from_slice(&msg.compressed);
                        slot[n + 1] = msg.omitted;
                    }
                    MemberStep::Terminal { first, len, .. } => {
                        slot[1..=len].copy_from_slice(&oracle.computed[first..first + len]);
                    }
                }
            }
            let before = DeviceTelemetry::local();
            let submitted = ctx.launch("replay read", leases.iter().copied(), |stream| {
                // SAFETY: the original capture leases and event pair are live through sync.
                unsafe { cuda_graph_launch(exec.0, stream) }
            });
            let drained = ctx.sync();
            submitted.unwrap();
            drained.unwrap();
            let delta = DeviceTelemetry::local().since(before);
            let replay = DeviceTelemetry {
                launches: 1,
                ..DeviceTelemetry::default()
            };
            assert_eq!(delta, replay);
            let mut ms = 0.;
            // SAFETY: both external events completed on this invocation before reuse.
            let status = unsafe { cuda_event_elapsed_time(&raw mut ms, begin.0, end.0) };
            assert_eq!(status, SUCCESS);
            assert!(ms.is_finite() && ms >= 0.);
            assert_eq!(out.to_host().unwrap(), expected);
        }
    }

    // keep: (c) the device read check's receipt equals the fake driver's
    #[test]
    #[ignore = "device suite: cargo nextest run --run-ignored only -p binary-jolt-cuda (5090 rental)"]
    fn device_read_check_matches_the_host() {
        // The sponge the host run starts from.
        let start = EndState::capture(&tape()).unwrap();
        for (log_t, bits) in [(3, 5), (12, 5), (10, 6)] {
            let case = Case::hashed(log_t, bits);
            let (host, _) = case.run_read(&Driver::default());
            let run = device_run!(
                &case,
                &start,
                read_plan,
                read_contents,
                map_read,
                RegistersRead,
                read_claim
            );
            // Records and final sponge state.
            assert_eq!(run, host, "log_t {log_t} bits {bits}");
        }
        for (log_t, bits) in [(1, 5), (2, 6), (3, 5), (4, 6), (5, 5)] {
            for widths in PARTITIONS {
                captured_read(log_t, bits, widths, &start);
            }
        }
    }

    // keep: (c) the device value evaluation's receipt equals the fake driver's
    #[test]
    #[ignore = "device suite: cargo nextest run --run-ignored only -p binary-jolt-cuda (5090 rental)"]
    fn device_value_evaluation_matches_the_host() {
        // The sponge the host run starts from.
        let start = EndState::capture(&tape()).unwrap();
        for (log_t, bits) in [(3, 5), (12, 5), (10, 6)] {
            let case = Case::hashed(log_t, bits);
            let (host, _) = case.run_value(&Driver::default());
            let run = device_run!(
                &case,
                &start,
                value_plan,
                value_contents,
                map_value,
                RegistersValue,
                value_claim
            );
            // Records and final sponge state.
            assert_eq!(run, host, "log_t {log_t} bits {bits}");
        }
    }

    // keep: (c) the device paired register read and value receipts equal the host driver's
    #[test]
    #[ignore = "device suite: cargo nextest run --run-ignored only -p binary-jolt-cuda (5090 rental)"]
    fn device_paired_read_and_value_match_the_host() {
        let start = EndState::capture(&tape()).unwrap();
        for (log_t, bits) in [(1, 5), (4, 5), (6, 6)] {
            let case = PairedCase::new(log_t, bits);
            let live_gf = case.gf_cycles.len();
            let read_sched = member_schedule(&[vec![2; bits], vec![4; log_t]].concat(), &[4, 4]);
            let read_plan = MemberPlan::new(&read_sched, Member::ReadPaired, log_t, bits).unwrap();
            let driver = Driver::default();
            let (read_claim, _) = case.read_claim_and_val();
            let host_read = {
                let tables = case.read_tables(&driver);
                let dir = driver.slice(tables.directory);
                let core = PairedReadCore::new(&read_plan, tables, &dir, live_gf).unwrap();
                host_run(&driver, &read_plan, &read_sched, read_claim, &|step| {
                    core.enqueue(step, &driver)
                })
                .0
            };
            let mut shape = Shape::new(log_t as u32, 1, Vec::new());
            let raw = case.read_contents();
            let ids = map_paired_read(&raw, |values| {
                let id = shape.table::<F128>(values.len(), 0..=0).unwrap();
                (id, values)
            });
            let lowered =
                MemberSchedule::new(&mut shape, &read_sched, Member::ReadPaired, log_t, bits)
                    .unwrap();
            let device = Device::new(0, &shape).unwrap();
            let ctx = device.begin().unwrap();
            let placed = map_paired_read(&ids, |(id, values)| {
                DeviceTable::from_host(&ctx, *id, values).unwrap()
            });
            let producer =
                PairedRegistersRead::new(lowered.plan(), map_paired_read(&placed, |t| t), live_gf)
                    .unwrap();
            let prepared = lowered.prepare(&ctx).unwrap();
            let values = Values::new(claim_slots(&read_sched, read_claim), Vec::new());
            let run = producer
                .run(&prepared, &start, &values, TailMode::PerRound)
                .unwrap();
            assert_eq!(run, host_read, "paired read log_t {log_t} bits {bits}");

            let val_sched = member_schedule(&vec![4; log_t], &[3, 2]);
            let val_plan = MemberPlan::new(&val_sched, Member::ValuePaired, log_t, bits).unwrap();
            let val_claim = case.value_claim();
            let host_val = {
                let tables = case.value_tables(&driver);
                let dir = driver.slice(tables.directory);
                let core = PairedValueCore::new(&val_plan, tables, &dir, live_gf).unwrap();
                host_run(&driver, &val_plan, &val_sched, val_claim, &|step| {
                    core.enqueue(step, &driver)
                })
                .0
            };
            let mut vshape = Shape::new(log_t as u32, 1, Vec::new());
            let vraw = case.value_contents();
            let vids = map_paired_value(&vraw, |values| {
                let id = vshape.table::<F128>(values.len(), 0..=0).unwrap();
                (id, values)
            });
            let vlowered =
                MemberSchedule::new(&mut vshape, &val_sched, Member::ValuePaired, log_t, bits)
                    .unwrap();
            let vdevice = Device::new(0, &vshape).unwrap();
            let vctx = vdevice.begin().unwrap();
            let vplaced = map_paired_value(&vids, |(id, values)| {
                DeviceTable::from_host(&vctx, *id, values).unwrap()
            });
            let vproducer = PairedRegistersValue::new(
                vlowered.plan(),
                map_paired_value(&vplaced, |t| t),
                live_gf,
            )
            .unwrap();
            let vprepared = vlowered.prepare(&vctx).unwrap();
            let val_values = Values::new(claim_slots(&val_sched, val_claim), Vec::new());
            let vrun = vproducer
                .run(&vprepared, &start, &val_values, TailMode::PerRound)
                .unwrap();
            assert_eq!(vrun, host_val, "paired value log_t {log_t} bits {bits}");
        }
    }
}

fn map_paired_read<'a, T, U>(
    tables: &'a PairedReadTables<T>,
    mut f: impl FnMut(&'a T) -> U,
) -> PairedReadTables<U> {
    PairedReadTables {
        operands: f(&tables.operands),
        inc: f(&tables.inc),
        directory: f(&tables.directory),
        inc_hi: f(&tables.inc_hi),
        inc_map: f(&tables.inc_map),
        constants: f(&tables.constants),
        eq: f(&tables.eq),
        checkpoints: f(&tables.checkpoints),
        scratch: f(&tables.scratch),
        a: tables.a.each_ref().map(&mut f),
        b: tables.b.each_ref().map(&mut f),
    }
}

fn map_paired_value<'a, T, U>(
    tables: &'a PairedValueTables<T>,
    mut f: impl FnMut(&'a T) -> U,
) -> PairedValueTables<U> {
    PairedValueTables {
        operands: f(&tables.operands),
        inc: f(&tables.inc),
        directory: f(&tables.directory),
        inc_hi: f(&tables.inc_hi),
        inc_map: f(&tables.inc_map),
        constants: f(&tables.constants),
        lt: f(&tables.lt),
        scratch: f(&tables.scratch),
        a: tables.a.each_ref().map(&mut f),
        b: tables.b.each_ref().map(&mut f),
    }
}

struct PairedCase {
    log_t: usize,
    bits: usize,
    ops: Vec<([usize; 3], bool, bool)>,
    inc: Vec<F128>,
    gf_cycles: Vec<usize>,
    inc_hi_raw: Vec<u64>,
    r_bit: [F128; 6],
    registers: Vec<F128>,
    r_cycle: Vec<F128>,
    coefficients: [F128; 6],
}

impl PairedCase {
    fn new(log_t: usize, bits: usize) -> Self {
        let cycles = 1usize << log_t;
        let seed = |tag: u64, k: usize| field((log_t << 8 | bits) as u64 ^ tag << 40 ^ k as u64);
        let r_bit = std::array::from_fn(|i| seed(9, i));
        let mut ops = Vec::with_capacity(cycles);
        let mut gf_cycles = Vec::new();
        let mut inc_hi_raw = Vec::new();
        // Exercise every (rs1, rs2, rd) alias partition, x2/x30 bounds, zero high delta,
        // and immediate scalar read of rd + 1 after a paired GF write.
        let aliases = [
            [2, 2, 2],
            [2, 4, 2],
            [4, 2, 2],
            [4, 4, 2],
            [30, 2, 6],
            [2, 30, 30],
        ];
        for j in 0..cycles {
            if j % 3 == 0 {
                let regs = aliases[gf_cycles.len() % aliases.len()];
                let raw = if gf_cycles.len() == 1 {
                    0
                } else {
                    seed(7, j).to_raw() as u64 | 1
                };
                gf_cycles.push(j);
                inc_hi_raw.push(raw);
                ops.push((regs, false, true));
            } else if j % 3 == 1 && !gf_cycles.is_empty() {
                let prev_rd = ops[j - 1].0[2];
                ops.push(([prev_rd + 1, (prev_rd + 1) & 31, 4], false, false));
            } else {
                let (regs, store) = hashed(j, bits);
                ops.push((regs, store, false));
            }
        }
        Self {
            log_t,
            bits,
            ops,
            inc: (0..cycles).map(|j| seed(1, j)).collect(),
            gf_cycles,
            inc_hi_raw,
            r_bit,
            registers: (0..1 << bits).map(|k| seed(2, k)).collect(),
            r_cycle: (0..log_t).map(|c| seed(3, c)).collect(),
            coefficients: [4, 5, 6, 11, 12, 13].map(|tag| seed(tag, 0)),
        }
    }

    fn inc_hi_lifted(&self) -> Vec<F128> {
        let lift = WordLift::new(&self.r_bit).unwrap();
        let mut out = vec![F128::zero(); 1 << self.log_t];
        for (&cycle, &word) in self.gf_cycles.iter().zip(&self.inc_hi_raw) {
            out[cycle] = lift.evaluate(word);
        }
        out
    }

    fn read_contents(&self) -> PairedReadTables<Vec<F128>> {
        let s = PairedReadSizes::new(self.log_t, self.bits, self.gf_cycles.len());
        let zero = |len: usize| vec![F128::zero(); len.max(1)];
        let dir = pack_directory(1 << self.log_t, &self.gf_cycles, &[]).unwrap();
        PairedReadTables {
            operands: padded(pack_paired_operands(self.ops.iter().copied()), s.operands),
            inc: padded(self.inc.clone(), s.inc),
            directory: padded(dir, s.directory),
            inc_hi: padded(pack_inc_hi(&self.inc_hi_raw), s.inc_hi),
            inc_map: padded(inc_map_table(&self.r_bit).unwrap(), s.inc_map),
            constants: padded(
                paired_read_constants(self.coefficients, &self.registers, &self.r_cycle),
                s.constants,
            ),
            eq: padded(read_equality(&self.r_cycle), s.eq),
            checkpoints: zero(s.checkpoints),
            scratch: zero(s.scratch),
            a: std::array::from_fn(|_| zero(s.a)),
            b: std::array::from_fn(|_| zero(s.b)),
        }
    }

    fn read_tables(&self, driver: &Driver) -> PairedReadTables<Region> {
        map_paired_read(&self.read_contents(), |v| driver.alloc(v))
    }

    fn value_contents(&self) -> PairedValueTables<Vec<F128>> {
        let s = PairedValueSizes::new(self.log_t, self.bits, self.gf_cycles.len());
        let zero = |len: usize| vec![F128::zero(); len.max(1)];
        let dir = pack_directory(1 << self.log_t, &self.gf_cycles, &[]).unwrap();
        let constants = value_constants(
            [self.coefficients[0], self.coefficients[1]],
            &self.registers[..self.bits],
            &self.r_cycle,
        );
        PairedValueTables {
            operands: padded(pack_paired_operands(self.ops.iter().copied()), s.operands),
            inc: padded(self.inc.clone(), s.inc),
            directory: padded(dir, s.directory),
            inc_hi: padded(pack_inc_hi(&self.inc_hi_raw), s.inc_hi),
            inc_map: padded(inc_map_table(&self.r_bit).unwrap(), s.inc_map),
            constants: padded(constants, s.constants),
            lt: padded(value_less_than(&self.r_cycle), s.lt),
            scratch: zero(s.scratch),
            a: std::array::from_fn(|_| zero(s.a)),
            b: std::array::from_fn(|_| zero(s.b)),
        }
    }

    fn value_tables(&self, driver: &Driver) -> PairedValueTables<Region> {
        map_paired_value(&self.value_contents(), |v| driver.alloc(v))
    }

    fn read_claim_and_val(&self) -> (F128, Vec<F128>) {
        let regs = 1usize << self.bits;
        let inc_hi = self.inc_hi_lifted();
        let mut state = self.registers.clone();
        let mut val_table = Vec::with_capacity(regs << self.log_t);
        let mut claim = F128::zero();
        for (j, &(r, store, pair)) in self.ops.iter().enumerate() {
            let e = eq_at(&self.r_cycle, j);
            for (op, &reg) in r.iter().enumerate() {
                claim += e * self.coefficients[op] * state[reg];
                if pair {
                    claim += e * self.coefficients[3 + op] * state[reg ^ 1];
                }
            }
            val_table.extend_from_slice(&state);
            if !store {
                state[r[2]] += self.inc[j];
            }
            if pair {
                state[r[2] ^ 1] += inc_hi[j];
            }
        }
        (claim, val_table)
    }

    fn value_claim(&self) -> F128 {
        let a_reg = &self.registers[..self.bits];
        let inc_hi = self.inc_hi_lifted();
        let [c_val, c_final] = [self.coefficients[0], self.coefficients[1]];
        self.ops
            .iter()
            .enumerate()
            .map(|(j, &(r, store, _))| {
                let bits: Vec<F128> = (0..self.log_t)
                    .map(|b| F128::from_raw(((j >> b) & 1) as u128))
                    .collect();
                let w = c_val * verify_lt(&bits, &self.r_cycle).unwrap() + c_final;
                let native = if store {
                    F128::zero()
                } else {
                    eq_at(a_reg, r[2]) * self.inc[j]
                };
                w * (native + eq_at(a_reg, r[2] ^ 1) * inc_hi[j])
            })
            .sum()
    }
}

// keep: (c) paired register read and value match dense/verifier ground truth across shapes, aliases, reflection, and terminal slices
#[test]
fn paired_read_and_value_match_verifier_and_dense_oracle() {
    for &(log_t, bits) in &[(1, 5), (2, 5), (3, 5), (4, 5), (5, 5), (5, 6)] {
        let case = PairedCase::new(log_t, bits);
        let (read_claim, val_table) = case.read_claim_and_val();
        for widths in [&[8u32][..], &[4, 4], &[1; 8], &[2, 3, 3]] {
            let degrees = [vec![2; bits], vec![4; log_t]].concat();
            let schedule = member_schedule(&degrees, widths);
            let plan = MemberPlan::new(&schedule, Member::ReadPaired, log_t, bits).unwrap();
            let driver = Driver::default();
            let tables = case.read_tables(&driver);
            let dir = driver.slice(tables.directory);
            let core = PairedReadCore::new(&plan, tables, &dir, case.gf_cycles.len()).unwrap();
            let (run, _) = host_run(&driver, &plan, &schedule, read_claim, &|step| {
                core.enqueue(step, &driver)
            });
            let coeff = run.records.squeezed[0];
            let mut claim = coeff * read_claim;
            for (r, msg) in run.records.rounds.iter().enumerate() {
                let d = msg.compressed.len();
                let mut c = vec![F128::zero(); d + 1];
                c[0] = msg.compressed[0];
                c[1] = msg.omitted;
                c[2..].copy_from_slice(&msg.compressed[1..]);
                let eval = |x: F128| c.iter().rev().fold(F128::zero(), |a, &k| a * x + k);
                assert_eq!(eval(F128::zero()) + eval(F128::one()), claim, "round {r}");
                claim = eval(run.records.squeezed[1 + r]);
            }
            let addr = &run.records.squeezed[1..=bits];
            let cyc = &run.records.squeezed[1 + bits..1 + bits + log_t];
            let out = &run.records.computed;
            let refl = reflect_register(addr, cyc);
            let sel_at = |op: usize, pt: &[F128]| -> F128 {
                let t: Vec<F128> = case
                    .ops
                    .iter()
                    .flat_map(|&(r, _, _)| {
                        (0..1 << bits).map(move |k| F128::from_raw(u128::from(k == r[op])))
                    })
                    .collect();
                mle_at(&t, pt).unwrap()
            };
            let full: Vec<F128> = addr.iter().chain(cyc).copied().collect();
            for op in 0..3 {
                assert_eq!(out[op], sel_at(op, &full));
                assert_eq!(out[5 + op], sel_at(op, &refl));
            }
            let pair_col: Vec<F128> = case
                .ops
                .iter()
                .map(|&(_, _, p)| F128::from_raw(u128::from(p)))
                .collect();
            assert_eq!(out[3], mle_at(&val_table, &full).unwrap());
            assert_eq!(out[4], mle_at(&pair_col, cyc).unwrap());
            let eq_c = verify_eq(&case.r_cycle, cyc).unwrap();
            let lo_sel = case.coefficients[0] * out[0]
                + case.coefficients[1] * out[1]
                + case.coefficients[2] * out[2];
            let hi_sel = case.coefficients[3] * out[5]
                + case.coefficients[4] * out[6]
                + case.coefficients[5] * out[7];
            assert_eq!(claim, coeff * eq_c * out[3] * (lo_sel + out[4] * hi_sel));
        }

        let val_claim = case.value_claim();
        let inc_hi = case.inc_hi_lifted();
        for widths in [&[5u32][..], &[3, 2], &[1; 5]] {
            let schedule = member_schedule(&vec![4; log_t], widths);
            let plan = MemberPlan::new(&schedule, Member::ValuePaired, log_t, bits).unwrap();
            let driver = Driver::default();
            let tables = case.value_tables(&driver);
            let dir = driver.slice(tables.directory);
            let core = PairedValueCore::new(&plan, tables, &dir, case.gf_cycles.len()).unwrap();
            let (run, _) = host_run(&driver, &plan, &schedule, val_claim, &|step| {
                core.enqueue(step, &driver)
            });
            let coeff = run.records.squeezed[0];
            let mut claim = coeff * val_claim;
            for (r, msg) in run.records.rounds.iter().enumerate() {
                let mut c = [F128::zero(); 5];
                c[0] = msg.compressed[0];
                c[1] = msg.omitted;
                c[2..].copy_from_slice(&msg.compressed[1..]);
                let eval = |x: F128| c.iter().rev().fold(F128::zero(), |a, &k| a * x + k);
                assert_eq!(
                    eval(F128::zero()) + eval(F128::one()),
                    claim,
                    "val round {r}"
                );
                claim = eval(run.records.squeezed[1 + r]);
            }
            let r5 = &run.records.squeezed[1..=log_t];
            let out = &run.records.computed;
            let a_reg = &case.registers[..bits];
            let rd_pt: Vec<F128> = a_reg.iter().chain(r5).copied().collect();
            let refl_pt = reflect_register(a_reg, r5);
            let rd_tbl: Vec<F128> = case
                .ops
                .iter()
                .flat_map(|&(r, _, _)| {
                    (0..1 << bits).map(move |k| F128::from_raw(u128::from(k == r[2])))
                })
                .collect();
            let store_col: Vec<F128> = case
                .ops
                .iter()
                .map(|&(_, s, _)| F128::from_raw(u128::from(s)))
                .collect();
            assert_eq!(out[0], mle_at(&rd_tbl, &rd_pt).unwrap());
            assert_eq!(out[1], mle_at(&store_col, r5).unwrap());
            assert_eq!(out[2], mle_at(&case.inc, r5).unwrap());
            assert_eq!(out[3], mle_at(&rd_tbl, &refl_pt).unwrap());
            assert_eq!(out[4], mle_at(&inc_hi, r5).unwrap());
            let w =
                case.coefficients[0] * verify_lt(r5, &case.r_cycle).unwrap() + case.coefficients[1];
            assert_eq!(
                claim,
                coeff * w * (out[0] * (F128::one() + out[1]) * out[2] + out[3] * out[4])
            );
        }
    }
}

// keep: (e) paired register schedules, directory packing, and terminal partitions reject invalid shapes and overlaps
#[test]
fn paired_register_plans_and_directory_reject_invalid_inputs() {
    let wrong_deg = member_schedule(&[vec![2; 5], vec![3; 3]].concat(), &[8]);
    assert!(MemberPlan::new(&wrong_deg, Member::ReadPaired, 3, 5).is_err());
    let wrong_out = member_schedule(&[vec![2; 5], vec![4; 3]].concat(), &[4]);
    assert!(MemberPlan::new(&wrong_out, Member::ReadPaired, 3, 5).is_err());
    let val_wrong = member_schedule(&[4; 3], &[3]);
    assert!(MemberPlan::new(&val_wrong, Member::ValuePaired, 3, 5).is_err());
    assert!(pack_directory(16, &[3, 3], &[]).is_err());
    assert!(pack_directory(16, &[16], &[]).is_err());
    assert!(pack_directory(16, &[4], &[4]).is_err());
    assert!(inc_map_table(&[F128::zero(); 5]).is_err());
    let case = PairedCase::new(4, 5);
    let schedule = member_schedule(&[vec![2; 5], vec![4; 4]].concat(), &[8]);
    let plan = MemberPlan::new(&schedule, Member::ReadPaired, 4, 5).unwrap();
    let driver = Driver::default();
    let mut tables = case.read_tables(&driver);
    let dir = driver.slice(tables.directory);
    tables.scratch.fields = 1;
    assert!(PairedReadCore::new(&plan, tables, &dir, case.gf_cycles.len()).is_err());
    let mut fail = Driver::default();
    fail.fail_at = Some(2);
    let tables = case.read_tables(&fail);
    let fail_dir = fail.slice(tables.directory);
    let core = PairedReadCore::new(&plan, tables, &fail_dir, case.gf_cycles.len()).unwrap();
    assert!(
        try_host_run(&fail, &plan, &schedule, F128::zero(), &|step| {
            core.enqueue(step, &fail)
        })
        .is_err()
    );
}

// keep: (e) paired constructors validate directory ranks against live_gf and reject mismatches before launch
#[test]
fn paired_high_increment_bounds_reject_mismatches_at_construction() {
    let dir_three = pack_directory(16, &[1, 5, 9], &[]).unwrap();
    assert!(validate_directory_live_gf(&dir_three, 16, 3).is_ok());
    assert!(validate_directory_live_gf(&dir_three, 16, 1).is_err());
    assert!(validate_directory_live_gf(&dir_three, 64, 3).is_err());
    // Out-of-range lane bit past `cycles = 16`.
    let bad_lane = [F128::from_raw(1u128 << 16)];
    assert!(validate_directory_live_gf(&bad_lane, 16, 1).is_err());

    let mut case = PairedCase::new(4, 5);
    case.ops = (0..16)
        .map(|j| ([2, 4, 6], false, matches!(j, 1 | 5 | 9)))
        .collect();
    case.gf_cycles = vec![1, 5, 9];
    case.inc_hi_raw = vec![0x1111, 0x2222, 0x3333];

    let read_sched = member_schedule(&[vec![2; 5], vec![4; 4]].concat(), &[8]);
    let read_plan = MemberPlan::new(&read_sched, Member::ReadPaired, 4, 5).unwrap();
    let val_sched = member_schedule(&[4; 4], &[5]);
    let val_plan = MemberPlan::new(&val_sched, Member::ValuePaired, 4, 5).unwrap();

    // Both paired constructors reject live_gf > cycles, mismatched buffer sizes, and
    // a 3-call directory paired with live_gf = 1 (even when inc_hi is sized for 1 call).
    let driver = Driver::default();
    let r_tables = case.read_tables(&driver);
    let r_dir = driver.slice(r_tables.directory);
    assert!(PairedReadCore::new(&read_plan, r_tables, &r_dir, 17).is_err());
    assert!(PairedReadCore::new(&read_plan, r_tables, &r_dir, 1).is_err());
    let mut bad_dir = r_tables;
    bad_dir.directory.fields += 1;
    assert!(PairedReadCore::new(&read_plan, bad_dir, &r_dir, 3).is_err());
    let mut mismatch_r = r_tables;
    mismatch_r.inc_hi = driver.alloc(&pack_inc_hi(&[0x1111]));
    assert!(PairedReadCore::new(&read_plan, mismatch_r, &r_dir, 1).is_err());

    let v_tables = case.value_tables(&driver);
    let v_dir = driver.slice(v_tables.directory);
    assert!(PairedValueCore::new(&val_plan, v_tables, &v_dir, 17).is_err());
    assert!(PairedValueCore::new(&val_plan, v_tables, &v_dir, 1).is_err());
    let mut bad_vdir = v_tables;
    bad_vdir.directory.fields += 1;
    assert!(PairedValueCore::new(&val_plan, bad_vdir, &v_dir, 3).is_err());
    let mut mismatch_v = v_tables;
    mismatch_v.inc_hi = driver.alloc(&pack_inc_hi(&[0x1111]));
    assert!(PairedValueCore::new(&val_plan, mismatch_v, &v_dir, 1).is_err());

    // Real host-backed DeviceTable admission: PairedRegistersRead/Value read back the
    // resident directory and reject a 3-call directory with live_gf = 1 + 1-field inc_hi.
    #[cfg(all(feature = "test-utils", not(feature = "cuda")))]
    {
        use crate::device::{DeviceTable, ProofContext};

        let mut shape = Shape::new(4, 1, Vec::new());
        let raw_r = case.read_contents();
        let ids_r = map_paired_read(&raw_r, |v| shape.table::<F128>(v.len(), 0..=0).unwrap());
        let inc_hi_one_r = shape.table::<F128>(1, 0..=0).unwrap();
        let lowered_r =
            MemberSchedule::new(&mut shape, &read_sched, Member::ReadPaired, 4, 5).unwrap();
        let raw_v = case.value_contents();
        let ids_v = map_paired_value(&raw_v, |v| shape.table::<F128>(v.len(), 1..=1).unwrap());
        let inc_hi_one_v = shape.table::<F128>(1, 1..=1).unwrap();
        let lowered_v =
            MemberSchedule::new(&mut shape, &val_sched, Member::ValuePaired, 4, 5).unwrap();
        let ctx = ProofContext::backed(&shape).unwrap();
        {
            let placed = PairedReadTables {
                operands: DeviceTable::from_host(&ctx, ids_r.operands, &raw_r.operands).unwrap(),
                inc: DeviceTable::from_host(&ctx, ids_r.inc, &raw_r.inc).unwrap(),
                directory: DeviceTable::from_host(&ctx, ids_r.directory, &raw_r.directory).unwrap(),
                inc_hi: DeviceTable::from_host(&ctx, ids_r.inc_hi, &raw_r.inc_hi).unwrap(),
                inc_map: DeviceTable::from_host(&ctx, ids_r.inc_map, &raw_r.inc_map).unwrap(),
                constants: DeviceTable::from_host(&ctx, ids_r.constants, &raw_r.constants).unwrap(),
                eq: DeviceTable::from_host(&ctx, ids_r.eq, &raw_r.eq).unwrap(),
                checkpoints: ctx
                    .reserve(ids_r.checkpoints, raw_r.checkpoints.len())
                    .unwrap(),
                scratch: ctx.reserve(ids_r.scratch, raw_r.scratch.len()).unwrap(),
                a: std::array::from_fn(|k| ctx.reserve(ids_r.a[k], raw_r.a[k].len()).unwrap()),
                b: std::array::from_fn(|k| ctx.reserve(ids_r.b[k], raw_r.b[k].len()).unwrap()),
            };
            let one_hi =
                DeviceTable::from_host(&ctx, inc_hi_one_r, &pack_inc_hi(&[0x1111])).unwrap();
            let tables = map_paired_read(&placed, |t| t);
            assert!(PairedRegistersRead::new(lowered_r.plan(), tables, 3).is_ok());
            assert!(PairedRegistersRead::new(lowered_r.plan(), tables, 1).is_err());
            let mut mismatched = tables;
            mismatched.inc_hi = &one_hi;
            assert!(PairedRegistersRead::new(lowered_r.plan(), mismatched, 1).is_err());
        }
        let placed_v = PairedValueTables {
            operands: DeviceTable::from_host(&ctx, ids_v.operands, &raw_v.operands).unwrap(),
            inc: DeviceTable::from_host(&ctx, ids_v.inc, &raw_v.inc).unwrap(),
            directory: DeviceTable::from_host(&ctx, ids_v.directory, &raw_v.directory).unwrap(),
            inc_hi: DeviceTable::from_host(&ctx, ids_v.inc_hi, &raw_v.inc_hi).unwrap(),
            inc_map: DeviceTable::from_host(&ctx, ids_v.inc_map, &raw_v.inc_map).unwrap(),
            constants: DeviceTable::from_host(&ctx, ids_v.constants, &raw_v.constants).unwrap(),
            lt: DeviceTable::from_host(&ctx, ids_v.lt, &raw_v.lt).unwrap(),
            scratch: ctx.reserve(ids_v.scratch, raw_v.scratch.len()).unwrap(),
            a: std::array::from_fn(|k| ctx.reserve(ids_v.a[k], raw_v.a[k].len()).unwrap()),
            b: std::array::from_fn(|k| ctx.reserve(ids_v.b[k], raw_v.b[k].len()).unwrap()),
        };
        let one_hi_v = DeviceTable::from_host(&ctx, inc_hi_one_v, &pack_inc_hi(&[0x1111])).unwrap();
        let vtables = map_paired_value(&placed_v, |t| t);
        assert!(PairedRegistersValue::new(lowered_v.plan(), vtables, 3).is_ok());
        assert!(PairedRegistersValue::new(lowered_v.plan(), vtables, 1).is_err());
        let mut vmismatched = vtables;
        vmismatched.inc_hi = &one_hi_v;
        assert!(PairedRegistersValue::new(lowered_v.plan(), vmismatched, 1).is_err());
    }
}

// keep: (c) paired register read matches CPU RegistersCore::with_pair_reads round-for-round on RV64I
#[test]
fn paired_read_matches_cpu_registers_core() {
    for log_t in [1, 3, 5] {
        let mut case = PairedCase::new(log_t, 5);
        // Align ops with Source::registers so CPU MemoryTrace sees the exact same registers and store flags.
        case.ops = (0..1 << log_t)
            .map(|j| {
                let (regs, store) = Source::registers(j % 64);
                let pair = !store && j % 3 == 0;
                (regs, store, pair)
            })
            .collect();
        case.gf_cycles = case
            .ops
            .iter()
            .enumerate()
            .filter_map(|(j, &(_, _, pair))| pair.then_some(j))
            .collect();
        case.inc_hi_raw = case
            .gf_cycles
            .iter()
            .enumerate()
            .map(|(k, &j)| {
                if k == 1 {
                    0
                } else {
                    field(0x4d ^ j as u64).to_raw() as u64 | 1
                }
            })
            .collect();
        let (read_claim, _) = case.read_claim_and_val();
        let degrees = [vec![2; 5], vec![4; log_t]].concat();
        let schedule = member_schedule(&degrees, &[4, 4]);
        let plan = MemberPlan::new(&schedule, Member::ReadPaired, log_t, 5).unwrap();
        let driver = Driver::default();
        let tables = case.read_tables(&driver);
        let dir = driver.slice(tables.directory);
        let core = PairedReadCore::new(&plan, tables, &dir, case.gf_cycles.len()).unwrap();
        let (run, _) = host_run(&driver, &plan, &schedule, read_claim, &|step| {
            core.enqueue(step, &driver)
        });
        let base = SyntheticTrace::new(SynthProfile::AllRows, log_t, 128, 739).unwrap();
        let memory = Source {
            base,
            cycles: 1 << log_t,
        }
        .memory();
        let mut initial = [F128::default(); 64];
        initial[..32].copy_from_slice(&case.registers);
        let inc_hi = case.inc_hi_lifted();
        let pair_reads = PairReads {
            coefficients: [
                case.coefficients[3],
                case.coefficients[4],
                case.coefficients[5],
            ],
            increments: case.gf_cycles.iter().map(|&c| (c, inc_hi[c])).collect(),
        };
        let mut cpu = RegistersCore::with_pair_reads(
            memory,
            Arc::new(case.inc.clone()),
            &case.r_cycle,
            [
                case.coefficients[0],
                case.coefficients[1],
                case.coefficients[2],
            ],
            &initial,
            None,
            Some(pair_reads),
        )
        .unwrap();
        let draws = &run.records.squeezed;
        let mut claim = read_claim;
        for (round, message) in run.records.rounds.iter().enumerate() {
            let bind = round.checked_sub(1).map(|k| draws[k + 1]);
            let poly = cpu.prove_round(bind, round, claim).unwrap();
            let degree = if round < 5 { 2 } else { 4 };
            assert_eq!(
                *message,
                wire(poly.coefficients(), degree, draws[0]),
                "log_t {log_t} round {round}"
            );
            claim = poly.evaluate(draws[round + 1]);
        }
        cpu.finish_rounds(*draws.last().unwrap()).unwrap();
        let [selector, value] = cpu.final_values();
        let out = &run.records.computed;
        let weighted: F128 = (0..3).map(|o| case.coefficients[o] * out[o]).sum();
        assert_eq!((weighted, out[3]), (selector, value));
        assert_eq!(Some(out[4]), cpu.pair_value());
    }
}
