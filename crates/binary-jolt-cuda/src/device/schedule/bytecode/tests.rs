#![expect(clippy::unwrap_used, reason = "fixture failures fail the test")]

use std::cell::{Cell, RefCell};
use std::convert::Infallible;

use super::*;
use crate::device::schedule::outer::equality;
use binary_jolt_arith::{BitsRow, Bytecode, Configuration, Layout, ROW_WORDS};
use binary_jolt_kernels::memory::{CycleWeights, RowWeight};
use binary_jolt_kernels::pair_sum::{BytecodePairs, PairSelector};
use binary_jolt_transcript::schedule::{run_host, OpSink, ProducerInputs, RoundMessage};
use binary_jolt_verifier::public::bytecode::packed_columns;
use binary_jolt_verifier::stages::memory::bytecode::{
    BytecodeReadAddressInputClaims, MemoryBytecodeBatchInputClaims,
};
use jolt_field::Zero;
use jolt_poly::UnivariatePoly;
use jolt_sumcheck::ProveRounds;
use jolt_transcript::{protocol_tag, TAG_BYTES};

mod parity;
mod records;

const TAG: [u8; TAG_BYTES] = protocol_tag(b"folded memory bytecode");
const BASE: usize = 1 << 20;

fn tape() -> ProverState<LaneKeccak> {
    ProverState::new_with_seed(&TAG.into(), &7u64, [0; 32])
}

fn field(seed: u64) -> F128 {
    let mix = |x: u64| x.wrapping_mul(0x9E37_79B9_7F4A_7C15).rotate_left(29) ^ x;
    F128::from_raw(u128::from(mix(seed)) << 64 | u128::from(mix(!seed)))
}

/// The batch schedule over `log_k` address variables; its rounds and outputs
/// do not depend on the trace length or the claims.
fn schedule(log_k: usize, configuration: Configuration) -> BytecodeSchedule {
    let layout = Layout::new_with_configuration(log_k, 20, 0, configuration).unwrap();
    let batch = MemoryBytecodeBatchSumchecks::for_geometry(4, &layout).unwrap();
    let challenges = batch.draw_challenges(&mut tape()).unwrap();
    let exit = challenges.bytecode_read_address.exit.map(|_| F128::zero());
    let claims = MemoryBytecodeBatchInputClaims {
        bytecode_read_address: BytecodeReadAddressInputClaims {
            exit,
            ..Default::default()
        },
    };
    BytecodeSchedule::new(&batch, &claims, &challenges).unwrap()
}

/// Random inputs at `geometry`, with the dense `R` tables the scatter must
/// produce and the native sum they give.
struct Fixture {
    inputs: BytecodeInputs,
    weights: [Vec<F128>; PAIRS],
    words: Vec<BitsRow>,
    claim: F128,
}

impl Fixture {
    fn new(geometry: Geometry, seed: u64) -> Self {
        let (cycles, rows) = (geometry.cycles(), geometry.rows());
        let point = |k: u64| -> Vec<F128> {
            (0..geometry.log_t() as u64)
                .map(|i| field(seed << 16 | k << 8 | i))
                .collect()
        };
        let [r_3, r_4, r_5] = [3, 4, 5].map(point);
        // Long runs on one row stand in for padding; the rest jump around.
        let index = |t: usize| match t % 7 {
            0..3 => rows - 1,
            _ => (field(seed ^ t as u64).to_raw() as usize) % rows,
        };
        let cycle_rows: Vec<_> = (0..cycles).map(|t| index(t) as u32).collect();
        let public: Vec<_> = (0..(PUBLIC_COLUMNS * rows) as u64)
            .map(|k| field(seed << 32 | 1 << 31 | k))
            .collect();
        let words: Vec<BitsRow> = (0..rows as u64)
            .map(|k| std::array::from_fn(|w| field(seed << 40 | k << 2 | w as u64).to_raw() as u64))
            .collect();
        let scalars = Scalars {
            entry: field(seed + 1),
            next: field(seed + 2),
            kappa: field(seed + 3),
            final_index: (seed as usize * 5 + 3) % rows,
        };
        let scatter = |weight: RowWeight<'_>, scale: Option<F128>| {
            let weights = match scale {
                Some(scale) => CycleWeights::scaled(cycles, weight, scale),
                None => CycleWeights::new(cycles, weight),
            }
            .unwrap();
            let mut table = vec![F128::zero(); rows];
            for (t, &row) in cycle_rows.iter().enumerate() {
                table[row as usize] += weights.value(t);
            }
            table
        };
        let mut pc = scatter(RowWeight::Next(&r_3), Some(scalars.next));
        pc[cycle_rows[0] as usize] += scalars.entry;
        let weights = [
            scatter(RowWeight::Eq(&r_3), None),
            scatter(RowWeight::Eq(&r_4), None),
            scatter(RowWeight::Eq(&r_5), None),
            pc,
        ];
        let column = |c: usize| &public[c * rows..(c + 1) * rows];
        let native =
            (0..PAIRS).flat_map(|p| column(p).iter().zip(&weights[p]).map(|(h, r)| *h * *r));
        let claim = native.sum::<F128>() + scalars.kappa * column(PAIRS)[scalars.final_index];
        let mut eq = Vec::new();
        let halves = [&r_3, &r_4, &r_5].map(|point| point.split_at(geometry.lo_bits()));
        eq.extend(halves.iter().flat_map(|(lo, _)| equality(lo)));
        eq.extend(halves.iter().flat_map(|(_, hi)| equality(hi)));
        let pack = |values: Vec<u128>, width: usize| -> Vec<F128> {
            let per = 128 / width;
            let fold = |chunk: &[u128]| chunk.iter().rev().fold(0, |acc, v| acc << width | v);
            values
                .chunks(per)
                .map(|chunk| F128::from_raw(fold(chunk)))
                .collect()
        };
        let inputs = BytecodeInputs {
            geometry,
            public,
            indices: Some(pack(
                cycle_rows.iter().map(|&r| u128::from(r)).collect(),
                32,
            )),
            eq,
            rows: pack(words.iter().flatten().map(|&w| u128::from(w)).collect(), 64),
            scalars,
        };
        Self {
            inputs,
            weights,
            words,
            claim,
        }
    }

    fn job(&self, plan: &BytecodePlan) -> BytecodeJob {
        BytecodeJob::assemble(plan.clone(), self.inputs.clone(), self.claim, None).unwrap()
    }

    /// The CPU's pair-sum core over the dense tables.
    fn host(&self) -> Host {
        let rows = self.inputs.geometry.rows();
        let column = |c: usize| self.inputs.public[c * rows..(c + 1) * rows].to_vec();
        let pairs = (0..PAIRS)
            .map(|p| (column(p), self.weights[p].clone()))
            .collect();
        let selector = PairSelector {
            index: self.inputs.scalars.final_index,
            factor: self.inputs.scalars.kappa,
        };
        Host {
            pairs: BytecodePairs::new(pairs, column(PAIRS), selector).unwrap(),
            words: self.words.clone(),
            claim: self.claim,
            last: None,
            outputs: Vec::new(),
        }
    }
}

/// The CPU model: `BytecodePairs` rounds and terminal, then `packed_columns`.
struct Host {
    pairs: BytecodePairs,
    words: Vec<BitsRow>,
    claim: F128,
    last: Option<UnivariatePoly<F128>>,
    outputs: Vec<F128>,
}

impl OpSink for Host {
    fn round_message(
        &mut self,
        round: u32,
        inputs: ProducerInputs<'_>,
    ) -> Result<RoundMessage, Failure> {
        let squeezed = inputs.recorded.squeezed;
        let bind = (round > 0).then(|| squeezed[round as usize]);
        if let (Some(r), Some(last)) = (bind, &self.last) {
            self.claim = last.evaluate(r);
        }
        let polynomial = (self.pairs.prove_round(bind, round as usize, self.claim))
            .map_err(|_| Failure::Sink)?;
        let [c0, c1, c2] = <[F128; 3]>::try_from(polynomial.coefficients()).unwrap();
        self.last = Some(polynomial);
        let c = squeezed[0];
        Ok(RoundMessage {
            compressed: vec![c * c0, c * c2],
            omitted: c * c1,
        })
    }

    fn computed_field(&mut self, _: u32, inputs: ProducerInputs<'_>) -> Result<F128, Failure> {
        let (computed, squeezed) = (inputs.recorded.computed, inputs.recorded.squeezed);
        if computed.is_empty() {
            self.pairs.finish_rounds(*squeezed.last().unwrap()).unwrap();
            let terminal = self.pairs.final_values().unwrap();
            let address = terminal.values().iter().map(|(h, r)| *h * *r).sum();
            let columns = packed_columns(&self.words, &squeezed[1..]).unwrap();
            self.outputs = [address].into_iter().chain(columns).collect();
        }
        self.outputs
            .get(computed.len())
            .copied()
            .ok_or(Failure::Sink)
    }
}

/// The fake driver: device memory is one host arena at fake addresses, and each
/// launch runs its kernel's arithmetic there and is logged. It cannot wait.
#[derive(Default)]
struct Driver {
    arena: RefCell<Vec<F128>>,
    log: RefCell<Vec<&'static str>>,
}

fn start(region: Region) -> *const c_void {
    ptr::without_provenance(region.address)
}

fn bind(low: F128, high: F128, r: F128) -> F128 {
    low + r * (low + high)
}

fn pair_of(value: [u64; 2]) -> F128 {
    F128::from_raw(u128::from(value[1]) << 64 | u128::from(value[0]))
}

impl Driver {
    fn alloc(&self, values: &[F128]) -> Region {
        let mut arena = self.arena.borrow_mut();
        let address = BASE + arena.len() * size_of::<F128>();
        arena.extend_from_slice(values);
        Region {
            address,
            fields: values.len(),
            read_only: false,
        }
    }

    fn slot(at: *const c_void, index: usize) -> usize {
        (at.addr() - BASE) / size_of::<F128>() + index
    }

    fn get(&self, at: *const c_void, index: usize) -> F128 {
        self.arena.borrow()[Self::slot(at, index)]
    }

    fn set(&self, at: *const c_void, index: usize, value: F128) {
        self.arena.borrow_mut()[Self::slot(at, index)] = value;
    }

    /// Entry `index` of `width`-bit entries packed low first into fields.
    fn bits(&self, at: *const c_void, index: usize, width: usize) -> u64 {
        let per = 128 / width;
        (self.get(at, index / per).to_raw() >> (width * (index % per))) as u64
            & (u64::MAX >> (64 - width))
    }

    /// Entry `k` of column `c` as a round reads it from `source`.
    fn load(
        &self,
        source: *const c_void,
        c: usize,
        k: usize,
        raw: Option<(F128, F128, usize)>,
    ) -> F128 {
        let index = if raw.is_some() && (PAIRS..2 * PAIRS).contains(&c) {
            PAIRS * k
        } else {
            k
        };
        let value = self.get(source, index);
        match raw {
            Some((next, entry, row)) if c == 2 * PAIRS - 1 => {
                next * value + if k == row { entry } else { F128::zero() }
            }
            _ => value,
        }
    }

    fn raw(
        &self,
        raw: u32,
        next: [u64; 2],
        entry: [u64; 2],
        indices: *const c_void,
    ) -> Option<(F128, F128, usize)> {
        (raw != 0).then(|| {
            (
                pair_of(next),
                pair_of(entry),
                self.bits(indices, 0, 32) as usize,
            )
        })
    }

    /// `bytecode_scatter`, cycle by cycle, writing AoS `weights[row][0..4]`.
    fn scatter(&self, a: &ScatterArgs) {
        assert!(a.chunk_bits <= a.lo_bits);
        let (cycles, lo_bits) = (a.cycles as usize, a.lo_bits as usize);
        let (lo, hi) = (1 << lo_bits, cycles >> lo_bits);
        let eq = |w: usize, t: usize| {
            self.get(a.eq, w * lo + (t & (lo - 1)))
                * self.get(a.eq, 3 * lo + w * hi + (t >> lo_bits))
        };
        for t in 0..cycles {
            let row = self.bits(a.indices, t, 32) as usize;
            let previous = if t > 0 { eq(0, t - 1) } else { F128::zero() };
            for (p, w) in [eq(0, t), eq(1, t), eq(2, t), previous]
                .into_iter()
                .enumerate()
            {
                let sum = self.get(a.weights, PAIRS * row + p) + w;
                self.set(a.weights, PAIRS * row + p, sum);
            }
        }
        self.set(a.counter, 0, F128::zero());
    }

    /// `bytecode_round`, pair by pair.
    fn round(&self, a: &RoundArgs) {
        let round = a.round as usize;
        let raw = self.raw(a.raw, a.next, a.entry, a.indices);
        let r = (round > 0).then(|| self.get(a.bound[round - 1], 0));
        let selector = a.final_index as usize >> round;
        let mut sums = [F128::zero(); 3];
        for i in 0..a.pairs as usize {
            let mut ends = [[F128::zero(); COLUMNS]; 2];
            for c in 0..COLUMNS {
                let load = |k: usize| self.load(a.source[c], c, k, raw);
                for (e, end) in ends.iter_mut().enumerate() {
                    end[c] = match r {
                        Some(r) => bind(load(4 * i + 2 * e), load(4 * i + 2 * e + 1), r),
                        None => load(2 * i + e),
                    };
                    if r.is_some() {
                        self.set(a.target[c], 2 * i + e, end[c]);
                    }
                }
            }
            let [v0, v1] = ends;
            for p in 0..PAIRS {
                sums[0] += v0[p] * v0[PAIRS + p];
                sums[1] += v1[p] * v1[PAIRS + p];
                sums[2] += (v0[p] + v1[p]) * (v0[PAIRS + p] + v1[PAIRS + p]);
            }
            if i == selector >> 1 {
                let bound = (0..round).map(|j| {
                    let r = self.get(a.bound[j], 0);
                    if a.final_index >> j & 1 == 1 {
                        r
                    } else {
                        F128::one() + r
                    }
                });
                let factor = pair_of(a.kappa) * bound.product::<F128>();
                let valid = [v0[2 * PAIRS], v1[2 * PAIRS]];
                sums[selector & 1] += factor * valid[selector & 1];
                sums[2] += factor * (valid[0] + valid[1]);
            }
        }
        let c = self.get(a.coefficient, 0);
        let message = [sums[0], sums[2], sums[0] + sums[1] + sums[2]];
        for (k, value) in message.into_iter().enumerate() {
            self.set(a.out, k, c * value);
        }
    }

    /// `bytecode_terminal`: the columns at the bound point, then the claim.
    fn terminal(&self, a: &TerminalArgs) {
        let rounds = a.rounds as usize;
        let point: Vec<_> = (0..rounds).map(|j| self.get(a.bound[j], 0)).collect();
        let weights = equality(&point);
        assert_eq!(weights.len(), a.row_count as usize);
        for y in 0..SHEET_COLUMNS {
            let rows = weights.iter().enumerate();
            let set = rows.filter(|(k, _)| {
                self.bits(a.rows, ROW_WORDS * k + y / 64, 64) >> (y % 64) & 1 == 1
            });
            self.set(a.outputs, 1 + y, set.map(|(_, w)| *w).sum());
        }
        let raw = self.raw(a.raw, a.next, a.entry, a.indices);
        let r = point[rounds - 1];
        let load = |c: usize, k: usize| self.load(a.source[c], c, k, raw);
        let claim = (0..PAIRS)
            .map(|p| {
                bind(load(p, 0), load(p, 1), r) * bind(load(PAIRS + p, 0), load(PAIRS + p, 1), r)
            })
            .sum();
        self.set(a.outputs, 0, claim);
    }
}

impl Kernels for Driver {
    unsafe fn launch(&self, launch: Launch<'_>, _: Handle) -> Status {
        let name = match launch {
            Launch::Public(_) => unreachable!("dense fixture"),
            Launch::Clear { at, fields } => {
                (0..fields).for_each(|k| self.set(at, k, F128::zero()));
                "clear"
            }
            Launch::Scatter(args) => {
                self.scatter(args);
                "scatter"
            }
            Launch::Round(args) => {
                self.round(args);
                "round"
            }
            Launch::Terminal(args) => {
                self.terminal(args);
                "terminal"
            }
        };
        self.log.borrow_mut().push(name);
        SUCCESS
    }
}

/// A schedule step with draw `k` at field `k` of `draws`, the first `drawn` set,
/// leasing every region but `omitted`.
#[derive(Clone, Copy)]
struct Fake {
    index: usize,
    op: Op,
    draws: Region,
    drawn: usize,
    out: Region,
    omitted: Option<Region>,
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
            .then(|| super::field(start(self.draws), draw))
            .ok_or(Failure::UnsetValue)
    }

    fn input(&self, table: Region) -> Result<*const c_void, Failure> {
        (self.omitted != Some(table))
            .then(|| start(table))
            .ok_or(Failure::Sink)
    }

    fn destination(&self) -> (*mut c_void, Handle) {
        (start(self.out).cast_mut(), ptr::null_mut())
    }
}

/// `job`'s tables in `driver`'s arena, the written ones zeroed.
fn arena(driver: &Driver, job: &BytecodeJob) -> BytecodeRegions<Tagged<Region>> {
    let alloc = |_, len, values: Option<&[F128]>| {
        Ok::<_, Infallible>(driver.alloc(values.unwrap_or(&vec![F128::zero(); len])))
    };
    job.stage(alloc).unwrap()
}

/// The folded core on the fake driver: each round and output enqueues its
/// launches, then reads the destination.
struct Folded<'a> {
    driver: &'a Driver,
    core: BytecodeCore<'a, Region>,
    schedule: &'a Schedule,
    draws: Region,
    out: Region,
    outputs: Vec<F128>,
}

impl Folded<'_> {
    fn run(&self, index: usize, squeezed: &[F128], len: usize) -> Result<Vec<F128>, Failure> {
        for (k, &value) in squeezed.iter().enumerate() {
            self.driver.set(start(self.draws), k, value);
        }
        let step = Fake {
            index,
            op: self.schedule.ops()[index],
            draws: self.draws,
            drawn: squeezed.len(),
            out: self.out,
            omitted: None,
        };
        let (status, _) = self.core.enqueue(&step, self.driver)?;
        (status == SUCCESS).then_some(()).ok_or(Failure::Sink)?;
        Ok((0..len)
            .map(|k| self.driver.get(start(self.out), k))
            .collect())
    }
}

impl OpSink for Folded<'_> {
    fn round_message(
        &mut self,
        round: u32,
        inputs: ProducerInputs<'_>,
    ) -> Result<RoundMessage, Failure> {
        let index = self.core.job.plan().steps()[round as usize].0;
        let reply = self.run(index, inputs.recorded.squeezed, 3)?;
        Ok(RoundMessage {
            compressed: reply[..2].to_vec(),
            omitted: reply[2],
        })
    }

    fn computed_field(&mut self, slot: u32, inputs: ProducerInputs<'_>) -> Result<F128, Failure> {
        let (index, offset) = (self.core.job.plan().steps().iter())
            .find_map(|&(index, step)| match step {
                BytecodeStep::Output { slot: at } => Some((index, slot.checked_sub(at)? as usize)),
                BytecodeStep::Round { .. } => None,
            })
            .ok_or(Failure::Sink)?;
        if offset == 0 {
            self.outputs = self.run(index, inputs.recorded.squeezed, OUTPUTS)?;
        }
        self.outputs.get(offset).copied().ok_or(Failure::Sink)
    }
}

/// The launches a folded run enqueues, in order.
fn launches(plan: &BytecodePlan) -> Vec<&'static str> {
    (plan.steps().iter())
        .flat_map(|(_, step)| match step {
            BytecodeStep::Round { round: 0 } => ["clear", "scatter", "round"].as_slice(),
            BytecodeStep::Round { .. } => ["round"].as_slice(),
            BytecodeStep::Output { .. } => ["terminal"].as_slice(),
        })
        .copied()
        .collect()
}

/// Runs `job` through the folded core on the fake driver over `schedule` from
/// `transcript`, returning the run and the launches it enqueued.
fn folded(
    job: &BytecodeJob,
    schedule: &Schedule,
    transcript: &mut ProverState<LaneKeccak>,
) -> Result<(Run, Vec<&'static str>), ScheduleError> {
    let driver = Driver::default();
    let mut folded = Folded {
        driver: &driver,
        core: BytecodeCore::new(job, arena(&driver, job), schedule)?,
        schedule,
        draws: driver.alloc(&[F128::zero(); MAX_ROUNDS + 1]),
        out: driver.alloc(&[F128::zero(); OUTPUTS]),
        outputs: Vec::new(),
    };
    let run = run_host(schedule, transcript, &mut job.values(), &mut folded).unwrap();
    Ok((run, driver.log.take()))
}

/// The fake-driver run of the lowered schedule and the CPU model's run of the
/// recorder's schedule over one fixture.
struct Runs {
    job: BytecodeJob,
    host: Run,
    device: Run,
    launches: Vec<&'static str>,
}

fn runs(log_t: usize, log_k: usize, seed: u64) -> Runs {
    let schedule = self::schedule(log_k, Configuration::RV64I).schedule;
    let plan = BytecodePlan::new(&schedule, log_k).unwrap();
    let fixture = Fixture::new(Geometry::new(log_t, log_k).unwrap(), seed);
    let job = fixture.job(&plan);
    let mut host = fixture.host();
    let host = run_host(&schedule, &mut tape(), &mut job.values(), &mut host).unwrap();
    let (device, launches) = folded(&job, plan.lowered(), &mut tape()).unwrap();
    Runs {
        job,
        host,
        device,
        launches,
    }
}

// keep: (c) the plan accepts exactly the recorder's schedule, lowers its output absorbs to one message over the same slots, and refuses another address width
#[test]
fn bytecode_plan_is_value_independent() {
    for (log_k, configuration) in [
        (1, Configuration::RV64I),
        (5, Configuration::RV64I),
        (3, Configuration::from_mask(63).unwrap()),
    ] {
        let schedule = schedule(log_k, configuration).schedule;
        let plan = BytecodePlan::new(&schedule, log_k).unwrap();
        assert_eq!(plan.canonical(), &schedule);
        let (canonical, lowered) = (plan.canonical().ops(), plan.lowered().ops());
        assert_eq!(lowered[..lowered.len() - 1], canonical[..lowered.len() - 1]);
        assert_eq!(lowered.len() + OUTPUTS - 1, canonical.len());
        assert_eq!(plan.steps().len(), log_k + 1);
        assert!(BytecodePlan::new(&schedule, log_k + 1).is_err());
    }
}

// keep: (e) from one to six address variables and across trace lengths, the fake-driver run of the coalesced schedule equals the CPU pair-sum core's run of the recorder's schedule, transcript end state included, so every bank parity and the raw R_pc read in rounds 0 and 1 are covered
#[test]
fn folded_runs_match_the_cpu_pair_sums() {
    for (log_t, log_k, seed) in [(1, 1, 1), (3, 2, 2), (6, 3, 3), (5, 4, 4), (8, 6, 5)] {
        let runs = runs(log_t, log_k, seed);
        assert_eq!(runs.device, runs.host, "log T {log_t}, log K {log_k}");
        assert_eq!(runs.launches, launches(runs.job.plan()), "log K {log_k}");
    }
}

/// A driver that counts launches and touches no memory.
#[derive(Default)]
struct Tally {
    kernels: Cell<usize>,
    memsets: Cell<usize>,
}

impl Kernels for Tally {
    unsafe fn launch(&self, launch: Launch<'_>, _: Handle) -> Status {
        let count = match launch {
            Launch::Clear { .. } => &self.memsets,
            Launch::Public(_) | Launch::Scatter(_) | Launch::Round(_) | Launch::Terminal(_) => {
                &self.kernels
            }
        };
        count.set(count.get() + 1);
        SUCCESS
    }
}

// keep: (c) up to log K = 23 the lowered batch takes 2 log K + 2 interpreter and log K grind kernels, and the core enqueues log K + 2 producer kernels over its producer spans, under the 100-kernel chunk budget, plus one memset
#[test]
fn lowered_batch_fits_the_chunk_kernel_budget() {
    use super::super::compile::Step;
    use super::super::SchedulePlan;
    for log_k in [1, 3, 16, 23] {
        let plan = BytecodePlan::new(&schedule(log_k, Configuration::RV64I).schedule, log_k);
        let plan = plan.unwrap();
        let inputs = BytecodeInputs {
            geometry: Geometry::new(4, log_k).unwrap(),
            public: Vec::new(),
            indices: None,
            eq: Vec::new(),
            rows: Vec::new(),
            scalars: Scalars {
                entry: F128::one(),
                next: F128::one(),
                kappa: F128::one(),
                final_index: 0,
            },
        };
        let job = BytecodeJob::unfilled(plan.clone(), inputs);
        // Disjoint address ranges with no memory behind them.
        let mut address = BASE;
        let mut region = |fields: usize| {
            let region = Region {
                address,
                fields,
                read_only: false,
            };
            address += fields * size_of::<F128>();
            region
        };
        let tables = job.stage(|_, fields, _| Ok::<_, Infallible>(region(fields)));
        let core = BytecodeCore::new(&job, tables.unwrap(), plan.lowered()).unwrap();
        let (draws, out) = (region(MAX_ROUNDS + 1), region(OUTPUTS));
        let shape = &mut Shape::new(0, 1, Vec::new());
        let lowered = SchedulePlan::new(shape, plan.lowered().clone()).unwrap();
        let tally = Tally::default();
        let (mut interpret, mut grind) = (0, 0);
        for span in &lowered.spans {
            match span.step {
                Step::Interpret(_) => interpret += 1,
                Step::Grind(_) => grind += 1,
                Step::Produce { op, draws: drawn } => {
                    let step = Fake {
                        index: span.ops.start as usize,
                        op,
                        draws,
                        drawn,
                        out,
                        omitted: None,
                    };
                    assert_eq!(core.enqueue(&step, &tally).unwrap().0, SUCCESS);
                }
            }
        }
        let (producer, memsets) = (tally.kernels.get(), tally.memsets.get());
        assert_eq!(
            (interpret, grind, producer, memsets),
            (2 * log_k + 2, log_k, log_k + 2, 1),
            "log K {log_k}"
        );
        let kernels = interpret + grind + producer;
        assert!(kernels < 100, "log K {log_k}: {kernels} kernel launches");
    }
}

// keep: (e) the receipt replays on the recorder's uncoalesced schedule into the batch's wire and outputs, and replay fails at a tampered output
#[test]
fn folded_receipt_replays_and_rejects_tampering() {
    let runs = runs(6, 3, 7);
    let wire: Vec<_> = (runs.host.records.rounds.iter())
        .flat_map(|m| m.compressed.clone())
        .collect();
    let outputs = runs.host.records.computed.clone();
    let replayed = |outputs: &[F128]| {
        let (plan, values) = (runs.job.plan(), &mut runs.job.values());
        replay_bytecode(plan, &mut tape(), values, &runs.device, &wire, outputs)
    };
    let reduced = replayed(&outputs).unwrap().unwrap();
    let (proof, claims, points) = receipt(&runs.device, &reduced.point, true).unwrap();
    assert_eq!(proof.values.address_claim, outputs[0]);
    assert_eq!(claims.bytecode_read_address.columns, outputs[1..]);
    assert_eq!(points.bytecode_read_address.address_claim.len(), 3);
    let mut tampered = outputs;
    tampered[OUTPUTS - 1] += F128::one();
    assert!(replayed(&tampered).is_err());
}

/// `schedule` with `edit` applied to its ops, at the same slots and claim.
fn edited(schedule: &Schedule, edit: fn(&mut Vec<Op>)) -> Schedule {
    let (values, digests, nonces) = schedule.slot_counts();
    let mut ops = schedule.ops().to_vec();
    edit(&mut ops);
    let mut builder = Schedule::builder(values, digests, nonces);
    for op in ops {
        builder.push(op).unwrap();
    }
    builder.build(schedule.batch_claim()).unwrap()
}

// keep: (a) a schedule that draws the coefficient before absorbing the claim, or draws query indices after the outputs, keeps every producer op at its index, yet the plan and the core refuse it before any launch
#[test]
fn altered_schedules_are_refused_before_any_launch() {
    let log_k = 2;
    let plan = BytecodePlan::new(&schedule(log_k, Configuration::RV64I).schedule, log_k).unwrap();
    let job = Fixture::new(Geometry::new(4, log_k).unwrap(), 3).job(&plan);
    let swap: fn(&mut Vec<Op>) = |ops| ops.swap(0, 1);
    let draw: fn(&mut Vec<Op>) = |ops| {
        let (count, bits, into) = (1, 4, 0);
        ops.push(Op::SqueezeIndices { count, bits, into });
    };
    for edit in [swap, draw] {
        let canonical = edited(plan.canonical(), edit);
        assert!(BytecodePlan::new(&canonical, log_k).is_err());
        let lowered = edited(plan.lowered(), edit);
        for &(index, step) in plan.steps() {
            assert_eq!(plan.step_for(index, lowered.ops()[index]), Ok(step));
        }
        let driver = Driver::default();
        assert!(BytecodeCore::new(&job, arena(&driver, &job), &lowered).is_err());
        assert!(folded(&job, &lowered, &mut tape()).is_err());
        assert!(driver.log.borrow().is_empty());
    }
}

// keep: (e) in one arena, the core refuses job A with any one table staged for job B, B's tables with A's scalars, or a table in another role, while each job alone runs
#[test]
fn folded_core_refuses_cross_job_tables() {
    let (log_t, log_k) = (5, 3);
    let plan = BytecodePlan::new(&schedule(log_k, Configuration::RV64I).schedule, log_k).unwrap();
    let geometry = Geometry::new(log_t, log_k).unwrap();
    let [a, b] = [12, 13].map(|seed| Fixture::new(geometry, seed).job(&plan));
    let driver = Driver::default();
    let (ours, theirs) = (arena(&driver, &a), arena(&driver, &b));
    let refused = |tables| BytecodeCore::new(&a, tables, plan.lowered()).is_err();
    for role in 0..8 {
        let mut mixed = ours.into_array();
        mixed[role] = theirs.into_array()[role];
        assert!(refused(BytecodeRegions::from_array(mixed)), "role {role}");
    }
    assert!(refused(theirs));
    let swapped = BytecodeRegions {
        a: ours.b,
        b: ours.a,
        ..ours
    };
    assert!(refused(swapped));
    assert!(driver.log.borrow().is_empty());
    let [ran_a, ran_b] = [&a, &b].map(|job| folded(job, plan.lowered(), &mut tape()).unwrap().0);
    assert_ne!(ran_a.records.computed, ran_b.records.computed);
}

// keep: (e) the core refuses a mis-sized or read-only written table and aliased tables, a job refuses another plan's address width or a final index outside it, and a step must lease every table it reads
#[test]
fn folded_core_refuses_bad_tables_and_unleased_steps() {
    let (log_t, log_k) = (5, 3);
    let plan = BytecodePlan::new(&schedule(log_k, Configuration::RV64I).schedule, log_k).unwrap();
    let fixture = Fixture::new(Geometry::new(log_t, log_k).unwrap(), 9);
    let job = fixture.job(&plan);
    let driver = Driver::default();
    let tables = arena(&driver, &job);
    let refused = |tables| BytecodeCore::new(&job, tables, plan.lowered()).is_err();
    let retable = |tagged: Tagged<Region>, table| Tagged { table, ..tagged };
    let short = Region {
        fields: tables.b.table.fields - 1,
        ..tables.b.table
    };
    let sealed = Region {
        read_only: true,
        ..tables.weights.table
    };
    let b = retable(tables.b, short);
    assert!(refused(BytecodeRegions { b, ..tables }));
    let weights = retable(tables.weights, sealed);
    assert!(refused(BytecodeRegions { weights, ..tables }));
    let a = retable(tables.a, tables.b.table);
    assert!(refused(BytecodeRegions { a, ..tables }));
    let wider = BytecodePlan::new(
        &schedule(log_k + 1, Configuration::RV64I).schedule,
        log_k + 1,
    );
    let (inputs, claim) = (fixture.inputs.clone(), fixture.claim);
    assert!(BytecodeJob::assemble(wider.unwrap(), inputs.clone(), claim, None).is_err());
    let mut far = inputs;
    far.scalars.final_index = far.geometry.rows();
    assert!(BytecodeJob::assemble(plan.clone(), far, claim, None).is_err());

    let core = BytecodeCore::new(&job, tables, plan.lowered()).unwrap();
    let draws = driver.alloc(&[F128::one(); MAX_ROUNDS + 1]);
    let out = driver.alloc(&[F128::zero(); OUTPUTS]);
    let [(first, _), (second, _)] = [plan.steps()[0], plan.steps()[1]];
    let step = |index: usize, omitted: Option<Tagged<Region>>| Fake {
        index,
        op: plan.lowered().ops()[index],
        draws,
        drawn: log_k + 1,
        out,
        omitted: omitted.map(|tagged| tagged.table),
    };
    for (index, omitted) in [
        (first, tables.eq),
        (second, tables.a),
        (first, tables.indices),
    ] {
        let refused = core.enqueue(&step(index, Some(omitted)), &driver);
        assert_eq!(refused, Err(Failure::Sink), "op {index}");
    }
    assert!(driver.log.borrow().is_empty(), "no refused step launched");
    let pending = Fake {
        drawn: 1,
        ..step(second, None)
    };
    assert_eq!(core.enqueue(&pending, &driver), Err(Failure::UnsetValue));
}

// keep: (e) only `Geometry::new` builds a geometry, so every one it returns sizes its tables without overflow and declares without panicking
#[test]
fn geometry_bounds_every_dimension() {
    for (log_t, log_k) in [(0, 1), (41, 1), (1, 0), (1, MAX_ROUNDS)] {
        assert_eq!(
            Geometry::new(log_t, log_k),
            None,
            "log T {log_t}, log K {log_k}"
        );
    }
    for (log_t, log_k) in (1..=40).flat_map(|t| [(t, 1), (t, MAX_ROUNDS - 1)]) {
        let g = Geometry::new(log_t, log_k).unwrap();
        assert!(g.chunk_bits() <= g.lo_bits() && g.lo_bits() <= g.log_t());
        assert_eq!((g.log_t(), g.log_k(), g.rows()), (log_t, log_k, 1 << log_k));
        assert!(g.bytes() >= g.eq_fields() * size_of::<F128>());
        let _ = g.declare(&mut Shape::new(0, 1, Vec::new()), 0..=0, false);
    }
}

fn compact_fixture(
    log_k: usize,
) -> (
    Bytecode,
    MemoryBytecodeBatchSumchecks<F128>,
    MemoryBytecodeBatchInputClaims<F128>,
    MemoryBytecodeBatchChallenges<F128>,
) {
    use binary_jolt_isa::decode_instruction;
    use binary_jolt_verifier::public::routes::SHORT_VARIABLES;
    use binary_jolt_verifier::stages::memory::bytecode::{BytecodeReadAddress, BytecodeReadPoints};

    let log_t = 6;
    let configuration = Configuration::from_mask(63).unwrap();
    let layout = Layout::new_with_configuration(log_k, 20, 0, configuration).unwrap();
    let profile = configuration.source_profile();
    let base = 0x1_0000_1000;
    let instructions = [0xfff1_8293, 0x0231_8333]
        .into_iter()
        .enumerate()
        .map(|(i, word)| decode_instruction(word, base + (i * 4) as u64, false, &profile).unwrap())
        .collect::<Vec<_>>();
    let bytecode = Bytecode::preprocess(&instructions, &layout).unwrap();
    let point = |n, seed| (0..n).map(|i| field(seed + i as u64)).collect::<Vec<_>>();
    let points = BytecodeReadPoints::configured(
        configuration,
        &point(SHORT_VARIABLES, 1),
        point(configuration.log_register_count(), 101),
        point(log_t, 201),
        point(log_t, 301),
        point(log_t, 401),
    )
    .unwrap();
    let batch = MemoryBytecodeBatchSumchecks {
        bytecode_read_address: BytecodeReadAddress::new(
            base,
            log_k,
            points,
            base,
            base,
            configuration,
            bytecode.extent(),
        )
        .unwrap(),
    };
    let challenges = batch.draw_challenges(&mut tape()).unwrap();
    let claims = MemoryBytecodeBatchInputClaims {
        bytecode_read_address: BytecodeReadAddressInputClaims {
            exit: challenges.bytecode_read_address.exit.map(|_| F128::zero()),
            ..Default::default()
        },
    };
    (bytecode, batch, claims, challenges)
}

// keep: (b) record occupancy changes the claims and LUTs, while compact rows keep their lease.
#[cfg(not(feature = "cuda"))]
#[test]
fn compact_stream_reuses_rows_across_record_cuts() {
    use crate::device::expand::TraceOrigin;
    use crate::device::{Device, DeviceTelemetry, StreamInputs};
    use binary_jolt_verifier::claims::bytecode_read::FamilyOccupancy;
    use std::sync::Arc;

    for log_k in [6, 14, 18] {
        let (bytecode, mut batch, mut claims, _) = compact_fixture(log_k);
        let layout =
            Layout::new_with_configuration(log_k, 20, 0, bytecode.configuration()).unwrap();
        let origin = TraceOrigin::new(&layout, bytecode.rows());
        let cache = StreamInputs::new(bytecode.rows().into(), &origin);
        let mut shape = Shape::new(6, 1, Vec::new());
        let id = shape.table(2 << log_k, 0..=u32::MAX).unwrap();
        let bank = shape.table::<F128>(COLUMNS << (log_k - 1), 1..=1).unwrap();
        let ctx = Device::emulated(&shape).unwrap().begin().unwrap();
        let mut first = None;
        let mut transcript = tape();
        for advice in [true, false, true] {
            batch.bytecode_read_address =
                batch.bytecode_read_address.with_occupancy(FamilyOccupancy {
                    advice,
                    ..FamilyOccupancy::EMPTY
                });
            claims.bytecode_read_address.advice = advice.then_some(F128::zero());
            let draws = batch.draw_challenges(&mut transcript).unwrap();
            let job = BytecodeJob::new_resident(
                &batch,
                &claims,
                &draws,
                &bytecode,
                Some((&cache, &origin)),
            )
            .unwrap();
            assert_eq!(job.compact_public().is_some(), log_k >= 14);
            let Some(compact) = job.compact_public() else {
                continue;
            };
            let rows = &compact.rows.fields;
            let before = DeviceTelemetry::local();
            let lease = cache.fields(&ctx, id, rows.len(), rows).unwrap();
            let uploaded = DeviceTelemetry::local().since(before);
            assert_eq!(
                uploaded.h2d_bytes,
                if first.is_some() { 0 } else { 32 << log_k }
            );
            assert_eq!(uploaded.d2h_bytes, 0);
            let dynamic = ctx.reserve(bank, COLUMNS << (log_k - 1)).unwrap();
            let before = DeviceTelemetry::local();
            ctx.write_host(&dynamic, &compact.lut).unwrap();
            assert_eq!(DeviceTelemetry::local().since(before).h2d_bytes, 8709 * 16);
            let fresh =
                BytecodeJob::new_resident(&batch, &claims, &draws, &bytecode, None).unwrap();
            let reference = fresh.compact_public().unwrap();
            assert_eq!(rows, &reference.rows.fields);
            assert_eq!(compact.lut, reference.lut);
            assert_eq!(rows.len() * size_of::<F128>(), 32 << log_k);
            if let Some((prior, table, lut)) = &first {
                assert!(Arc::ptr_eq(prior, &compact.rows));
                assert_eq!(*table, lease.device());
                assert_ne!(lut, &compact.lut);
            } else {
                first = Some((
                    Arc::clone(&compact.rows),
                    lease.device(),
                    compact.lut.clone(),
                ));
            }
        }
        let mut changed = bytecode.rows().to_vec();
        changed[0].imm ^= 1;
        assert!(cache.origin(&layout, &changed).is_err());
    }
}

// keep: (c) the packed rows and lookup recipe reproduce the canonical public weights
#[test]
fn bytecode_compact_recipe_matches_canonical_weights() {
    let (bytecode, batch, claims, challenges) = compact_fixture(14);
    let job = BytecodeJob::new_resident(&batch, &claims, &challenges, &bytecode, None).unwrap();
    let rows = job.geometry().rows();
    let compact = job.compact_public().unwrap();
    let payload = &compact.rows.fields;
    let lut = &compact.lut;
    let lift = |map: usize, word: u64| {
        (0..8)
            .map(|byte| lut[map * 2048 + byte * 256 + ((word >> (8 * byte)) & 255) as usize])
            .fold(F128::zero(), |sum, value| sum + value)
    };
    let relation = &batch.bytecode_read_address;
    let challenges = &challenges.bytecode_read_address;
    let weights = relation.public_weights(challenges).unwrap();
    for index in [0, 1, 2, rows - 1] {
        let a = payload[2 * index].to_raw();
        let b = payload[2 * index + 1].to_raw();
        let (pc, imm, pc_imm, packed) = (a as u64, (a >> 64) as u64, b as u64, (b >> 64) as usize);
        let variant = packed & 127;
        let [rs1, rs2, rd] = [8, 14, 20].map(|shift| (packed >> shift) & 63);
        let hpc = lift(0, pc);
        let mut router = lift(2, pc.wrapping_add(4)) + lut[8708] * hpc;
        let (mut read, mut val) = (F128::zero(), F128::zero());
        if variant != 0 {
            router += lift(1, imm)
                + lift(3, pc_imm)
                + lut[8192 + variant]
                + lut[8704 + ((packed >> 26) & 3)];
            read = lut[8448 + rs1] + lut[8512 + rs2] + lut[8576 + rd];
            val = lut[8640 + rd] + lut[8320 + variant];
        }
        let expected = weights
            .row_parts(
                &bytecode.rows()[index],
                bytecode.pc_at_index(index).unwrap(),
            )
            .unwrap();
        assert_eq!([router, read, val, hpc], expected, "bytecode row {index}");
    }
}

#[cfg(feature = "cuda")]
mod device {
    use super::*;
    use crate::device::{Device, DeviceTable, ExpandedTrace};
    use binary_jolt_transcript::schedule::EndState;

    // keep: (e) both index sources match the CPU pair sums in one graph launch
    #[test]
    #[ignore = "device suite: cargo nextest run --run-ignored only -p binary-jolt-cuda (5090 rental)"]
    fn device_runs_match_the_cpu_pair_sums() {
        for (log_t, log_k, seed) in [
            (1, 1, 1),
            (5, 1, 21),
            (6, 3, 3),
            (8, 6, 5),
            (12, 9, 11),
            (16, 12, 13),
        ] {
            let schedule = schedule(log_k, Configuration::RV64I).schedule;
            let plan = BytecodePlan::new(&schedule, log_k).unwrap();
            let fixture = Fixture::new(Geometry::new(log_t, log_k).unwrap(), seed);
            let job = fixture.job(&plan);
            let host = run_host(
                &schedule,
                &mut tape(),
                &mut job.values(),
                &mut fixture.host(),
            );

            let mut shape = Shape::new(log_t as u32, 1, Vec::new());
            let layout = BytecodeLayout::declare(&mut shape, &plan, job.geometry(), 0..=0);
            let layout = layout.unwrap();
            let resident = (log_t >= 2).then(|| {
                let indices = shape.table::<u32>(job.geometry().cycles(), 1..=1).unwrap();
                let resident = BytecodeLayout::declare_resident(&mut shape, log_k, 1..=1).unwrap();
                (indices, resident)
            });
            let device = Device::new(0, &shape).unwrap();
            let ctx = device.begin().unwrap();
            let start = EndState::capture(&tape()).unwrap();
            let uploaded = layout.upload(&job, &ctx).unwrap();
            assert_eq!(uploaded.launches().unwrap(), 1);
            let run = uploaded.run(&start).unwrap();
            drop(uploaded);
            assert_eq!(run, host.unwrap(), "log T {log_t}, log K {log_k}");
            if let Some((index_id, layout)) = resident {
                let mut inputs = fixture.inputs.clone();
                let packed = inputs.indices.take().unwrap();
                inputs.rows.clear();
                let indices = packed
                    .iter()
                    .flat_map(|f| (0..4).map(move |i| (f.to_raw() >> (32 * i)) as u32))
                    .collect::<Vec<_>>();
                let index = DeviceTable::from_host(&ctx, index_id, &indices).unwrap();
                let trace = ExpandedTrace::from_tables(Vec::new(), index);
                let job = BytecodeJob::assemble(plan, inputs, fixture.claim, None).unwrap();
                let uploaded = layout
                    .upload_resident(&job, &ctx, &trace, &fixture.words, false)
                    .unwrap();
                assert_eq!(uploaded.launches().unwrap(), 1);
                assert_eq!(uploaded.run(&start).unwrap(), run);
            }
        }
        compact_resident_matches_dense();
    }

    fn compact_resident_matches_dense() {
        use binary_jolt_verifier::program::encode_bytecode;

        let (bytecode, batch, claims, challenges) = compact_fixture(14);
        let log_t = batch.bytecode_read_address.public_points().r_3.len();
        let log_k = bytecode.log_K();
        let indices = (0..1 << log_t).map(|i| i % 2).collect::<Vec<_>>();
        let dense = BytecodeJob::new(&batch, &claims, &challenges, &bytecode, &indices).unwrap();
        let compact =
            BytecodeJob::new_resident(&batch, &claims, &challenges, &bytecode, None).unwrap();
        assert!(compact.compact_public().is_some());
        let mut rows = vec![BitsRow::default(); 1 << log_k];
        encode_bytecode(&bytecode, &mut rows).unwrap();
        let mut shape = Shape::new(log_t as u32, 1, Vec::new());
        let dense_layout =
            BytecodeLayout::declare(&mut shape, dense.plan(), dense.geometry(), 0..=0).unwrap();
        let index = shape.table::<u32>(indices.len(), 1..=1).unwrap();
        let compact_layout = BytecodeLayout::declare_resident(&mut shape, log_k, 1..=1).unwrap();
        let ctx = Device::new(0, &shape).unwrap().begin().unwrap();
        let start = EndState::capture(&tape()).unwrap();
        let cpu_checked = dense_layout
            .upload(&dense, &ctx)
            .unwrap()
            .run(&start)
            .unwrap();
        let index = DeviceTable::from_host(&ctx, index, &indices).unwrap();
        let trace = ExpandedTrace::from_tables(Vec::new(), index);
        let staged = compact_layout
            .upload_resident(&compact, &ctx, &trace, &rows, false)
            .unwrap();
        assert_eq!(staged.launches().unwrap(), 1);
        assert_eq!(staged.run(&start).unwrap(), cpu_checked);
        assert!(staged.run(&start).is_err());
    }
}
