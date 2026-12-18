#![expect(clippy::unwrap_used, reason = "fixture failures fail the test")]

use std::cell::RefCell;

use super::rows::{packed_flags, RowCore, RowRegions, Seal};
use super::*;
use crate::device::bytes_of;
use binary_jolt_arith::{LaneValues, LANE_ROWS};
use binary_jolt_transcript::schedule::{
    extract, run_host, Channel, ClaimChannels, OpSink, ProducerInputs, RoundMessage, ValueRange,
};
use binary_jolt_verifier::stages::spartan::lane::{
    SpartanLaneBatchInputClaims, SpartanLaneBatchSumchecks,
};
use jolt_sumcheck::ClearSumcheckRecorder;
use jolt_transcript::{protocol_tag, TAG_BYTES};

type Tamper = (usize, fn(&mut Run));

const TAG: [u8; TAG_BYTES] = protocol_tag(b"folded spartan outer");

fn tape() -> ProverState<LaneKeccak> {
    ProverState::new_with_seed(&TAG.into(), &7u64, [0; 32])
}

fn field(seed: u64) -> F128 {
    let mix = |x: u64| x.wrapping_mul(0x9E37_79B9_7F4A_7C15).rotate_left(29) ^ x;
    F128::from_raw(u128::from(mix(seed)) << 64 | u128::from(mix(!seed)))
}

fn schedule(log_t: usize, placeholder: F128) -> Schedule {
    let batch = SpartanLaneBatchSumchecks::for_geometry(log_t).unwrap();
    let challenges = batch.draw_challenges(&mut tape()).unwrap();
    let inputs = SpartanLaneBatchInputClaims {
        spartan_outer: Default::default(),
    };
    let channels = ClaimChannels {
        inputs: Channel::Private,
        outputs: Channel::Public,
    };
    let degrees = batch.degree_schedule().unwrap();
    let recorder = ClearSumcheckRecorder::<F128>::new();
    extract(
        recorder,
        channels,
        &degrees,
        &[placeholder; OUTPUTS],
        |rec, tape| {
            batch
                .begin_batch(&inputs, &challenges, rec, tape)
                .map(|(head, _)| head)
        },
    )
    .unwrap()
}

/// The host model of the folded producer over dense columns, rows first.
struct Host {
    columns: [Vec<F128>; 3],
    tau: Vec<F128>,
    scalar: F128,
    outputs: Vec<F128>,
}

impl Host {
    fn bind(&mut self, r: F128) {
        for column in &mut self.columns {
            *column = column.chunks(2).map(|p| p[0] + r * (p[0] + p[1])).collect();
        }
    }
}

impl OpSink for Host {
    fn round_message(
        &mut self,
        round: u32,
        inputs: ProducerInputs<'_>,
    ) -> Result<RoundMessage, Failure> {
        let (j, squeezed) = (round as usize, inputs.recorded.squeezed);
        if let (Some(&r), true) = (squeezed.last(), j > 0) {
            self.bind(r);
            self.scalar *= F128::one() + self.tau[j - 1] + r;
        }
        let weights = equality(&self.tau[j + 1..]);
        let [a, b, c] = &self.columns;
        let mut reply = [F128::default(); 3];
        for (i, w) in weights.iter().enumerate() {
            let (x, y) = (2 * i, 2 * i + 1);
            reply[0] += *w * (a[x] * b[x] + c[x]);
            reply[1] += *w * (a[x] + a[y]) * (b[x] + b[y]);
            reply[2] += *w * (a[y] * b[y] + c[y]);
        }
        let [c0, c2, c3, c1] = message(reply, self.scalar, self.tau[j], squeezed[0]);
        Ok(RoundMessage {
            compressed: vec![c0, c2, c3],
            omitted: c1,
        })
    }

    fn computed_field(&mut self, _: u32, inputs: ProducerInputs<'_>) -> Result<F128, Failure> {
        if inputs.recorded.computed.is_empty() {
            self.bind(*inputs.recorded.squeezed.last().unwrap());
            self.outputs = self.columns.iter().rev().map(|column| column[0]).collect();
        }
        self.outputs.pop().ok_or(Failure::Sink)
    }
}

/// Lanes at `log_t`: every third cycle is irregular with a patch, and the others
/// carry words with each pair of row-0 flags in turn.
struct Lanes {
    words: Vec<[u64; 3]>,
    flags: Vec<u8>,
    patches: Vec<(usize, [Vec<F128>; 3])>,
}

impl Lanes {
    fn new(log_t: usize) -> Self {
        let (mut words, mut flags, mut patches) = (Vec::new(), Vec::new(), Vec::new());
        for c in 0..1u64 << log_t {
            let irregular = c % 3 == 2;
            words
                .push([1, 2, 3].map(|k| u64::from(!irregular) * field(c << 8 | k).to_raw() as u64));
            flags.push(if irregular { 4 } else { (c % 4) as u8 });
            if irregular {
                let rows =
                    [1, 2, 3].map(|k| (0..64).map(|i| field(c << 16 | k << 8 | i)).collect());
                patches.push((c as usize, rows));
            }
        }
        Self {
            words,
            flags,
            patches,
        }
    }

    /// Row `i` of lane `lane` (`A`, `B′`, `C″`) of cycle `c`.
    fn row(&self, c: usize, lane: usize, i: usize) -> F128 {
        if let Some((_, rows)) = self.patches.iter().find(|(cycle, _)| *cycle == c) {
            return rows[lane][i];
        }
        let theta = i == 0 && (self.flags[c] & lane as u8) != 0;
        F128::from_raw(u128::from((self.words[c][lane] >> i) & 1) | u128::from(theta) << 4)
    }
}

// keep: (c) the fake driver and dense host share the same comparison flag decoder
#[test]
fn comparison_flags_match_lane_values() {
    let lanes = Lanes::new(3);
    for (c, &flags) in lanes.flags.iter().enumerate() {
        if flags & 4 != 0 {
            continue;
        }
        let values = LaneValues::new(lanes.words[c], [0; 3], 0, flags & 1 != 0, flags & 2 != 0);
        for i in 0..LANE_ROWS {
            let actual = [0, 1, 2].map(|lane| lanes.row(c, lane, i));
            assert_eq!(actual, values.row(i).unwrap(), "flags {flags}, row {i}");
        }
    }
}

const BASE: usize = 1 << 20;

/// The fake driver: device memory is one host arena at fake addresses, and each
/// launch runs its kernel's arithmetic there and is logged. It cannot wait.
#[derive(Default)]
struct Driver {
    arena: RefCell<Vec<F128>>,
    log: RefCell<Vec<&'static str>>,
}

fn moments(sums: &mut [F128; 3], weight: F128, zero: [F128; 3], one: [F128; 3]) {
    sums[0] += weight * (zero[0] * zero[1] + zero[2]);
    sums[1] += weight * (zero[0] + one[0]) * (zero[1] + one[1]);
    sums[2] += weight * (one[0] * one[1] + one[2]);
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

    fn get(&self, at: *const c_void, index: usize) -> F128 {
        self.arena.borrow()[(at.addr() - BASE) / size_of::<F128>() + index]
    }

    fn set(&self, at: *const c_void, index: usize, value: F128) {
        self.arena.borrow_mut()[(at.addr() - BASE) / size_of::<F128>() + index] = value;
    }

    /// Entry `index` of `width`-bit entries packed low first into fields.
    fn bits(&self, at: *const c_void, index: usize, width: usize) -> u64 {
        let per = 128 / width;
        (self.get(at, index / per).to_raw() >> (width * (index % per))) as u64
            & (u64::MAX >> (64 - width))
    }

    fn weight(&self, eq: *const c_void, [lo, lo_bits, hi]: [usize; 3], i: usize) -> F128 {
        self.get(eq, lo + (i & ((1 << lo_bits) - 1))) * self.get(eq, hi + (i >> lo_bits))
    }

    fn partials(&self, at: *const c_void, sums: &[[F128; 3]]) {
        for (index, value) in sums.iter().flatten().enumerate() {
            self.set(at, index, *value);
        }
    }

    fn rows(&self, args: &RowArgs) {
        let (j, eq) = (args.round as usize, &args.eq);
        let window = [eq.lo_offset, u64::from(eq.lo_bits), eq.hi_offset].map(|v| v as usize);
        let bound: Vec<_> = args.bound[..j].iter().map(|&r| self.get(r, 0)).collect();
        let above: Vec<_> = (j + 1..6).map(|k| self.get(args.tau, k)).collect();
        let (low, high) = (equality(&bound), equality(&above));
        let blocks = args.blocks as usize;
        let mut sums = vec![[F128::default(); 3]; blocks + args.patch_blocks as usize];
        let mut add = |block: usize, c: usize, row: &dyn Fn(usize, usize) -> F128| {
            assert!(c >> eq.lo_bits < eq.hi_len as usize && eq.hi_offset + eq.hi_len <= eq.eq_len);
            let weight = self.weight(eq.eq, window, c);
            for (y, h) in high.iter().enumerate() {
                let end = |b: usize| -> [F128; 3] {
                    std::array::from_fn(|lane| {
                        let rows = (0..1 << j).map(|x| low[x] * row(lane, x + ((2 * y + b) << j)));
                        rows.sum()
                    })
                };
                moments(&mut sums[block], weight * *h, end(0), end(1));
            }
        };
        for c in 0..args.cycles as usize {
            let flag = self.bits(args.flags, c, 8);
            let words: Vec<_> = (0..3)
                .map(|lane| self.bits(args.words, 3 * c + lane, 64))
                .collect();
            let lanes = Lanes {
                words: vec![[words[0], words[1], words[2]]],
                flags: vec![flag as u8],
                patches: Vec::new(),
            };
            let regular = flag & 4 == 0;
            add(c / 256 % blocks, c, &|lane, i| {
                F128::from_raw(u128::from(regular)) * lanes.row(0, lane, i)
            });
        }
        for p in 0..args.patch_count as usize {
            let at = ROW_PATCH_FIELDS * p;
            let c = self.get(args.patches, at).to_raw() as usize;
            let block = blocks + p / 256 % args.patch_blocks as usize;
            add(block, c, &|lane, i| {
                self.get(args.patches, at + 1 + 64 * lane + i)
            });
        }
        self.partials(args.partials, &sums);
    }

    /// `binary_jolt_outer_decode`: each cycle's lanes at the full row point.
    fn decode(&self, args: &DecodeArgs) {
        let outputs = args.out.iter().filter(|out| !out.is_null()).count();
        assert!(args.cycle <= 1 && args.pairs << (args.cycle + 1) <= args.cycles);
        assert!(outputs == 0 || outputs == 3, "partial output set");
        let bound: Vec<_> = args.bound.iter().map(|&r| self.get(r, 0)).collect();
        let low = equality(&bound);
        let value = |c: usize| -> [F128; 3] {
            let flag = self.bits(args.flags, c, 8) as u8;
            if flag & 4 != 0 {
                let patch = (0..args.patch_count as usize)
                    .map(|p| ROW_PATCH_FIELDS * p)
                    .find(|&at| self.get(args.patches, at).to_raw() == c as u128);
                return std::array::from_fn(|lane| {
                    patch.map_or(F128::default(), |at| {
                        let row = |x: usize| self.get(args.patches, at + 1 + 64 * lane + x);
                        (0..64).map(|x| low[x] * row(x)).sum()
                    })
                });
            }
            let words = std::array::from_fn(|lane| self.bits(args.words, 3 * c + lane, 64));
            let lanes = Lanes {
                words: vec![words],
                flags: vec![flag],
                patches: Vec::new(),
            };
            std::array::from_fn(|lane| (0..64).map(|x| low[x] * lanes.row(0, lane, x)).sum())
        };
        let r = match args.cycle {
            0 => F128::default(),
            _ => self.get(args.challenge, 0),
        };
        let eq = &args.eq;
        let window = [eq.lo_offset, u64::from(eq.lo_bits), eq.hi_offset].map(|v| v as usize);
        let mut sums = vec![[F128::default(); 3]; args.blocks as usize];
        for i in 0..args.pairs as usize {
            let (zero, one) = if args.cycle == 0 {
                (value(2 * i), value(2 * i + 1))
            } else {
                let [v0, v1, v2, v3] = [0, 1, 2, 3].map(|k| value(4 * i + k));
                let bind = |low: F128, high: F128| low + r * (low + high);
                (
                    std::array::from_fn(|lane| bind(v0[lane], v1[lane])),
                    std::array::from_fn(|lane| bind(v2[lane], v3[lane])),
                )
            };
            for lane in (0..3).filter(|_| outputs == 3) {
                self.set(args.out[lane], 2 * i, zero[lane]);
                self.set(args.out[lane], 2 * i + 1, one[lane]);
            }
            let weight = self.weight(eq.eq, window, i);
            moments(&mut sums[i / 256 % args.blocks as usize], weight, zero, one);
        }
        self.partials(args.partials, &sums);
    }

    fn round(&self, args: &RoundArgs, zero_high: bool) {
        assert!(!zero_high || (args.fused == 1 && args.pairs == 1));
        let r = self.get(args.challenge, 0);
        let bind = |low: F128, high: F128| low + r * (low + high);
        let mut sums = vec![[F128::default(); 3]; args.blocks as usize];
        for i in 0..args.pairs as usize {
            let (mut zero, mut one) = ([F128::default(); 3], [F128::default(); 3]);
            for lane in 0..3 {
                let (from, to, at) = if args.fused == 0 {
                    (
                        args.a[lane],
                        args.a[lane],
                        [2 * i, 2 * i, 2 * i + 1, 2 * i + 1],
                    )
                } else {
                    (
                        args.a[lane],
                        args.b[lane],
                        [4 * i, 4 * i + 1, 4 * i + 2, 4 * i + 3],
                    )
                };
                let other = if args.fused == 0 { args.b[lane] } else { from };
                zero[lane] = bind(self.get(from, at[0]), self.get(other, at[1]));
                if !zero_high {
                    one[lane] = bind(self.get(from, at[2]), self.get(other, at[3]));
                }
                self.set(to, 2 * i, zero[lane]);
                self.set(to, 2 * i + 1, one[lane]);
            }
            let window = [args.lo_offset, u64::from(args.lo_bits), args.hi_offset];
            let weight = self.weight(args.eq, window.map(|v| v as usize), i);
            moments(&mut sums[i / 256 % args.blocks as usize], weight, zero, one);
        }
        self.partials(args.partials, &sums);
    }
}

impl Kernels for Driver {
    unsafe fn launch(&self, launch: Launch<'_>, _: Handle) -> Status {
        let name = match launch {
            Launch::Rows(args) => {
                self.rows(args);
                "rows"
            }
            Launch::Decode(args) => {
                self.decode(args);
                "decode"
            }
            Launch::Round { args, zero_high } => {
                self.round(args, zero_high);
                "round"
            }
            Launch::Message(args) => {
                let one = F128::one();
                let mut s = if args.reset == 0 {
                    self.get(args.scalar, 0)
                } else {
                    one
                };
                for k in 0..args.bound_count as usize {
                    s *= one
                        + self.get(args.tau, args.first_bound as usize + k)
                        + self.get(args.bound[k], 0);
                }
                self.set(args.scalar, 0, s);
                let reply = std::array::from_fn(|k| {
                    (0..args.blocks as usize)
                        .map(|b| self.get(args.partials, 3 * b + k))
                        .sum()
                });
                let tau = self.get(args.tau, args.coordinate as usize);
                let coefficient = self.get(args.coefficient, 0);
                for (k, c) in message(reply, s, tau, coefficient).into_iter().enumerate() {
                    self.set(args.out, k, c);
                }
                "message"
            }
            Launch::Terminal(args) => {
                let r = self.get(args.challenge, 0);
                for (lane, &table) in args.tables.iter().enumerate().take(args.lanes as usize) {
                    let (low, high) = (self.get(table, 0), self.get(table, 1));
                    self.set(args.reply, lane, low + r * (low + high));
                }
                "terminal"
            }
        };
        self.log.borrow_mut().push(name);
        SUCCESS
    }
}

impl Table for Region {
    fn region(self) -> Region {
        self
    }
}

impl Region {
    /// The address of field `index`.
    fn at(self, index: usize) -> *const c_void {
        ptr::without_provenance(self.address + index * size_of::<F128>())
    }

    fn start(self) -> *const c_void {
        self.at(0)
    }
}

impl Seal for Region {
    fn seal(self) -> Self {
        Self {
            read_only: true,
            ..self
        }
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
            .then(|| self.draws.at(draw))
            .ok_or(Failure::UnsetValue)
    }

    fn input(&self, table: Region) -> Result<*const c_void, Failure> {
        (self.omitted != Some(table))
            .then(|| table.start())
            .ok_or(Failure::Sink)
    }

    fn destination(&self) -> (*mut c_void, Handle) {
        (self.out.start().cast_mut(), ptr::null_mut())
    }
}

/// Admits `lanes`' flags and patches into `driver`'s arena.
fn admit(driver: &Driver, lanes: &Lanes) -> Result<RowPatches<Region>, ScheduleError> {
    RowPatches::admit(&lanes.flags, &lanes.patches, |flags, patches| {
        Ok([driver.alloc(&packed_flags(flags)), driver.alloc(patches)])
    })
}

/// The regions of a folded run at `tau` on `driver`: banks, `tau`, both
/// equality tables, scratch and the packed row inputs.
fn arena(
    driver: &Driver,
    plan: &OuterPlan,
    lanes: &Lanes,
    tau: &[F128],
) -> (OuterRegions, Vec<[usize; 4]>, RowRegions) {
    let zero = |fields: usize| driver.alloc(&vec![F128::default(); fields]);
    let bank = |fields: usize| driver.alloc(&vec![field(123); fields]);
    let [a, b] = bank_fields(lanes.words.len().ilog2() as usize).unwrap();
    let (eq, windows) = plan.cycle_equality(tau).unwrap();
    let (row_eq, window) = plan.row_equality(tau).unwrap();
    let pack = |values: Vec<u128>, width: usize| {
        let fields: Vec<_> = values
            .chunks(128 / width)
            .map(|chunk| F128::from_raw(chunk.iter().rev().fold(0, |acc, v| acc << width | v)))
            .collect();
        driver.alloc(&fields)
    };
    let outer = OuterRegions {
        a: [(); 3].map(|()| bank(a)),
        b: [(); 3].map(|()| bank(b)),
        tau: driver.alloc(tau),
        eq: driver.alloc(&eq),
        scratch: zero(SCRATCH_FIELDS),
    };
    let rows = RowRegions {
        words: pack(
            lanes.words.concat().into_iter().map(u128::from).collect(),
            64,
        ),
        patches: admit(driver, lanes).unwrap(),
        eq: driver.alloc(&row_eq),
        window,
    };
    (outer, windows, rows)
}

/// `FoldedOuter<FoldedOuterRows>` on the fake driver: each round and output
/// enqueues its launches through the folded cores, then reads the destination.
struct Folded<'a> {
    driver: &'a Driver,
    outer: OuterCore<'a, Region>,
    rows: RowCore<'a, Region>,
    schedule: &'a Schedule,
    draws: Region,
    out: Region,
    outputs: Vec<F128>,
}

impl Folded<'_> {
    fn run(&self, index: usize, squeezed: &[F128], len: usize) -> Result<Vec<F128>, Failure> {
        for (k, &value) in squeezed.iter().enumerate() {
            self.driver.set(self.draws.start(), k, value);
        }
        let step = Fake {
            index,
            op: self.schedule.ops()[index],
            draws: self.draws,
            drawn: squeezed.len(),
            out: self.out,
            omitted: None,
        };
        let enqueue = |step: Fake| self.rows.enqueue(&step, self.driver);
        let (status, _) = self.outer.enqueue(step, self.driver, enqueue)?;
        (status == SUCCESS).then_some(()).ok_or(Failure::Sink)?;
        Ok((0..len)
            .map(|k| self.driver.get(self.out.start(), k))
            .collect())
    }
}

impl OpSink for Folded<'_> {
    fn round_message(
        &mut self,
        round: u32,
        inputs: ProducerInputs<'_>,
    ) -> Result<RoundMessage, Failure> {
        let steps = self.outer.plan.steps().iter();
        let mut rounds = steps.filter(|(_, s)| !matches!(s, OuterStep::Terminal { .. }));
        let index = rounds.nth(round as usize).ok_or(Failure::Sink)?.0;
        let reply = self.run(index, inputs.recorded.squeezed, 4)?;
        Ok(RoundMessage {
            compressed: reply[..3].to_vec(),
            omitted: reply[3],
        })
    }

    fn computed_field(&mut self, slot: u32, inputs: ProducerInputs<'_>) -> Result<F128, Failure> {
        let (index, offset) = (self.outer.plan.steps().iter())
            .find_map(|&(index, step)| match step {
                OuterStep::Terminal {
                    slot: start, len, ..
                } => {
                    let offset = slot.checked_sub(start).filter(|&k| (k as usize) < len)?;
                    Some((index, offset as usize))
                }
                _ => None,
            })
            .ok_or(Failure::Sink)?;
        if offset == 0 {
            self.outputs = self.run(index, inputs.recorded.squeezed, OUTPUTS)?;
        }
        Ok(self.outputs[offset])
    }
}

// keep: (c) the folded plan is value-independent and covers every outer round
#[test]
fn outer_plan_is_value_independent() {
    for log_t in [1, 3, 6] {
        let primary = schedule(log_t, F128::one());
        assert_eq!(primary, schedule(log_t, F128::default()), "log_t {log_t}");
        let plan = OuterPlan::new(&primary, log_t).unwrap();
        let rows = plan
            .steps()
            .iter()
            .filter(|(_, s)| matches!(s, OuterStep::Row { .. }))
            .count();
        let cycles = plan
            .steps()
            .iter()
            .filter(|(_, s)| matches!(s, OuterStep::Cycle { .. }));
        let outputs: usize = plan
            .steps()
            .iter()
            .map(|(_, s)| match s {
                OuterStep::Terminal { len, .. } => *len,
                _ => 0,
            })
            .sum();
        assert_eq!(
            (rows, cycles.count(), outputs),
            (LANE_ROW_VARIABLES, log_t, OUTPUTS)
        );
        assert!(
            OuterPlan::new(&primary, log_t + 1).is_err(),
            "log_t {log_t}"
        );
    }
}

/// A folded run at `log_t` beside the dense host model's: the schedule, its plan
/// and values, the host run, the fake-driver run and the driver's launch log.
struct Runs {
    schedule: Schedule,
    plan: OuterPlan,
    values: Values,
    host: Run,
    device: Run,
    launches: Vec<&'static str>,
}

fn runs(log_t: usize, active_log_t: usize) -> Runs {
    let schedule = schedule(log_t, F128::default());
    let plan = OuterPlan::new(&schedule, log_t).unwrap();
    let n = LANE_ROW_VARIABLES + log_t;
    let tau: Vec<_> = (0..n as u64).map(field).collect();
    let lanes = Lanes::new(active_log_t);
    let columns = [0, 1, 2].map(|lane| {
        let mut column: Vec<_> = (0..1usize << (LANE_ROW_VARIABLES + active_log_t))
            .map(|x| lanes.row(x >> LANE_ROW_VARIABLES, lane, x % 64))
            .collect();
        column.resize(1 << n, F128::default());
        column
    });
    let weights = equality(&tau);
    let sum = (0..1 << n).map(|x| weights[x] * (columns[0][x] * columns[1][x] + columns[2][x]));
    let mut fields = vec![None; schedule.slot_counts().0 as usize];
    fields[schedule.batch_claim().unwrap().inputs.start as usize] = Some(sum.sum());
    let values = Values::new(fields, Vec::new());
    let mut host = Host {
        columns,
        tau: tau.clone(),
        scalar: F128::one(),
        outputs: Vec::new(),
    };
    let run = run_host(&schedule, &mut tape(), &mut values.clone(), &mut host).unwrap();
    let driver = Driver::default();
    let (outer, windows, rows) = arena(&driver, &plan, &lanes, &tau);
    let (outer, rows) =
        OuterCore::with_rows(&plan, outer, windows, rows, 1 << active_log_t).unwrap();
    let mut folded = Folded {
        driver: &driver,
        outer,
        rows,
        schedule: &schedule,
        draws: driver.alloc(&vec![F128::default(); n + 1]),
        out: driver.alloc(&[F128::default(); 4]),
        outputs: Vec::new(),
    };
    let device = run_host(&schedule, &mut tape(), &mut values.clone(), &mut folded).unwrap();
    let launches = driver.log.take();
    Runs {
        schedule,
        plan,
        values,
        host: run,
        device,
        launches,
    }
}

/// The launches a folded run enqueues, in order.
fn launches(plan: &OuterPlan) -> Vec<&'static str> {
    (plan.steps().iter())
        .flat_map(|(_, step)| match step {
            OuterStep::Row { .. } => ["rows", "message"].as_slice(),
            OuterStep::Cycle { cycle, .. } if *cycle < DECODED_CYCLES => {
                ["decode", "message"].as_slice()
            }
            OuterStep::Cycle { .. } => ["round", "message"].as_slice(),
            OuterStep::Terminal { .. } => ["terminal"].as_slice(),
        })
        .copied()
        .collect()
}

// keep: (e) from log T 1 to 6 the fake-driver run matches the dense host model, so either decoded round may write bank a and the terminal may read either bank
#[test]
fn folded_runs_match_the_host_model_at_every_bank_parity() {
    for log_t in 1..=6 {
        let runs = runs(log_t, log_t);
        assert_eq!(runs.device, runs.host, "log T {log_t}: fake-driver receipt");
        assert_eq!(runs.launches, launches(&runs.plan), "log T {log_t}");
    }
}

// keep: (d) an omitted zero suffix must preserve every logical round and terminal claim
#[test]
fn zero_suffix_folded_runs_match_the_dense_host_model() {
    for (log_t, active_log_t) in [(6, 2), (6, 5)] {
        let runs = runs(log_t, active_log_t);
        assert_eq!(runs.device, runs.host);
        assert_eq!(runs.launches, launches(&runs.plan));
    }
}

// keep: (a) the prefix must fit the logical schedule and match the admitted patches
#[test]
fn folded_runs_reject_invalid_prefixes() {
    let plan = OuterPlan::new(&schedule(3, F128::default()), 3).unwrap();
    let tau = vec![F128::one(); LANE_ROW_VARIABLES + 3];
    let driver = Driver::default();
    let (outer, windows, rows) = arena(&driver, &plan, &Lanes::new(2), &tau);
    for cycles in [0, 1, 2, 3, 6, 8, 16] {
        assert!(matches!(
            OuterCore::with_rows(&plan, outer, windows.clone(), rows, cycles),
            Err(ScheduleError::Op {
                op_index: 0,
                kind: Failure::TableShape,
            })
        ));
    }
}

// keep: (e) the fake-driver folded run of the six row rounds, the cycle rounds and the outputs matches the dense host model, enqueues only launches, and replay fails at the first tampered op
#[test]
fn folded_receipt_replays_and_rejects_tampering() {
    let Runs {
        schedule,
        plan,
        values,
        host: run,
        device,
        launches: log,
    } = runs(3, 3);
    assert_eq!(device, run, "fake-driver receipt");
    assert_eq!(log, launches(&plan), "only launches, in order");
    let tau: Vec<_> = (0..(LANE_ROW_VARIABLES + 3) as u64).map(field).collect();
    let wire: Vec<_> = run
        .records
        .rounds
        .iter()
        .flat_map(|m| m.compressed.clone())
        .collect();
    let outputs: [F128; OUTPUTS] = run.records.computed.clone().try_into().unwrap();
    let replayed = |run: &Run| {
        replay_outer(
            &plan,
            &schedule,
            &mut tape(),
            &mut values.clone(),
            run,
            (&wire, &outputs),
            &mut WireOutput::default(),
        )
    };

    let reduced = replayed(&run).unwrap().unwrap();
    let eq = tau
        .iter()
        .zip(&reduced.point)
        .map(|(t, r)| F128::one() + *t + *r)
        .product::<F128>();
    let [az, bz, cz] = outputs;
    assert_eq!(
        reduced.value,
        run.records.squeezed[0] * eq * (az * bz + cz),
        "output claim"
    );

    let op = |nth: usize, f: fn(&Op) -> usize| {
        let mut seen = 0;
        schedule
            .ops()
            .iter()
            .position(|op| {
                seen += f(op);
                seen > nth
            })
            .unwrap()
    };
    let round = op(7, |op| usize::from(matches!(op, Op::AbsorbRound { .. })));
    let row = op(2, |op| usize::from(matches!(op, Op::AbsorbRound { .. })));
    let draw = op(4, |op| match op {
        Op::Squeeze { into } => into.len as usize,
        _ => 0,
    });
    let computed = op(1, |op| match op {
        Op::Absorb {
            values,
            source: FieldSource::Computed,
            ..
        } => values.len as usize,
        _ => 0,
    });
    let cases: [Tamper; 5] = [
        (round, |run| {
            run.records.rounds[7].compressed[1] += F128::one();
        }),
        (row, |run| {
            run.records.rounds[2].compressed[0] += F128::one();
        }),
        (draw, |run| run.records.squeezed[4] += F128::one()),
        (computed, |run| run.records.computed[1] += F128::one()),
        (schedule.ops().len(), |run| run.end_state.lanes[0] ^= 1),
    ];
    for (expected, tamper) in cases {
        let mut tampered = run.clone();
        tamper(&mut tampered);
        assert_eq!(
            replayed(&tampered).unwrap_err().0.op_index,
            expected,
            "tampered op"
        );
    }
}

// keep: (e) a lowered op that differs from the plan's and a terminal absorb before the last draw are refused
#[test]
fn outer_plan_refuses_mismatched_ops_and_pending_draws() {
    let log_t = 3;
    let schedule = schedule(log_t, F128::default());
    let plan = OuterPlan::new(&schedule, log_t).unwrap();
    let ops = schedule.ops();
    let at = |want: fn(&OuterStep) -> bool| {
        plan.steps()
            .iter()
            .find_map(|(index, step)| want(step).then_some(*index))
            .unwrap()
    };
    let (row, cycle) = (
        at(|s| matches!(s, OuterStep::Row { .. })),
        at(|s| matches!(s, OuterStep::Cycle { .. })),
    );
    let terminal = at(|s| matches!(s, OuterStep::Terminal { .. }));
    let shorter = match ops[terminal] {
        Op::Absorb {
            channel,
            values,
            source,
        } => Op::Absorb {
            channel,
            values: ValueRange {
                start: values.start,
                len: values.len - 1,
            },
            source,
        },
        other => other,
    };
    assert!(plan.step_for(terminal, ops[terminal]).is_ok());
    for (index, op) in [(terminal, shorter), (cycle, ops[row])] {
        assert_eq!(plan.step_for(index, op), Err(Failure::TableShape));
    }
    assert_eq!(plan.step_for(ops.len(), ops[row]), Err(Failure::Sink));

    let draw = ops[..terminal]
        .iter()
        .rposition(|op| matches!(op, Op::Squeeze { .. }))
        .unwrap();
    let mut late = ops.to_vec();
    let squeeze = late.remove(draw);
    late.insert(terminal, squeeze);
    let (fields, digests, nonces) = schedule.slot_counts();
    let mut builder = Schedule::builder(fields, digests, nonces);
    for op in late {
        builder.push(op).unwrap();
    }
    let late = builder.build(schedule.batch_claim()).unwrap();
    assert!(matches!(
        OuterPlan::new(&late, log_t),
        Err(ScheduleError::Op {
            op_index,
            kind: Failure::TableShape,
        }) if op_index == terminal - 1
    ));
}

// keep: (e) windows that miss a round's pairs or leave the table, and aliased regions, are refused
#[test]
fn folded_outer_refuses_short_windows_and_aliased_regions() {
    let log_t = 3;
    let plan = OuterPlan::new(&schedule(log_t, F128::default()), log_t).unwrap();
    let tau: Vec<_> = (0..(LANE_ROW_VARIABLES + log_t) as u64)
        .map(field)
        .collect();
    let (table, windows) = plan.cycle_equality(&tau).unwrap();
    assert!(windows_fit(log_t, table.len(), &windows));
    assert!(!windows_fit(log_t, table.len() - 1, &windows));
    assert!(!windows_fit(log_t + 1, table.len(), &windows));
    // The first round weighs four pairs; one-field windows cover only pair 0.
    for (first, eq_len) in [
        ([0, 0, 1, 0], 2),
        ([0, 0, 1, 0], table.len()),
        ([usize::MAX, 1, 0, 1], usize::MAX),
        ([0, usize::MAX, 0, 2], usize::MAX),
        ([0, 64, 0, usize::MAX - 63], usize::MAX),
    ] {
        let mut short = windows.clone();
        short[0] = first;
        assert!(!windows_fit(log_t, eq_len, &short), "{first:?}");
    }

    let width = size_of::<F128>();
    let regions = |list: &[(usize, usize)]| {
        disjoint(list.iter().map(|&(address, fields)| Region {
            address,
            fields,
            read_only: false,
        }))
    };
    assert!(regions(&[(0, 4), (4 * width, 4), (64 * width, 1)]));
    for aliased in [
        [(0, 4), (0, 4)],
        [(0, 4), (3 * width, 2)],
        [(usize::MAX - width, 2), (0, 1)],
    ] {
        assert!(!regions(&aliased), "{aliased:?}");
    }
}

// keep: (e) short, misplaced or aliased row regions, a mismatched op and a missing draw are refused before any launch
#[test]
fn folded_rows_refuse_bad_regions_ops_and_draws() {
    let log_t = 3;
    let schedule = schedule(log_t, F128::default());
    let plan = OuterPlan::new(&schedule, log_t).unwrap();
    let tau: Vec<_> = (0..(LANE_ROW_VARIABLES + log_t) as u64)
        .map(field)
        .collect();
    let driver = Driver::default();
    let (outer, _, rows) = arena(&driver, &plan, &Lanes::new(log_t), &tau);
    let bad: [fn(&mut OuterRegions, &mut RowRegions); 7] = [
        |_, r| r.words.fields -= 1,
        |_, r| r.window[1] += 1,
        |o, _| o.a[1].fields -= 1,
        |o, _| o.scratch.fields -= 1,
        |o, r| r.words.address = o.b[2].address + size_of::<F128>(),
        |o, r| r.eq.address = o.scratch.address,
        |o, _| o.eq.fields -= 1,
    ];
    for (case, bad) in bad.iter().enumerate() {
        let (mut o, mut r) = (outer, rows);
        bad(&mut o, &mut r);
        assert!(RowCore::new(&plan, o, r).is_err(), "case {case}");
    }
    // A short flag or patch table, then patches admitted over twice the cycles.
    let lanes = Lanes::new(log_t);
    let short = [0, 1].map(|table| {
        RowPatches::admit(&lanes.flags, &lanes.patches, |flags, patches| {
            let mut tables = [driver.alloc(&packed_flags(flags)), driver.alloc(patches)];
            tables[table].fields -= 1;
            Ok(tables)
        })
    });
    for patches in short
        .into_iter()
        .chain([admit(&driver, &Lanes::new(log_t + 1))])
    {
        let bad = RowRegions {
            patches: patches.unwrap(),
            ..rows
        };
        assert!(RowCore::new(&plan, outer, bad).is_err(), "{bad:?}");
    }
    let core = RowCore::new(&plan, outer, rows).unwrap();
    let rounds: Vec<_> = (plan.steps().iter())
        .filter(|(_, step)| !matches!(step, OuterStep::Terminal { .. }))
        .map(|&(index, _)| index)
        .collect();
    let (ops, draws, out) = (
        schedule.ops(),
        driver.alloc(&[F128::default(); 16]),
        driver.alloc(&[F128::default(); 4]),
    );
    let step = |index: usize, round: usize, drawn: usize| Fake {
        index,
        op: ops[rounds[round]],
        draws,
        drawn,
        out,
        omitted: None,
    };
    for (fake, refusal) in [
        (step(rounds[2], 3, 9), Failure::TableShape),
        (step(rounds[8], 8, 9), Failure::TableShape),
        (step(ops.len(), 0, 9), Failure::Sink),
        (step(rounds[3], 3, 3), Failure::UnsetValue),
    ] {
        assert_eq!(core.enqueue(&fake, &driver).map(drop), Err(refusal));
    }
    assert!(driver.log.borrow().is_empty(), "no launch before a refusal");
}

// keep: (e) the staged flag bytes are the memory of the packed flag fields, sixteen to a field low first with a zero tail, so the device reads the table the host model packs
#[test]
fn staged_flag_bytes_are_the_packed_fields() {
    let flags: Vec<u8> = (0..37_u8).map(|k| k.wrapping_mul(29) & 7).collect();
    let packed = packed_flags(&flags);
    assert_eq!(packed.len(), flags.len().div_ceil(16));
    let memory = bytes_of(&packed);
    assert_eq!(&memory[..flags.len()], flags.as_slice());
    assert!(memory[flags.len()..].iter().all(|&byte| byte == 0));
}

// keep: (e) flags and patches that are not one patch per irregular cycle in increasing order are refused before any upload, so no core exists to launch over them
#[test]
fn row_patches_refuse_all_but_one_per_irregular_cycle() {
    // At `log_t = 3`, cycles 2 and 5 are irregular.
    let bad: [fn(&mut Lanes); 7] = [
        |l| l.patches[1].0 = 2,             // duplicate
        |l| l.patches.reverse(),            // decreasing
        |l| l.patches[1].0 = 8,             // out of range
        |l| l.patches.truncate(1),          // missing
        |l| l.patches[1].0 = 6,             // regular cycle
        |l| l.flags[2] |= 1,                // regular flag bit on an irregular cycle
        |l| l.patches[0].1[2].truncate(63), // short rows
    ];
    for (case, bad) in bad.iter().enumerate() {
        let (driver, mut lanes) = (Driver::default(), Lanes::new(3));
        bad(&mut lanes);
        let refused = admit(&driver, &lanes);
        assert!(
            matches!(
                refused,
                Err(ScheduleError::Op {
                    kind: Failure::TableShape,
                    ..
                })
            ),
            "case {case}: {refused:?}"
        );
        assert!(driver.arena.borrow().is_empty(), "case {case}: uploaded");
    }
}

// keep: (e) a second producer cannot take an admitted flag or patch table as a bank or scratch, which the same range unsealed could be
#[test]
fn folded_producers_refuse_to_write_admitted_patches() {
    let log_t = 3;
    let plan = OuterPlan::new(&schedule(log_t, F128::default()), log_t).unwrap();
    let tau: Vec<_> = (0..(LANE_ROW_VARIABLES + log_t) as u64)
        .map(field)
        .collect();
    let driver = Driver::default();
    // Another producer's handle over 2^8 cycles: its flags are long enough for
    // a bank here and its patches for a bank or the scratch.
    let [flags, patches] = admit(&driver, &Lanes::new(8)).unwrap().tables();
    let (outer, windows, rows) = arena(&driver, &plan, &Lanes::new(log_t), &tau);
    let build = |outer: OuterRegions| {
        [
            OuterCore::new(&plan, outer, windows.clone()).map(drop),
            RowCore::new(&plan, outer, rows).map(drop),
            OuterCore::with_rows(&plan, outer, windows.clone(), rows, 1 << log_t).map(drop),
        ]
    };
    // Slots 0..6 are the bank columns and slot 6 is the scratch.
    for (table, slots) in [(flags, 6), (patches, 7)] {
        for slot in 0..slots {
            let put = |table: Region| {
                let mut second = outer;
                let mut written: Vec<_> = (second.a.iter_mut())
                    .chain(&mut second.b)
                    .chain([&mut second.scratch])
                    .collect();
                *written[slot] = table;
                build(second)
            };
            for refused in put(table) {
                assert!(
                    matches!(
                        refused,
                        Err(ScheduleError::Op {
                            op_index: 0,
                            kind: Failure::TableShape,
                        })
                    ),
                    "slot {slot}: {refused:?}"
                );
            }
            let unsealed = Region {
                read_only: false,
                ..table
            };
            assert!(put(unsealed).iter().all(Result::is_ok), "slot {slot}");
        }
    }
    assert!(driver.log.borrow().is_empty(), "no launch before a refusal");
}

// keep: (e) on the fake driver, a row, cycle or terminal step missing the lease of any table it launches is refused before any launch
#[test]
fn folded_steps_refuse_an_unleased_table() {
    let log_t = 3;
    let schedule = schedule(log_t, F128::default());
    let plan = OuterPlan::new(&schedule, log_t).unwrap();
    let n = LANE_ROW_VARIABLES + log_t;
    let tau: Vec<_> = (0..n as u64).map(field).collect();
    let driver = Driver::default();
    let (outer, windows, rows) = arena(&driver, &plan, &Lanes::new(log_t), &tau);
    let cycle_core = OuterCore::new(&plan, outer, windows).unwrap();
    let row_core = RowCore::new(&plan, outer, rows).unwrap();
    let draws = driver.alloc(&vec![F128::default(); n + 1]);
    let out = driver.alloc(&[F128::default(); 4]);
    let run = |index: usize, omitted: Option<Region>| {
        let step = Fake {
            index,
            op: schedule.ops()[index],
            draws,
            drawn: n + 1,
            out,
            omitted,
        };
        let rows = |step: Fake| row_core.enqueue(&step, &driver);
        cycle_core.enqueue(step, &driver, rows).map(drop)
    };
    let [flags, patches] = rows.patches.tables();
    let decoded = [
        outer.tau,
        outer.eq,
        outer.scratch,
        rows.words,
        flags,
        patches,
    ];
    let banks: Vec<_> = outer.a.into_iter().chain(outer.b).collect();
    // No row round reads a bank; decoded round 1 writes `a`; fused round 2
    // reads `a` and writes `b`, which the terminal then reads.
    let launched = [
        (
            0,
            vec![
                outer.tau,
                outer.scratch,
                rows.words,
                flags,
                patches,
                rows.eq,
            ],
        ),
        (LANE_ROW_VARIABLES, decoded.to_vec()),
        (LANE_ROW_VARIABLES + 1, [&decoded[..], &outer.a].concat()),
        (
            LANE_ROW_VARIABLES + 2,
            [&banks[..], &[outer.tau, outer.eq, outer.scratch]].concat(),
        ),
        (n, outer.b.to_vec()),
    ];
    for (step, tables) in launched {
        let index = plan.steps()[step].0;
        driver.log.borrow_mut().clear();
        for table in tables {
            assert_eq!(
                run(index, Some(table)),
                Err(Failure::Sink),
                "op {index}: {table:?}"
            );
        }
        assert!(driver.log.borrow().is_empty(), "op {index}: launched");
        assert_eq!(run(index, None), Ok(()), "op {index}");
        assert!(!driver.log.borrow().is_empty(), "op {index}: no launch");
    }
}

#[cfg(feature = "cuda")]
mod leases {
    use super::*;
    use crate::device::schedule::{SchedulePlan, TailMode};
    use crate::device::{Device, Shape};
    use binary_jolt_transcript::schedule::EndState;

    /// A row producer that enqueues nothing.
    struct Idle;

    impl Producer for Idle {
        fn enqueue(&self, _: ProducerStep<'_>) -> Result<(i32, u8), Failure> {
            Ok((SUCCESS, DEGREE as u8))
        }
    }

    /// Forwards the steps from op `from` on, leasing only `inputs`.
    struct Forwarding<'a, P> {
        inner: &'a P,
        inputs: Vec<&'a DeviceTable<F128>>,
        from: usize,
    }

    impl<P: Producer> Producer for Forwarding<'_, P> {
        fn inputs(&self) -> &[&DeviceTable<F128>] {
            &self.inputs
        }

        fn enqueue(&self, step: ProducerStep<'_>) -> Result<(i32, u8), Failure> {
            if step.index() < self.from {
                Idle.enqueue(step)
            } else {
                self.inner.enqueue(step)
            }
        }
    }

    // keep: (e) a forwarded step whose leases omit a bank column is refused before its launch
    #[test]
    #[ignore = "device suite: cargo nextest run --run-ignored only -p binary-jolt-cuda (5090 rental)"]
    fn folded_outer_refuses_an_unleased_bank_column() {
        let log_t = 3;
        let schedule = schedule(log_t, F128::default());
        let plan = OuterPlan::new(&schedule, log_t).unwrap();
        let tau: Vec<_> = (0..(LANE_ROW_VARIABLES + log_t) as u64)
            .map(field)
            .collect();
        let (equality, windows) = plan.cycle_equality(&tau).unwrap();
        let mut fields = vec![None; schedule.slot_counts().0 as usize];
        fields[schedule.batch_claim().unwrap().inputs.start as usize] = Some(F128::default());
        let values = Values::new(fields, Vec::new());

        let mut shape = Shape::new(log_t as u32, 1, Vec::new());
        let mut contents = vec![vec![F128::default(); 1 << log_t]; 6];
        contents.extend([tau, equality, vec![F128::default(); SCRATCH_FIELDS]]);
        let ids: Vec<_> = contents
            .iter()
            .map(|values| shape.table::<F128>(values.len(), 0..=0).unwrap())
            .collect();
        let lowered = SchedulePlan::new(&mut shape, schedule).unwrap();
        let device = Device::new(0, &shape).unwrap();
        let ctx = device.begin().unwrap();
        let tables: Vec<_> = ids
            .into_iter()
            .zip(&contents)
            .map(|(id, values)| DeviceTable::from_host(&ctx, id, values).unwrap())
            .collect();
        let [a0, a1, a2, b0, b1, b2, tau, eq, scratch]: [DeviceTable<F128>; 9] =
            tables.try_into().unwrap();
        let banks = OuterTables {
            a: [&a0, &a1, &a2],
            b: [&b0, &b1, &b2],
            tau: &tau,
            eq: &eq,
            scratch: &scratch,
        };
        let folded = FoldedOuter::new(Idle, &plan, banks, windows, &[]).unwrap();
        let prepared = lowered.prepare(&ctx).unwrap();

        let first = |want: fn(&OuterStep) -> bool| {
            plan.steps()
                .iter()
                .find_map(|(index, step)| want(step).then_some(*index))
                .unwrap()
        };
        // The first fused cycle round reads `a` and writes `b`. With three
        // cycle rounds, the terminal reads bank `b`.
        for (from, omitted) in [
            (
                first(|s| matches!(s, OuterStep::Cycle { cycle, .. } if *cycle == DECODED_CYCLES)),
                &b2,
            ),
            (first(|s| matches!(s, OuterStep::Terminal { .. })), &b0),
        ] {
            let run = |omit: Option<&DeviceTable<F128>>| {
                let inputs = folded
                    .inputs()
                    .iter()
                    .copied()
                    .filter(|&table| !omit.is_some_and(|omit| ptr::eq(omit, table)))
                    .collect();
                let producer = Forwarding {
                    inner: &folded,
                    inputs,
                    from,
                };
                prepared.run(&EndState::default(), &values, &producer, TailMode::PerRound)
            };
            let leased = run(None);
            assert!(leased.is_ok(), "op {from}: {leased:?}");
            let refused = run(Some(omitted));
            assert!(
                matches!(
                    refused,
                    Err(ScheduleError::Op { op_index, kind: Failure::Sink }) if op_index == from
                ),
                "op {from}: {refused:?}"
            );
        }
    }
}

// keep: (d) the folded native message uses the batch point after any idle head, with the recorder applying its coefficient once
#[test]
fn mixed_outer_matches_cpu_lane_with_long_and_short_comparison() {
    use binary_jolt_arith::integer::MOpcode;
    use binary_jolt_kernels::outer::lane_rows::OuterLaneRowsCore;
    use binary_jolt_prover::bitz::{piop::Witness, sparse::fixture_members};
    use binary_jolt_prover::recorder::ClaimRecorder;
    use binary_jolt_prover::stages::hosted::HostedRecorder;
    use binary_jolt_verifier::bitz::{
        piop::IntegerLayout,
        sparse::{SparseGeometry, SparsePrologue},
    };
    use jolt_poly::UnivariatePoly;
    use jolt_sumcheck::{ProveRounds, SumcheckRecorder};

    let mut witness = Witness::default();
    let opcode = MOpcode::DIVU;
    witness.records[opcode as usize] = [(91, 7), (17, 0), (99, 11)]
        .map(|(x, y)| opcode.encode(x, y))
        .to_vec();
    let layout = IntegerLayout::new(&witness.counts()).unwrap();
    let geometry = SparseGeometry::new(&layout, 0, None).unwrap();
    for log_t in [3, 9] {
        let mut transcript = tape();
        let prologue =
            SparsePrologue::draw(&layout, &geometry, std::iter::empty(), &mut transcript).unwrap();
        let members = fixture_members(&prologue, &witness).unwrap();
        assert_eq!(members.len(), 1);
        let rounds = LANE_ROW_VARIABLES + log_t;
        let tau: Vec<_> = (0..rounds as u64).map(field).collect();
        let batch = SpartanLaneBatchSumchecks::new(log_t, tau.clone()).unwrap();
        let challenges = batch.draw_challenges(&mut transcript).unwrap();
        let inputs = SpartanLaneBatchInputClaims {
            spartan_outer: Default::default(),
        };
        let mut recorder = HostedRecorder::new(ClaimRecorder::default(), members);
        let (head, _) = batch
            .begin_batch(&inputs, &challenges, &mut recorder, &mut transcript)
            .unwrap();
        recorder.schedule(&head, &mut transcript).unwrap();

        let schedule = schedule(log_t, F128::default());
        let plan = OuterPlan::new(&schedule, log_t).unwrap();
        let driver = Driver::default();
        let lanes = Lanes {
            words: (0..1_u64 << log_t)
                .map(|i| {
                    let [a, b] = [2 * i, 2 * i + 1].map(|j| field(j).to_raw() as u64);
                    [a, b, a & b]
                })
                .collect(),
            flags: vec![0; 1 << log_t],
            patches: Vec::new(),
        };
        let (outer, windows, rows) = arena(&driver, &plan, &lanes, &tau);
        let (outer, rows) = OuterCore::with_rows(&plan, outer, windows, rows, 1 << log_t).unwrap();
        let folded = Folded {
            driver: &driver,
            outer,
            rows,
            schedule: &schedule,
            draws: driver.alloc(&vec![F128::default(); rounds + 1]),
            out: driver.alloc(&[F128::default(); 4]),
            outputs: Vec::new(),
        };
        let mut cpu =
            OuterLaneRowsCore::from_words(lanes.words, lanes.flags, lanes.patches, &tau).unwrap();
        let mut draws = vec![F128::one()];
        let mut claim = F128::default();
        let mut bind = None;
        let coefficient = head.members[0].coefficient;
        for round in 0..rounds {
            let raw = folded.run(plan.steps()[round].0, &draws, 4).unwrap();
            let message = hosted::polynomial(raw.try_into().unwrap());
            let expected = cpu.prove_round(bind, round, claim).unwrap();
            assert_eq!(message.coefficients(), expected.coefficients());
            let combined = UnivariatePoly::new(
                message
                    .coefficients()
                    .iter()
                    .map(|&c| coefficient * c)
                    .collect(),
            );
            let challenge = recorder
                .absorb_round(&combined, DEGREE, &mut transcript)
                .unwrap();
            draws.push(challenge);
            claim = message.evaluate(challenge);
            bind = Some(challenge);
        }
        cpu.finish_rounds(bind.unwrap()).unwrap();
        let outputs = cpu.final_values().unwrap();
        for &(index, step) in &plan.steps()[rounds..] {
            if let OuterStep::Terminal { first, len, .. } = step {
                assert_eq!(
                    folded.run(index, &draws, len).unwrap(),
                    outputs[first..first + len]
                );
            }
        }
        let (recorded, outcomes) = recorder
            .finish_hosted(&outputs, None, &mut transcript)
            .unwrap();
        assert_eq!(recorded.proof.round_polynomials.len(), rounds.max(14));
        assert_eq!(outcomes[0].point.len(), 14);
        assert_eq!(outcomes[0].output_claims.len(), 7);
    }
}
