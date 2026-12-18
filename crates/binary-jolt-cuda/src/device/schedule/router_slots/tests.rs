#![expect(clippy::unwrap_used, reason = "fixture failures fail the test")]

use std::cell::RefCell;
use std::sync::Arc;

use binary_jolt_arith::bytecode::BytecodeRow;
use binary_jolt_arith::{Addon, Configuration, CycleFacts, Layout};
use binary_jolt_kernels::router::shape::RouterShapeRequest;
use binary_jolt_kernels::router::short::RouterShortCore;
use binary_jolt_kernels::source::layout::TraceLayout;
use binary_jolt_pcs::backend::CheckedCommitShape;
use binary_jolt_prover::key::StaticBytecode;
use binary_jolt_prover::plane::{BinaryJoltWitness, WitnessTraceRef};
use binary_jolt_prover::state::BinaryProofState;
use binary_jolt_prover::test_programs::{program_words_fixture_with_facts, Program};
use binary_jolt_transcript::schedule::{
    extract, replay, run_host, BatchClaim, Channel, ClaimChannels, OpSink, ProducerInputs,
    RoundEncoding, RoundMessage, Run, ValueRange, Values,
};
use binary_jolt_transcript::LaneKeccak;
use binary_jolt_verifier::commitment::BitsGeometry;
use binary_jolt_verifier::ids::Router;
use binary_jolt_verifier::program::ProgramMode;
use binary_jolt_verifier::public::routes::RouteTensors;
use binary_jolt_verifier::stages::router::slots::{
    RouterShortLaneInputClaims, RouterSlotsBatchInputClaims, RouterSlotsBatchSumchecks,
};
use binary_jolt_verifier::whir::params::{ParameterSet, TraceOpening};
use binary_jolt_verifier::whir::WhirBits;
use jolt_field::One;
use jolt_poly::UnivariatePoly;
use jolt_sumcheck::{ClearSumcheckRecorder, ProveRounds};
use jolt_transcript::{protocol_tag, ProverState, TAG_BYTES};

use super::super::compile::{Step, FIELDS};
use super::program::{
    warp_only, Addresses, Pass, COMMITTED_BITS, MAX_TRACE_WORDS, NEXT_PC, ROW_DIGITS,
};
use super::*;
use crate::device::ffi::SUCCESS;
use crate::device::{fits, DEVICE_BYTES};

type Tamper = (usize, fn(&mut Run));

const TAG: [u8; TAG_BYTES] = protocol_tag(b"router slots device");
const LOG_T: u8 = 10;
const BASE: usize = 1 << 20;

fn tape() -> ProverState<LaneKeccak> {
    ProverState::new_with_seed(&TAG.into(), &7u64, [0; 32])
}

fn field(seed: u64) -> F128 {
    let mix = |x: u64| x.wrapping_mul(0x9E37_79B9_7F4A_7C15).rotate_left(29) ^ x;
    F128::from_raw(u128::from(mix(seed)) << 64 | u128::from(mix(!seed)))
}

/// Builds the fold program of some shapes over a case's trace.
type Rebuild = Box<dyn Fn(&[RouterShape]) -> Result<FoldProgram, Unsupported>>;

/// A fixture trace (with one PAD row under AP), its CPU folds and schedule,
/// and the expanded words, bytecode index and committed rows.
struct Case {
    shapes: Arc<[RouterShape]>,
    folds: Vec<Vec<F128>>,
    weights: Vec<F128>,
    r_1: Vec<F128>,
    schedule: Schedule,
    program: FoldProgram,
    layout: Layout,
    bytecode: Vec<BytecodeRow>,
    exit: bool,
    words: Vec<Vec<u64>>,
    index: Vec<u32>,
    rows: Vec<u64>,
    rebuild: Rebuild,
}

fn case(configuration: Configuration) -> Case {
    case_for(configuration, Program::ByteCopy)
}

fn case_for(configuration: Configuration, program: Program) -> Case {
    let mode = ProgramMode::Committed;
    let (_, _, mut witness, mut facts) = program_words_fixture_with_facts::<WhirBits>(
        program,
        LOG_T,
        program.words(),
        3,
        mode,
        configuration,
    );
    if configuration.ap() {
        let bytecode = (**witness.bytecode()).clone().with_continuations().unwrap();
        let pad_pc = bytecode.pad_pc().unwrap();
        let [.., penultimate, last] = facts.as_mut_slice() else {
            unreachable!("the fixture has at least two cycles");
        };
        penultimate.next_pc = pad_pc;
        *last = CycleFacts {
            bytecode_index: bytecode.pad_index().unwrap() as u32,
            next_pc: pad_pc,
            ..CycleFacts::default()
        };
        let layout = Layout::new_with_configuration(
            bytecode.log_K(),
            witness.layout().log_K_ram(),
            witness.layout().lowest_address(),
            configuration,
        )
        .unwrap();
        witness = BinaryJoltWitness::from_facts(
            layout,
            StaticBytecode::new(Arc::new(bytecode)).unwrap(),
            &facts,
            witness.initial_ram().to_vec(),
        )
        .unwrap();
    }
    let WitnessTraceRef::Narrow(trace) = witness.trace() else {
        unreachable!("every fixture layout fits 64-bit digits")
    };
    let mut state = BinaryProofState::for_witness(trace).unwrap();
    let (layout, cycles) = (witness.layout(), witness.cycle_count());
    let bytecode = witness.bytecode().rows();
    let mut words: Vec<_> = (0..MAX_TRACE_WORDS)
        .map(|_| Vec::with_capacity(cycles))
        .collect();
    let mut index = Vec::with_capacity(cycles);
    {
        let reader = state.cycle_reader(trace.plane_view()).unwrap();
        for cycle in 0..cycles {
            let parts = reader.parts(cycle).unwrap();
            let base = parts.base;
            let row = [
                base.rs1_value,
                base.rs2_value,
                base.rd_pre_value,
                base.ram_read_value,
                base.next_pc,
                parts.sources.inc,
                base.prev_address,
                base.prev_ft2,
            ];
            for (column, word) in words.iter_mut().zip(row) {
                column.push(word);
            }
            let fetched = bytecode.iter().position(|row| ptr::eq(row, parts.fetched));
            index.push(fetched.unwrap() as u32);
        }
    }
    let r_1: Vec<F128> = (0..u64::from(LOG_T)).map(|k| field(k + 10)).collect();
    let routes = Arc::new(RouteTensors::lane(layout, false).unwrap());
    let batch =
        RouterSlotsBatchSumchecks::new((0..6).map(field).collect(), r_1.clone(), routes, layout)
            .unwrap();
    let lane = &batch.router_short;
    let weights = lane
        .weights(field(20), field(21))
        .unwrap()
        .columns()
        .unwrap();
    state.share_fold(trace.plane_view(), &r_1).unwrap();
    let folds = state.take_fold(&r_1).unwrap().folds;
    if configuration.ap() {
        // ByteCopy executes no conditional branches. The last cycle's PAD
        // row contributes eq(r_1, cycles - 1) at each set bit of its two PCs.
        let row = &bytecode[*index.last().unwrap() as usize];
        let weight: F128 = r_1.iter().copied().product();
        let branch = &folds[Router::Branch.index()];
        assert_ne!(weight, F128::default());
        assert!(row.exit);
        assert_eq!(
            branch
                .iter()
                .filter(|&&value| value != F128::default())
                .count(),
            (row.fall_through_pc.count_ones() + row.pc_plus_imm.count_ones()) as usize
        );
        assert!(branch
            .iter()
            .all(|&value| value == F128::default() || value == weight));
    }
    let shapes = state.router_shapes();
    let columns = TraceLayout::new(layout);
    let program = FoldProgram::new(&shapes, &columns, &**trace.view(), bytecode).unwrap();
    let challenges = batch.draw_challenges(&mut tape()).unwrap();
    let inputs = RouterSlotsBatchInputClaims {
        router_short: RouterShortLaneInputClaims {
            az: F128::default(),
            bz: F128::default(),
            cz: F128::default(),
        },
    };
    let channels = ClaimChannels {
        inputs: Channel::Private,
        outputs: Channel::Public,
    };
    let degrees = batch.degree_schedule().unwrap();
    let recorder = ClearSumcheckRecorder::<F128>::new();
    let outputs = [F128::default(); SHAPES];
    let schedule = extract(recorder, channels, &degrees, &outputs, |rec, tape| {
        batch
            .begin_batch(&inputs, &challenges, rec, tape)
            .map(|(head, _)| head)
    })
    .unwrap();
    let rows = witness.bits().as_flattened().to_vec();
    let (layout, bytecode) = (layout.clone(), bytecode.to_vec());
    let rebuild = move |shapes: &[RouterShape]| {
        let WitnessTraceRef::Narrow(trace) = witness.trace() else {
            unreachable!("every fixture layout fits 64-bit digits")
        };
        let columns = TraceLayout::new(witness.layout());
        FoldProgram::new(shapes, &columns, &**trace.view(), witness.bytecode().rows())
    };
    Case {
        shapes,
        folds,
        weights,
        r_1,
        schedule,
        program,
        layout,
        bytecode,
        exit: configuration.ap(),
        words,
        index,
        rows,
        rebuild: Box::new(rebuild),
    }
}

/// `shape` with `edit` applied to its request; the route keeps the entries
/// whose selector the edited factors still reach.
fn reshaped(shape: &RouterShape, edit: impl FnOnce(&mut RouterShapeRequest)) -> RouterShape {
    let mut request = RouterShapeRequest {
        slots: shape.slots(),
        sources: shape.sources().to_vec(),
        factors: shape.factors().to_vec(),
        word_slots: shape.word_slots().to_vec(),
        log_outputs: shape.log_outputs(),
        route: shape.route().to_vec(),
    };
    edit(&mut request);
    let selectors = 1 << request.factors.iter().map(|f| f.slots.len()).sum::<usize>();
    request.route.retain(|entry| entry.selector < selectors);
    RouterShape::new(request).unwrap()
}

/// The CPU prover's batch: `RouterShortCore` weighted by its batch coefficient.
struct Host {
    core: RouterShortCore,
    coefficient_slot: u32,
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
        let bind = (round > 0).then(|| *squeezed.last().unwrap());
        if let (Some(r), Some(poly)) = (bind, &self.last) {
            self.claim = poly.evaluate(r);
        }
        let poly = (self.core)
            .prove_round(bind, round as usize, self.claim)
            .map_err(|_| Failure::Sink)?;
        let coefficient = inputs.values.read_field(self.coefficient_slot)?;
        let [c0, c1, c2] = [0, 1, 2].map(|k| coefficient * poly.coefficients()[k]);
        self.last = Some(poly);
        Ok(RoundMessage {
            compressed: vec![c0, c2],
            omitted: c1,
        })
    }

    fn computed_field(&mut self, _: u32, inputs: ProducerInputs<'_>) -> Result<F128, Failure> {
        if inputs.recorded.computed.is_empty() {
            let r = *inputs.recorded.squeezed.last().unwrap();
            self.core.finish_rounds(r).map_err(|_| Failure::Sink)?;
            let values = self.core.final_values().map_err(|_| Failure::Sink)?;
            self.outputs = values.iter().rev().map(|&(fold, _)| fold).collect();
        }
        self.outputs.pop().ok_or(Failure::Sink)
    }
}

/// The host run of `case`, its trusted values and its finished model.
fn host_run(case: &Case) -> (Run, Values, Host) {
    let core =
        RouterShortCore::with_output_weights(&case.shapes, &case.weights, case.folds.clone())
            .unwrap();
    let claim = core.input_claim();
    let mut fields = vec![None; case.schedule.slot_counts().0 as usize];
    fields[case.schedule.batch_claim().unwrap().inputs.start as usize] = Some(claim);
    let values = Values::new(fields, Vec::new());
    let mut host = Host {
        core,
        coefficient_slot: case.schedule.batch_claim().unwrap().coefficients.start,
        claim,
        last: None,
        outputs: Vec::new(),
    };
    let run = run_host(&case.schedule, &mut tape(), &mut values.clone(), &mut host).unwrap();
    (run, values, host)
}

fn at(region: Region, index: usize) -> *const c_void {
    ptr::without_provenance(region.address + index * size_of::<F128>())
}

/// The fake driver: device memory is one host arena of words at fake
/// addresses, and each launch runs its kernel's arithmetic there and is logged.
#[derive(Default)]
struct Driver {
    arena: RefCell<Vec<u64>>,
    log: RefCell<Vec<&'static str>>,
}

impl Driver {
    fn words(&self, words: &[u64]) -> *const c_void {
        let mut arena = self.arena.borrow_mut();
        let address = BASE + arena.len() * size_of::<u64>();
        arena.extend(words);
        let len = arena.len().next_multiple_of(2);
        arena.resize(len, 0);
        ptr::without_provenance(address)
    }

    fn alloc(&self, values: &[F128]) -> Region {
        let raw = values.iter().map(|value| value.to_raw());
        let words: Vec<_> = raw
            .flat_map(|raw| [raw as u64, (raw >> 64) as u64])
            .collect();
        Region {
            address: self.words(&words).addr(),
            fields: values.len(),
            read_only: false,
        }
    }

    fn word(&self, at: *const c_void, index: usize) -> u64 {
        self.arena.borrow()[(at.addr() - BASE) / size_of::<u64>() + index]
    }

    fn get(&self, at: *const c_void, index: usize) -> F128 {
        let [lo, hi] = [0, 1].map(|k| u128::from(self.word(at, 2 * index + k)));
        F128::from_raw(lo | hi << 64)
    }

    fn set(&self, at: *const c_void, index: usize, value: F128) {
        let start = (at.addr() - BASE) / size_of::<u64>() + 2 * index;
        let raw = value.to_raw();
        self.arena.borrow_mut()[start..start + 2]
            .copy_from_slice(&[raw as u64, (raw >> 64) as u64]);
    }

    /// The encoded digit of a column rule: row slot, committed flag or chunk.
    fn digit(&self, a: &FoldArgs, rule: u32, cycle: usize) -> u64 {
        let payload = (rule & 0xff_ffff) as usize;
        let committed = |y: usize| {
            let row = (y / 256 * a.cycles as usize + cycle) * 4;
            self.word(a.rows, row + y % 256 / 64) >> (y % 64) & 1
        };
        if rule >> 24 == 2 {
            committed(payload)
        } else {
            let (y, width) = (payload & 0xffff, payload >> 16);
            let set = (1..1_usize << width).filter(|k| committed(y + k - 1) == 1);
            set.fold(0, |digit, k| digit ^ k as u64) + 1
        }
    }

    fn fold(&self, a: &FoldArgs) {
        for i in 0..a.fold_fields as usize {
            self.set(a.fold, i, F128::default());
        }
        self.set(a.counter, 0, F128::default());
        let program = |i: u64| self.word(a.program, i as usize);
        let entry = |i: u32| (program(a.indices + u64::from(i / 2)) >> (32 * (i % 2))) as u32;
        let scatter = |statics: bool, cycle, fetched, weight| {
            let row = |k: u64| (fetched < a.bytecode_rows).then(|| program(fetched * 6 + k));
            let rules = &a.columns[..a.column_count as usize];
            let row_digits = row(4).unwrap_or(0);
            let digits: Vec<_> = (0..ROW_DIGITS)
                .map(|slot| row_digits >> (8 * slot) & 0xff)
                .chain(rules.iter().map(|&rule| {
                    if statics {
                        0
                    } else {
                        self.digit(a, rule, cycle)
                    }
                }))
                .collect();
            for (p, pass) in a.passes[..a.pass_count as usize].iter().enumerate() {
                let Some(selector) = selector(pass, row(5).unwrap_or(0), &digits) else {
                    continue;
                };
                if !statics && p == 0 && a.crossings_bound != 0 {
                    let fault = if a.history_fault.is_null() {
                        0
                    } else {
                        self.word(a.history_fault, 0) & 0xffff_ffff
                    };
                    if fault == 0 {
                        for (f, &map) in a.crossings.iter().enumerate() {
                            if !map.is_null()
                                && (self.word(map, cycle >> 6) >> (cycle & 63)) & 1 != 0
                            {
                                let at = a.crossing_src[f] + entry(pass.sel_offset + selector);
                                self.set(
                                    a.fold,
                                    at as usize,
                                    self.get(a.fold, at as usize) + weight,
                                );
                            }
                        }
                    }
                }
                let sources = if statics {
                    pass.static_sources
                } else {
                    pass.dynamic_sources
                };
                for (s, &source) in pass.sources[..pass.source_count as usize]
                    .iter()
                    .enumerate()
                {
                    if sources & (1 << s) == 0 {
                        continue;
                    }
                    let payload = u64::from(source & 0xff_ffff);
                    let word = match source >> 24 {
                        0 => self.word(a.words[payload as usize], cycle),
                        1 => row(payload).unwrap_or(0),
                        2 => {
                            let at = a.luts + payload;
                            (0..program(at + 1)).fold(program(at), |bits, t| {
                                let table = program(at + 2 + t);
                                bits | program(at + (table >> 8) + digits[(table & 0xff) as usize])
                            })
                        }
                        COMMITTED_BITS => {
                            let at = a.luts + payload;
                            let word = program(at) as usize;
                            let row = (word / 4 * a.cycles as usize + cycle) * 4;
                            (self.word(a.rows, row + word % 4) & program(at + 1)) | program(at + 2)
                        }
                        NEXT_PC => {
                            let predictor = row(payload >> 8).unwrap_or(0);
                            if statics {
                                predictor
                            } else {
                                predictor ^ self.word(a.words[(payload & 0xff) as usize], cycle)
                            }
                        }
                        _ => 0,
                    };
                    let word = if word >> 32 & 1 != 0 {
                        word ^ (u64::MAX << 33)
                    } else {
                        word
                    };
                    for bit in (0..64).filter(|bit| word >> bit & 1 == 1) {
                        let at = entry(pass.src_offset + s as u32)
                            + bit
                            + entry(pass.sel_offset + selector);
                        self.set(a.fold, at as usize, self.get(a.fold, at as usize) + weight);
                    }
                }
            }
        };
        let lo = a.lo_bits;
        let mut row_weights = vec![F128::default(); a.bytecode_rows as usize + 1];
        for cycle in 0..a.cycles as usize {
            let low = self.get(a.eq, cycle & ((1 << lo) - 1));
            let weight = low * self.get(a.eq, (1 << lo) + (cycle >> lo));
            let fetched = self.word(a.index, cycle / 2) >> (32 * (cycle % 2)) & 0xffff_ffff;
            let bucket = fetched.min(a.bytecode_rows);
            row_weights[bucket as usize] += weight;
            scatter(false, cycle, bucket, weight);
        }
        for (row, weight) in row_weights.into_iter().enumerate() {
            scatter(true, 0, row as u64, weight);
        }
        for at in (0..a.fold_fields as usize).step_by(64) {
            let sign = self.get(a.fold, at + 32);
            for bit in 33..64 {
                self.set(a.fold, at + bit, self.get(a.fold, at + bit) + sign);
            }
        }
    }

    fn round(&self, a: &RoundArgs) {
        let zero = F128::default();
        let r = if a.challenge.is_null() {
            zero
        } else {
            self.get(a.challenge, 0)
        };
        let bound = |table, i: usize| {
            let (low, high) = (self.get(table, 2 * i), self.get(table, 2 * i + 1));
            low + r * (low + high)
        };
        let (mut message, mut blocks) = ([zero; 3], 0);
        for (s, shape) in a.shapes.iter().enumerate() {
            assert_eq!(shape.first_block, blocks, "contiguous blocks");
            assert_eq!(shape.items == 0, shape.blocks == 0, "covered items");
            blocks += shape.blocks;
            let (bind, active) = (shape.mode & BIND != 0, shape.mode & ACTIVE != 0);
            let mut sums = [zero; 3];
            for i in 0..shape.items as usize {
                if bind && !active {
                    self.set(shape.fold_out, i, bound(shape.fold_in, i));
                    self.set(shape.weight_out, i, bound(shape.weight_in, i));
                    continue;
                }
                let [f0, f1, w0, w1] = if bind {
                    let tables = [
                        (shape.fold_in, shape.fold_out),
                        (shape.weight_in, shape.weight_out),
                    ];
                    let mut v = [zero; 4];
                    for (k, (from, to)) in [tables[0], tables[0], tables[1], tables[1]]
                        .into_iter()
                        .enumerate()
                    {
                        v[k] = bound(from, 2 * i + k % 2);
                        self.set(to, 2 * i + k % 2, v[k]);
                    }
                    v
                } else {
                    let (f, w) = (shape.fold_in, shape.weight_in);
                    [(f, 0), (f, 1), (w, 0), (w, 1)].map(|(t, k)| self.get(t, 2 * i + k))
                };
                if active {
                    sums[0] += f0 * w0;
                    sums[1] += (f0 + f1) * (w0 + w1);
                }
                if shape.mode & TOTAL != 0 {
                    sums[2] += f0 * w0 + f1 * w1;
                }
            }
            let state = 3 * MAX_BLOCKS + s * STATE_FIELDS;
            let get = |k: usize| self.get(a.scratch, state + k);
            let (mut sum, mut scalar) = (get(0), get(1));
            if a.first != 0 {
                (sum, scalar) = (sums[2], F128::one());
            } else if bind {
                sum = get(2) + r * (get(3) + r * get(4));
            } else {
                scalar *= F128::one() + r;
            }
            let poly = if active {
                [sums[0], sum + sums[1], sums[1]]
            } else {
                [sum, sum, zero]
            };
            let kept = if active {
                poly
            } else {
                [get(2), get(3), get(4)]
            };
            for (k, value) in [sum, scalar].into_iter().chain(kept).enumerate() {
                self.set(a.scratch, state + k, value);
            }
            for (total, value) in message.iter_mut().zip(poly) {
                *total += scalar * value;
            }
        }
        assert_eq!(a.blocks, blocks.max(1), "grid");
        let coefficient = self.get(a.coefficient, 0);
        for (k, value) in [message[0], message[2], message[1]].into_iter().enumerate() {
            self.set(a.out, k, coefficient * value);
        }
    }

    fn terminal(&self, a: &TerminalArgs) {
        for t in 0..a.len as usize {
            let s = a.first as usize + t;
            let low = self.get(a.folds[s], 0);
            let value = if a.bind >> s & 1 == 1 {
                low + self.get(a.challenge, 0) * (low + self.get(a.folds[s], 1))
            } else {
                low
            };
            self.set(a.out, t, value);
        }
    }
}

/// The selector of `pass` at a cycle, as the fold kernel decodes it.
fn selector(pass: &Pass, flags: u64, digits: &[u64]) -> Option<u32> {
    if pass.exit != 0 {
        return (flags & 1 == 1).then_some(pass.exit_selector);
    }
    let factors = &pass.factors[..pass.factor_count as usize];
    factors.iter().try_fold(0, |value, &factor| {
        let digit = digits[(factor & 0xff) as usize];
        (digit != 0).then(|| value | ((digit - 1) as u32) << (factor >> 8))
    })
}

impl Kernels for Driver {
    unsafe fn launch(&self, launch: Launch<'_>, _: Handle) -> Status {
        let name = match launch {
            Launch::Fold(args) => {
                self.fold(args);
                "fold"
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

/// A schedule step with draw `k` at field `k` of `draws`, the first `drawn`
/// set, leasing every region but `omitted`.
#[derive(Clone, Copy)]
struct Fake {
    index: usize,
    op: Op,
    draws: Region,
    drawn: usize,
    out: Region,
    values: Region,
    omitted: Option<Region>,
}

impl LiveSlots for Fake {
    fn values(&self, range: ValueRange) -> Result<*const c_void, Failure> {
        let end = range.start as usize + range.len as usize;
        (end <= self.values.fields)
            .then(|| at(self.values, range.start as usize))
            .ok_or(Failure::ValueRange(range))
    }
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
            .then(|| at(self.draws, draw))
            .ok_or(Failure::UnsetValue)
    }

    fn input(&self, table: Region) -> Result<*const c_void, Failure> {
        (self.omitted != Some(table))
            .then(|| at(table, 0))
            .ok_or(Failure::Sink)
    }

    fn destination(&self) -> (*mut c_void, Handle) {
        (at(self.out, 0).cast_mut(), ptr::null_mut())
    }
}

/// The run's tables on `driver`, with the route weights uploaded.
fn regions(driver: &Driver, plan: &RouterSlotsPlan, case: &Case) -> SlotsRegions {
    let zero = |fields: usize| driver.alloc(&vec![F128::default(); fields]);
    SlotsRegions {
        fold: zero(plan.fold_fields()),
        fold_half: zero(plan.half_fields()),
        weight: driver.alloc(&route_weights(&case.shapes, &case.weights).unwrap()),
        weight_half: zero(plan.half_fields()),
        scratch: zero(SCRATCH_FIELDS),
    }
}

/// Enqueues the fold of `case` into `tables` on the fake driver.
fn fold_on(driver: &Driver, case: &Case, tables: &SlotsRegions) -> FoldArgs {
    let args = fold_args(driver, case, tables);
    // SAFETY: the fake driver touches only its own arena.
    let status = unsafe { driver.launch(Launch::Fold(&args), ptr::null_mut()) };
    assert_eq!(status, SUCCESS);
    args
}

/// The fold of `case` into `tables`, its inputs on the fake driver.
fn fold_args(driver: &Driver, case: &Case, tables: &SlotsRegions) -> FoldArgs {
    case.program
        .args(fold_addresses(driver, case, tables))
        .unwrap()
}

fn fold_addresses(driver: &Driver, case: &Case, tables: &SlotsRegions) -> Addresses {
    let mut words = [ptr::null(); MAX_TRACE_WORDS];
    for (slot, word) in words.iter_mut().zip(&case.words) {
        *slot = driver.words(word);
    }
    let pairs = case.index.chunks(2);
    let index: Vec<_> = pairs
        .map(|p| u64::from(p[0]) | u64::from(p[1]) << 32)
        .collect();
    Addresses {
        words,
        index: driver.words(&index),
        rows: driver.words(&case.rows),
        program: at(driver.alloc(&case.program.fields()), 0),
        eq: at(driver.alloc(&FoldProgram::equality(&case.r_1)), 0),
        fold: at(tables.fold, 0),
        partials: ptr::null(),
        counter: counter(at(tables.scratch, 0)),
        cycles: case.index.len(),
        constant_suffix: None,
        crossings_bound: false,
        crossings: [ptr::null(); 2],
        history_fault: ptr::null(),
    }
}

// Expansion only publishes power-of-two suffix starts. Supply the checked
// fold builder directly so the first cycle past the block is testable too.
fn suffix_args(case: &Case, mut addresses: Addresses, fixture: SuffixFold) -> FoldArgs {
    let SuffixFold {
        start,
        groups,
        warp,
    } = fixture;
    assert!(case.index[start..].iter().all(|&i| i == case.index[start]));
    for word in &case.words {
        assert!(word[start..].iter().all(|&w| w == word[start]));
    }
    addresses.constant_suffix = Some(start);
    let mut args = case.program.args(addresses).unwrap();
    assert_eq!(
        args.blocks as usize,
        case.index.len().div_ceil(FOLD_THREADS)
    );
    assert_eq!(args.warp_only, u32::from(warp));
    let count = args.column_count as usize;
    assert!((1..=ROW_DIGITS).contains(&count));
    if groups == 4 {
        // Keep the original columns for bit lookups. Move committed selector
        // factors to the last packed word without changing their digits.
        let shift = MAX_COLUMNS - count;
        let filler = args.columns[0];
        args.columns[count..shift].fill(filler);
        args.columns.copy_within(..count, shift);
        args.column_count = MAX_COLUMNS as u32;
        let mut moved = false;
        for pass in &mut args.passes[..args.pass_count as usize] {
            for factor in &mut pass.factors[..pass.factor_count as usize] {
                if (*factor & 0xff) as usize >= ROW_DIGITS {
                    *factor += shift as u32;
                    moved = true;
                }
            }
        }
        assert!(moved);
    }
    assert_eq!((args.column_count as usize).div_ceil(ROW_DIGITS), groups);
    args
}

#[derive(Clone, Copy)]
struct SuffixFold {
    start: usize,
    groups: usize,
    warp: bool,
}

const FOLD_THREADS: usize = 256;
const WARP_ONE: SuffixFold = SuffixFold {
    start: FOLD_THREADS / 2,
    groups: 1,
    warp: true,
};
const WARP_FOUR: SuffixFold = SuffixFold {
    groups: 4,
    ..WARP_ONE
};
const AT_BLOCK: SuffixFold = SuffixFold {
    start: FOLD_THREADS,
    ..WARP_ONE
};
const PAST_BLOCK: SuffixFold = SuffixFold {
    start: FOLD_THREADS + 1,
    warp: false,
    ..WARP_ONE
};

// keep: (b) mixed T26 reserved block aggregation resources for a 1/512 prefix
#[test]
fn padded_fold_scales_the_prefix_limit_up_to_one_grid_stride() {
    assert!(warp_only(1 << 26, Some(1 << 17)));
    assert!(warp_only(1 << 22, Some(1 << 15)));
    assert!(!warp_only(1 << 22, Some((1 << 15) + 1)));
    assert!(warp_only(1 << 27, Some(1 << 19)));
    assert!(!warp_only(1 << 27, Some((1 << 19) + 1)));
    assert!(!warp_only(1 << 26, None));
}

// keep: (c) both packed widths and the block cutoff preserve every CPU fold field
#[test]
fn suffix_fold_model_matches_cpu() {
    let case = case_for(Configuration::RV64I, Program::Separating);
    let plan = RouterSlotsPlan::new(&case.schedule, &case.shapes).unwrap();
    for fixture in [WARP_ONE, WARP_FOUR, AT_BLOCK, PAST_BLOCK] {
        let driver = Driver::default();
        let tables = regions(&driver, &plan, &case);
        let args = suffix_args(&case, fold_addresses(&driver, &case, &tables), fixture);
        driver.fold(&args);
        let folded: Vec<_> = (0..plan.fold_fields())
            .map(|i| driver.get(args.fold, i))
            .collect();
        assert_eq!(folded, case.folds.concat());
    }
}

// keep: (c) placed straddle counts in router.slots fold into VARIANT_COUNT_SOURCES and gate on history_fault
#[test]
fn placed_straddle_counts_fold_and_gate_on_fault() {
    use crate::device::schedule::outer::equality;
    use binary_jolt_verifier::public::routes::VARIANT_COUNT_SOURCES;

    let case = case_for(Configuration::RV64I, Program::Separating);
    let plan = RouterSlotsPlan::new(&case.schedule, &case.shapes).unwrap();
    let cycles = case.index.len();
    let eq = equality(&case.r_1);
    let variant = &case.shapes[Router::Variant.index()];
    let mut load_bits = vec![0_u64; cycles.div_ceil(64)];
    let mut store_bits = vec![0_u64; cycles.div_ceil(64)];
    for c in (1..cycles).step_by(5) {
        load_bits[c / 64] |= 1_u64 << (c % 64);
    }
    for c in (2..cycles).step_by(7) {
        store_bits[c / 64] |= 1_u64 << (c % 64);
    }

    for (has_load, has_store, fault_val) in [
        (true, false, 0_u64),
        (false, true, 0_u64),
        (true, true, 0_u64),
        (true, true, 1_u64),
    ] {
        let driver = Driver::default();
        let tables = regions(&driver, &plan, &case);
        let mut addresses = fold_addresses(&driver, &case, &tables);
        addresses.crossings_bound = true;
        addresses.crossings = [
            if has_load {
                driver.words(&load_bits)
            } else {
                ptr::null()
            },
            if has_store {
                driver.words(&store_bits)
            } else {
                ptr::null()
            },
        ];
        addresses.history_fault = driver.words(&[fault_val]);
        let args = case.program.args(addresses).unwrap();
        assert_eq!(args.crossings_bound, 1);
        driver.fold(&args);
        let mut expected = case.folds.concat();
        if fault_val == 0 {
            let base = 0;
            for c in 0..cycles {
                let row = case.index[c] as usize;
                let sel = case.bytecode[row]
                    .variant
                    .and_then(|v| case.layout.configuration().selector(v))
                    .unwrap_or(0);
                if has_load && (load_bits[c / 64] >> (c % 64)) & 1 != 0 {
                    expected[base + variant.fold_index(VARIANT_COUNT_SOURCES[0], sel)] += eq[c];
                }
                if has_store && (store_bits[c / 64] >> (c % 64)) & 1 != 0 {
                    expected[base + variant.fold_index(VARIANT_COUNT_SOURCES[1], sel)] += eq[c];
                }
            }
        }
        let folded: Vec<_> = (0..plan.fold_fields())
            .map(|i| driver.get(args.fold, i))
            .collect();
        assert_eq!(folded, expected);
    }
}

/// The producer on the fake driver: each step enqueues through the core, then
/// the sink reads the destination.
struct Model<'a> {
    driver: &'a Driver,
    core: SlotsCore<'a, Region>,
    schedule: &'a Schedule,
    draws: Region,
    out: Region,
    values: Region,
    outputs: Vec<F128>,
}

impl Model<'_> {
    fn run(
        &self,
        index: usize,
        inputs: ProducerInputs<'_>,
        len: usize,
    ) -> Result<Vec<F128>, Failure> {
        let squeezed = inputs.recorded.squeezed;
        for (k, &value) in squeezed.iter().enumerate() {
            self.driver.set(at(self.draws, 0), k, value);
        }
        let range = self.core.plan.coefficients;
        for (offset, &value) in inputs.values.read(range)?.iter().enumerate() {
            self.driver
                .set(at(self.values, range.start as usize), offset, value);
        }
        let step = Fake {
            index,
            op: self.schedule.ops()[index],
            draws: self.draws,
            drawn: squeezed.len(),
            out: self.out,
            values: self.values,
            omitted: None,
        };
        let (status, _) = self.core.enqueue(&step, self.driver)?;
        (status == SUCCESS).then_some(()).ok_or(Failure::Sink)?;
        Ok((0..len)
            .map(|k| self.driver.get(at(self.out, 0), k))
            .collect())
    }
}

impl OpSink for Model<'_> {
    fn round_message(
        &mut self,
        round: u32,
        inputs: ProducerInputs<'_>,
    ) -> Result<RoundMessage, Failure> {
        let mut rounds = (self.core.plan.steps().iter())
            .filter(|(_, step)| matches!(step, SlotsStep::Round { .. }));
        let index = rounds.nth(round as usize).ok_or(Failure::Sink)?.0;
        let reply = self.run(index, inputs, 3)?;
        Ok(RoundMessage {
            compressed: reply[..2].to_vec(),
            omitted: reply[2],
        })
    }

    fn computed_field(&mut self, slot: u32, inputs: ProducerInputs<'_>) -> Result<F128, Failure> {
        let (index, offset) = (self.core.plan.steps().iter())
            .find_map(|&(index, step)| match step {
                SlotsStep::Terminal {
                    slot: start, len, ..
                } => {
                    let offset = slot.checked_sub(start).filter(|&k| (k as usize) < len)?;
                    Some((index, offset as usize))
                }
                SlotsStep::Round { .. } | SlotsStep::Exit { .. } => None,
            })
            .ok_or(Failure::Sink)?;
        if offset == 0 {
            self.outputs = self.run(index, inputs, SHAPES)?;
        }
        self.outputs.get(offset).copied().ok_or(Failure::Sink)
    }
}

/// The fake-driver run of `case`, whose round 0 folds first: its receipt and
/// the driver's launch log.
fn device_run(case: &Case, values: &Values) -> (Run, Vec<&'static str>) {
    let plan = RouterSlotsPlan::new(&case.schedule, &case.shapes).unwrap();
    let driver = Driver::default();
    let tables = regions(&driver, &plan, case);
    let fold = fold_args(&driver, case, &tables);
    let mut model = Model {
        driver: &driver,
        core: SlotsCore::new(&plan, tables)
            .unwrap()
            .with_fold(fold)
            .unwrap(),
        schedule: &case.schedule,
        draws: driver.alloc(&vec![
            F128::default();
            case.schedule.slot_counts().0 as usize
        ]),
        out: driver.alloc(&[F128::default(); SHAPES]),
        values: driver.alloc(&vec![
            F128::default();
            case.schedule.slot_counts().0 as usize
        ]),
        outputs: Vec::new(),
    };
    let run = run_host(&case.schedule, &mut tape(), &mut values.clone(), &mut model).unwrap();
    (run, driver.log.take())
}

// keep: (d) an unrelated leading draw shifts the native coefficient and every bind without changing CPU/device byte parity.
#[test]
fn shifted_coefficient_draw_matches_cpu_receipt() {
    let mut case = case(Configuration::RV64I);
    let (fields, digests, nonces) = case.schedule.slot_counts();
    let mut builder = Schedule::builder(fields + 1, digests, nonces);
    builder
        .push(Op::Squeeze {
            into: ValueRange {
                start: fields,
                len: 1,
            },
        })
        .unwrap();
    for &op in case.schedule.ops() {
        builder.push(op).unwrap();
    }
    case.schedule = builder.build(case.schedule.batch_claim()).unwrap();
    let (cpu, values, _) = host_run(&case);
    assert_ne!(cpu.records.squeezed[0], cpu.records.squeezed[1]);
    assert_eq!(device_run(&case, &values).0, cpu);
}

// keep: (a) CPU fold and receipt parity with all five routers active and with the Exit pass on mask 63
#[test]
fn device_model_matches_the_cpu_fold_and_prover() {
    let rv64i = Configuration::RV64I;
    for (configuration, program) in [
        (rv64i, Program::ByteCopy),
        (Configuration::from_mask(63).unwrap(), Program::ByteCopy),
        (rv64i, Program::Separating),
        (rv64i.with(Addon::M), Program::Separating),
        (rv64i.with(Addon::Zicclsm), Program::Separating),
    ] {
        let case = case_for(configuration, program);
        if matches!(program, Program::Separating) {
            assert_eq!(case.folds.len(), SHAPES);
            for (router, fold) in case.folds.iter().enumerate() {
                assert!(
                    fold.iter().any(|&value| value != F128::default()),
                    "{configuration:?}: router {router} has a zero fold"
                );
            }
        }
        let plan = RouterSlotsPlan::new(&case.schedule, &case.shapes).unwrap();
        let driver = Driver::default();
        let tables = regions(&driver, &plan, &case);
        let args = fold_on(&driver, &case, &tables);
        assert_eq!(args.pass_count as usize, SHAPES + usize::from(case.exit));
        let variant = &args.passes[Router::Variant.index()];
        assert!(variant
            .sources
            .iter()
            .any(|source| source >> 24 == COMMITTED_BITS));
        assert!(variant.sources.iter().any(|source| source >> 24 == NEXT_PC));
        let folded: Vec<_> = (0..plan.fold_fields())
            .map(|i| driver.get(at(tables.fold, 0), i))
            .collect();
        assert_eq!(folded, case.folds.concat(), "{configuration:?}: folds");

        let (host, values, _) = host_run(&case);
        let (device, log) = device_run(&case, &values);
        assert_eq!(device, host, "{configuration:?}: receipt");
        let mut expected = vec!["fold"];
        expected.extend(vec!["round"; plan.slots]);
        expected.push("terminal");
        assert_eq!(log, expected, "{configuration:?}: launches");
    }
}

// keep: (e) the fake-driver receipt replays to the CPU's final claim and replay fails at the first tampered round, draw or output
#[test]
fn device_receipt_replays_and_rejects_tampering() {
    let case = case(Configuration::RV64I);
    let (host, values, model) = host_run(&case);
    let (run, _) = device_run(&case, &values);
    let wire: Vec<_> = (run.records.rounds.iter())
        .flat_map(|m| m.compressed.clone())
        .collect();
    let outputs = run.records.computed.clone();
    let replayed = |run: &Run| {
        replay(
            &case.schedule,
            &mut tape(),
            &mut values.clone(),
            run,
            &wire,
            |_, inputs| Ok(outputs[inputs.recorded.computed.len()]),
        )
    };
    let reduced = replayed(&run).unwrap().unwrap();
    let finals = model.core.final_values().unwrap();
    let total: F128 = finals.iter().map(|&(fold, weight)| fold * weight).sum();
    assert_eq!(
        reduced.value,
        host.records.squeezed[0] * total,
        "final claim"
    );

    let position = |want: fn(&Op) -> bool, nth: usize| {
        let ops = case.schedule.ops().iter().enumerate();
        ops.filter(|(_, op)| want(op)).nth(nth).unwrap().0
    };
    let round = position(|op| matches!(op, Op::AbsorbRound { .. }), 5);
    let computed = position(
        |op| matches!(op, Op::Absorb { source: FieldSource::Computed, values, .. } if values.len != 0),
        0,
    );
    let cases: [Tamper; 2] = [
        (round, |run| {
            run.records.rounds[5].compressed[1] += F128::one();
        }),
        (computed, |run| run.records.computed[2] += F128::one()),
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

// keep: (d) hosted coefficients precede the slot challenges and the exit restarts the native claim
#[test]
fn prefix_schedule_addresses_its_own_round_draws() {
    struct ZeroRounds;

    impl OpSink for ZeroRounds {
        fn round_message(
            &mut self,
            _: u32,
            _: ProducerInputs<'_>,
        ) -> Result<RoundMessage, Failure> {
            Ok(RoundMessage {
                compressed: vec![F128::default(); DEGREE],
                omitted: F128::default(),
            })
        }

        fn computed_field(&mut self, _: u32, _: ProducerInputs<'_>) -> Result<F128, Failure> {
            Ok(F128::default())
        }
    }

    let case = case(Configuration::RV64I);
    let slots = SHORT_VARIABLES as u32;
    let exit = 6;
    let single = |start| ValueRange { start, len: 1 };
    let build = |restart, hosted_coeffs: u32| {
        let claim_len = 1 + hosted_coeffs;
        let round_base = 2 * claim_len;
        let exit_slot = round_base + slots;
        let extra = exit_slot + 1 + SHAPES as u32;
        let mut builder = Schedule::builder(extra + 1, 0, 0);
        let native_coeff = claim_len;
        for slot in (native_coeff + 1..native_coeff + claim_len).chain([extra, native_coeff]) {
            builder.push(Op::Squeeze { into: single(slot) }).unwrap();
        }
        for round in 0..slots {
            builder
                .push(Op::AbsorbRound {
                    round,
                    form: RoundForm::Plain { degree: DEGREE },
                    encoding: RoundEncoding::Private,
                })
                .unwrap();
            builder
                .push(Op::Squeeze {
                    into: single(round_base + round),
                })
                .unwrap();
            if round + 1 == exit {
                builder
                    .push(Op::Absorb {
                        channel: Channel::Public,
                        source: FieldSource::Computed,
                        values: single(exit_slot),
                    })
                    .unwrap();
                if restart {
                    builder.push(Op::RestartClaim { from: exit_slot }).unwrap();
                }
            }
        }
        builder
            .push(Op::Absorb {
                channel: Channel::Public,
                source: FieldSource::Computed,
                values: ValueRange {
                    start: exit_slot + 1,
                    len: SHAPES as u32,
                },
            })
            .unwrap();
        builder
            .build(Some(BatchClaim {
                inputs: ValueRange {
                    start: 0,
                    len: claim_len,
                },
                coefficients: ValueRange {
                    start: native_coeff,
                    len: claim_len,
                },
            }))
            .unwrap()
    };
    let schedule = build(true, 1);
    assert!(RouterSlotsPlan::new(&schedule, &case.shapes).is_err());
    assert!(RouterSlotsPlan::new_prefix(&build(false, 1), &case.shapes, 2).is_err());
    assert!(RouterSlotsPlan::new_prefix(&schedule, &case.shapes, 0).is_err());
    assert!(RouterSlotsPlan::new_prefix(&build(true, 2), &case.shapes, 2).is_err());
    let plan = RouterSlotsPlan::new_prefix(&schedule, &case.shapes, 2).unwrap();
    assert_eq!(
        plan.prefix,
        Some(PrefixPlan {
            members: 2,
            rounds: exit as usize,
            shares: 0
        })
    );
    let driver = Driver::default();
    let tables = regions(&driver, &plan, &case);
    let core = SlotsCore::new(&plan, tables).unwrap();
    let draws = driver.alloc(&vec![F128::default(); 3 + exit as usize]);
    let values = driver.alloc(&vec![F128::default(); schedule.slot_counts().0 as usize]);
    let mut cpu_values = Values::new(
        (0..schedule.slot_counts().0).map(|slot| (slot < 2).then(F128::default)),
        Vec::new(),
    );
    let cpu = run_host(&schedule, &mut tape(), &mut cpu_values, &mut ZeroRounds).unwrap();
    let lowered = SchedulePlan::new(&mut Shape::new(10, 1, Vec::new()), schedule.clone()).unwrap();
    for (command, &value) in lowered
        .commands
        .iter()
        .zip(schedule.ops())
        .filter_map(|(command, op)| matches!(op, Op::Squeeze { .. }).then_some(command))
        .zip(&cpu.records.squeezed)
    {
        driver.set(at(values, 0), (command.a - FIELDS) as usize, value);
    }
    let index = plan.steps()[1].0;
    let step = Fake {
        index,
        op: schedule.ops()[index],
        draws,
        drawn: 4,
        out: draws,
        values,
        omitted: None,
    };
    let args = core.round(&step, 1).unwrap();
    assert_eq!(args.challenge, at(draws, 3));
    assert_eq!(args.coefficient, at(values, 2));
    assert_eq!(
        plan.prefix_coefficient(),
        Ok(ValueRange { start: 3, len: 1 })
    );
    let hosted = step.values(plan.prefix_coefficient().unwrap()).unwrap();
    assert_eq!(hosted, at(values, 3));
    assert_eq!(driver.get(args.coefficient, 0), cpu.records.squeezed[2]);
    assert_eq!(driver.get(hosted, 0), cpu.records.squeezed[0]);
    assert!(plan.steps().iter().any(|(_, step)| {
        matches!(step, SlotsStep::Exit { first: 0, len: 1, bind } if *bind == 3 + exit as usize - 1)
    }));
}

// keep: (e) the plan refuses a shape list other than five and an op it did not plan, and the core refuses read-only, short or overlapping tables, a step before its draw and a step without a leased table
#[test]
fn plan_and_core_fail_closed() {
    let case = case(Configuration::RV64I);
    let plan = RouterSlotsPlan::new(&case.schedule, &case.shapes).unwrap();
    assert!(RouterSlotsPlan::new(&case.schedule, &case.shapes[..4]).is_err());
    let mut six = case.shapes.to_vec();
    six.push(case.shapes[0].clone());
    assert!(RouterSlotsPlan::new(&case.schedule, &six).is_err());
    assert_eq!(plan.slots, SHORT_VARIABLES);
    let wider: Vec<_> = (case.shapes.iter())
        .map(|shape| reshaped(shape, |request| request.slots += 1))
        .collect();
    assert!(RouterSlotsPlan::new(&case.schedule, &wider).is_err());
    let ops = case.schedule.ops();
    let (round, _) = plan.steps()[1];
    let (terminal, _) = *plan.steps().last().unwrap();
    assert_eq!(
        plan.step_for(round, ops[terminal]),
        Err(Failure::TableShape)
    );
    assert_eq!(plan.step_for(round - 1, ops[round - 1]), Err(Failure::Sink));
    let at_terminal = plan.step_for(terminal, ops[terminal]);
    assert!(matches!(
        at_terminal,
        Ok(SlotsStep::Terminal {
            first: 0,
            len: SHAPES,
            ..
        })
    ));

    let driver = Driver::default();
    let tables = regions(&driver, &plan, &case);
    let scratch = tables.scratch;
    let refused = [
        Region {
            read_only: true,
            ..scratch
        },
        Region {
            fields: SCRATCH_FIELDS - 1,
            ..scratch
        },
        Region {
            address: tables.weight.address,
            ..scratch
        },
    ];
    for scratch in refused {
        assert!(SlotsCore::new(&plan, SlotsRegions { scratch, ..tables }).is_err());
    }
    let fold = || fold_args(&driver, &case, &tables);
    let foreign = [
        FoldArgs {
            fold: at(tables.fold_half, 0),
            ..fold()
        },
        FoldArgs {
            counter: at(tables.scratch, 0),
            ..fold()
        },
        FoldArgs {
            fold_fields: plan.fold_fields() as u64 - 1,
            ..fold()
        },
    ];
    for fold in foreign {
        let core = SlotsCore::new(&plan, tables).unwrap();
        assert!(core.with_fold(fold).is_err());
    }
    let core = SlotsCore::new(&plan, tables).unwrap();
    let step = |drawn, omitted| Fake {
        index: round,
        op: ops[round],
        draws: driver.alloc(&[F128::default(); 24]),
        drawn,
        out: driver.alloc(&[F128::default(); SHAPES]),
        values: driver.alloc(&[F128::default(); 24]),
        omitted,
    };
    let early = core.enqueue(&step(1, None), &driver);
    assert!(matches!(early, Err(Failure::UnsetValue)), "{early:?}");
    let unleased = core.enqueue(&step(2, Some(tables.fold_half)), &driver);
    assert!(matches!(unleased, Err(Failure::Sink)), "{unleased:?}");
    assert!(driver.log.take().is_empty(), "no launch");
}

// keep: (a) at log T 26 the engine's declared tables fit the device beside the committed plan and stay below the 21 B per cycle router.slots estimate
#[test]
fn declared_tables_fit_at_log_t_26() {
    let case = case(Configuration::RV64I);
    let plan = RouterSlotsPlan::new(&case.schedule, &case.shapes).unwrap();
    let log_t = 26;
    let commit = CheckedCommitShape::trace(
        BitsGeometry { log_rows: log_t },
        ParameterSet::trace(1).unwrap(),
        TraceOpening::Public,
    )
    .unwrap();
    let mut shape = Shape::new(log_t as u32, 1, Vec::new());
    shape.commit(&commit).unwrap();
    shape.outer(1 << (log_t - 12)).unwrap();
    // A program of a million bytecode rows.
    let program = case.program.fields_len() + (3 << 20);
    let layout = RouterSlotsLayout::declare(&mut shape, &plan, log_t, program).unwrap();
    assert!(fits(&shape).unwrap().bytes() <= DEVICE_BYTES);
    assert!(layout.bytes() < 21 << log_t, "{}", layout.bytes());
}

// keep: (e) a job refuses a fold program of other shapes or of its shapes in another order, and its lowering holds one producer node per round and output beside the interpreter and grind nodes
#[test]
fn job_binds_its_schedule_program_and_tables() {
    let (case, other) = (
        case(Configuration::RV64I),
        case(Configuration::from_mask(63).unwrap()),
    );
    let shape = || Shape::new(u32::from(LOG_T), 1, Vec::new());
    let (schedule, shapes) = (case.schedule.clone(), &case.shapes);
    let foreign = RouterSlotsJob::declare(&mut shape(), schedule.clone(), shapes, other.program);
    assert!(foreign.is_err());
    // Swapping two shapes keeps the fold total and the 17 rounds, but pairs
    // the program's passes with other banks and weights.
    let mut swapped = shapes.to_vec();
    swapped.swap(0, 1);
    let swapped_plan = RouterSlotsPlan::new(&schedule, &swapped).unwrap();
    assert_eq!(swapped_plan.fold_fields(), case.program.fold_fields());
    let mut declared = shape();
    let before = fits(&declared).unwrap().tables;
    let reordered = RouterSlotsJob::declare(
        &mut declared,
        schedule.clone(),
        &swapped,
        case.program.clone(),
    );
    assert!(reordered.is_err());
    assert_eq!(fits(&declared).unwrap().tables, before, "nothing declared");
    let separate = SchedulePlan::new(&mut shape(), schedule.clone()).unwrap();
    let job = RouterSlotsJob::declare(&mut shape(), schedule, shapes, case.program).unwrap();
    let nodes = |plan: &SchedulePlan| {
        let count =
            |want: fn(&Step) -> bool| plan.spans.iter().filter(|span| want(&span.step)).count();
        [
            count(|step| matches!(step, Step::Produce { .. })),
            count(|step| matches!(step, Step::Interpret(_))),
            count(|step| matches!(step, Step::Grind(_))),
        ]
    };
    assert_eq!(nodes(&separate), [job.plan().slots + 1, 36, 17]);
    let fused = &job.runtime.lowered;
    assert_eq!(nodes(fused), [job.plan().slots + 1, 19, 17]);
    assert_eq!(fused.commands, separate.commands);
    for span in &fused.spans {
        if matches!(span.step, Step::Grind(_)) {
            assert!(matches!(
                &fused.schedule.ops()[span.ops.start as usize..span.ops.end as usize],
                [Op::AbsorbRound { .. }, Op::Grind { .. }]
            ));
        }
    }
}

// keep: (b) RV64IM must reuse the declared host table without accumulating earlier draws.
#[test]
fn rv64im_weights_reuse_storage_across_draws() {
    let case = case(Configuration::RV64I.with(Addon::M));
    let (_, job) = job_shape(&case);
    let runtime = &job.runtime;
    let declared = lock(&runtime.weights).fields.as_ptr();
    let first = runtime.weights(&case.weights).unwrap();
    assert_eq!(first.fields.as_ptr(), declared);
    assert!(first.fields.iter().any(|w| *w != F128::default()));
    drop(first);
    let zeros = vec![F128::default(); case.weights.len()];
    let second = runtime.weights(&zeros).unwrap();
    assert_eq!(second.fields.as_ptr(), declared);
    assert_eq!(second.fields.len(), case.program.fold_fields());
    assert!(second.fields.iter().all(|w| *w == F128::default()));
}

// keep: (e) the fold program refuses a valid shape whose factor slots differ from its column's width, so no selector passes the packed table, and route weights need exactly 2^log_outputs output weights
#[test]
fn program_bounds_selectors_and_weights() {
    let case = case(Configuration::RV64I);
    assert_eq!((case.rebuild)(&case.shapes).unwrap(), case.program);
    let (s, f) = (case.shapes.iter().enumerate())
        .find_map(|(s, shape)| {
            let f = shape.factors().iter().position(|f| f.slots.len() > 1)?;
            Some((s, f))
        })
        .unwrap();
    let mut narrow = case.shapes.to_vec();
    narrow[s] = reshaped(&narrow[s], |request| {
        let _ = request.factors[f].slots.pop();
    });
    assert_eq!(
        (case.rebuild)(&narrow),
        Err(Unsupported(
            "a factor whose slots differ from its column width"
        ))
    );

    let outputs = 1 << case.shapes[0].log_outputs();
    assert_eq!(case.weights.len(), outputs);
    let mut expected = Vec::new();
    for shape in case.shapes.iter() {
        let mut table = vec![F128::default(); shape.fold_len()];
        for entry in shape.route() {
            table[shape.fold_index(entry.source, entry.selector)] += case.weights[entry.column];
        }
        expected.extend(table);
    }
    assert_eq!(route_weights(&case.shapes, &case.weights), Some(expected));
    assert!(route_weights(&case.shapes, &case.weights[..outputs - 1]).is_none());
    let mut longer = case.weights.clone();
    longer.push(F128::one());
    assert!(route_weights(&case.shapes, &longer).is_none());
}

// keep: (e) the layout refuses a cycle count past the kernels' u32 bound, and a failed layout declaration withdraws the tables it declared
#[test]
fn layout_refuses_and_withdraws() {
    let case = case(Configuration::RV64I);
    let plan = RouterSlotsPlan::new(&case.schedule, &case.shapes).unwrap();
    let mut shape = Shape::new(u32::from(LOG_T), 1, Vec::new());
    let before = fits(&shape).unwrap().tables;
    let fields = case.program.fields_len();
    for log_t in [32, usize::MAX] {
        assert!(RouterSlotsLayout::declare(&mut shape, &plan, log_t, fields).is_err());
    }
    let huge = usize::MAX / 16;
    assert!(RouterSlotsLayout::declare(&mut shape, &plan, usize::from(LOG_T), huge).is_err());
    assert_eq!(fits(&shape).unwrap().tables, before);
    assert!(RouterSlotsLayout::declare(&mut shape, &plan, 31, fields).is_ok());
}

fn job_shape(case: &Case) -> (Shape, RouterSlotsJob) {
    let cycles = case.index.len();
    let sheets = case.rows.len() / 4 / cycles;
    let mut shape = Shape::new(u32::from(LOG_T), sheets as u32, Vec::new());
    let job = RouterSlotsJob::declare(
        &mut shape,
        case.schedule.clone(),
        &case.shapes,
        case.program.clone(),
    )
    .unwrap();
    (shape, job)
}

fn resident_shape(case: &Case) -> (Shape, RouterSlotsJob, Vec<TableId<u64>>, TableId<u32>) {
    let (mut shape, job) = job_shape(case);
    let cycles = case.index.len();
    let words = (0..MAX_TRACE_WORDS)
        .map(|_| {
            shape
                .table::<u64>(cycles, ROUTER_SLOTS..=ROUTER_SLOTS)
                .unwrap()
        })
        .collect();
    let index = shape
        .table::<u32>(cycles, ROUTER_SLOTS..=ROUTER_SLOTS)
        .unwrap();
    (shape, job, words, index)
}

// keep: (e) a job refuses a missing expansion or rows claim, foreign tables or claims, and mismatched geometry or bytecode before upload or launch
#[cfg(not(feature = "cuda"))]
#[test]
fn run_refuses_foreign_or_mismatched_resident_inputs() {
    use crate::device::expand::ExpandCapacity;
    use crate::device::whir::ClaimedRows;
    use crate::device::Device;
    use crate::CudaBackend;

    let case = case(Configuration::RV64I);
    let (_, values, _) = host_run(&case);
    let (mut shape, job, word_ids, index_id) = resident_shape(&case);
    shape
        .expand(ExpandCapacity::for_trace(
            u32::from(LOG_T),
            false,
            case.bytecode.len(),
        ))
        .unwrap();
    let count = case.rows.len() / 4;
    let start = EndState::capture(&tape()).unwrap();
    let call = RouterSlotsInputs {
        r_1: &case.r_1,
        output_weights: &case.weights,
        start: &start,
        values: &values,
        mode: TailMode::PerRound,
    };
    let refusal = |result: Result<Run, ScheduleError>| match result {
        Err(ScheduleError::Unsupported { op_index: 0, op }) => Some(op),
        _ => None,
    };

    let backend = CudaBackend::emulated(&shape).unwrap();
    let session = backend.session(&shape).unwrap();
    let run = || {
        refusal(job.run(
            &session,
            &case.r_1,
            &case.weights,
            &start,
            &values,
            TailMode::PerRound,
        ))
    };
    let missing = Some("a run without a resident expanded trace");
    assert_eq!(run(), missing);
    let claim = ClaimedRows::claim(session.context().whir_workspace(), count).unwrap();
    assert!(session.publish_leased_trace().is_some());
    assert_eq!(
        run(),
        missing,
        "an unbound trace even with a matching active claim"
    );
    drop(claim);
    assert_eq!(run(), missing, "an unbound trace after the claim drops");
    drop(session);

    let (ours, theirs) = (
        Device::emulated(&shape).unwrap(),
        Device::emulated(&shape).unwrap(),
    );
    let (ctx, other) = (ours.begin().unwrap(), theirs.begin().unwrap());
    let lease = |ctx: &ProofContext| {
        let words: Vec<_> = (word_ids.iter())
            .map(|&id| ctx.reserve(id, case.index.len()).unwrap())
            .collect();
        (words, ctx.reserve(index_id, case.index.len()).unwrap())
    };
    let (words, index) = lease(&ctx);
    let (foreign_words, foreign_index) = lease(&other);
    let claim = ClaimedRows::claim(ctx.whir_workspace(), count).unwrap();
    let trace_rows = |claim: &ClaimedRows, native, origin| TraceRows {
        stream: None,
        native,
        origin,
        claim: claim.share(),
    };
    let origin = TraceOrigin::new(&case.layout, &case.bytecode);
    let rows = trace_rows(&claim, count, origin.clone());
    let mut different_bytecode = case.bytecode.clone();
    different_bytecode[0].imm ^= 1;
    let different_layout = Layout::new(
        case.layout.log_K_bytecode(),
        case.layout.log_K_ram(),
        case.layout.lowest_address() + 8,
    )
    .unwrap();
    let foreign_bytecode = trace_rows(
        &claim,
        count,
        TraceOrigin::new(&case.layout, &different_bytecode),
    );
    let foreign_layout = trace_rows(
        &claim,
        count,
        TraceOrigin::new(&different_layout, &case.bytecode),
    );
    let short_rows = trace_rows(
        &claim,
        case.program.sheets() * case.index.len() - 1,
        origin.clone(),
    );
    let other_claim = ClaimedRows::claim(other.whir_workspace(), count).unwrap();
    let foreign_claim = trace_rows(&other_claim, count, origin.clone());
    let resident = |words, index, rows| Resident {
        words,
        index,
        rows,
        constant_suffix: None,
    };
    let cases = [
        (
            resident(&foreign_words[..], &foreign_index, &rows),
            "a trace of another proof context",
        ),
        (
            resident(&words[..], &foreign_index, &rows),
            "a trace of another proof context",
        ),
        (
            resident(&words[..2], &index, &rows),
            "a trace of another length or word count",
        ),
        (
            resident(&words[..], &index, &foreign_bytecode),
            "a trace of another bytecode table",
        ),
        (
            resident(&words[..], &index, &foreign_layout),
            "a trace of another layout",
        ),
        (
            resident(&words[..], &index, &short_rows),
            "committed rows that miss a sheet the fold reads",
        ),
        (
            resident(&words[..], &index, &foreign_claim),
            "committed rows without a matching live claim",
        ),
    ];
    for (resident, expected) in cases {
        assert_eq!(
            refusal(
                job.runtime
                    .run_on(
                        &ctx,
                        &resident,
                        &job.program,
                        &call,
                        (PrefixInput::Host(&[]), None),
                        || {}
                    )
                    .map(|(run, _)| run)
            ),
            Some(expected)
        );
    }
    let matching = job
        .runtime
        .run_on(
            &ctx,
            &resident(&words[..], &index, &rows),
            &job.program,
            &call,
            (PrefixInput::Host(&[]), None),
            || {},
        )
        .map(|(run, _)| run);
    assert_eq!(
        refusal(matching),
        None,
        "a matching trace passes the checks"
    );

    let separate = resident_shape(&case).0;
    let device = Device::emulated(&separate).unwrap();
    let elsewhere = device.begin().unwrap();
    let run = job
        .runtime
        .run_on(
            &elsewhere,
            &resident(&words[..], &index, &rows),
            &job.program,
            &call,
            (PrefixInput::Host(&[]), None),
            || {},
        )
        .map(|(run, _)| run);
    assert_eq!(refusal(run), Some("a proof context of another plan"));

    drop((rows, foreign_bytecode, foreign_layout, short_rows, claim));
    let claim = ClaimedRows::claim(ctx.whir_workspace(), count + 1).unwrap();
    let rows = trace_rows(&claim, count, origin);
    let resident = Resident {
        words: &words,
        index: &index,
        rows: &rows,
        constant_suffix: None,
    };
    let run = job
        .runtime
        .run_on(
            &ctx,
            &resident,
            &job.program,
            &call,
            (PrefixInput::Host(&[]), None),
            || {},
        )
        .map(|(run, _)| run);
    assert_eq!(refusal(run), Some("committed rows the plan does not hold"));
}

#[cfg(feature = "cuda")]
mod device {
    use super::*;
    use crate::device::expand::{ExpandCapacity, ExpandSource};
    use crate::device::schedule::{SchedulePlan, TailMode};
    use crate::device::Device;
    use crate::CudaBackend;

    fn check_suffix_fold(fixture: SuffixFold) {
        let case = case_for(Configuration::RV64I, Program::Separating);
        let (mut shape, job, word_ids, index_id) = resident_shape(&case);
        let rows_id = shape
            .table::<u64>(case.rows.len(), ROUTER_SLOTS..=ROUTER_SLOTS)
            .unwrap();
        let device = Device::new(0, &shape).unwrap();
        let ctx = device.begin().unwrap();
        let words: Vec<_> = word_ids
            .into_iter()
            .zip(&case.words)
            .map(|(id, values)| DeviceTable::from_host(&ctx, id, values).unwrap())
            .collect();
        let index = DeviceTable::from_host(&ctx, index_id, &case.index).unwrap();
        let rows = DeviceTable::from_host(&ctx, rows_id, &case.rows).unwrap();
        let [fold_id, _, _, _, scratch_id, eq_id, program_id] = job.layout().tables;
        let eq = DeviceTable::from_host(&ctx, eq_id, &FoldProgram::equality(&case.r_1)).unwrap();
        let program =
            DeviceTable::from_host(&ctx, program_id, case.program.packed_fields()).unwrap();
        let fold = ctx.reserve(fold_id, case.program.fold_fields()).unwrap();
        let scratch = ctx.reserve(scratch_id, SCRATCH_FIELDS).unwrap();
        let len =
            FoldProgram::partial_fields(case.index.len(), fold.len(), case.program.bytecode_rows())
                .unwrap();
        let partials = ctx.reserve(job.layout().partials, len).unwrap();
        let mut inputs: Vec<_> = words.iter().map(DeviceTable::ordered_fields).collect();
        inputs.extend([index.ordered_fields(), rows.ordered_fields()]);
        let addresses = Addresses {
            words: std::array::from_fn(|i| words[i].device()),
            index: index.device(),
            rows: rows.device(),
            program: program.device(),
            eq: eq.device(),
            fold: fold.device(),
            partials: partials.device(),
            counter: counter(scratch.device()),
            cycles: case.index.len(),
            constant_suffix: None,
            crossings_bound: false,
            crossings: [ptr::null(); 2],
            history_fault: ptr::null(),
        };
        let args = suffix_args(&case, addresses, fixture);
        let tables = inputs
            .iter()
            .chain([&fold, &scratch, &eq, &program, &partials]);
        ctx.launch("bjg_router_slots_fold", tables, |stream| {
            // SAFETY: the job sizes all fold buffers and the context tracks
            // every input and output lease through the readback below.
            unsafe { Cuda.launch(Launch::Fold(&args), stream) }
        })
        .unwrap();
        assert_eq!(
            fold.to_host().unwrap(),
            case.folds.concat(),
            "suffix {}",
            fixture.start
        );
    }

    // keep: (c) the single-word warp fold must reproduce every CPU fold field
    #[test]
    #[ignore = "device suite: cargo nextest run --run-ignored only -p binary-jolt-cuda (5090 rental)"]
    fn device_warp_fold_one_word_matches_cpu() {
        check_suffix_fold(WARP_ONE);
    }

    // keep: (c) the wide warp fold must read selectors in the fourth packed word
    #[test]
    #[ignore = "device suite: cargo nextest run --run-ignored only -p binary-jolt-cuda (5090 rental)"]
    fn device_warp_fold_four_words_matches_cpu() {
        check_suffix_fold(WARP_FOUR);
    }

    // keep: (c) the block cutoff is inclusive and both kernels must agree with the CPU
    #[test]
    #[ignore = "device suite: cargo nextest run --run-ignored only -p binary-jolt-cuda (5090 rental)"]
    fn device_fold_suffix_boundary_matches_cpu() {
        check_suffix_fold(AT_BLOCK);
        check_suffix_fold(PAST_BLOCK);
    }

    // keep: (e) on the GPU the rounds and outputs over the uploaded CPU folds reproduce the CPU prover's receipt
    #[test]
    #[ignore = "device suite: cargo nextest run --run-ignored only -p binary-jolt-cuda (5090 rental)"]
    fn device_rounds_match_the_cpu_prover() {
        let case = case(Configuration::RV64I);
        let plan = RouterSlotsPlan::new(&case.schedule, &case.shapes).unwrap();
        let (host, values, _) = host_run(&case);
        let zero = |fields: usize| vec![F128::default(); fields];
        let contents = [
            case.folds.concat(),
            zero(plan.half_fields()),
            route_weights(&case.shapes, &case.weights).unwrap(),
            zero(plan.half_fields()),
            zero(SCRATCH_FIELDS),
        ];
        let mut shape = Shape::new(u32::from(LOG_T), 1, Vec::new());
        let ids = contents
            .each_ref()
            .map(|values| shape.table::<F128>(values.len(), 0..=0).unwrap());
        let lowered = SchedulePlan::new(&mut shape, case.schedule.clone()).unwrap();
        let device = Device::new(0, &shape).unwrap();
        let ctx = device.begin().unwrap();
        let [fold, fold_half, weight, weight_half, scratch] = ids
            .into_iter()
            .zip(&contents)
            .map(|(id, values)| DeviceTable::from_host(&ctx, id, values).unwrap())
            .collect::<Vec<_>>()
            .try_into()
            .ok()
            .unwrap();
        let tables = RouterSlotsTables {
            fold: &fold,
            fold_half: &fold_half,
            weight: &weight,
            weight_half: &weight_half,
            scratch: &scratch,
        };
        let producer = RouterSlots::new(&plan, tables).unwrap();
        let prepared = lowered.prepare(&ctx).unwrap();
        let start = EndState::capture(&tape()).unwrap();
        let run = prepared
            .run(&start, &values, &producer, TailMode::PerRound)
            .unwrap();
        assert_eq!(run.records, host.records);
    }

    // keep: (e) the public CUDA job reproduces the CPU receipt, including a nonzero Exit output and the final sponge, in both submission modes
    #[test]
    #[ignore = "device suite: cargo nextest run --run-ignored only -p binary-jolt-cuda (5090 rental)"]
    fn device_job_matches_the_cpu_prover() {
        for configuration in [Configuration::RV64I, Configuration::from_mask(63).unwrap()] {
            let case = case(configuration);
            let (host, values, _) = host_run(&case);
            let (mut shape, job) = job_shape(&case);
            let cycles = case.index.len();
            shape
                .expand(ExpandCapacity {
                    zicclsm: configuration.zicclsm(),
                    bytecode_rows: case.bytecode.len(),
                    tape: cycles,
                    patches: cycles * MAX_TRACE_WORDS,
                })
                .unwrap();
            let backend = CudaBackend::new(0, &shape).unwrap();
            let session = backend.session(&shape).unwrap();
            let ctx = session.context();
            let (rows, remainder) = case.rows.as_chunks::<4>();
            let empty: &[u64] = &[];
            assert_eq!(remainder, empty);
            let offset = whir::rows_offset(&ctx.device().plan, rows.len()).unwrap();
            let claimed = whir::stage_rows(ctx, offset, rows.len(), &case.rows).unwrap();
            let claim = claimed.share();
            drop(claimed);
            let source = ExpandSource {
                layout: &case.layout,
                bytecode: &case.bytecode,
                rows,
                claim,
                cycles,
                ram_trace: None,
                truth: &|cycle: usize| Some(std::array::from_fn(|word| case.words[word][cycle])),
                suffix: None,
            };
            session.publish_expansion(source).unwrap();
            let start = EndState::capture(&tape()).unwrap();
            let branch = Router::Branch.index();
            if case.exit {
                assert_ne!(host.records.computed[branch], F128::default());
            }
            let wire: Vec<_> = host
                .records
                .rounds
                .iter()
                .flat_map(|round| round.compressed.iter().copied())
                .collect();
            let replay_claim = |run: &Run| {
                replay(
                    &case.schedule,
                    &mut tape(),
                    &mut values.clone(),
                    run,
                    &wire,
                    |_, inputs| Ok(host.records.computed[inputs.recorded.computed.len()]),
                )
                .unwrap()
                .unwrap()
            };
            let expected_claim = replay_claim(&host);
            for mode in [TailMode::Auto, TailMode::PerRound] {
                let run = job
                    .run(&session, &case.r_1, &case.weights, &start, &values, mode)
                    .unwrap();
                assert_eq!(run, host, "{configuration:?} {mode:?}");
                assert_eq!(
                    replay_claim(&run),
                    expected_claim,
                    "{configuration:?} {mode:?}"
                );
            }
        }
    }
}
