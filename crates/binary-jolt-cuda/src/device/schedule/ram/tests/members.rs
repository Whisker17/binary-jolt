//! Each member's host-model run against its CPU core: the output check, the
//! cycle rounds after the address rounds, and the value relation.

use super::super::cycle::chunk_fields;
use super::super::output::{output_member, pack_words, OutputRegions};
use super::super::value::{less_than, value_member, value_params, value_suffix, ValueRegions};
use super::*;
use binary_jolt_kernels::ram_output::RamOutputCore;
use binary_jolt_kernels::{ValEvaluationCore, ValEvaluationMember};
use jolt_sumcheck::{GroupMemberInput, GroupedRounds};

/// One member's table contents in its regions' order, its input claim, its
/// suffix windows and the CPU sink of its reference core.
struct Case<R> {
    member: Member,
    contents: Vec<Vec<F128>>,
    windows: Vec<[usize; 4]>,
    claim: F128,
    cpu: Cpu<R>,
}

impl<R: Reference> Case<R> {
    /// The case's regions on `arena`, in its contents' order.
    fn alloc(&self, arena: &HostArena) -> Vec<Region> {
        self.contents
            .iter()
            .map(|values| alloc(arena, values))
            .collect()
    }
}

/// The output check of `RamOutputCore` over `bits` address bits and `window`.
struct Output(RamOutputCore);

impl Reference for Output {
    fn round(&mut self, squeezed: &[F128], round: usize, claim: F128) -> UnivariatePoly<F128> {
        let bind = (round > 0).then(|| *squeezed.last().unwrap());
        self.0.prove_round(bind, round, claim).unwrap()
    }

    fn finish(&mut self, bind: F128) -> Vec<F128> {
        self.0.finish_rounds(bind).unwrap();
        vec![self.0.final_value()]
    }
}

/// Regions: banks `a`, `b`, `τ`, its equality table, scratch, the final and
/// I/O words, the lift weights and the point table.
fn output_case(bits: usize, window: Range<u64>, seed: u64) -> Case<Output> {
    let entries = 1u64 << bits;
    let words: Vec<_> = (0..entries).map(|k| word(seed << 32 | k)).collect();
    let io: Vec<_> = window.clone().map(|k| word(!seed << 32 | k)).collect();
    let weights: [F128; 64] = std::array::from_fn(|b| field(seed << 8 | b as u64));
    let tau: Vec<_> = (0..bits as u64).map(|k| field(seed << 16 | k)).collect();
    let claim = (window.clone())
        .map(|k| {
            eq(&tau, k)
                * lift(
                    &weights,
                    words[k as usize] ^ io[(k - window.start) as usize],
                )
        })
        .sum();
    let lifted = Arc::new(BitLinearMap::new(&weights));
    let range = window.start as usize..window.end as usize;
    let reference = RamOutputCore::new(Arc::new(words.clone()), range, &io, lifted, &tau).unwrap();
    let [a, b] = bank_fields(bits).unwrap();
    let (equality, windows) = suffix_equality(&tau);
    let mut contents = vec![vec![ZERO; a], vec![ZERO; a], vec![ZERO; b], vec![ZERO; b]];
    contents.extend([tau, equality, dirty_scratch(), pack_words(&words)]);
    contents.extend([
        pack_words(&io),
        weights.to_vec(),
        vec![ZERO; point_fields(bits)],
    ]);
    Case {
        member: output_member(bits),
        contents,
        windows,
        claim,
        cpu: Cpu {
            reference: Output(reference),
            weighted: false,
            degree: 3,
            claim,
            last: None,
            outputs: Vec::new(),
        },
    }
}

/// The output core over regions `r` of an [`output_case`] with `window`.
fn output_core<'a>(
    plan: &'a RamPlan,
    r: &[Region],
    windows: Vec<[usize; 4]>,
    window: Range<u64>,
) -> PairCore<'a, Region> {
    let tables = PairRegions {
        a: [r[0], r[1]],
        b: [r[2], r[3]],
        point: r[4],
        eq: r[5],
        scratch: r[6],
    };
    let source = OutputRegions {
        words: r[7],
        io: r[8],
        lift: r[9],
        table: r[10],
        window: [window.start, window.end],
    };
    PairCore::new(plan, tables, PairSource::Output(source), windows).unwrap()
}

fn output_runs(bits: usize, window: Range<u64>, seed: u64) -> Runs {
    let case = output_case(bits, window.clone(), seed);
    let arena = HostArena::default();
    let r = case.alloc(&arena);
    let schedule = schedule(case.member, false);
    let plan = RamPlan::new(&schedule, case.member).unwrap();
    let core = output_core(&plan, &r, case.windows, window);
    compare(&arena, &core, &schedule, case.claim, case.cpu)
}

/// The launches of a two-column member's `rounds` rounds and terminal.
fn pair_launches(
    rounds: usize,
    prepare: &[&'static str],
    terminal: &[&'static str],
) -> Vec<&'static str> {
    let mut launches = prepare.to_vec();
    launches.extend(std::iter::repeat_n("bjg_ram_pair", rounds));
    launches.extend(terminal);
    launches
}

// keep: (e) the host-model output check matches RamOutputCore round by round and at its output, for empty, interior, edge and full windows
#[test]
fn output_rounds_match_the_cpu_core() {
    for (bits, window) in [
        (1, 0..2),
        (1, 1..1),
        (2, 1..3),
        (3, 0..0),
        (5, 3..17),
        (6, 60..64),
        (7, 0..128),
    ] {
        let runs = output_runs(bits, window.clone(), bits as u64);
        assert_eq!(runs.device, runs.cpu, "bits {bits} window {window:?}");
        let terminal = ["bjg_ram_point", "bjg_ram_words", "bjg_ram_terminal"];
        let expected = pair_launches(bits, &["bjg_ram_reset"], &terminal);
        assert_eq!(runs.launches, expected, "bits {bits}");
    }
}

/// `RamCore`'s cycle rounds, after its address rounds at the prefix draws.
struct Cycle {
    core: RamCore,
    bits: usize,
}

impl Reference for Cycle {
    fn round(&mut self, squeezed: &[F128], round: usize, claim: F128) -> UnivariatePoly<F128> {
        let bind = Some(*squeezed.last().unwrap());
        self.core
            .prove_round(bind, self.bits + round, claim)
            .unwrap()
    }

    fn finish(&mut self, bind: F128) -> Vec<F128> {
        self.core.finish_rounds(bind).unwrap();
        self.core.final_values().unwrap().to_vec()
    }
}

/// Regions: banks `a`, `b`, `r_cycle`, its equality table, scratch, the
/// trace, `Inc`, the initial words, the lift weights, the protected ranges,
/// `gamma`, the point table and the chunk starts.
fn cycle_case(fixture: &Fixture) -> Case<Cycle> {
    let (bits, log_t) = (fixture.bits, fixture.log_t);
    let member = cycle_member(bits, log_t);
    let draws = prefix_draws(member);
    let mut core = fixture.reference();
    let mut claim = fixture.read_claim();
    for round in 0..bits {
        let bind = (round > 0).then(|| draws[round]);
        claim = core
            .prove_round(bind, round, claim)
            .unwrap()
            .evaluate(draws[round + 1]);
    }
    let [a, b] = bank_fields(log_t).unwrap();
    let (equality, windows) = suffix_equality(&fixture.r_cycle);
    let mut contents = vec![vec![ZERO; a], vec![ZERO; a], vec![ZERO; b], vec![ZERO; b]];
    contents.extend([fixture.r_cycle.clone(), equality, dirty_scratch()]);
    contents.extend([fixture.trace_fields(), fixture.inc.clone()]);
    contents.extend([
        pack_initial(&fixture.initial, bits).unwrap(),
        fixture.weights.to_vec(),
    ]);
    contents.extend([
        pack_ranges(&fixture.ranges, bits).unwrap(),
        vec![fixture.gamma],
        vec![ZERO; point_fields(bits)],
    ]);
    contents.push(vec![ZERO; chunk_fields(log_t).unwrap()]);
    Case {
        member,
        contents,
        windows,
        claim,
        cpu: Cpu {
            reference: Cycle { core, bits },
            weighted: false,
            degree: 3,
            claim,
            last: None,
            outputs: Vec::new(),
        },
    }
}

/// The cycle core over regions `r` of a [`cycle_case`].
fn cycle_core<'a>(
    plan: &'a RamPlan,
    r: &[Region],
    windows: Vec<[usize; 4]>,
) -> PairCore<'a, Region> {
    let tables = PairRegions {
        a: [r[0], r[1]],
        b: [r[2], r[3]],
        point: r[4],
        eq: r[5],
        scratch: r[6],
    };
    let source = CycleRegions {
        trace: r[7],
        inc: r[8],
        initial: r[9],
        lift: r[10],
        ranges: r[11],
        gamma: r[12],
        table: r[13],
        chunks: r[14],
        address_bits: plan.member().address_bits,
    };
    PairCore::new(plan, tables, PairSource::Cycle(source), windows).unwrap()
}

/// The cycle rounds' runs with terminal absorbs of `terminals` fields.
fn cycle_runs(fixture: &Fixture, terminals: &[usize]) -> Runs {
    let case = cycle_case(fixture);
    let arena = HostArena::default();
    let r = case.alloc(&arena);
    let schedule = schedule_with(case.member, 3, terminals, false);
    let plan = RamPlan::new(&schedule, case.member).unwrap();
    let core = cycle_core(&plan, &r, case.windows);
    compare(&arena, &core, &schedule, case.claim, case.cpu)
}

// keep: (e) the host-model cycle rounds match RamCore's after its address rounds, with and without protected ranges, across chunk boundaries, at one cycle bit, with one or two terminal absorbs, from a dirty scratch and when run twice
#[test]
fn cycle_rounds_match_the_cpu_core() {
    for (bits, log_t, protected, terminals) in [
        (1, 1, true, &[2][..]),
        (3, 2, false, &[1, 1]),
        (5, 4, true, &[2]),
        (6, 13, true, &[1, 1]),
        (9, 6, false, &[2]),
    ] {
        let fixture = Fixture::new(bits, log_t, protected, (bits * 31 + log_t) as u64);
        let runs = cycle_runs(&fixture, terminals);
        assert_eq!(runs.device, runs.cpu, "bits {bits} log T {log_t}");
        let prepare = [
            "bjg_ram_reset",
            "bjg_ram_point",
            "bjg_ram_words",
            "bjg_ram_chunks",
            "bjg_ram_chunks",
        ];
        let terminal = vec!["bjg_ram_terminal"; terminals.len()];
        let expected = pair_launches(log_t, &prepare, &terminal);
        assert_eq!(runs.launches, expected, "bits {bits} log T {log_t}");
    }
}

/// The RAM member of `ValEvaluationCore`'s group.
struct Value {
    core: ValEvaluationCore,
    member: ValEvaluationMember,
}

impl Reference for Value {
    fn round(&mut self, squeezed: &[F128], round: usize, claim: F128) -> UnivariatePoly<F128> {
        if round == 0 {
            let input = GroupMemberInput {
                slot: self.member.round_group().unwrap().slot,
                coefficient: squeezed[0],
                input_claim: claim,
            };
            self.core.configure(&[input]).unwrap();
        }
        let bind = (round > 0).then(|| *squeezed.last().unwrap());
        let poly = GroupedRounds::prove_round(&mut self.core, bind, round, claim).unwrap();
        self.member.accept_group_round(bind, round).unwrap();
        poly
    }

    fn finish(&mut self, bind: F128) -> Vec<F128> {
        GroupedRounds::finish_rounds(&mut self.core, bind).unwrap();
        self.member.accept_group_finish(bind).unwrap();
        self.member.final_values().unwrap().to_vec()
    }
}

/// Regions: banks `a`, `b`, `r_cycle`, its suffix table, the parameters, the
/// trace, `Inc`, the point table at `a_ram` and scratch.
fn value_case(fixture: &Fixture, protection: Option<F128>, seed: u64) -> Case<Value> {
    let (bits, log_t) = (fixture.bits, fixture.log_t);
    let a_ram: Vec<_> = (0..bits as u64).map(|k| field(seed << 12 | k)).collect();
    let [c_val, c_final] = [field(seed ^ 1), field(seed ^ 2)];
    let ra: Vec<_> = (fixture.trace.addresses.iter())
        .map(|&address| eq(&a_ram, address as u64))
        .collect();
    let (lt, weights) = (less_than(&fixture.r_cycle), equality(&fixture.r_cycle));
    let pw = protection.unwrap_or(ZERO);
    let claim: F128 = (0..1 << log_t)
        .filter(|&j| fixture.trace.stores[j])
        .map(|j| {
            let su = fixture.inc[j];
            (c_val * lt[j] + c_final) * ra[j] * su + c_val * pw * weights[j] * su
        })
        .sum();
    let mut core = ValEvaluationCore::new(
        Arc::clone(&fixture.memory),
        Arc::new(fixture.inc.clone()),
        &fixture.r_cycle,
    )
    .unwrap();
    let member = core
        .ram(ra, Vec::new(), [c_val, c_final], protection)
        .unwrap();
    let [a, b] = bank_fields(log_t).unwrap();
    let (suffix, windows) = value_suffix(&fixture.r_cycle);
    let mut contents = vec![vec![ZERO; a]; 3];
    contents.extend(vec![vec![ZERO; b]; 3]);
    contents.extend([
        fixture.r_cycle.clone(),
        suffix,
        value_params(c_val, c_final, pw).to_vec(),
    ]);
    contents.extend([
        fixture.trace_fields(),
        fixture.inc.clone(),
        point_table(&a_ram),
    ]);
    contents.push(dirty_scratch());
    let draws = prefix_draws(value_member(log_t));
    Case {
        member: value_member(log_t),
        contents,
        windows,
        claim,
        cpu: Cpu {
            reference: Value { core, member },
            weighted: true,
            degree: 4,
            claim: claim * draws[0],
            last: None,
            outputs: Vec::new(),
        },
    }
}

/// The value core over regions `r` of a [`value_case`] over `bits` address bits.
fn value_core<'a>(
    plan: &'a RamPlan,
    r: &[Region],
    windows: Vec<[usize; 4]>,
    bits: usize,
) -> ValueCore<'a, Region> {
    let tables = ValueRegions {
        a: [r[0], r[1], r[2]],
        b: [r[3], r[4], r[5]],
        r_cycle: r[6],
        suffix: r[7],
        params: r[8],
        trace: r[9],
        inc: r[10],
        weights: r[11],
        scratch: r[12],
        address_bits: bits,
    };
    ValueCore::new(plan, tables, windows).unwrap()
}

fn value_runs(fixture: &Fixture, protection: Option<F128>, seed: u64, terminals: &[usize]) -> Runs {
    let case = value_case(fixture, protection, seed);
    let arena = HostArena::default();
    let r = case.alloc(&arena);
    let schedule = schedule_with(case.member, 4, terminals, false);
    let plan = RamPlan::new(&schedule, case.member).unwrap();
    let core = value_core(&plan, &r, case.windows, fixture.bits);
    compare(&arena, &core, &schedule, case.claim, case.cpu)
}

// keep: (e) the host-model value rounds match ValEvaluationCore's RAM relation round by round and at [Ra, S, U], with and without a protection weight, with one or three terminal absorbs, from a dirty scratch and when run twice
#[test]
fn value_rounds_match_the_cpu_core() {
    for (bits, log_t, protection, terminals) in [
        (1, 1, None, &[3][..]),
        (3, 2, Some(field(9)), &[1, 1, 1]),
        (5, 5, None, &[3]),
        (6, 13, Some(field(3)), &[3]),
    ] {
        let fixture = Fixture::new(bits, log_t, false, (bits * 17 + log_t) as u64);
        let runs = value_runs(&fixture, protection, log_t as u64, terminals);
        assert_eq!(runs.device, runs.cpu, "bits {bits} log T {log_t}");
        let mut expected = vec!["bjg_ram_reset"];
        expected.extend(vec!["bjg_ram_value"; log_t]);
        expected.extend(vec!["bjg_ram_terminal"; terminals.len()]);
        assert_eq!(runs.launches, expected, "bits {bits} log T {log_t}");
    }
}

/// The reply to `core`'s first round on `arena`, and the launches it ran.
fn first_round<C: Core>(
    arena: &HostArena,
    core: &C,
    member: Member,
) -> (Result<Vec<F128>, Failure>, Vec<&'static str>) {
    let schedule = schedule(member, false);
    let index = core.plan().steps()[0].index;
    let reply = Device::new(arena, core, &schedule).run(index, &prefix_draws(member), 1);
    (reply, arena.take_log())
}

// keep: (e) on the host model, an address past the point table fails the launch, as the device traps: a wide cycle trace address, initial word address or value trace address
#[test]
fn wide_addresses_fail_the_launch() {
    let (bits, log_t) = (3, 2);
    let fixture = Fixture::new(bits, log_t, true, 11);
    let wide_trace = pack_words(&[0, 1 << bits, 2, 3]);
    let wide_initial = vec![F128::from_raw(1 << bits | 5 << 64)];
    for (slot, wide) in [(7, &wide_trace), (9, &wide_initial)] {
        let mut case = cycle_case(&fixture);
        case.contents[slot] = wide.clone();
        let arena = HostArena::default();
        let r = case.alloc(&arena);
        let schedule = schedule(case.member, false);
        let plan = RamPlan::new(&schedule, case.member).unwrap();
        let core = cycle_core(&plan, &r, case.windows);
        let (status, log) = first_round(&arena, &core, case.member);
        assert_eq!(status, Err(Failure::Sink), "{slot}");
        assert_eq!(log.len(), if slot == 7 { 4 } else { 3 }, "{log:?}");
    }
    let mut case = value_case(&fixture, None, 1);
    case.contents[9] = wide_trace;
    let arena = HostArena::default();
    let r = case.alloc(&arena);
    let schedule = schedule(case.member, false);
    let plan = RamPlan::new(&schedule, case.member).unwrap();
    let core = value_core(&plan, &r, case.windows, bits);
    let (status, log) = first_round(&arena, &core, case.member);
    assert_eq!(
        (status, log),
        (Err(Failure::Sink), vec!["bjg_ram_reset", "bjg_ram_value"])
    );
}

// keep: (b) a run refuses a producer planned for another schedule with the same producer ops: the widened first squeeze moves the round challenge, so the planned bind would open the final word at the extra prefix draw
#[cfg(not(feature = "cuda"))]
#[test]
fn a_run_refuses_a_plan_of_another_schedule() {
    use crate::device::schedule::{PreparedSchedule, SchedulePlan, TailMode};
    use crate::device::{ProofContext, Shape};
    use binary_jolt_transcript::schedule::EndState;
    use std::sync::Mutex;

    let planned = one_bit_output(&[squeeze(1, 1)], 1);
    let widened = one_bit_output(&[squeeze(1, 2)], 1);
    let plan = RamPlan::new(&planned, output_member(1)).unwrap();
    for step in plan.steps() {
        let op = widened.ops()[step.index];
        assert_eq!(plan.step_for(step.index, op), Ok(step.step));
    }

    // Without the schedule check, the host model opens at the wrong draw.
    let case = output_case(1, 0..0, 3);
    let arena = HostArena::default();
    let r = case.alloc(&arena);
    let core = output_core(&plan, &r, case.windows.clone(), 0..0);
    let mut sink = Device::new(&arena, &core, &widened);
    let mut fields = values(&widened, case.claim);
    let run = run_host(&widened, &mut tape(), &mut fields, &mut sink).unwrap();
    let words = case.contents[7][0].to_raw();
    let weights: &[F128; 64] = case.contents[9].as_slice().try_into().unwrap();
    let [low, high] = [words as u64, (words >> 64) as u64].map(|word| lift(weights, word));
    let opening = |r: F128| (F128::one() + r) * low + r * high;
    let draws = &run.records.squeezed;
    assert_eq!(run.records.computed, [opening(draws[1])]);
    assert_ne!(opening(draws[1]), opening(draws[2]));

    let mut shape = Shape::new(0, 1, Vec::new());
    let sizes = case.contents.iter().map(|values| values.len().max(1));
    let ids: Vec<_> = sizes
        .map(|len| (shape.table::<F128>(len, 0..=0).unwrap(), len))
        .collect();
    let lowered = [widened, planned].map(|schedule| {
        let lowered = SchedulePlan::new(&mut shape, schedule.clone()).unwrap();
        (lowered, schedule)
    });
    let ctx = ProofContext::unsubmitted(&shape).unwrap();
    let t: Vec<_> = (ids.into_iter())
        .map(|(id, len)| ctx.reserve(id, len).unwrap())
        .collect();
    let tables = OutputTables {
        a: [&t[0], &t[1]],
        b: [&t[2], &t[3]],
        tau: &t[4],
        eq: &t[5],
        scratch: &t[6],
        words: &t[7],
        io: &t[8],
        lift: &t[9],
        table: &t[10],
        window: 0..0,
    };
    let producer = FoldedOutput::new(&plan, tables, case.windows).unwrap();
    // The context submits nothing: an admitted run fails at its first upload,
    // which precedes every enqueue.
    let start = EndState::capture(&tape()).unwrap();
    let [refused, admitted] = lowered.map(|(lowered, schedule)| {
        let commands = ctx.reserve(lowered.command_id, lowered.commands.len());
        let prepared = PreparedSchedule {
            plan: &lowered,
            commands: commands.unwrap(),
            graph: Mutex::new(None),
        };
        let values = values(&schedule, case.claim);
        prepared.run(&start, &values, &producer, TailMode::PerRound)
    });
    assert!(
        matches!(refused, Err(ScheduleError::ForeignSchedule)),
        "{refused:?}"
    );
    assert!(
        matches!(admitted, Err(ScheduleError::Gpu(_))),
        "{admitted:?}"
    );
}

#[cfg(feature = "cuda")]
mod device;
