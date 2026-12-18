use super::super::PortBinding;
use super::mixed::{delta, Scenario, CALLS};
use super::resident::{check_programs, sealed::Native, Dispatch, HistoryView, ResidentBatch};
use super::*;
use crate::device::schedule::ram::batch::Batch;
use crate::device::schedule::ram::joint::{Driver, Program, Provider};
use binary_jolt_arith::Layout as ProgramLayout;
use binary_jolt_kernels::ram::RamOptions;
use binary_jolt_transcript::schedule::{Op, Schedule};
use binary_jolt_verifier::points::{self, eq_index, lt, WordLift};
use jolt_transcript::TAG_BYTES;
use std::error::Error;

const ZERO: F128 = F128::from_raw(0);
const ONE: F128 = F128::from_raw(1);

#[repr(C)]
struct Inputs {
    history: HistoryView,
    data: u64,
    scratch: u64,
    result: u64,
    fields: u64,
    mode: u64,
}
const _: () = assert!(size_of::<Inputs>() == size_of::<HistoryView>() + 40);

#[cfg(feature = "cuda")]
extern "C" {
    fn bjg_ram_explicit(
        args: *const Inputs,
        read: *const Driver,
        count: u32,
        value: *const Driver,
        progress: Handle,
        stream: Handle,
    ) -> Status;
}

pub(super) fn compile(bits: usize) -> Result<Program, Box<dyn Error>> {
    fixture_program(bits, Scenario::Mixed, false)
}

pub(super) fn fixture_program(
    bits: usize,
    scenario: Scenario,
    shifted: bool,
) -> Result<Program, Box<dyn Error>> {
    let mut shape = Shape::new(9, 1, Vec::new());
    let layout = ProgramLayout::new(8, bits.max(8), 0).map_err(|_| invalid())?;
    let (batch, program) = if bits == 0 {
        Batch::value_fixture(&mut shape, &layout)?
    } else {
        let (plan, recipe) = super::mixed::plans(bits, scenario)?;
        let counts = recipe.counts();
        let ports = super::mixed::port_layout(&mut shape, &plan, &recipe, 0)?;
        Batch::read_fixture(&mut shape, &layout, ports, counts, bits == 8)?
    };
    if !shifted {
        return Ok(program);
    }
    let original = batch.schedule();
    let (fields, digests, nonces) = original.slot_counts();
    let mut builder = Schedule::builder(fields, digests, nonces);
    for op in std::iter::once(Op::Label(&[0; TAG_BYTES])).chain(original.ops().iter().copied()) {
        builder.push(op).map_err(|_| invalid())?;
    }
    let script = builder
        .build(original.batch_claim())
        .map_err(|_| invalid())?;
    let batch = Batch::declare(&mut shape, script, batch.members, 0..=0)?;
    let providers = [Provider::Registers, Provider::Ram, Provider::Output];
    Ok(Program::compile(
        bits,
        9,
        &providers[..batch.members.len()],
        &batch,
    )?)
}

// keep: (e) Matching geometry cannot authorize a shifted script or reordered phases.
#[test]
fn explicit_driver_shapes_match_the_verifier_windows() -> Result<(), Box<dyn Error>> {
    let value = compile(0)?;
    let other_value = fixture_program(0, Scenario::Mixed, true)?;
    for bits in [8, 21, 25] {
        let read = compile(bits)?;
        let expected = [&read, &value];
        if bits == 8 {
            for scenario in [Scenario::Empty, Scenario::Sponge] {
                check_programs([&fixture_program(bits, scenario, false)?, &value], expected)?;
            }
        }
        let other_read = fixture_program(bits, Scenario::Mixed, true)?;
        check_programs(expected, expected)?;
        for actual in [[&other_read, &value], [&read, &other_value]] {
            assert!(matches!(
                check_programs(actual, expected),
                Err(ScheduleError::ForeignSchedule)
            ));
        }
        for program in expected {
            let drivers = program.drivers();
            assert!(drivers
                .iter()
                .flat_map(Driver::ops)
                .eq(0..program.ops().len()));
            let rounds = program
                .ops()
                .iter()
                .filter(|op| matches!(op, Op::AbsorbRound { .. }))
                .count();
            assert!(drivers.iter().flat_map(Driver::rounds).eq(0..rounds));
        }
        let phases = bits.div_ceil(RamOptions::default().phase_bits);
        assert_eq!(read.drivers().len(), phases);
        if phases > 1 {
            let mut swapped = read.clone();
            swapped.swap_phases();
            assert!(matches!(
                check_programs([&swapped, &value], expected),
                Err(ScheduleError::ForeignSchedule)
            ));
        }
    }
    Ok(())
}

#[expect(
    clippy::unwrap_used,
    reason = "the masked vertex fits the bound prefix"
)]
fn eq(r: &[F128], index: usize) -> F128 {
    eq_index(r, index & ((1 << r.len()) - 1)).unwrap()
}
fn mle(pt: &[F128], values: &[F128]) -> F128 {
    values
        .iter()
        .enumerate()
        .fold(ZERO, |v, (i, w)| v + eq(pt, i) * *w)
}
fn extensions(prefix: &[F128], bits: usize) -> impl Iterator<Item = Vec<F128>> + '_ {
    let remaining = bits - prefix.len();
    (0..1usize << remaining).map(move |h| {
        let mut full = prefix.to_vec();
        full.extend((0..remaining).map(|k| F128::from_raw(((h >> k) & 1) as u128)));
        full
    })
}
#[expect(
    clippy::unwrap_used,
    reason = "compare the bound prefix of the same point"
)]
fn point(q: &[F128], r: &[F128]) -> F128 {
    points::eq(&q[..r.len()], r).unwrap()
}
fn evaluate(wire: &[F128], x: F128) -> F128 {
    let degree = wire.len() - 1;
    let high = wire[1..degree].iter().rev().fold(ZERO, |v, c| v * x + *c);
    wire[0] + x * (wire[degree] + x * high)
}

const KEYS: [usize; 5] = [7, 0, 0, 9, 12];
const SLOTS: [usize; 4] = [2, 0, 1, 3];

fn mask(a: &[F128], suffix: usize) -> F128 {
    (8..13)
        .filter(|k| k >> a.len() == suffix)
        .fold(ZERO, |v, k| v + eq(a, k))
}

struct Transcript(F128);
impl Transcript {
    fn absorb(&mut self, x: F128) {
        self.0 = self.0 * F128::from_raw(7) + x + F128::from_raw(0xfeed);
    }
    fn draw(&mut self) -> F128 {
        self.absorb(ZERO);
        self.0
    }
    fn check_draws(&mut self, draws: &[F128]) {
        for draw in draws {
            assert_eq!(*draw, self.draw());
        }
    }
    fn round(&mut self, wire: &[F128], draw: F128) {
        for &v in wire {
            self.absorb(v);
        }
        assert_eq!(self.draw(), draw);
    }
}

fn verify(
    initial: &[u64],
    image: &[u64],
    lift: &WordLift<F128>,
    bits: usize,
    d: &[F128],
    r: &[F128],
    scenario: Scenario,
) -> Result<(), Box<dyn Error>> {
    let mut tx = Transcript(ZERO);
    let mut reads: [Vec<_>; 4] = std::array::from_fn(|_| Vec::new());
    let mut changes: [Vec<_>; 4] = std::array::from_fn(|_| Vec::new());
    let mut before = initial.to_vec();
    for (cycle, ports, n) in CALLS {
        if !scenario.live(cycle - 1) {
            continue;
        }
        for (p, port) in ports.iter().enumerate() {
            for (j, key) in port.clone().enumerate() {
                reads[cycle].push((key, r[12] * F128::from_raw((5 + 32 * p + j) as u128)));
            }
        }
        for j in 0..n {
            let change = delta(cycle, j);
            changes[cycle].push((7 + j, lift.evaluate(change)));
            before[7 + j] ^= change;
        }
    }
    let comparisons = if scenario == Scenario::Mixed { 2 } else { 0 };
    for (k, cycle) in [0, 3].into_iter().take(comparisons).enumerate() {
        let rho = tx.draw();
        let beta = tx.draw();
        assert_eq!(r[6 + 2 * k..8 + 2 * k], [rho, beta]);
        let mut target = ZERO;
        for lane in 0..2 {
            let key = KEYS[cycle] + lane;
            let old = if cycle == 0 {
                initial[key]
            } else {
                before[key]
            };
            let w = beta * eq(&[rho], lane);
            target += w * lift.evaluate(old);
            reads[cycle].push((key, r[10 + k] * w));
            if cycle == 3 {
                changes[cycle].push((key, lift.evaluate(old ^ image[key])));
            }
        }
        assert_eq!(r[1 + 2 * k], target);
        tx.absorb(target);
    }
    assert_eq!(r[5], F128::from_raw((2 * comparisons) as u128));
    tx.absorb(F128::from_raw(0x5250));
    let q = &r[14..14 + bits];
    tx.check_draws(q);
    assert!(q.iter().all(|x| *x != ZERO && *x != ONE));
    let gamma = tx.draw();
    assert_eq!(r[13], gamma);
    assert_ne!(gamma, ZERO);
    tx.check_draws(&r[10..10 + comparisons]);
    tx.check_draws(&r[12..13]);
    let native = lift.evaluate(before[12] ^ image[12]);
    let lifted = |words: &[u64]| words.iter().map(|v| lift.evaluate(*v)).collect::<Vec<_>>();
    let (start_image, final_image) = (lifted(initial), lifted(image));
    let tau = &d[80..89];
    let address = |a: &[F128]| {
        let mut cells = vec![ZERO; 256];
        let width = a.len();
        for (key, v) in start_image.iter().enumerate() {
            cells[key >> width] += eq(a, key) * *v;
        }
        let mut sum = ZERO;
        let mut padding = ONE;
        for (c, key) in KEYS.into_iter().enumerate() {
            let t = eq(tau, c);
            padding += t;
            sum += t * eq(a, key) * cells[key >> width];
            if c == 4 {
                let delta = native * eq(a, key);
                cells[key >> width] += delta;
                sum += t * delta * gamma * mask(a, key >> width);
                continue;
            }
            for &(k, w) in &reads[c] {
                sum += w * eq(a, k) * cells[k >> width];
            }
            for &(k, w) in &changes[c] {
                let suffix = k >> width;
                let delta = w * eq(a, k);
                cells[suffix] += delta;
                sum += t * delta * gamma * mask(a, suffix) * point(q, a) * eq(&q[width..], suffix);
            }
        }
        sum + padding * eq(a, 0) * cells[0]
    };
    let out = bits == 8;
    let start = 2 + usize::from(out);
    for _ in 0..start {
        tx.absorb(ONE);
    }
    tx.check_draws(&r[400..400 + start]);
    let draws = &r[400 + start..400 + start + bits + 9];
    let (a, cycle) = draws.split_at(bits);
    let project =
        |events: &[(usize, F128)]| events.iter().fold(ZERO, |v, (i, w)| v + eq(a, *i) * *w);
    let mut val = mle(a, &start_image);
    let mut values = [ZERO; 5];
    let mut read_weights = [ZERO; 4];
    let mut writes = [ZERO; 4];
    let pw = gamma * mask(a, 0);
    let protect = pw * point(q, a);
    let n = scenario.families();
    for (c, slot) in SLOTS.into_iter().enumerate() {
        values[c] = val;
        read_weights[c] = project(&reads[c]);
        writes[c] = project(&changes[c]);
        val += writes[c];
        if slot < n {
            assert_eq!(r[60 + slot], read_weights[c] * eq(cycle, c));
            assert_eq!(r[60 + n + slot], writes[c] * eq(cycle, c));
            assert_eq!(r[80 + slot], ZERO);
            assert_eq!(r[80 + n + slot], writes[c] * eq(&r[452..461], c));
        }
    }
    values[4] = val + pw * native;
    val += eq(a, 12) * native;
    assert_eq!(val, mle(a, &final_image));
    let ra = |pt: &[F128]| {
        KEYS.iter()
            .enumerate()
            .fold(eq(a, 0), |v, (i, k)| v + eq(pt, i) * (eq(a, 0) + eq(a, *k)))
    };
    let value = |pt: &[F128]| (0..5).fold(val, |v, i| v + eq(pt, i) * (values[i] + val));
    assert_eq!(r[56], ra(cycle));
    assert_eq!(r[57], value(cycle));
    assert_eq!(r[52], draws[bits - 5..].iter().fold(ONE, |v, x| v * *x));
    if out {
        assert_eq!(r[58], val);
    }
    for j in 0..bits + 9 {
        for x in [ZERO, ONE, F128::from_raw(17), F128::from_raw(51)] {
            let mut pt = draws[..j].to_vec();
            pt.push(x);
            let ram = if j < bits {
                address(&pt)
            } else {
                let z = &pt[bits..];
                extensions(z, 9).fold(ZERO, |sum, full| {
                    let weight = point(tau, &full);
                    sum + value(&full) * (ra(&full) * weight + mle(&full, &read_weights))
                        + protect * weight * mle(&full, &writes)
                })
            };
            let reg = pt.iter().enumerate().fold(ONE, |v, (k, y)| {
                v * if k < bits - 5 { ONE + *y } else { *y }
            });
            let output = if !out {
                ZERO
            } else if j < bits {
                extensions(&pt, bits).fold(ZERO, |v, full| {
                    v + point(&d[96..104], &full) * mle(&full, &final_image)
                })
            } else {
                pt[bits..]
                    .iter()
                    .fold(val * point(&d[96..104], a), |v, y| v * (ONE + *y))
            };
            assert_eq!(
                evaluate(&r[96 + 5 * j..100 + 5 * j], x),
                r[400] * reg + r[401] * ram + r[402] * output,
                "Read {bits}/{j}"
            );
        }
        tx.round(&r[96 + 5 * j..100 + 5 * j], draws[j]);
    }
    assert_eq!(r[53..56], [ZERO; 3]);
    for &word in &r[52..58 + usize::from(out)] {
        tx.absorb(word);
    }
    tx.check_draws(&r[313..315]);
    assert_eq!(r[315], r[313] * pw);
    tx.absorb(ONE);
    tx.absorb(ONE);
    tx.check_draws(&r[450..452]);
    let value_draws = &r[452..461];
    assert_eq!(r[75], ra(value_draws));
    assert_eq!(r[72], value_draws.iter().fold(ONE, |v, x| v * *x));
    for j in 0..9 {
        for x in [0, 1, 7, 11, 19].map(F128::from_raw) {
            let mut pt = value_draws[..j].to_vec();
            pt.push(x);
            let reg = pt.iter().fold(ONE, |v, y| v * *y);
            let mut change = ZERO;
            for full in extensions(&pt, 9) {
                let less = lt(&full, cycle).map_err(|_| invalid())?;
                let weight = r[314] + r[313] * less;
                let mut store = eq(&full, 4);
                if scenario == Scenario::Mixed {
                    store += eq(&full, 3);
                }
                let inc = d[256] * eq(&full, 0) + native * eq(&full, 4);
                let tagged = mle(&full, &writes);
                change += tagged * weight
                    + store * inc * (weight * ra(&full) + r[315] * point(cycle, &full));
            }
            assert_eq!(
                evaluate(&r[256 + 5 * j..261 + 5 * j], x),
                r[450] * reg + r[451] * change,
                "Value {j}"
            );
        }
        tx.round(&r[256 + 5 * j..261 + 5 * j], value_draws[j]);
    }
    assert_eq!(r[73..75], [ZERO; 2]);
    for &word in &r[72..76] {
        tx.absorb(word);
    }
    assert_eq!(r[4], tx.0);
    Ok(())
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
#[repr(u64)]
pub(super) enum Mode {
    Valid,
    Generation,
    Invocation,
    DrawCount,
    LateFailure,
    NoLaunch,
    MissingValue,
    MissingAbsorption,
}
impl Mode {
    pub(super) fn cases(bits: usize) -> Vec<Self> {
        let mut cases = if bits == 8 {
            vec![
                Self::NoLaunch,
                Self::Generation,
                Self::Invocation,
                Self::Valid,
                Self::LateFailure,
                Self::MissingValue,
                Self::MissingAbsorption,
            ]
        } else {
            vec![]
        };
        cases.extend([Self::DrawCount, Self::Valid]);
        cases
    }
}
struct Explicit<'a> {
    mode: Mode,
    data: &'a DeviceTable<F128>,
    scratch: &'a DeviceTable<F128>,
    result: &'a DeviceTable<F128>,
}

impl Native for Explicit<'_> {
    fn tables(&self) -> Vec<&DeviceTable<F128>> {
        vec![self.data, self.scratch, self.result]
    }
    fn launch(&self, run: Dispatch<'_>, stream: Handle) -> Option<Status> {
        if self.mode == Mode::NoLaunch {
            return None;
        }
        let args = Inputs {
            history: run.history,
            mode: self.mode as u64,
            data: address(self.data),
            scratch: address(self.scratch),
            result: address(self.result),
            fields: self.scratch.len() as u64,
        };
        #[cfg(feature = "cuda")]
        // SAFETY: the fixture fixes all lengths and retains the leases through the stream edge.
        unsafe {
            Some(bjg_ram_explicit(
                &raw const args,
                run.read.as_ptr(),
                run.read.len() as u32,
                run.value,
                run.progress,
                stream,
            ))
        }
        #[cfg(not(feature = "cuda"))]
        {
            let _ = (&args, stream);
            Some(ERROR_NO_DEVICE)
        }
    }
}

type Attempt<'a> = (
    Mode,
    PortBinding<'a>,
    HistoryIdentity,
    u64,
    DeviceTable<F128>,
);

#[expect(
    clippy::too_many_arguments,
    reason = "borrow the real replay buffers through the driver handoff"
)]
pub(super) fn check_joint(
    ctx: &ProofContext,
    batches: &[Attempt<'_>],
    trace: &RamTrace,
    incoming: &IncomingImage,
    scratch: &DeviceTable<F128>,
    initial: &[u64],
    image: &[u64],
    bit: &[F128],
    data_id: TableId<F128>,
    scenario: Scenario,
) -> Result<(), Box<dyn Error>> {
    let lift = WordLift::new(bit).map_err(|_| invalid())?;
    let mut d = [ZERO; 896];
    for (i, cell) in d[80..104].iter_mut().enumerate() {
        *cell = F128::from_raw(11 + i as u128 * 37);
    }

    d[160..166].copy_from_slice(bit);
    d[170] = F128::from_raw(8 | (13 << 64));
    if scenario == Scenario::Mixed {
        d[256] = lift.evaluate(0x1800);
    }
    let sponge = if scenario.live(1) { delta(2, 5) } else { 0 };
    d[260] = lift.evaluate(initial[12] ^ sponge ^ image[12]);
    for i in 0..48 {
        d[192 + i] = if i < 16 {
            eq(&d[80..84], i)
        } else {
            eq(&d[84..89], i - 16)
        };
    }

    let data = DeviceTable::from_host(ctx, data_id, &d)?;
    let bits = trace.address_bits();
    let read = fixture_program(bits, scenario, false)?;
    let value = compile(0)?;
    let shifted = fixture_program(bits, scenario, true)?;
    let read_end = read.ops().len() as u128;
    let value_end = value.ops().len() as u128;
    let last_op = |f: fn(&Op) -> bool| {
        value
            .ops()
            .iter()
            .rposition(f)
            .ok_or_else(invalid)
            .map(|i| i as u128)
    };
    let last_round = last_op(|op| matches!(op, Op::AbsorbRound { .. }))?;
    let terminal = last_op(|op| matches!(op, Op::Squeeze { .. }))? + 1;
    for (mode, binding, id, invocation, result) in batches {
        let batch = ResidentBatch {
            expected: *id,
            invocation: *invocation,
            incoming,
            trace,
            read: &read,
            value: &value,
        };
        assert!(binding.indexed_projection(*id, *invocation).is_err());
        let adapter = Explicit {
            mode: *mode,
            data: &data,
            scratch,
            result,
        };
        let enqueue = |candidate| binding.enqueue_resident(ctx, candidate, &adapter);
        assert!(matches!(
            enqueue(ResidentBatch {
                read: &shifted,
                ..batch
            }),
            Err(ScheduleError::ForeignSchedule)
        ));
        if *mode == Mode::LateFailure {
            let prior = batches
                .iter()
                .find(|a| a.0 == Mode::Valid)
                .ok_or_else(invalid)?
                .3;
            assert!(enqueue(ResidentBatch {
                invocation: prior,
                ..batch
            })
            .is_err());
        }
        let submitted = enqueue(batch);
        if *mode == Mode::NoLaunch {
            assert!(matches!(submitted, Err(ScheduleError::Unsupported { .. })));
            assert!(binding.indexed_projection(*id, *invocation).is_err());
        } else {
            submitted?;
        }
    }
    // No host read separates a rejected submission from its successor.
    let mut successful: Option<(&PortBinding<'_>, IndexedProjection, F128)> = None;
    for (mode, binding, id, invocation, result) in batches {
        if *mode == Mode::NoLaunch {
            continue;
        }
        let drained = binding.indexed_projection(*id, *invocation);
        let projection = if *mode == Mode::Valid {
            drained?
        } else {
            assert!(
                matches!(drained, Err(ScheduleError::Unsupported { .. })),
                "{mode:?}"
            );
            binding.pending(*id, *invocation)?.projection
        };
        assert_eq!(projection.invocation(), *invocation);
        let (words, fault) = projection.pending_image(*id, *invocation)?;
        assert!(words.is_read_only() && fault.is_read_only());
        assert!(projection.bit().is_read_only() && projection.address().is_read_only());
        for slot in 0..scenario.families() {
            let family = projection.family(slot)?;
            assert_eq!(family.live(), usize::from(scenario.live(slot)));
            let expected = scenario.live(slot).then_some(true);
            let header = family.headers().map(|h| match h {
                RetainedHeaders::Crossing(t) => t.is_read_only(),
                RetainedHeaders::Call(t) => t.is_read_only(),
            });
            assert_eq!(header, expected);
            assert_eq!(family.data().map(DeviceTable::is_read_only), expected);
        }
        let populated = (scenario != Scenario::Empty).then_some(true);
        assert_eq!(
            projection.records().map(DeviceTable::is_read_only),
            populated
        );
        assert_eq!(
            projection.prefix().map(DeviceTable::is_read_only),
            populated
        );
        let r = result.to_host()?;
        if *mode == Mode::LateFailure {
            let (prior, cached, last_draw) = successful.as_ref().ok_or_else(invalid)?;
            // The last Value squeeze runs, but rejection prevents the cursor advance.
            assert_eq!(r[2].to_raw(), (last_round << 32) + read_end);
            assert_eq!([r[460], r[4]], [*last_draw; 2]);
            let (prior_image, prior_fault) = cached.pending_image(*id, cached.invocation())?;
            assert!(!words.lease.same_claim(&prior_image.lease));
            assert!(!fault.lease.same_claim(&prior_fault.lease));
            assert_eq!(cached.identity(), *id);
            assert_ne!(cached.invocation(), *invocation);
            assert!(prior.indexed_projection(*id, *invocation).is_err());
            assert!(cached.pending_image(*id, *invocation).is_err());
            assert!(binding
                .indexed_projection(*id, cached.invocation())
                .is_err());
            assert!(projection.pending_image(*id, cached.invocation()).is_err());
        }
        if *mode == Mode::MissingAbsorption {
            assert_eq!(r[2].to_raw() >> 32, terminal);
        }
        let clean = matches!(mode, Mode::Valid | Mode::MissingValue);
        assert_eq!(fault.to_host()?[0] == 0, clean, "{mode:?}");
        assert_eq!(r[0] == ZERO, clean, "{mode:?}");
        if *mode != Mode::Valid {
            continue;
        }
        assert_eq!(r[2].to_raw(), (value_end << 32) + read_end);
        let at = 402 + usize::from(bits == 8);
        assert_eq!(projection.address().to_host()?, r[at..at + bits]);
        verify(initial, image, &lift, bits, &d, &r, scenario)?;
        successful = Some((binding, projection, r[460]));
    }
    Ok(())
}

// keep: (e) A stale or partial terminal stamp must fail even with no device fault.
#[test]
fn drain_requires_both_terminal_absorptions() -> Result<(), ScheduleError> {
    use super::super::check_completion;
    let stamps = [7, 11];
    let complete = [3, 7, 8, 0, 0, 0, 7, stamps[0], 7, stamps[1]];
    let check = |words: &[u64]| check_completion(words, 3, 7, 8, stamps);
    check(&complete)?;
    for word in [0, 1, 2, 6, 7, 8, 9] {
        let mut stale = complete;
        stale[word] -= 1;
        assert!(check(&stale).is_err());
    }
    assert!(check(&complete[..8]).is_err());
    Ok(())
}
