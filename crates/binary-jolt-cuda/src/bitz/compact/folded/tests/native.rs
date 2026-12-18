use std::ffi::c_void;

use binary_jolt_integer::{ProofPrime, Residue};
use binary_jolt_transcript::schedule::{
    BatchClaim, Channel, EndState, Failure, FieldSource, Op, RoundEncoding, RoundForm, RunRecords,
    Schedule, ValueRange, Values,
};
use binary_jolt_verifier::transcript::BinaryJoltTranscript;
use jolt_field::F128;

use super::super::{FixtureLayout, Handle, RecordTables, ZerocheckProducer};
use super::{
    layout_for, oracle, raw, Case, CompactSource, FoldedZerocheckLayout, OuterChallenges,
    RecordMetadata, Step, B, SOURCE,
};
use crate::device::schedule::{Producer, ProducerStep, SchedulePlan, TailMode};
use crate::device::{
    Device, DeviceTable, DeviceTelemetry, ProofContext, Shape, TableId, BITZ_FRONT,
};

fn schedule(rounds: usize, terminals: usize, outer: bool) -> Schedule {
    let mut builder = Schedule::builder(2 + rounds.max(terminals) as u32, 0, rounds as u32);
    let mut push = |op| builder.push(op).unwrap();
    let range = |start, len| ValueRange { start, len };
    let absorb = |channel, values, source| Op::Absorb {
        channel,
        values,
        source,
    };
    let (inputs, coefficients) = (range(0, 1), range(1, 1));
    for round in 0..rounds as u32 {
        let form = if outer {
            let coordinate = 2 + round;
            RoundForm::EqualityFactored { coordinate }
        } else {
            RoundForm::Plain { degree: 2 }
        };
        push(Op::AbsorbRound {
            round,
            form,
            encoding: RoundEncoding::Private,
        });
        let nonce = round;
        push(Op::Grind { bits: 1, nonce });
        push(Op::Squeeze { into: coefficients });
    }
    let outputs = range(2, terminals as u32);
    push(absorb(Channel::Public, outputs, FieldSource::Computed));
    let claim = BatchClaim {
        inputs,
        coefficients,
    };
    builder.build((rounds != 0).then_some(claim)).unwrap()
}

struct Arena<S> {
    device: Device,
    fixture: FixtureLayout,
    stages: Vec<S>,
    template: SchedulePlan,
    addresses: Option<[usize; 2]>,
    previous: Option<CompactSource>,
}

pub(crate) struct Runner<S>(Option<Arena<S>>);

impl<S> Runner<S> {
    pub(crate) fn new() -> Self {
        Self(None)
    }

    pub(crate) fn run<T>(
        &mut self,
        case: Case<'_, '_>,
        outer: bool,
        declare: impl Fn(&mut Shape, &RecordMetadata) -> S,
        run: impl for<'a> FnOnce(
            &'a S,
            &ProofContext,
            RecordTables<'a>,
            &'a RecordMetadata,
            &SchedulePlan,
        ) -> T,
    ) -> T {
        let meta = case.records;
        let layout = meta.layout();
        let (rounds, terminals) = if outer {
            (layout.log_slots(), 3 * layout.equation_slots())
        } else {
            (layout.log_bits(), 1)
        };
        let tape = schedule(rounds, terminals, outer);
        if matches!(case.step, Step::Single | Step::First) {
            self.0 = None;
            let mut shape = Shape::new(0, 1, Vec::new());
            let mut stages = vec![declare(&mut shape, meta)];
            let fixture = if case.step == Step::First {
                let b = RecordMetadata::new(case.fq, &layout_for(&B, 3)).unwrap();
                stages.push(declare(&mut shape, &b));
                meta.declare_replay_binding(&mut shape, &b).unwrap()
            } else {
                meta.declare_binding(&mut shape, 2).unwrap()
            };
            let template = SchedulePlan::declare_fq(&mut shape, tape.clone()).unwrap();
            self.0 = Some(Arena {
                device: Device::new(0, &shape).unwrap(),
                fixture,
                stages,
                template,
                addresses: None,
                previous: None,
            });
        }
        let arena = self.0.as_mut().unwrap();
        let stage = &arena.stages[usize::from(case.step == Step::Second)];
        let plan = arena.template.bind_fq(tape, *case.fq.modulus()).unwrap();
        let source = case.step.source();
        let fixture = &arena.fixture;
        let result = fixture.with_fixture(&arena.device, case, source, |ctx, records| {
            let records = records.unwrap();
            let before = DeviceTelemetry::now();
            let first = (case.step == Step::Replay).then_some(SOURCE);
            for old in [arena.previous, first].into_iter().flatten() {
                assert!(records.tables(old).is_err());
            }
            assert_eq!(DeviceTelemetry::now(), before);
            let tables = records.tables(source).unwrap();
            if case.step != Step::Single {
                let slabs = [tables.primary()[0], tables.secondary().unwrap()];
                let addresses = slabs.map(|t| t.device().addr());
                assert_eq!(*arena.addresses.get_or_insert(addresses), addresses);
            }
            run(stage, ctx, tables, meta, &plan)
        });
        arena.previous = Some(source);
        if case.step == Step::Second {
            let empty = CompactSource { epoch: 3, ..source };
            let blank = Case {
                m: &[],
                x: &[],
                ..case
            };
            let before = DeviceTelemetry::now();
            fixture.with_fixture(&arena.device, blank, empty, |_, r| assert!(r.is_none()));
            let delta = DeviceTelemetry::now().since(before);
            assert_eq!((delta.launches, delta.graph_nodes), (0, 0));
            arena.previous = Some(empty);
        }
        result
    }
}

pub(crate) fn execute<'q>(
    ctx: &ProofContext,
    fq: &ProofPrime<'q>,
    plan: &SchedulePlan,
    producer: &impl Producer,
    claim: Residue<'q>,
    rounds: usize,
    terminals: usize,
) -> RunRecords {
    let mut transcript = BinaryJoltTranscript::new_with_seed(&[9; 32].into(), &7u64, [0; 32]);
    let start = EndState::capture(&transcript).unwrap();
    let mut slots = vec![None; 2 + rounds.max(terminals)];
    slots[0] = Some(F128::from_raw(fq.to_canonical(claim)));
    slots[1] = Some(F128::from_raw(1));
    let values = Values::new(slots, vec![]);
    let prepared = plan.prepare(ctx).unwrap();
    let run = prepared
        .run(&start, &values, producer, TailMode::Graph)
        .unwrap();
    plan.replay_fq(&mut transcript, fq, &values, &run.records, &run, None)
        .unwrap();
    assert_eq!(run.records.squeezed.len(), rounds);
    assert_eq!(run.records.nonces.len(), rounds);
    assert_eq!(run.records.computed.len(), terminals);
    run.records
}

unsafe extern "C" {
    fn cudaMemcpyAsync(dst: Handle, src: *const c_void, n: usize, kind: i32, s: Handle) -> i32;
}

// Snapshot statistics and the first odd bank on the captured stream before their reuse.
struct Capture<'a>(ZerocheckProducer<'a>, &'a DeviceTable<F128>);

impl Producer for Capture<'_> {
    fn inputs(&self) -> &[&DeviceTable<F128>] {
        self.0.inputs()
    }

    fn enqueue(&self, step: ProducerStep<'_>) -> Result<(i32, u8), Failure> {
        let Self(producer, snapshot) = self;
        let kernel = producer.0;
        let rounds = kernel.forms.len();
        let dst = step.input(snapshot)?.cast_mut();
        let stream = step.destination().1;
        let stats = step.input(&kernel.result)?;
        let bank = step.input(&kernel.banks[1])?;
        let r = match step.op() {
            Op::AbsorbRound { round, .. } => round as usize,
            _ => rounds,
        };
        let (mut status, n) = producer.enqueue(step)?;
        let copy = |offset, src, len| {
            // SAFETY: the snapshot covers one pair per round followed by the first odd bank.
            unsafe { cudaMemcpyAsync(dst.wrapping_byte_add(offset), src, len, 3, stream) }
        };
        if status == 0 && r < rounds {
            status = copy(32 * r, stats, 32);
        }
        if status == 0 && r == 1 {
            status = copy(32 * rounds, bank, 16 * kernel.banks[1].len());
        }
        Ok((status, n))
    }
}

pub(super) type Outer = (FoldedZerocheckLayout, TableId<F128>, usize);

pub(super) fn compare<'q>(
    runner: &mut Runner<Outer>,
    case: Case<'_, 'q>,
    challenges: &OuterChallenges<'q>,
) {
    let meta = case.records;
    let fq = *case.fq;
    let rounds = meta.layout().log_slots();
    let terminals = 3 * meta.layout().equation_slots();
    runner.run(
        case,
        true,
        |shape, meta| {
            let stage = FoldedZerocheckLayout::declare(shape, meta.layout(), meta).unwrap();
            let len = (2 * meta.layout().log_slots() + meta.bank_words()[1]).max(1);
            let copy = shape.table(len, BITZ_FRONT..=BITZ_FRONT).unwrap();
            (stage, copy, len)
        },
        |(stage, copy, len), ctx, tables, meta, plan| {
            let kernel = stage.stage(ctx, &fq, tables, meta, challenges).unwrap();
            let snapshot = ctx.reserve(*copy, *len).unwrap();
            let mut inputs = kernel.tables();
            inputs.push(&snapshot);
            let producer = Capture(ZerocheckProducer(&kernel, inputs), &snapshot);
            let run = execute(ctx, &fq, plan, &producer, fq.zero(), rounds, terminals);
            let decode = |v: F128| fq.from_canonical(v.to_raw()).unwrap();
            let rho: Vec<_> = run.squeezed.into_iter().map(decode).collect();
            let expected = oracle(case, challenges, &rho);
            let initial = kernel.initial.as_ref().unwrap().to_host().unwrap();
            assert_eq!(raw(initial), expected.initial);
            if rounds != 0 {
                let data = raw(snapshot.to_host().unwrap());
                assert_eq!(data[..2 * rounds], expected.statistics);
                assert_eq!(data[2 * rounds..], expected.first);
            }
            assert_eq!(run.rounds.len(), rounds);
            for (msg, [a, b, c]) in run.rounds.into_iter().zip(expected.polynomials) {
                assert_eq!(raw(msg.compressed), [b, c]);
                assert_eq!(msg.omitted.to_raw(), a);
            }
            assert_eq!(raw(run.computed), expected.terminals);
        },
    );
}
