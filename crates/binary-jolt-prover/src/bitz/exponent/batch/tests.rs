//! Replay the real mixed witness with the isolated schedule and the Keccak verifier.
//! The prover supplies the unweighted round polynomials and the opened leaf equations.
#![expect(
    clippy::unwrap_used,
    clippy::indexing_slicing,
    clippy::panic,
    reason = "the pinned mixed guest, its proof and all intermediate observations must be valid"
)]

// The prover cannot depend on the CUDA crate, which already depends on the prover.
#[path = "../../../../../binary-jolt-cuda/src/backend/bitz/tree/ticks.rs"]
mod ticks;

#[expect(dead_code, reason = "the shared fixture supports other guest programs")]
mod fixture {
    include!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/support/keccak.rs"
    ));
}

use super::*;
use crate::{
    backend::BinaryJoltBackend,
    prover::{prove_with_transcript, wire_log, WitnessAdmission},
    stages::link::keccak::port_link::PortPartition,
    witness_fixtures::asm,
};
use binary_jolt_arith::{Addon, Configuration, KeccakCall};
use binary_jolt_keccak::{nonce::GrindBits, verify_head, verify_tail, Challenger, Proof};
use binary_jolt_transcript::{
    schedule::{Channel, Item},
    LaneInspection, LaneKeccak, ScriptedLaneInspection,
};
use binary_jolt_verifier::{
    admission::{descriptor::rows, Admission, DescriptorPolicy},
    bitz::{exponent::claims::BitClaim, leaves::combine},
    grinding::{GrindingError, PhaseSite, VectorChallenges},
    points::eq,
    program::ProgramMode,
    proof::{inspect_checked, stream::Stream},
    stages::link::keccak::{BoundaryTargets, Proof as NativeProof, Routing, SplitTargets},
    transcript::{recorded_fixture, BinaryJoltTranscript, RecordedTranscript},
    whir::WhirBits,
};
use jolt_poly::{eval_round_wire, WireFormat};
use jolt_transcript::{Encoding, Transcript, TranscriptEvent};
use std::{cell::RefCell, iter::Peekable, slice::Iter};
use ticks::{Command, Front, Mix, Op, Plan, Step, Writer as Destination};

thread_local! {
    static OBSERVATION: RefCell<Option<Trace>> = const { RefCell::new(None) };
}

pub(super) fn observe(f: impl FnOnce(&mut Trace)) {
    OBSERVATION.with_borrow_mut(|slot| {
        if let Some(trace) = slot {
            f(trace);
        }
    });
}

#[derive(Default)]
pub(super) struct Trace {
    start: Option<(LaneKeccak, VectorProver)>,
    pub(super) head: Option<ForestClaim>,
    ticks: Vec<Layer>,
    leaves: Option<(LaneInspection, Vec<BitClaim>)>,
}

struct Member {
    bind: Option<F128>,
    claim: F128,
    coefficients: Vec<F128>,
    cofactor_claim: Option<F128>,
    equality: Option<(F128, F128)>,
}

#[derive(Default)]
struct Layer {
    point: Vec<F128>,
    inputs: [F128; 2],
    weights: [F128; 2],
    messages: [Vec<Member>; 2],
    finishes: Vec<(usize, F128)>,
    challenges: Vec<F128>,
    outputs: Vec<F128>,
    sum: F128,
}

impl Trace {
    pub(super) fn seed(
        &mut self,
        transcript: &mut impl PreparedTranscript,
        vectors: &VectorProver,
    ) {
        let lane = &transcript.integer_prover_transcript().duplex_sponge_state;
        self.start = Some((lane.clone(), vectors.clone()));
    }

    pub(super) fn begin(&mut self, point: &[F128], inputs: [F128; 2], weights: [F128; 2]) {
        self.ticks.push(Layer {
            point: point.to_vec(),
            inputs,
            weights,
            ..Layer::default()
        });
    }

    pub(super) fn bitz(
        &mut self,
        bind: Option<F128>,
        claim: F128,
        value: F128,
        coefficients: &[F128],
    ) {
        let layer = self.ticks.last_mut().unwrap();
        assert_eq!(layer.finishes, []);
        layer.messages[0].push(Member {
            bind,
            claim,
            coefficients: coefficients.to_vec(),
            cofactor_claim: Some(value),
            equality: None,
        });
    }

    pub(super) fn keccak(
        &mut self,
        bind: Option<F128>,
        claim: F128,
        coefficients: &[F128; 4],
        equality: Option<(F128, F128)>,
    ) {
        let layer = self.ticks.last_mut().unwrap();
        assert_eq!(layer.finishes, []);
        layer.messages[1].push(Member {
            bind,
            claim,
            coefficients: coefficients.to_vec(),
            cofactor_claim: None,
            equality,
        });
    }

    pub(super) fn finish(&mut self, member: usize, bind: F128) {
        self.ticks.last_mut().unwrap().finishes.push((member, bind));
    }

    pub(super) fn end(&mut self, challenges: &[F128], outputs: &[F128], sum: F128) {
        let layer = self.ticks.last_mut().unwrap();
        layer.challenges = challenges.to_vec();
        layer.outputs = outputs.to_vec();
        layer.sum = sum;
    }

    pub(super) fn leaves(&mut self, transcript: &mut impl PreparedTranscript, proof: &BitzProof) {
        let lane = &transcript.integer_prover_transcript().duplex_sponge_state;
        self.leaves = Some((lane.inspect(), proof.claims.clone()));
    }
}

// Integer challenges bypass the F128 event log. Start both diagnostic copies
// on the actual lane after that prefix, never on a replay of an incomplete log.
fn seeded(lane: &LaneKeccak) -> RecordedTranscript {
    let mut transcript = recorded_fixture(b"shared-ticks");
    transcript.integer_prover_transcript().duplex_sponge_state = lane.clone();
    transcript
}

// The cursor is private. Only an untouched copy permits replanning.
fn vector_index(vectors: &VectorProver) -> usize {
    match VectorChallenges::<RecordedTranscript>::replan(&mut vectors.clone(), Vec::new()) {
        Ok(()) => 0,
        Err(GrindingError::PlanMismatch { site }) => site,
        Err(error) => panic!("unexpected phase cursor error {error}"),
    }
}

struct Encoded<'a>(&'a [u8]);

impl Encoding for Encoded<'_> {
    fn encode(&self) -> impl AsRef<[u8]> {
        self.0
    }
}

/// Check K's native cursor only at its own calls. The statement and initial
/// output lanes precede the first sample and are outside the GKR proof.
struct NativeWriter<'a> {
    proof: &'a Proof,
    fields: usize,
    nonce_bytes: usize,
}

impl NativeWriter<'_> {
    fn check(&mut self, checks: &mut Checkpoints<'_>, live: &RecordedTranscript) {
        let events = &live.events()[checks.at..];
        let mut started = self.fields != 0;
        for (i, event) in events.iter().enumerate() {
            match event {
                TranscriptEvent::Challenges(_) => started = true,
                TranscriptEvent::Absorb(bytes) if started && bytes.len() == 16 => {
                    assert_eq!(
                        events[i - 1],
                        TranscriptEvent::Absorb(2u64.to_le_bytes().to_vec())
                    );
                    assert_eq!(
                        bytes,
                        &self.proof.messages[self.fields].to_raw().to_le_bytes()
                    );
                    self.fields += 1;
                }
                _ => {}
            }
        }
        for grind in live.grinds().iter().filter(|g| g.event >= checks.at) {
            let bits = GrindBits::new(grind.bits).unwrap();
            let actual =
                binary_jolt_keccak::nonce::read(&self.proof.nonces, &mut self.nonce_bytes, bits)
                    .unwrap();
            assert_eq!(grind.nonce, Some(u64::from(actual)));
        }
        checks.check(live);
    }
}

struct Checkpoints<'a> {
    events: &'a [TranscriptEvent<F128>],
    oracle: BinaryJoltTranscript,
    words: BinaryJoltTranscript,
    probe: BinaryJoltTranscript,
    at: usize,
    challenges: u32,
}

impl Checkpoints<'_> {
    fn snapshot(&mut self) {
        assert_eq!(
            self.oracle.duplex_sponge_state.inspect(),
            self.words.duplex_sponge_state.inspect(),
            "event {}",
            self.at
        );
        let mut next = |t: &BinaryJoltTranscript| -> F128 {
            self.probe.duplex_sponge_state = t.duplex_sponge_state.clone();
            self.probe.challenge().unwrap()
        };
        assert_eq!(next(&self.oracle), next(&self.words));
    }

    // The adapter can issue several messages per command. Replay the CPU log
    // as framed messages and the scheduled log one word or field at a time.
    fn check(&mut self, live: &RecordedTranscript) {
        self.snapshot();
        for event in &live.events()[self.at..] {
            let expected = &self.events[self.at];
            assert_eq!(event, expected, "duplex event {}", self.at);
            match expected {
                TranscriptEvent::Absorb(bytes) => {
                    self.oracle.public_message(&Encoded(bytes));
                    let (words, rest) = bytes.as_chunks::<8>();
                    assert_eq!(rest, &[] as &[u8]);
                    for word in words {
                        self.words.append(&u64::from_le_bytes(*word));
                    }
                }
                TranscriptEvent::Squeeze(len) => {
                    assert_eq!(*len, 8);
                    let word = |bytes: &[u8]| u64::from_le_bytes(bytes.try_into().unwrap());
                    assert_eq!(
                        self.oracle.verifier_message_as(*len, word),
                        self.words.verifier_message_as(8, word)
                    );
                }
                TranscriptEvent::Challenges(values) => {
                    let drawn: Vec<F128> = self.oracle.challenge_vector(values.len()).unwrap();
                    assert_eq!(&drawn, values);
                    for value in values {
                        let next: F128 = self.words.challenge().unwrap();
                        assert_eq!(next, *value);
                    }
                }
            }
            self.at += 1;
            self.snapshot();
        }
        assert_eq!(
            self.oracle.duplex_sponge_state.inspect(),
            live.state(),
            "event {}",
            self.at
        );
    }

    fn fields(&mut self, live: &RecordedTranscript, values: &[F128]) {
        let bytes = values
            .iter()
            .flat_map(|x| x.to_raw().to_le_bytes())
            .collect();
        assert_eq!(&live.events()[self.at..], &[TranscriptEvent::Absorb(bytes)]);
        self.check(live);
    }
}

#[derive(Default)]
struct Writer {
    fields: u32,
    nonces: u32,
    wire: ProofWriter,
}

impl Writer {
    fn send(&mut self, cmd: &Command, bytes: &[u8]) -> Vec<F128> {
        assert_eq!(cmd.fields.start, self.fields);
        let values: Vec<_> = cmd
            .fields
            .clone()
            .map(|i| {
                let at = 16 * i as usize + 8 * self.nonces as usize;
                F128::from_raw(u128::from_le_bytes(bytes[at..at + 16].try_into().unwrap()))
            })
            .collect();
        self.wire.values(&values);
        self.fields += values.len() as u32;
        values
    }

    fn draw(
        &mut self,
        cmd: &Command,
        transcript: &mut RecordedTranscript,
        checks: &mut Checkpoints<'_>,
    ) -> Vec<F128> {
        let bits = match cmd.op {
            Op::Columns { bits } | Op::Slots { bits } | Op::Selector { bits } => bits,
            Op::Round(r) => r.bits,
            _ => panic!("expected a draw, got {:?}", cmd.op),
        };
        let len = cmd.challenges.len();
        assert_eq!(cmd.challenges.start, checks.challenges);
        checks.challenges = cmd.challenges.end;
        if len == 0 {
            assert!(cmd.nonces.is_empty());
            return Vec::new();
        }
        checks.check(transcript);
        let pow = binary_jolt_transcript::prepare_public_grind(transcript.inner()).unwrap();
        let nonce =
            ticks::bounded_grind(bits, |n| pow.check_word(n).trailing_zeros() >= bits).unwrap();
        assert_eq!(transcript.public_grind(bits).unwrap(), nonce);
        self.wire.nonce(bits, nonce).unwrap();
        assert_eq!(
            cmd.nonces,
            self.nonces..self.nonces + u32::from(nonce.is_some())
        );
        self.nonces = cmd.nonces.end;
        checks.check(transcript);
        let values = transcript.challenge_vector(len).unwrap();
        checks.check(transcript);
        values
    }
}

fn evaluate(coefficients: &[F128], x: F128) -> F128 {
    coefficients
        .iter()
        .rev()
        .fold(F128::default(), |v, &c| v * x + c)
}

// The CPU oracle reports final binds in member order after the batch. The
// fixture must close each native cursor at its own last active challenge.
#[derive(Default)]
struct MemberCursor {
    prefix: Vec<F128>,
    terminal: Option<F128>,
}

impl MemberCursor {
    fn finish(&mut self, rho: F128, poly: &[F128]) {
        assert!(self.terminal.is_none(), "duplicate final bind");
        self.prefix.push(rho);
        self.terminal = Some(evaluate(poly, rho));
    }
}

impl Layer {
    fn rounds(
        &self,
        commands: &mut Peekable<Iter<'_, Command>>,
        transcript: &mut RecordedTranscript,
        checks: &mut Checkpoints<'_>,
        ticks: (&mut Writer, &[u8]),
        pack: &[F128],
    ) -> (Mix, Vec<F128>, [F128; 2]) {
        let (writer, wire) = ticks;
        let mut mix = Mix::new(self.inputs, self.weights);
        let mut bound = Vec::new();
        let mut claimed = self.inputs;
        let mut cofactor = self.inputs[0];
        let mut cursors = [MemberCursor::default(), MemberCursor::default()];
        while let Some(Op::Round(r)) = commands.peek().map(|cmd| cmd.op) {
            let cmd = commands.next().unwrap();
            let index = bound.len();
            assert_eq!(r.index as usize, index);
            assert_eq!(bound, self.challenges[..index]);
            let mut polys = [Vec::new(), Vec::new()];
            for (i, step) in [r.bitz, r.keccak].into_iter().enumerate() {
                let Some(msg) = self.messages[i].get(index) else {
                    assert_eq!(step, Step::Pad);
                    continue;
                };
                let last = index + 1 == self.messages[i].len();
                assert_eq!(step, if last { Step::Last } else { Step::Active });
                assert!(cursors[i].terminal.is_none());
                assert_eq!(msg.bind, bound.last().copied());
                if let Some(&previous) = bound.last() {
                    cursors[i].prefix.push(previous);
                }
                assert_eq!(cursors[i].prefix, bound);
                assert_eq!(msg.claim, claimed[i]);
                let axis = if i == 0 { &self.point[..] } else { pack };
                let mut poly = msg.coefficients.clone();
                if i == 0 {
                    assert_eq!(msg.cofactor_claim, Some(cofactor));
                }
                if let Some(&tau) = axis.get(index) {
                    let prefix = eq(&axis[..index], &bound).unwrap();
                    if i == 1 {
                        assert_eq!(
                            msg.equality,
                            Some((prefix * (F128::one() + tau), prefix * tau))
                        );
                        assert_eq!(poly.pop(), Some(F128::default()));
                    }
                    ticks::weight_equality(&mut poly, prefix, tau);
                } else {
                    assert_eq!(i, 1);
                    assert!(msg.equality.is_none());
                }
                assert_eq!(poly[0] + evaluate(&poly, F128::one()), claimed[i]);
                polys[i] = poly;
            }
            let coeffs = [&polys[0][..], &polys[1][..]];
            let previous = mix.sum();
            let pending = mix.prepare(r, coeffs).unwrap();
            let sent = pending.wire();
            assert_eq!(sent, writer.send(cmd, wire));
            checks.check(transcript);
            assert_eq!(cmd.op.channel(), Some(Channel::Private));
            transcript.append_private(sent);
            checks.fields(transcript, sent);
            let rho = writer.draw(cmd, transcript, checks)[0];
            let expected = eval_round_wire(WireFormat::Compressed, sent, previous, rho);
            pending.bind(rho).unwrap();
            assert_eq!(mix.sum(), expected);
            for (i, step) in [r.bitz, r.keccak].into_iter().enumerate() {
                if step == Step::Pad {
                    claimed[i] *= F128::one() + rho;
                } else {
                    claimed[i] = evaluate(&polys[i], rho);
                    if i == 0 {
                        cofactor = evaluate(&self.messages[i][index].coefficients, rho);
                    }
                    if step == Step::Last {
                        cursors[i].finish(rho, &polys[i]);
                    }
                }
            }
            bound.push(rho);
            for (cursor, messages) in cursors.iter().zip(&self.messages) {
                let rounds = messages.len();
                assert_eq!(
                    cursor.terminal.is_some(),
                    rounds != 0 && bound.len() >= rounds,
                    "final bind must complete in the last active round"
                );
                if cursor.terminal.is_some() {
                    assert_eq!(cursor.prefix, bound[..rounds]);
                }
            }
            assert_eq!(bound, self.challenges[..bound.len()]);
            assert_eq!(
                mix.sum(),
                claimed[0] * self.weights[0] + claimed[1] * self.weights[1]
            );
        }
        assert_eq!(self.challenges, bound);
        assert_eq!(self.outputs, claimed);
        assert_eq!(self.sum, mix.sum());
        assert_eq!(
            self.finishes,
            cursors
                .iter()
                .enumerate()
                .filter_map(|(i, c)| c.prefix.last().map(|&x| (i, x)))
                .collect::<Vec<_>>()
        );
        let terminals = [0, 1].map(|i| cursors[i].terminal.unwrap_or(self.inputs[i]));
        (mix, bound, terminals)
    }
}

#[derive(Default)]
struct Captured {
    partials: Vec<u128>,
    exponent: Vec<u8>,
    ticks: Vec<u8>,
    splits: Vec<F128>,
}

// The isolated replay checks separate component writers against the interleaved CPU output.
fn components(bytes: &[u8], log: &[Item]) -> (Captured, NativeProof) {
    let mut captured = Captured::default();
    let mut output_lanes = Vec::new();
    let mut output_flags = Vec::new();
    let mut reduction = Proof {
        messages: Vec::new(),
        nonces: Vec::new(),
    };
    let mut split = Vec::new();
    let end = log
        .iter()
        .rposition(|item| item.label == "keccak.split")
        .unwrap();
    let mut previous = "";
    for item in &log[..=end] {
        let span = &bytes[item.range.clone()];
        let mut stream = Stream::new(span, item.range.start);
        match item.label {
            "bitz.partial" => captured.partials.extend(stream.raw_u128(1).unwrap()),
            "bitz.grind" if previous == "bitz.keccak.round" => {
                captured.ticks.extend_from_slice(span);
            }
            "bitz.keccak.round" => captured.ticks.extend_from_slice(span),
            "bitz.roots" | "bitz.children" | "bitz.leaves" | "bitz.round" | "bitz.grind" => {
                captured.exponent.extend_from_slice(span);
            }
            "bitz.splits" => captured.splits = stream.vector(span.len() / 16).unwrap(),
            "keccak.output_lanes" => output_lanes.push(stream.values().unwrap()),
            "keccak.output_flags" => output_flags.push(stream.values().unwrap()),
            "computed" | "round" if !output_flags.is_empty() => {
                reduction
                    .messages
                    .extend(stream.vector(span.len() / 16).unwrap());
            }
            "grind" if !output_flags.is_empty() => reduction.nonces.extend_from_slice(span),
            "keccak.split" => split.extend(stream.values::<1>().unwrap()),
            _ => {}
        }
        previous = item.label;
    }
    let mut fields = split.into_iter();
    let mut boundary = || BoundaryTargets {
        input: fields.next().unwrap(),
        checkpoints: fields.by_ref().take(output_lanes.len()).collect(),
    };
    let split = SplitTargets {
        middle: boundary(),
        inputs: boundary(),
        input_short_flags: (!fields.as_slice().is_empty())
            .then(|| fields.as_slice().try_into().unwrap()),
    };
    (
        captured,
        NativeProof {
            output_lanes,
            output_flags,
            reduction,
            split,
        },
    )
}

// keep: (d) Real mixed proof, every shared message, nonce, bind and successor state.
#[test]
fn shared_ticks_match_the_cpu_prover() {
    let config = Configuration::RV64I
        .with(Addon::M)
        .with(Addon::Xgf128)
        .with(Addon::Xkeccak);
    let row = rows::fixture(config, 2).unwrap();
    let p = fixture::prepare_with_scheme::<WhirBits>(
        &fixture::literal_guest(config, KeccakCall::Sha3_256_64),
        config,
        ProgramMode::Committed,
        &[],
        Some(12),
        (),
        &Admission::admit(DescriptorPolicy::experimental(), &row.encode()).unwrap(),
    );
    OBSERVATION.set(Some(Trace::default()));
    let ((proof, cpu), logs) = wire_log::capture(|| {
        prove_with_transcript::<_, RecordedTranscript>(
            &p.preprocessing,
            &p.statement,
            &p.witness,
            &BinaryJoltBackend::optimized(),
        )
        .unwrap()
    });
    let [log] = logs.as_slice() else {
        panic!("expected one completed proof")
    };
    let trace = OBSERVATION.take().unwrap();
    let (lane, mut vectors) = trace.start.unwrap();
    let checked = inspect_checked(&proof, p.preprocessing.verifier(), &p.statement).unwrap();
    let prepared = checked.prepared_integer().unwrap();
    let levels = &prepared.plan().unwrap().schedule.levels;
    let (captured, native) = components(&proof, log);
    let chains = checked.chains().unwrap();
    let plan = Plan::lower(
        chains,
        levels,
        Front {
            mixed: false,
            registration: false,
        },
    )
    .unwrap();
    let mut cursor = 0;
    for cmd in plan.commands() {
        let destination = if matches!(cmd.op, Op::Round(_)) {
            Destination::Shared
        } else {
            Destination::Bitz
        };
        assert_eq!(cmd.writer, destination);
        let end = cursor + u32::from(cmd.op == Op::KeccakHead);
        assert_eq!(cmd.vectors, cursor..end);
        cursor = end;
    }
    let mut commands = plan.commands().iter().peekable();
    let mut bitz = Writer::default();
    let mut ticks = Writer::default();
    let batch = Batch::new(levels);

    let head = commands.next().unwrap().op;
    assert_eq!(head, Op::BitzHead);
    assert_eq!(head.channel(), Some(Channel::Public));
    let mut replay = seeded(&lane);
    bind_terminal_partials(&mut replay, &captured.partials).unwrap();
    let start = cpu
        .events()
        .windows(replay.events().len())
        .position(|w| w == replay.events())
        .unwrap();
    let mut checks = Checkpoints {
        events: &cpu.events()[start..],
        oracle: seeded(&lane).into_inner(),
        words: seeded(&lane).into_inner(),
        probe: seeded(&lane).into_inner(),
        at: 0,
        challenges: 0,
    };
    checks.check(&replay);
    let mut point = if batch.column_log() == 0 {
        Vec::new()
    } else {
        let cmd = commands.next().unwrap();
        assert!(matches!(cmd.op, Op::Columns { .. }));
        bitz.draw(cmd, &mut replay, &mut checks)
    };
    let cmd = commands.next().unwrap();
    assert_eq!(cmd.op, Op::Roots);
    assert_eq!(cmd.op.channel(), Some(Channel::Public));
    let roots = bitz.send(cmd, &captured.exponent);
    batch.bind_roots(&mut replay, &roots).unwrap();
    checks.check(&replay);
    let slots = if batch.slot_log() == 0 {
        Vec::new()
    } else {
        let cmd = commands.next().unwrap();
        assert!(matches!(cmd.op, Op::Slots { .. }));
        bitz.draw(cmd, &mut replay, &mut checks)
    };
    let weights = root_weights(&point, levels.terminal().unwrap().left()).unwrap();
    let terminal = terminal_root(&weights, &captured.partials);
    let mut claim = batch.root_claim(&slots, &roots, terminal).unwrap();
    point.extend(slots);
    assert_eq!(
        trace.head.unwrap(),
        ForestClaim {
            point: point.clone(),
            value: claim
        }
    );

    assert_eq!(commands.next().unwrap().op, Op::KeccakHead);
    let low = checked
        .phase_plan()
        .unwrap()
        .iter()
        .position(|phase| phase.site() == PhaseSite::KeccakLow)
        .unwrap();
    assert_eq!(vector_index(&vectors), low);
    let geometry = checked.keccak_link_geometry().unwrap();
    let tables = checked
        .families()
        .keccak_ports()
        .iter()
        .zip(&geometry)
        .map(|(table, link)| link.routing(&table.shape).unwrap());
    let mut routing = Routing::joint(tables, (&mut replay, &mut vectors)).unwrap();
    assert_eq!(vector_index(&vectors), low + 1);
    checks.check(&replay);
    let statement = routing
        .native_statement(
            &native.output_lanes,
            &native.output_flags,
            (&mut replay, &mut vectors),
        )
        .unwrap();
    checks.check(&replay);
    let mut k_writer = NativeWriter {
        proof: &native.reduction,
        fields: 0,
        nonce_bytes: 0,
    };
    let (mut adapter, mut k) = verify_head(
        &mut replay,
        &statement,
        &native.reduction,
        chains.ticked_keccak(),
    )
    .unwrap();
    k_writer.check(&mut checks, adapter.transcript());
    assert!(!trace.ticks.is_empty());
    let mut observed = trace.ticks.iter();
    for tick in chains.ticks() {
        let cmd = commands.next().unwrap();
        assert_eq!(cmd.bitz.map(usize::from), tick.bitz.map(|b| b.index()));
        assert_eq!(cmd.keccak.map(usize::from), tick.keccak);
        if tick.bitz.is_none() {
            assert!(matches!(cmd.op, Op::KeccakLayer { .. }));
            k = k.verify_layer(&mut adapter).unwrap();
            adapter.check_error().unwrap();
            k_writer.check(&mut checks, adapter.transcript());
            continue;
        }
        let layer = observed.next().unwrap();
        let Op::BeginLayer(span) = cmd.op else {
            panic!("missing layer")
        };
        assert_eq!(span.len as usize, layer.challenges.len());
        assert_eq!(
            span.start as usize,
            plan.commands().len() - commands.len() + 2
        );
        assert_eq!(layer.point, point);
        let input = commands.next().unwrap().op;
        assert_eq!(input, Op::BindInput);
        assert_eq!(input.channel(), None);
        binary_jolt_verifier::transcript::bind_derived_clear_hook(adapter.transcript(), &claim);
        assert_eq!(adapter.transcript().events().len(), checks.at);
        checks.check(adapter.transcript());
        assert_eq!(commands.next().unwrap().op, Op::Prologue);
        let (mu, kappa, product_value) = k.layer_prologue(&mut adapter).unwrap();
        k_writer.check(&mut checks, adapter.transcript());
        let alpha_b = adapter.sample();
        checks.check(adapter.transcript());
        let weights = [alpha_b, adapter.sample()];
        adapter.check_error().unwrap();
        checks.check(adapter.transcript());
        assert_eq!(layer.inputs, [claim, product_value]);
        assert_eq!(layer.weights, weights);
        let (mix, bound, finished) = layer.rounds(
            &mut commands,
            adapter.transcript(),
            &mut checks,
            (&mut ticks, &captured.ticks),
            k.pack_segment_point(),
        );
        let cmd = commands.next().unwrap();
        assert_eq!(cmd.op, Op::Children);
        assert_eq!(cmd.op.channel(), Some(Channel::Public));
        let children = bitz.send(cmd, &captured.exponent);
        absorb(
            adapter.transcript(),
            &Fields128::new(&children, ARITY).unwrap(),
        );
        checks.fields(adapter.transcript(), &children);
        let terminals_op = commands.next().unwrap().op;
        assert_eq!(terminals_op, Op::Terminals);
        assert_eq!(terminals_op.channel(), Some(Channel::Public));
        let terminals = k.layer_terminals(&mut adapter).unwrap();
        adapter.check_error().unwrap();
        let framed = terminals
            .into_iter()
            .flat_map(|field| {
                [
                    TranscriptEvent::Absorb(2_u64.to_le_bytes().to_vec()),
                    TranscriptEvent::Absorb(field.to_raw().to_le_bytes().to_vec()),
                ]
            })
            .collect::<Vec<_>>();
        assert_eq!(&adapter.transcript().events()[checks.at..], framed);
        k_writer.check(&mut checks, adapter.transcript());
        assert_eq!(commands.next().unwrap().op, Op::Check);
        let b = &bound[..point.len()];
        let (pack, local) = bound[..tick.keccak_rounds()].split_at(k.pack_segment_point().len());
        let (term, lanes, bit_point) = k
            .layer_term(kappa, terminals, local.try_into().unwrap())
            .unwrap();
        let opened = [
            eq(&point, b).unwrap() * product(&children),
            eq(k.pack_segment_point(), pack).unwrap() * term,
        ];
        assert_eq!(finished, opened);
        assert!(mix.terminal(opened));
        let selector = bitz.draw(commands.next().unwrap(), adapter.transcript(), &mut checks);
        claim = combine_children(&children, &selector);
        point = child_point(b, batch.column_log(), &selector);
        assert_eq!(commands.next().unwrap().op, Op::Beta);
        k.set_pack_segment_point(pack).unwrap();
        k.layer_draw(&mut adapter, mu, terminals, &lanes, bit_point);
        adapter.check_error().unwrap();
        k_writer.check(&mut checks, adapter.transcript());
    }
    assert!(observed.next().is_none());
    let cmd = commands.next().unwrap();
    assert_eq!(cmd.op, Op::Leaves);
    assert_eq!(cmd.op.channel(), Some(Channel::Public));
    let leaves = bitz.send(cmd, &captured.exponent);
    batch.check_leaf_claim(&point, &leaves, claim).unwrap();
    batch.bind_leaves(adapter.transcript(), &leaves).unwrap();
    checks.check(adapter.transcript());
    let (live, claims) = trace.leaves.unwrap();
    assert_eq!(adapter.transcript().state(), live);
    assert_eq!(bitz.wire.finish(), captured.exponent);
    assert_eq!(ticks.wire.finish(), captured.ticks);

    assert_eq!(commands.next().unwrap().op, Op::Normalize);
    let combined = combine(
        prepared.layout().unwrap(),
        levels,
        &claims,
        adapter.transcript(),
    )
    .unwrap();
    let (leaves, _) = combined
        .bind(&captured.splits, adapter.transcript())
        .unwrap()
        .split_decoder();
    let _normalized = leaves.normalize_endpoints(Default::default()).unwrap();
    checks.check(adapter.transcript());
    assert_eq!(commands.next().unwrap().op, Op::KeccakTail);
    let claims = verify_tail(adapter, k).unwrap();
    k_writer.check(&mut checks, &replay);
    assert_eq!(k_writer.fields, native.reduction.messages.len());
    assert_eq!(k_writer.nonce_bytes, native.reduction.nonces.len());
    assert_eq!(commands.next().unwrap().op, Op::Split);
    let mut routed = routing
        .finish(
            &claims,
            &native.output_lanes,
            &native.output_flags,
            &native.split,
            &mut replay,
        )
        .unwrap();
    checks.check(&replay);
    assert_eq!(commands.next().unwrap().op, Op::RegisterRam);
    let _gathers = routed.register_ram(&mut replay).unwrap();
    checks.check(&replay);
    assert_eq!(vector_index(&vectors), low + 1);
    assert_eq!(commands.next().unwrap().op, Op::Outer);
    assert!(commands.next().is_none());

    let cpu_grinds = cpu
        .grinds()
        .iter()
        .filter(|g| (start..start + checks.at).contains(&g.event))
        .map(|g| (g.event - start, g.bits, g.nonce));
    let scheduled = replay.grinds().iter().map(|g| (g.event, g.bits, g.nonce));
    assert_eq!(
        cpu_grinds.collect::<Vec<_>>(),
        scheduled.collect::<Vec<_>>()
    );
}

// keep: (b) KeccakChain::prove_ticked_resident completes all 12 GKR layers before prove_ticked_tail and fails closed on unstepped ticked layers.
#[test]
fn resident_ticked_keccak_completes_all_layers_before_tail() {
    let config = Configuration::RV64I.with(Addon::M).with(Addon::Xkeccak);
    let row = rows::fixture(config, 2).unwrap();
    let p = fixture::prepare_with_scheme::<WhirBits>(
        &fixture::literal_guest(config, KeccakCall::Sha3_256_64),
        config,
        ProgramMode::Committed,
        &[],
        Some(12),
        (),
        &Admission::admit(DescriptorPolicy::experimental(), &row.encode()).unwrap(),
    );
    let (checked, admission) =
        WitnessAdmission::new(&p.preprocessing, &p.statement, &p.witness).unwrap();
    let (family, _) = admission.family_for_test().unwrap();
    let geometry = checked.keccak_link_geometry().unwrap();
    let partitions: Vec<_> = checked
        .families()
        .keccak_ports()
        .iter()
        .zip(&geometry)
        .map(|(table, geometry)| PortPartition {
            shape: &table.shape,
            geometry,
            records: family.keccak_port_records(table.shape.partition()).unwrap(),
        })
        .collect();
    let keccak_phases: Vec<_> = checked
        .phase_plan()
        .unwrap()
        .iter()
        .filter(|phase| phase.site() == PhaseSite::KeccakLow)
        .cloned()
        .collect();

    let events = p.witness.view().ram_port_events();
    let mut unshared =
        KeccakChain::new(partitions.clone(), events, Chains::new(None, None)).unwrap();
    let mut t = BinaryJoltTranscript::new_with_seed(&[9; 32].into(), &0_u64, [0; 32]);
    let mut vecs = VectorProver::for_statement(keccak_phases.clone());
    let mut saw_depth = 0usize;
    unshared
        .prove_ticked_resident((&mut t, &mut vecs), None, |t, driver| {
            saw_depth = driver.depth();
            assert_eq!(driver.layer(), 0);
            driver.prove_layer(t)?;
            assert_eq!(driver.layer(), 1);
            Ok(())
        })
        .unwrap();
    assert_eq!(saw_depth, 12);
    assert!(unshared.split_field_count().unwrap() > 0);

    let shared_plan = checked.chains().unwrap();
    assert_ne!(shared_plan.ticked_keccak(), 0);
    let mut shared = KeccakChain::new(partitions, events, shared_plan).unwrap();
    let mut t_fail = BinaryJoltTranscript::new_with_seed(&[9; 32].into(), &0_u64, [0; 32]);
    let mut vecs_fail = VectorProver::for_statement(keccak_phases);
    let err = shared
        .prove_ticked_resident((&mut t_fail, &mut vecs_fail), None, |_, _| Ok(()))
        .unwrap_err();
    assert!(
        format!("{err}").contains("incomplete before tail"),
        "unexpected error: {err}"
    );
    assert!(shared.split_field_count().is_none());
}
