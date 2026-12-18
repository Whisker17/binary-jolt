//! Family continuations against a source-ISA oracle that does not use trace adaptation.
use binary_jolt_arith::integer::MOpcode;
use binary_jolt_isa::Stride;
use binary_jolt_prover::{plane::WitnessTraceRef, prover::prove_with_transcript};
use binary_jolt_verifier::{
    bitz::{piop::IntegerLayout, plan::PrimeSource},
    hash_suite::HashSuite,
    proof::stream::{ProofReads, ReadSection},
    statement::CheckedInputs,
    transcript::RecordedTranscript,
};
use jolt_transcript::TranscriptEvent;

use super::{interp::Machine, *};

#[path = "../../support/continuation.rs"]
mod fixture;
pub(crate) use fixture::Fixture;

const RAM_WORDS: usize = 1 << 12;
const FMUL128: u32 = 0xc0e3_050b;
const MUL: u32 = 0x0273_0533;
const DIVU: u32 = 0x0275_55b3;
const REMU: u32 = 0x0275_7633;

/// The guest state after each chunk, replayed from the source words.
struct Oracle<'a> {
    fixture: &'a Fixture,
    machine: Machine,
    registers: Vec<u64>,
    ram: Vec<u64>,
    consumed: usize,
}

impl<'a> Oracle<'a> {
    fn new(fixture: &'a Fixture, initial_ram: &[(u64, u64)]) -> Self {
        let bytecode = fixture.preprocessing.bytecode();
        // The RV64I oracle decodes jump targets; step_source implements families.
        let program: Vec<_> = (RAM_START_ADDRESS..)
            .step_by(4)
            .zip(fixture.words.iter().map(|&word| match word {
                FMUL128 | MUL | DIVU | REMU => asm::addi(0, 0, 0),
                word => word,
            }))
            .collect();
        let mut machine = Machine::new(
            &program,
            fixture.preprocessing.program().metadata().entry_pc,
            bytecode.lowest_address(),
            12,
            RAM_WORDS,
        )
        .unwrap()
        .with_misaligned_accesses();
        let mut ram = vec![0; RAM_WORDS];
        for &(index, value) in initial_ram {
            machine.set_ram_word(index, value).unwrap();
            ram[index as usize] = value;
        }
        Self {
            fixture,
            machine,
            registers: vec![0; bytecode.configuration().register_count()],
            ram,
            consumed: 0,
        }
    }

    /// Replays one chunk and returns the cycles of its integer records by opcode.
    fn replay(&mut self, index: usize, chunk: &ChunkWitness) -> [Vec<u32>; MOpcode::ALL.len()] {
        let rows = self.fixture.preprocessing.bytecode().rows();
        let (witness, layout) = (&chunk.witness, chunk.witness.layout());
        let block = chunk.statement.continuation.as_ref();
        let real = block
            .and_then(Continuation::t_c)
            .map_or(self.fixture.facts.len() - self.consumed, |t| t as usize);
        assert_eq!(witness.initial_registers(), self.registers);
        if let Some(input) = block.and_then(Continuation::r_in) {
            assert_eq!(input, self.registers);
        }
        let view = match witness.trace() {
            WitnessTraceRef::Narrow(trace) => trace.plane_view(),
            WitnessTraceRef::Wide(trace) => trace.plane_view(),
        };
        let mut pairs = witness
            .execution_records_for_test()
            .into_iter()
            .flat_map(|records| &records.gf);
        let mut cycles = std::array::from_fn(|_| Vec::new());
        for (cycle, bits) in witness.bits()[..real].iter().enumerate() {
            let row = &rows[layout.bytecode_index(bits) as usize];
            if Stride::FULL.is_text_pc(row.pc) {
                assert_eq!(row.pc, self.machine.pc());
                if let Some(opcode) = self.step_source() {
                    cycles[opcode as usize].push(cycle as u32);
                }
            }
            let increment = layout.inc(bits);
            if row.variant.unwrap().is_store() {
                self.ram[layout.ram_index(bits) as usize] ^= increment;
            } else {
                self.registers[usize::from(row.rd)] ^= increment;
                if row.pair {
                    let pair = pairs.next().unwrap();
                    assert_eq!(pair.cycle, cycle as u64);
                    self.registers[usize::from(row.rd ^ 1)] ^= pair.high_increment();
                }
            }
            for port in view.ram_port_events().at(cycle) {
                if let Some(delta) = port.access.delta() {
                    self.ram[port.address] ^= delta;
                }
            }
        }
        assert!(pairs.next().is_none());
        assert_eq!(&self.registers[..32], self.machine.registers());
        assert_eq!(witness.final_registers(), self.registers);
        for (word, &value) in self.ram.iter().enumerate() {
            assert_eq!(value, self.machine.ram_word(word as u64).unwrap());
            let sent = witness.final_ram().get(word).copied().unwrap_or(0);
            assert_eq!(sent, value);
        }
        if let Some(block) = block {
            assert_eq!(block.index() as usize, index);
            if let Some(pc) = block.pc_out() {
                assert_eq!(pc, self.machine.pc());
                assert_eq!(block.r_out().unwrap(), self.registers);
            }
        }
        self.consumed += real;
        cycles
    }

    /// Steps one source instruction and returns its opcode when it records an M operation.
    fn step_source(&mut self) -> Option<MOpcode> {
        let machine = &mut self.machine;
        let word =
            self.fixture.words[Stride::FULL.slots(machine.pc() - RAM_START_ADDRESS) as usize];
        let register = |index: u32| machine.registers()[(index & 31) as usize];
        let (a, b) = (register(word >> 15), register(word >> 20));
        let (opcode, value) = match word {
            MUL => (MOpcode::MUL, a.wrapping_mul(b)),
            DIVU => (MOpcode::DIVU, a.checked_div(b).unwrap_or(u64::MAX)),
            REMU => (MOpcode::REMU, a.checked_rem(b).unwrap_or(a)),
            FMUL128 => {
                let pair = |low| u128::from(register(low)) | (u128::from(register(low + 1)) << 64);
                let (mut a, b) = (pair(6), pair(14));
                let mut product = 0_u128;
                // Polynomial multiplication modulo x^128 + x^7 + x^2 + x + 1.
                for bit in 0..128 {
                    product ^= a * (b >> bit & 1);
                    a = (a << 1) ^ ((a >> 127) * 0x87);
                }
                machine.set_register(10, product as u64).unwrap();
                machine.set_register(11, (product >> 64) as u64).unwrap();
                machine.set_pc(machine.pc() + 4);
                return None;
            }
            _ => {
                let _record = machine.step().unwrap();
                return None;
            }
        };
        machine
            .set_register(((word >> 7) & 31) as u8, value)
            .unwrap();
        machine.set_pc(machine.pc() + 4);
        Some(opcode)
    }
}

impl Fixture {
    pub(super) fn new(
        configuration: Configuration,
        mode: ProgramMode,
        log_T: u8,
        count: usize,
    ) -> Self {
        let suite = HashSuite::Sha3_256;
        Self::build(configuration, mode, log_T, count, suite, false)
    }

    pub(super) fn cut(&self) -> ChunkWitnesses {
        let (p, s) = (&self.preprocessing, &self.statement);
        cut(p, s, self.log_t, &self.facts, None).unwrap()
    }

    pub(super) fn builder(&self) -> ChunkBuilder<'_, WhirBits> {
        builder(&self.preprocessing, &self.statement, self.log_t, None).unwrap()
    }

    /// The chunks of the source-tracing cutter under `caps`.
    pub(super) fn expand(&self, caps: ChunkCaps) -> Vec<ChunkWitness> {
        let bytecode = self.preprocessing.bytecode();
        expand_chunks(
            self.builder().with_caps(caps).unwrap(),
            &SourceTracerBackend::for_bytecode(bytecode, DecodeMode::Strict),
            &self.source,
            TraceInputs::new(Vec::new(), Vec::new(), Vec::new(), self.memory),
            |_| {},
        )
    }

    /// Replays every chunk against the oracle, then proves and joins the execution.
    pub(super) fn run(&self, count: usize) -> Run<'_> {
        let p = &self.preprocessing;
        let prepared = self.cut();
        assert_chunks_match_serial(&self.expand(ChunkCaps::default()), &prepared.chunks);
        assert_eq!(prepared.chunks.len(), count);
        let mut oracle = Oracle::new(self, prepared.chunks[0].witness.initial_ram());
        let mut run = Run::new(p, &self.statement, count);
        for (index, chunk) in prepared.chunks.into_iter().enumerate() {
            let entry_pc = oracle.machine.pc();
            let cycles = oracle.replay(index, &chunk);
            let ((proof, transcript), mut logs) = wire_log::capture(|| {
                prove_with_transcript::<WhirBits, RecordedTranscript>(
                    p,
                    &chunk.statement,
                    &chunk.witness,
                    backend(),
                )
                .unwrap()
            });
            let log = logs.pop().unwrap();
            let checked = inspect_checked(&proof, p.verifier(), &chunk.statement).unwrap();
            assert_eq!(checked.entry_pc(), entry_pc);
            let committed = p.program().mode() == ProgramMode::Committed;
            assert_eq!(
                log.iter().any(|item| item.label == "memory.image"),
                committed && index == 0
            );
            let header = inspect(&proof, p, &chunk.statement).unwrap();
            for (entry, &exponent) in p
                .program()
                .metadata()
                .families
                .iter()
                .zip(header.exponents())
            {
                // The fixture's misaligned word accesses stay within one RAM word.
                assert_eq!(exponent == 0, matches!(entry.kind, 3 | 9 | 10));
            }
            if p.bytecode().configuration().m() {
                let counts = cycles.each_ref().map(|cycles| cycles.len() as u64);
                assert_eq!(header.counts().unwrap().integer_counts, counts);
                let records = chunk.witness.integer_records().unwrap();
                for opcode in MOpcode::ALL {
                    assert_eq!(records.cycles(opcode), cycles[opcode as usize]);
                }
                assert_integer_layout(&chunk, &checked);
                assert_integer_wire(&checked, &counts, &transcript, &proof, &log);
            }
            run.push(chunk.statement, proof, log);
        }
        assert_eq!(oracle.consumed, self.facts.len());
        run.certify(prepared.snapshots);
        run
    }
}

fn assert_integer_layout(chunk: &ChunkWitness, checked: &CheckedInputs<'_, WhirBits>) {
    let (original, selected) = (chunk.witness.layout(), checked.layout());
    assert_eq!(selected.configuration(), original.configuration());
    assert_eq!(selected.log_K_bytecode(), original.log_K_bytecode());
    assert_eq!(selected.log_K_ram(), original.log_K_ram());
    assert_eq!(selected.lowest_address(), original.lowest_address());
    assert_eq!(selected.log_sheets(), 0);
    assert!(selected
        .bytecode_ra()
        .iter()
        .chain(selected.ram_ra())
        .all(|chunk| chunk.bits() <= 5));
}

/// The integer sections and transcript events that the chunk's own counts select.
fn assert_integer_wire(
    checked: &CheckedInputs<'_, WhirBits>,
    counts: &[u64; MOpcode::ALL.len()],
    transcript: &RecordedTranscript,
    proof: &[u8],
    log: &[Item],
) {
    let has = |label| log.iter().any(|item| item.label == label);
    let placement = checked.families().integer_placement().unwrap();
    assert_eq!(placement.counts(), counts);
    let shape = checked.prepared_integer().unwrap();
    let capacities = placement.capacities();
    let occupied = capacities.iter().any(|&capacity| capacity != 0);
    assert_eq!(shape.plan().is_some(), occupied);
    assert_eq!(has("integer.piop.claims"), occupied);
    let Some(selected) = shape.plan() else {
        return;
    };
    let layout = IntegerLayout::new(capacities).unwrap();
    assert_eq!(usize::from(selected.layout.log_N), layout.log_bits());
    assert_eq!(usize::from(selected.log_records), layout.log_slots());
    assert_eq!(
        selected.pointer_chunks.map(usize::from),
        placement.pointer().map(|pointer| pointer.widths().len())
    );
    let prime = selected.schedule.prime;
    assert_eq!(
        has("integer.prime"),
        matches!(prime, PrimeSource::Sampled { projection_grind, .. } if projection_grind != 0)
    );
    assert_eq!(has("bitz.auxiliary"), shape.auxiliary().is_some());
    let partials: Vec<_> = log
        .iter()
        .filter(|item| item.label == "bitz.partial")
        .collect();
    let terminal = selected.schedule.levels.terminal().unwrap();
    assert_eq!(partials.len(), terminal.columns());

    let events = transcript.events();
    let (query, bound_prime) = *transcript.script().integer_query.get().unwrap();
    let partials = TranscriptEvent::Absorb(
        partials
            .iter()
            .flat_map(|item| proof[item.range.clone()].iter().copied())
            .collect(),
    );
    let partials = events.iter().position(|event| *event == partials).unwrap();
    assert!(query <= partials);
    match prime {
        PrimeSource::Fixed { q0, .. } => assert_eq!(bound_prime, q0),
        PrimeSource::Sampled { low, high, .. } => assert!((low..high).contains(&bound_prime)),
    }
    // A chunk's seal is its last draw, immediately after its last opening.
    let draws = transcript.draws();
    let seals: Vec<_> = draws
        .iter()
        .filter(|draw| draw.fields == 2 && draw.caller.file().ends_with("/src/continuation.rs"))
        .collect();
    assert_eq!(seals.len(), usize::from(checked.role() != Role::Single));
    if let [seal] = seals.as_slice() {
        let [.., opening, terminal] = draws else {
            panic!("missing final draws")
        };
        assert_eq!(terminal.event, seal.event);
        assert!(opening.event > partials);
        assert_eq!(opening.event + 1, seal.event);
        assert_eq!(events.len(), seal.event + 1);
    }
}

fn check(configuration: Configuration, mode: ProgramMode, log_T: u8) {
    for count in [1, 2, 3, 5] {
        let fixture = Fixture::new(configuration, mode, log_T, count);
        let p = &fixture.preprocessing;
        let mut run = fixture.run(count);
        let streamed = Run::stream(p, &fixture.statement, fixture.builder(), &fixture.facts);
        assert_eq!(
            run.emitted(),
            streamed.emitted(),
            "batch and streamed emissions differ for {configuration} {mode:?} log T {log_T} count {count}",
        );
        for (index, chunk) in run.chunks.iter().enumerate() {
            let mut receipt = None;
            let reads = ProofReads::capture(|| {
                receipt = Some(verify_chunk(p, &chunk.statement, &chunk.proof)?);
                Ok(())
            })
            .unwrap();
            assert!(receipt.is_some());
            let auxiliary = |item: &Item| item.label == "bitz.auxiliary";
            assert_eq!(
                reads.section_start(ReadSection::AuxiliaryOpening).is_some(),
                run.logs[index].iter().any(auxiliary)
            );
            if configuration.ap() && index + 1 < count {
                let block = chunk.statement.continuation.as_ref().unwrap();
                assert_eq!(block.t_c(), Some(1 << log_T));
            }
        }
        if configuration.m()
            && configuration.zicclsm()
            && mode == ProgramMode::Committed
            && log_T == 10
        {
            groups::check(p.verifier(), &run.execution, &run.chunks, &run.certificates);
        }
        if count == 5 {
            let (left, right) = (run.header(3), run.header(4));
            if configuration.m() {
                let counts = |header: &Header<'_>| header.counts().unwrap().integer_counts;
                assert_ne!(counts(&left), counts(&right));
            } else {
                assert_ne!(left.exponents(), right.exponents());
            }
            if configuration.ap() {
                fill::reject_short_chunks(&fixture, &run.chunks[1].proof);
            }
            run.reject_edits();
        }
    }
}

macro_rules! matrix {
    ($($name:ident: $($addon:ident)+, $mode:ident, $log:literal;)+) => {$(
        // keep: (c) chunks of 1, 2, 3 and 5 match the source oracle, stream the batch bytes and refuse edited joins
        #[test]
        fn $name() {
            let configuration = Configuration::RV64I$(.with(Addon::$addon))+;
            check(configuration, ProgramMode::$mode, $log);
        }
    )+};
}

matrix! {
    rv64im_public_log10: M, Public, 10;
    rv64im_public_log12: M, Public, 12;
    rv64im_committed_log10: M, Committed, 10;
    rv64im_committed_log12: M, Committed, 12;
    rv64im_zicclsm_public_log10: M Zicclsm, Public, 10;
    rv64im_zicclsm_public_log12: M Zicclsm, Public, 12;
    rv64im_zicclsm_committed_log10: M Zicclsm, Committed, 10;
    rv64im_zicclsm_committed_log12: M Zicclsm, Committed, 12;
    rv64i_xgf128_public_log10: Xgf128, Public, 10;
    rv64i_xgf128_public_log12: Xgf128, Public, 12;
    rv64i_xgf128_committed_log10: Xgf128, Committed, 10;
    rv64i_xgf128_committed_log12: Xgf128, Committed, 12;
}
