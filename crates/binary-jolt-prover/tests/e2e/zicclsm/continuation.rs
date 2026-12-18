use crate::{
    segment_columns::{assert_chunks_match_serial, expand_chunks},
    segment_replay::trace_adapt,
};
use binary_jolt_arith::{straddle::Family, Addon, Configuration, TraceExponent};
use binary_jolt_isa::DecodeMode;
use binary_jolt_prover::{
    backend::BinaryJoltBackend,
    commitment::transparent::TransparentBits,
    continuation::{ChunkBuilder, ChunkWitness, ChunkingError, StraddlePort},
    prover::{prove_admitted_in, CpuBackend, ProverPreprocessing},
};
use binary_jolt_trace::preprocess_with_configuration;
use binary_jolt_tracer::{BinaryJoltProgram, SourceTracerBackend};
use binary_jolt_verifier::admission::Admission;
use binary_jolt_verifier::{
    program::{MachineConfig, ProgramMode},
    statement::Statement,
    verifier::{verify, Chunk as ChunkRole, VerifyRequest},
};
use common::{
    constants::RAM_START_ADDRESS,
    jolt_device::{MemoryConfig, MemoryLayout},
};
use jolt_program::execution::TraceInputs;
use sha2::{Digest, Sha256};
use std::io::Write;
use tracer::emulator::elf_analyzer::test_elf::{build_elf64, StrtabOrder};

use super::{
    asm,
    fixture::{li, pairs, sweep, Chunk, Program, Run, DATA, HEAP},
    interp::Machine,
};

const HIGH_WORD: u64 = 0x0001_2345_6789_abcd;
const HIGH_INDEX: usize = 1 << 12;

/// Chunk 0 stores DATA at byte 7 of the word below a power-of-two RAM index
/// h, chunk 1 touches no RAM, and chunk 2 loads h.
struct Crossing {
    program: Program,
    run: Run,
}

impl Crossing {
    const ROWS: [usize; 3] = [17, 4, 1];

    fn new() -> Self {
        let lowest = Program::new(&[]).lowest;
        let words = Self::words(lowest, Self::ROWS[0], Self::ROWS[1]);
        let program = Program::new(&words);
        let run = program.run(TraceExponent::literal::<5>());
        Self { program, run }
    }

    fn words(lowest: u64, store_rows: usize, middle_rows: usize) -> Vec<u32> {
        let mut words = li(9, lowest + 8 * (HIGH_INDEX as u64 - 1)).to_vec();
        words.extend(li(3, DATA));
        words.resize(store_rows - 1, asm::addi(0, 0, 0));
        words.push(asm::sd(9, 3, 7));
        words.resize(store_rows + middle_rows, asm::addi(10, 10, 1));
        words.push(asm::ld(11, 9, 8));
        words
    }

    fn assemble(
        &self,
        mutate: impl FnOnce(&mut Vec<StraddlePort>),
        ram_exponents: Option<&[u8]>,
    ) -> Result<Vec<Chunk>, ChunkingError> {
        let mut straddles = self.run.ports();
        mutate(&mut straddles);
        self.program
            .assemble(&self.run, &straddles, &Self::ROWS, ram_exponents)
    }
}

pub(super) fn production_chunks(
    log_T: TraceExponent,
    code: impl FnOnce(u64) -> Vec<u32>,
) -> (ProverPreprocessing<TransparentBits>, Vec<ChunkWitness>) {
    let memory = MemoryConfig {
        max_untrusted_advice_size: 0,
        heap_size: 0x8000,
        program_size: Some(0x1118),
        ..MemoryConfig::default()
    };
    let lowest = MemoryLayout::try_new(&memory).unwrap().get_lowest_address();
    let mut words = code(lowest);
    words.push(asm::jolt_success());
    let elf = build_elf64(&words, &[], StrtabOrder::GnuLd);
    let configuration = Configuration::RV64I.with(Addon::Zicclsm);
    let decode = DecodeMode::Strict;
    let program = preprocess_with_configuration(&elf, memory, decode, configuration).unwrap();
    let traced = trace_adapt(
        &elf,
        &[],
        &program.memory_config,
        decode,
        &program.bytecode,
        &program.image,
        program.entry_pc,
    )
    .unwrap();
    let statement = Statement {
        device: traced.device,
        continuation: None,
    };
    let preprocessing = ProverPreprocessing::<TransparentBits>::admitted(
        program.bytecode,
        program.image,
        MachineConfig::default(),
        (),
        &Admission::chunk_fixture::<TransparentBits>(configuration, ProgramMode::Public),
        program.entry_pc,
    )
    .unwrap();
    let trace = traced.trace;
    let facts = &trace.facts[..trace.source_rows];
    let mut builder = ChunkBuilder::new(&preprocessing, &statement, log_T, None, &())
        .unwrap()
        .with_validated_trace_and_ports(facts, &trace.ports, &trace.straddles)
        .unwrap();
    builder.queue_ports(&trace.ports, &trace.straddles).unwrap();
    let serial = builder.collect_chunks(facts).unwrap();
    let source =
        BinaryJoltProgram::from_elf_bytes_with_profile(elf, configuration.source_profile());
    let backend = SourceTracerBackend::for_bytecode(preprocessing.bytecode(), decode);
    let actual = expand_chunks(
        ChunkBuilder::new(&preprocessing, &statement, log_T, None, &()).unwrap(),
        &backend,
        &source,
        TraceInputs::new(Vec::new(), Vec::new(), Vec::new(), program.memory_config),
        |_| {},
    );
    assert_chunks_match_serial(&actual, &serial.chunks);
    (preprocessing, actual)
}

// keep: (b) a straddle's high-word write reaches a later chunk and sizes its own chunk's RAM
#[test]
fn straddle_store_high_word_crosses_an_untouched_chunk() {
    let log_T = TraceExponent::literal::<5>();
    let width = log_T.cycles();
    let h = HIGH_INDEX;
    let (preprocessing, chunks) =
        production_chunks(log_T, |lowest| Crossing::words(lowest, width, width));
    let [first, middle, last] = chunks.as_slice() else {
        panic!("expected three chunks");
    };
    assert_eq!(first.witness.final_ram()[h], HIGH_WORD);
    assert_eq!(middle.witness.final_ram()[h], HIGH_WORD);
    assert!(last.witness.initial_ram().contains(&(h as u64, HIGH_WORD)));
    assert_eq!(last.witness.final_registers()[11], HIGH_WORD);
    assert_eq!(
        first.witness.layout().log_K_ram(),
        (h + 1).next_power_of_two().ilog2() as usize
    );
    let backend = BinaryJoltBackend::optimized();
    let verifier = preprocessing.verifier();
    let mut digest = Sha256::new();
    for chunk in &chunks {
        let proof = prove_admitted_in(
            &preprocessing,
            &chunk.statement,
            &chunk.witness,
            chunk.admission.as_ref(),
            &backend,
            &CpuBackend,
            &(),
            Default::default(),
            |_| {},
        )
        .unwrap();
        let _ = verify(VerifyRequest::chunk_bytes(
            verifier,
            &chunk.statement,
            &proof,
            ChunkRole::default(),
        ))
        .unwrap();
        digest.update(proof);
    }
    writeln!(
        std::io::stderr().lock(),
        "cpu/high-word {}",
        hex::encode(digest.finalize())
    )
    .unwrap();
}

// keep: (e) a pinned RAM size that omits the straddle's high word is rejected
#[test]
fn a_pinned_ram_exponent_below_the_straddle_high_word_is_rejected() {
    let crossing = Crossing::new();
    assert!(matches!(
        crossing.assemble(|_| {}, Some(&[12, 13, 13])),
        Err(ChunkingError::RamSize { chunk: 0, .. })
    ));
}

// keep: (e) a straddle event with one pre-word is rejected
#[test]
fn a_straddle_event_with_one_pre_word_is_rejected() {
    let crossing = Crossing::new();
    let result = crossing.assemble(|straddles| straddles[0].words.pre_words.truncate(1), None);
    assert!(matches!(result, Err(ChunkingError::Dimension)));
}

// keep: (e) a store event without write deltas is rejected
#[test]
fn a_store_event_without_deltas_is_rejected() {
    let crossing = Crossing::new();
    let result = crossing.assemble(|straddles| straddles[0].words.xor_deltas = None, None);
    assert!(matches!(result, Err(ChunkingError::Dimension)));
}

// keep: (e) caller straddle geometry yields a chunk or a typed error, never a panic
#[test]
fn straddle_geometry_never_panics() {
    let crossing = Crossing::new();
    let valid = crossing.run.ports()[0].clone();
    let lowest = crossing.program.lowest;
    let addresses = [0, 1, lowest - 8, valid.words.first_address, !7, u64::MAX];
    for address in addresses {
        for cycle in [0, valid.cycle, usize::MAX] {
            for family in Family::ALL {
                for lanes in [1, 2] {
                    for deltas in [None, Some(vec![1; 2])] {
                        let _ = crossing.assemble(
                            |straddles| {
                                let straddle = &mut straddles[0];
                                straddle.cycle = cycle;
                                straddle.family = family;
                                straddle.words.first_address = address;
                                straddle.words.pre_words.truncate(lanes);
                                straddle.words.xor_deltas = deltas;
                            },
                            None,
                        );
                    }
                }
            }
        }
    }
}

// keep: (b) straddles on each side of a cut replay at their own chunk's cycles
#[test]
fn straddle_on_each_side_of_a_cut() {
    let words = [
        asm::auipc(9, 1),
        asm::addi(3, 0, 0x123),
        asm::addi(0, 0, 0),
        asm::sd(9, 3, 7),
        asm::ld(4, 9, 7),
        asm::sd(9, 0, 7),
        asm::ld(5, 9, 8),
    ];
    let (_, chunks) = production_chunks(TraceExponent::literal::<2>(), |_| words.to_vec());
    let [first, last] = chunks.as_slice() else {
        panic!("expected one cut between the fused store and load");
    };
    for chunk in &chunks {
        let witness = &chunk.witness;
        assert_eq!(witness.final_registers().len(), 32);
        assert_eq!(witness.final_registers()[0], 0);
    }
    assert_eq!(
        last.statement.continuation.as_ref().unwrap().pc_in(),
        first.statement.continuation.as_ref().unwrap().pc_in() + 16
    );
    assert_eq!(
        last.witness.initial_registers(),
        first.witness.final_registers()
    );
    assert_eq!(last.witness.final_registers()[4], 0x123);
    assert_eq!(last.witness.final_registers()[5], 0);
}

// keep: (c) chunked fused replay against an independent RV64I interpreter
#[test]
fn fused_replay_matches_an_independent_interpreter() {
    let log_T = TraceExponent::literal::<6>();
    let mut words = sweep(pairs());
    let (_, chunks) = production_chunks(log_T, |_| words.clone());
    let source_rows = words.len();
    words.push(asm::jolt_success());
    assert_eq!(chunks.len(), source_rows.div_ceil(log_T.cycles()));
    let entry = RAM_START_ADDRESS;
    let memory = &chunks[0].statement.device.memory_layout;
    let lowest = memory.get_lowest_address();
    let heap = ((entry + HEAP - lowest) / 8) as usize;
    let text: Vec<_> = words
        .into_iter()
        .enumerate()
        .map(|(index, word)| (entry + 4 * index as u64, word))
        .collect();
    let mut machine = Machine::new(&text, entry, lowest, 16, 4)
        .unwrap()
        .with_misaligned_accesses();
    for (chunk, rows) in chunks
        .iter()
        .zip(text[..source_rows].chunks(log_T.cycles()))
    {
        let witness = &chunk.witness;
        machine.run(rows.len()).unwrap();
        assert_eq!(&witness.final_registers()[..32], machine.registers());
        for word in [heap, heap + 1] {
            assert_eq!(
                witness.final_ram()[word],
                machine.ram_word(word as u64).unwrap()
            );
        }
        assert_eq!(witness.final_pc(), machine.pc());
    }
}
