//! Proofs of whole programs under configurations other than `rv64i`.
#![expect(
    clippy::unwrap_used,
    clippy::panic,
    reason = "fixture failures fail their enclosing test"
)]
#![expect(
    non_snake_case,
    reason = "protocol dimensions follow mathematical notation"
)]
mod bigint;
#[path = "../support/certify.rs"]
mod certify;
mod continuation_gf;
mod continuations;
mod endpoint;
mod family;
#[path = "../support/forged.rs"]
mod forged;
#[path = "../support/halt_columns.rs"]
mod halt_columns;
mod key;
mod link;
mod order;
mod ports;
mod public;
mod schedule;
#[path = "../support/segment_columns.rs"]
mod segment_columns;
#[path = "../support/segment_replay.rs"]
mod segment_replay;
use segment_replay::trace_adapt;
#[expect(
    dead_code,
    reason = "shared machine helpers serve the complete protocol corpus"
)]
#[path = "../support/mod.rs"]
mod support;
mod tamper;
#[expect(dead_code, reason = "the configured suite builds its own fixture")]
#[path = "../support/tamper.rs"]
mod tamper_support;
mod wire;
mod wiring;
use binary_jolt_arith::bytecode::Mode;
use binary_jolt_arith::family::calls;
use binary_jolt_arith::integer::MOpcode;
use binary_jolt_arith::{Addon, Bytecode, Configuration, CycleFacts, TraceExponent};
use binary_jolt_isa::DecodeMode;
use binary_jolt_prover::commitment::{transparent::TransparentBits, BitsCommitmentProver};
use binary_jolt_prover::plane::BinaryJoltWitness;
use binary_jolt_prover::{
    backend::BinaryJoltBackend,
    prover::{prove, prove_with_transcript, ProverPreprocessing},
    stages::hosted::device::testing::inspect_hosted_specs,
};
use binary_jolt_trace::{preprocess_with_configuration, Execution};
use binary_jolt_transcript::ScriptedLaneInspection;
use binary_jolt_verifier::admission::{descriptor::rows, Admission};
use binary_jolt_verifier::program::{MachineConfig, ProgramMode, PublicProgram};
use binary_jolt_verifier::proof::{inspect, inspect_checked};
use binary_jolt_verifier::statement::{CheckedInputs, Statement};
use binary_jolt_verifier::verifier::{replay_bytes, verify, ByteAdmission, Single, VerifyRequest};
use binary_jolt_verifier::whir::WhirBits;
use common::constants::RAM_START_ADDRESS;
use common::jolt_device::{MemoryConfig, MemoryLayout};
use std::ops::Range;
use support::{asm, Event, Program, RecordedTranscript, PROGRAMS};
use tracer::emulator::elf_analyzer::test_elf::{build_elf64, StrtabOrder};

fn zicclsm() -> Configuration {
    Configuration::RV64I.with(Addon::Zicclsm)
}

/// Proves `program` under `configuration` with both backends, checks the two proofs
/// are byte-identical and verify, and that the transcripts agree.
fn run_program<S: BitsCommitmentProver<ProverSetup = (), VerifierSetup = ()>>(
    program: Program,
    log_T: u8,
    mode: ProgramMode,
    configuration: Configuration,
) {
    let (statement, source, witness) = support::program_scheme::program_fixture_under_with_scheme::<
        S,
    >(program, log_T, mode, configuration);
    assert_eq!(witness.layout().configuration(), configuration);
    let preprocessing = source;
    let (proof, prover) = prove_with_transcript::<S, RecordedTranscript>(
        &preprocessing,
        &statement,
        &witness,
        &BinaryJoltBackend::optimized(),
    )
    .unwrap();
    let verifier = replay_bytes::<RecordedTranscript, _>(VerifyRequest::bytes(
        preprocessing.verifier(),
        &statement,
        &proof,
        ByteAdmission::Execution,
        Single::default(),
    ))
    .unwrap();
    verify(VerifyRequest::bytes(
        preprocessing.verifier(),
        &statement,
        &proof,
        ByteAdmission::Execution,
        Single::default(),
    ))
    .unwrap();
    assert_eq!(prover.events(), verifier.events());
    assert_eq!(prover.state(), verifier.state());
    assert!(verifier.draws().iter().any(|draw| draw
        .caller
        .file()
        .ends_with("verifier/openings.rs")
        && draw.fields == 8
        || draw.caller.file().ends_with("reduce/cycles/columns.rs")));
}

#[test]
fn five_programs_prove_under_zicclsm_in_both_modes() {
    for program in PROGRAMS {
        for log_T in [6, 8, 10] {
            for mode in [ProgramMode::Public, ProgramMode::Committed] {
                run_program::<TransparentBits>(program, log_T, mode, zicclsm());
                run_program::<WhirBits>(program, log_T, mode, zicclsm());
            }
        }
    }
}

/// Under `rv64im` and `rv64im_zicclsm` every multiply family is empty: the
/// coverage members prove a zero lane sum and `memory.bytecode` consumes
/// their lanes.
#[test]
fn five_programs_prove_under_rv64im_with_empty_families_in_both_modes() {
    let rv64im = Configuration::RV64I.with(Addon::M);
    for configuration in [rv64im, rv64im.with(Addon::Zicclsm)] {
        for program in PROGRAMS {
            for log_T in [6, 8, 10] {
                for mode in [ProgramMode::Public, ProgramMode::Committed] {
                    run_program::<WhirBits>(program, log_T, mode, configuration);
                }
            }
        }
    }
}

fn check_rv64im_proof<S: BitsCommitmentProver<ProverSetup = (), VerifierSetup = ()>>(
    statement: &Statement,
    preprocessing: &ProverPreprocessing<S>,
    witness: &BinaryJoltWitness,
) -> [u64; MOpcode::ALL.len()] {
    let optimized = prove::<S>(
        preprocessing,
        statement,
        witness,
        &BinaryJoltBackend::optimized(),
    )
    .unwrap();
    let _reads = wire::check(&optimized, preprocessing.verifier(), statement);
    inspect(&optimized, preprocessing.verifier(), statement)
        .unwrap()
        .counts()
        .unwrap()
        .integer_counts
}

/// Real RV64M execution, including both halves of a 64-by-64-bit product,
/// quotient and remainder. The loop has 64 calls per family while its text
/// has fewer than 32 rows, so the record exponent exceeds the bytecode exponent.
fn multiply_divide_program() -> Traced {
    let configuration = Configuration::RV64I.with(Addon::M);
    let config = MemoryConfig {
        max_output_size: 32,
        ..memory_config()
    };
    let memory = MemoryLayout::try_new(&config).unwrap();
    let mut words = vec![asm::addi(5, 0, -1), asm::addi(6, 0, 3), asm::addi(7, 0, 32)];
    let m_instruction = |funct3: u32, rd: u8| {
        0x33 | u32::from(rd) << 7 | funct3 << 12 | 5 << 15 | 6 << 20 | 1 << 25
    };
    words.extend([
        m_instruction(0b000, 10),
        m_instruction(0b011, 11),
        m_instruction(0b101, 12),
        m_instruction(0b111, 13),
        asm::addi(7, 7, -1),
        asm::bne(7, 0, -20),
    ]);
    load_address(&mut words, 8, memory.output_start);
    words.extend((0..4).map(|i| asm::sd(8, 10 + i, 8 * i32::from(i))));
    words.push(asm::jolt_success());
    let elf = build_elf64(&words, &[], StrtabOrder::GnuLd);
    let program =
        preprocess_with_configuration(&elf, config, DecodeMode::Strict, configuration).unwrap();
    let output = trace_adapt(
        &elf,
        &[],
        &program.memory_config,
        DecodeMode::Strict,
        &program.bytecode,
        &program.image,
        program.entry_pc,
    )
    .unwrap();
    assert!(!output.device.panic);
    let product = u128::from(u64::MAX) * 3;
    assert_eq!(
        output.device.output_words_le(),
        [
            product as u64,
            (product >> 64) as u64,
            u64::MAX / 3,
            u64::MAX % 3
        ]
    );
    let calls = calls(program.bytecode.rows(), &output.trace.facts).unwrap();
    let direct = calls
        .iter()
        .filter(|call| matches!(call.mode, Mode::Mul(opcode) if opcode.direct()))
        .count();
    assert_eq!((direct, calls.len() - direct), (64, 64));
    Traced {
        entry_pc: program.entry_pc,
        statement: Statement {
            continuation: None,
            device: output.device,
        },
        bytecode: program.bytecode,
        image: program.image,
        execution: output.trace,
    }
}

#[test]
fn five_programs_prove_under_rv64im_in_both_modes() {
    let configuration = Configuration::RV64I.with(Addon::M);
    let traced = multiply_divide_program();
    for mode in [ProgramMode::Public, ProgramMode::Committed] {
        let (preprocessing, witness) = traced_fixture::<WhirBits>(&traced, mode);
        let counts = check_rv64im_proof(&traced.statement, &preprocessing, &witness);
        assert_eq!(counts.iter().sum::<u64>(), 128);
        for opcode in MOpcode::ALL {
            assert_eq!(
                counts[opcode as usize],
                if matches!(
                    opcode,
                    MOpcode::MUL | MOpcode::MULHU | MOpcode::DIVU | MOpcode::REMU
                ) {
                    32
                } else {
                    0
                }
            );
        }
        assert!(
            counts
                .iter()
                .sum::<u64>()
                .next_power_of_two()
                .trailing_zeros() as usize
                > preprocessing.verifier().program().shape().log_K_bytecode()
        );
        for program in PROGRAMS.into_iter().take(4) {
            let (statement, source, witness) =
                support::program_scheme::program_fixture_under_with_scheme::<WhirBits>(
                    program,
                    6,
                    mode,
                    configuration,
                );
            assert_eq!(
                check_rv64im_proof(&statement, &source, &witness),
                [0; MOpcode::ALL.len()]
            );
        }
    }
}

/// Bytes the set-up copies from the input to `DATA`.
const ORIGINAL: [u8; 16] = [
    0x81, 0x23, 0x45, 0x67, 0x89, 0xab, 0xcd, 0xef, 0x92, 0x34, 0x56, 0x78, 0x9a, 0xbc, 0xde, 0xf0,
];
const DATA: u64 = RAM_START_ADDRESS + 0x1000;

// keep: (c) both modes use the ELF entry even when it differs from the first instruction
#[test]
fn public_and_committed_programs_use_the_elf_entry() {
    let mut elf = build_elf64(
        &[asm::addi(0, 0, 0), asm::jolt_success()],
        &[],
        StrtabOrder::GnuLd,
    );
    let entry = RAM_START_ADDRESS + 4;
    elf[24..32].copy_from_slice(&entry.to_le_bytes());
    let program = preprocess_with_configuration(
        &elf,
        memory_config(),
        DecodeMode::Strict,
        Configuration::RV64I,
    )
    .unwrap();
    let public =
        PublicProgram::new(&program.bytecode, program.image.clone(), program.entry_pc).unwrap();
    let committed = ProverPreprocessing::<TransparentBits>::new(
        program.bytecode,
        program.image,
        MachineConfig {
            program: ProgramMode::Committed,
            ..MachineConfig::default()
        },
        (),
        program.entry_pc,
    )
    .unwrap();
    assert_eq!(public.metadata().entry_pc, entry);
    assert_eq!(committed.key().unwrap().metadata().entry_pc, entry);
}

fn memory_config() -> MemoryConfig {
    MemoryConfig {
        max_input_size: 16,
        max_output_size: 16,
        max_trusted_advice_size: 0,
        max_untrusted_advice_size: 0,
        stack_size: 256,
        heap_size: 0x2000,
        program_size: Some(0),
    }
}

/// `x[rd] = address` for an address below `2^32`.
fn load_address(words: &mut Vec<u32>, rd: u8, address: u64) {
    let upper = (address + 0x800) & !0xfff;
    words.extend([
        asm::lui(rd, (upper as u32 as i32) >> 12),
        asm::slli(rd, rd, 32),
        asm::srli(rd, rd, 32),
        asm::addi(rd, rd, (address as i64 - upper as i64) as i32),
    ]);
}

/// A misaligned-access program: the set-up copies `ORIGINAL` to `DATA` and
/// leaves `x5 = DATA`; `body` runs; the program ends at `jolt.success`. Returns
/// the words and the index of `body`'s first word and of the halt.
fn misaligned_program(body: &[u32]) -> (Vec<u32>, usize, usize) {
    misaligned_program_at(body, DATA)
}

/// [`misaligned_program`] with its data at `data` instead of `DATA`.
fn misaligned_program_at(body: &[u32], data: u64) -> (Vec<u32>, usize, usize) {
    let memory = MemoryLayout::try_new(&memory_config()).unwrap();
    let mut words = Vec::new();
    load_address(&mut words, 5, data);
    load_address(&mut words, 6, memory.input_start);
    words.extend([
        asm::ld(7, 6, 0),
        asm::sd(5, 7, 0),
        asm::ld(8, 6, 8),
        asm::sd(5, 8, 8),
        asm::addi(15, 5, 0),
    ]);
    let first = words.len();
    words.extend_from_slice(body);
    let halt = words.len();
    words.push(asm::jolt_success());
    (words, first, halt)
}

struct Traced {
    entry_pc: u64,
    statement: Statement,
    bytecode: Bytecode,
    image: Vec<(u64, u64)>,
    execution: Execution,
}

impl Traced {
    /// The same execution over `2^log_T` cycles, padded with the halt's stall cycle.
    fn padded(&self, log_T: u8) -> Self {
        let mut facts = self.execution.facts.clone();
        let stall = CycleFacts::stall(&self.bytecode, self.execution.final_pc()).unwrap();
        assert!(facts.len() <= 1 << log_T);
        facts.resize(1 << log_T, stall);
        Self {
            entry_pc: self.entry_pc,
            statement: Statement {
                continuation: None,
                ..self.statement.clone()
            },
            bytecode: self.bytecode.clone(),
            image: self.image.clone(),
            execution: Execution {
                facts,
                precompile_records: self.execution.precompile_records.clone(),
                ports: self.execution.ports.clone(),
                gf_pairs: self.execution.gf_pairs.clone(),
                straddles: self.execution.straddles.clone(),
                ..self.execution
            },
        }
    }
}

/// Lowers, traces and expands `words` under rv64i_zicclsm.
fn trace_program(words: &[u32]) -> Traced {
    trace_program_under(words, zicclsm())
}

fn trace_program_under(words: &[u32], configuration: Configuration) -> Traced {
    trace_program_with(words, configuration, false)
}

fn trace_program_with(words: &[u32], configuration: Configuration, continuation: bool) -> Traced {
    let elf = build_elf64(words, &[], StrtabOrder::GnuLd);
    let mut program =
        preprocess_with_configuration(&elf, memory_config(), DecodeMode::Strict, configuration)
            .unwrap();
    if continuation {
        program.bytecode = program.bytecode.with_continuations().unwrap();
    }
    let output = trace_adapt(
        &elf,
        &ORIGINAL,
        &program.memory_config,
        DecodeMode::Strict,
        &program.bytecode,
        &program.image,
        program.entry_pc,
    )
    .unwrap();
    assert!(!output.device.panic);
    Traced {
        entry_pc: program.entry_pc,
        statement: Statement {
            continuation: None,
            device: output.device,
        },
        bytecode: program.bytecode,
        image: program.image,
        execution: output.trace,
    }
}

/// The first cycle of each text row in the requested program range.
fn origin_cycles(traced: &Traced, words: Range<usize>) -> Vec<usize> {
    let pcs: Vec<u64> = words
        .map(|word| RAM_START_ADDRESS + 4 * word as u64)
        .collect();
    let mut cycles = Vec::new();
    for pc in pcs {
        let index = traced.bytecode.index_of_pc(pc).unwrap();
        let cycle = traced
            .execution
            .facts
            .iter()
            .position(|fact| fact.bytecode_index as usize == index)
            .unwrap();
        cycles.push(cycle);
    }
    cycles
}

/// `traced`'s preprocessing under `S` and its witness over that preprocessing's bytecode.
fn traced_fixture<S: BitsCommitmentProver<ProverSetup = (), VerifierSetup = ()>>(
    traced: &Traced,
    mode: ProgramMode,
) -> (ProverPreprocessing<S>, BinaryJoltWitness) {
    let config = MachineConfig {
        program: mode,
        ..MachineConfig::default()
    };
    let configuration = traced.bytecode.configuration();
    let admission = if traced.bytecode.pad_index().is_some() {
        Admission::chunk_fixture::<S>(configuration, mode)
    } else {
        Admission::fixture::<S>(configuration, mode)
    };
    let preprocessing = ProverPreprocessing::<S>::admitted(
        traced.bytecode.clone(),
        traced.image.clone(),
        config,
        (),
        &admission,
        traced.entry_pc,
    )
    .unwrap();
    let metadata = preprocessing.verifier().program().metadata();
    let image_end = metadata.image_start + (1_u64 << metadata.geometry.log_image_words());
    let log_K_ram = traced
        .execution
        .log_K_ram
        .max((image_end - 1).bit_width() as u8);
    let checked = CheckedInputs::of_statement(
        &preprocessing,
        &traced.statement,
        TraceExponent::try_from(u64::from(traced.execution.log_T())).unwrap(),
        log_K_ram,
        traced.execution.final_pc(),
    )
    .unwrap();
    let witness = BinaryJoltWitness::from_facts_with_ports(
        checked.layout().clone(),
        preprocessing.shared_bytecode().clone(),
        &traced.execution.facts,
        preprocessing.initial_ram(&checked),
        &traced.statement.device.memory_layout,
        &traced.execution.ports,
        &traced.execution.straddles,
    )
    .unwrap();
    (preprocessing, witness)
}

fn prove_traced<S: BitsCommitmentProver<ProverSetup = (), VerifierSetup = ()>>(
    traced: &Traced,
    mode: ProgramMode,
) -> Vec<u8> {
    let (preprocessing, witness) = traced_fixture::<S>(traced, mode);
    let (proof, prover) = prove_with_transcript::<S, RecordedTranscript>(
        &preprocessing,
        &traced.statement,
        &witness,
        &BinaryJoltBackend::optimized(),
    )
    .unwrap();
    let verifier = replay_bytes::<RecordedTranscript, _>(VerifyRequest::bytes(
        preprocessing.verifier(),
        &traced.statement,
        &proof,
        ByteAdmission::Execution,
        Single::default(),
    ))
    .unwrap();
    assert_eq!(prover.events(), verifier.events());
    let optimized = prove::<S>(
        &preprocessing,
        &traced.statement,
        &witness,
        &BinaryJoltBackend::optimized(),
    )
    .unwrap();
    assert_ne!(proof.len(), 0);
    assert_eq!(proof, optimized);
    verify(VerifyRequest::bytes(
        preprocessing.verifier(),
        &traced.statement,
        &optimized,
        ByteAdmission::Execution,
        Single::default(),
    ))
    .unwrap();
    optimized
}

/// The sixth program's body: one straddle with each of LD, LH, LHU, LW, LWU,
/// SH, SW, SD and LOAD8_X0, the LWU load aliasing its base.
fn sixth_body() -> [u32; 9] {
    [
        asm::ld(10, 5, 1),
        asm::lh(11, 5, 7),
        asm::lhu(12, 5, 7),
        asm::lw(13, 5, 5),
        asm::lwu(15, 15, 6),
        asm::sh(5, 10, 7),
        asm::sw(5, 11, 5),
        asm::sd(5, 12, 3),
        asm::ld(0, 5, 2),
    ]
}

/// The sixth program of protocol "End to end": one straddle with each of LD,
/// LH, LHU, LW, LWU, SH, SW, SD and LOAD8_X0, the LWU load aliasing its base.
#[test]
fn sixth_program_straddles_once_per_width_and_proves() {
    let body = sixth_body();
    let (words, first, halt) = misaligned_program(&body);
    let traced = trace_program(&words);
    let cycles = origin_cycles(&traced, first..halt + 1);
    let spans: Vec<_> = cycles.windows(2).map(|pair| pair[1] - pair[0]).collect();
    assert_eq!(spans, [1; 9]);
    assert_eq!(cycles[body.len()] - cycles[0], 9);
    assert_eq!(traced.execution.unaligned_accesses, 9);
    assert_eq!(traced.execution.straddles.len(), 9);
    assert_eq!(traced.execution.slow_path_cycles, 0);
    assert_eq!(
        TraceExponent::try_from(u64::from(traced.execution.log_T())).unwrap(),
        TraceExponent::literal::<5>()
    );
    for log_T in [8, 10] {
        let padded = traced.padded(log_T);
        for mode in [ProgramMode::Public, ProgramMode::Committed] {
            let _ = prove_traced::<TransparentBits>(&padded, mode);
            let (_proof, specs) = inspect_hosted_specs(|| prove_traced::<WhirBits>(&padded, mode));
            assert!(
                specs.contains("AttachedLink"),
                "missing straddle link: {specs:?}"
            );
            assert!(!specs.contains("missing"));
        }
    }
}

#[test]
fn real_multiply_and_misaligned_accesses_prove_together() {
    let configuration = zicclsm().with(Addon::M);
    let (words, _, _) = misaligned_program(&sixth_body());
    let memory_only = trace_program_under(&words, configuration);
    assert_eq!(memory_only.execution.straddles.len(), 9);
    assert_eq!(memory_only.execution.slow_path_cycles, 0);
    for mode in [ProgramMode::Public, ProgramMode::Committed] {
        let _ = prove_traced::<WhirBits>(&memory_only, mode);
    }

    let multiply = 0x0200_0033 | 8 << 20 | 10 << 15 | 11 << 7;
    let divide = 0x0200_0033 | 8 << 20 | 10 << 15 | 5 << 12 | 12 << 7;
    let (words, first, _) = misaligned_program(&[
        asm::ld(10, 5, 1),
        multiply,
        divide,
        asm::sd(5, 11, 3),
        asm::ld(13, 5, 3),
        asm::addi(14, 13, 0),
    ]);
    let traced = trace_program_under(&words, configuration);
    assert_eq!(traced.execution.unaligned_accesses, 3);
    assert_eq!(traced.execution.straddles.len(), 3);
    assert_eq!(traced.execution.slow_path_cycles, 0);
    let calls = calls(traced.bytecode.rows(), &traced.execution.facts).unwrap();
    assert_eq!(calls.len(), 2);
    let a = u64::from_le_bytes(ORIGINAL[1..9].try_into().unwrap());
    let b = u64::from_le_bytes(ORIGINAL[8..].try_into().unwrap());
    let cycles = origin_cycles(&traced, first..first + 6);
    let results = [1, 2, 5].map(|i| traced.execution.facts[cycles[i]].rd_post_value);
    assert_eq!(results, [a.wrapping_mul(b), a / b, a.wrapping_mul(b)]);
    for mode in [ProgramMode::Public, ProgramMode::Committed] {
        let (preprocessing, witness) = traced_fixture::<WhirBits>(&traced, mode);
        let (mut proof, items) = wire::capture(|| {
            prove::<WhirBits>(
                &preprocessing,
                &traced.statement,
                &witness,
                &BinaryJoltBackend::optimized(),
            )
            .unwrap()
        });
        let counts = inspect(&proof, preprocessing.verifier(), &traced.statement)
            .unwrap()
            .counts()
            .unwrap()
            .integer_counts;
        assert_eq!(counts[MOpcode::MUL as usize], 1);
        assert_eq!(counts[MOpcode::DIVU as usize], 1);
        assert_eq!(counts.iter().sum::<u64>(), 2);
        let _reads = wire::check(&proof, preprocessing.verifier(), &traced.statement);
        let coverage = wire::ranges(&items, "integer.coverage", "fields")
            .next()
            .unwrap();
        *proof.get_mut(coverage.start).unwrap() ^= 1;
        assert!(verify(VerifyRequest::bytes(
            preprocessing.verifier(),
            &traced.statement,
            &proof,
            ByteAdmission::Execution,
            Single::default()
        ))
        .is_err());
    }
}

/// The seventh program of protocol "End to end": each of the 120 pairs of an
/// original memory variant and an offset once, nonzero load destinations
/// distinct from the base.
#[test]
fn seventh_program_executes_every_pair_once_and_proves() {
    type Access = fn(u8, u8, i32) -> u32;
    let loads: [Access; 7] = [
        asm::lb,
        asm::lbu,
        asm::lh,
        asm::lhu,
        asm::lw,
        asm::lwu,
        asm::ld,
    ];
    let zero_loads: [Access; 4] = [asm::lb, asm::lh, asm::lw, asm::ld];
    let stores: [Access; 4] = [asm::sb, asm::sh, asm::sw, asm::sd];
    let mut body = Vec::new();
    for offset in 0..8 {
        body.extend(loads.map(|load| load(10, 5, offset)));
        body.extend(zero_loads.map(|load| load(0, 5, offset)));
        body.extend(stores.map(|store| store(5, 10, offset)));
    }
    assert_eq!(body.len(), 120);
    let (words, first, halt) = misaligned_program(&body);
    let traced = trace_program(&words);
    let cycles = origin_cycles(&traced, first..halt + 1);
    assert!(cycles.windows(2).all(|pair| pair[1] == pair[0] + 1));
    assert_eq!(cycles[body.len()] - cycles[0], 120);
    assert_eq!(traced.execution.unaligned_accesses, 61);
    assert_eq!(traced.execution.straddles.len(), 37);
    assert_eq!(traced.execution.slow_path_cycles, 0);
    assert_eq!(
        TraceExponent::try_from(u64::from(traced.execution.log_T())).unwrap(),
        TraceExponent::literal::<8>()
    );
    for mode in [ProgramMode::Public, ProgramMode::Committed] {
        let _ = prove_traced::<TransparentBits>(&traced, mode);
        let _ = prove_traced::<WhirBits>(&traced, mode);
    }
}

mod integer;
