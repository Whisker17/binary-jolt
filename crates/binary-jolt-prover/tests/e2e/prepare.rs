//! Fixture builders delegating to `tests/support/**` and `test_programs`.

use std::sync::Arc;

use binary_jolt_arith::{Configuration, CycleFacts, KeccakCall, TraceExponent};
use binary_jolt_isa::DecodeMode;
use binary_jolt_prover::{
    commitment::BitsCommitmentProver,
    plane::BinaryJoltWitness,
    prover::ProverPreprocessing,
    test_programs::{program_fixture_under, Program},
};
use binary_jolt_trace::{adapt_with_keccak_records, preprocess_with_configuration, Execution};
use binary_jolt_tracer::SourceTracerBackend;
use binary_jolt_verifier::{
    admission::{
        descriptor::{rows, RegistrationDescriptor},
        Admission, DescriptorPolicy,
    },
    program::{MachineConfig, ProgramMode},
    statement::{CheckedInputs, Statement},
    whir::WhirBits,
};
use common::{
    constants::RAM_START_ADDRESS,
    jolt_device::{MemoryConfig, MemoryLayout},
};
use jolt_program::execution::{JoltProgram, TraceInputs};
use tracer::emulator::elf_analyzer::test_elf::{build_elf64, StrtabOrder};

use crate::{
    asm,
    bigint_fixture::{self, Call},
    binary_fixture::{self, Prepared},
    keccak_fixture,
    matrix::{MatrixCell, Route, Workload},
    mixed_records::{self, Population, Traced, ADVICE, MIXED},
    segment_replay,
};

pub struct SingleFixture {
    pub preprocessing: ProverPreprocessing<WhirBits>,
    pub statement: Statement,
    pub witness: BinaryJoltWitness,
    pub advice: Option<Vec<u8>>,
}

pub struct ContinuationFixture {
    pub preprocessing: ProverPreprocessing<WhirBits>,
    pub statement: Statement,
    pub facts: Vec<CycleFacts>,
    pub log_t: TraceExponent,
}

pub struct AdvisedChunkFixture {
    pub preprocessing: ProverPreprocessing<WhirBits>,
    pub statement: Statement,
    pub execution: Execution,
    pub log_t: TraceExponent,
    pub advice: Vec<u8>,
    pub max_chunks: u32,
}

pub fn fixture_admission(configuration: Configuration, mode: ProgramMode) -> Admission {
    let mode_bit = if mode == ProgramMode::Public { 1 } else { 2 };
    let row = rows::fixture(configuration, mode_bit).unwrap();
    Admission::admit(DescriptorPolicy::experimental(), &row.encode()).unwrap()
}

pub fn prepare_single(cell: &MatrixCell) -> SingleFixture {
    match (cell.route, cell.workload) {
        (Route::Public | Route::Committed, Workload::Program { program, log_t }) => {
            let mode = program_mode(cell.route);
            prepare_interpreted(program, log_t, mode, cell.configuration)
        }
        (Route::Public | Route::Committed, Workload::BinaryConfigured) => {
            let admission = fixture_admission(cell.configuration, program_mode(cell.route));
            prepare_configured(cell, &admission)
        }
        (Route::Public, Workload::Straddles { load, store }) => {
            let mut words = vec![asm::auipc(18, 1), asm::addi(19, 0, 7)];
            if store {
                words.extend([asm::sd(18, 19, 7), asm::sw(18, 19, 15)]);
            }
            if load {
                words.extend([asm::ld(19, 18, 7), asm::lw(19, 18, 15)]);
            }
            words.push(asm::jolt_success());
            from_binary_prepared(binary_fixture::prepare_elf_with_scheme::<WhirBits>(
                &build_elf64(&words, &[], StrtabOrder::GnuLd),
                cell.configuration,
                ProgramMode::Public,
                &[],
                (),
                &fixture_admission(cell.configuration, ProgramMode::Public),
            ))
        }
        (Route::Public | Route::Committed, Workload::Keccak { flavour, log_t }) => {
            let mode = program_mode(cell.route);
            let admission = fixture_admission(cell.configuration, mode);
            let elf = keccak_fixture::literal_guest(cell.configuration, flavour);
            let prepared = keccak_fixture::prepare_with_scheme::<WhirBits>(
                &elf,
                cell.configuration,
                mode,
                &[],
                Some(log_t),
                (),
                &admission,
            );
            SingleFixture {
                preprocessing: prepared.preprocessing,
                statement: prepared.statement,
                witness: prepared.witness,
                advice: None,
            }
        }
        (Route::Public | Route::Committed, Workload::AllOnCombined { log_t }) => {
            let mode = program_mode(cell.route);
            let admission = fixture_admission(cell.configuration, mode);
            let elf = all_on_elf(cell.configuration);
            let prepared = keccak_fixture::prepare_with_scheme::<WhirBits>(
                &elf,
                cell.configuration,
                mode,
                &[],
                Some(log_t),
                (),
                &admission,
            );
            SingleFixture {
                preprocessing: prepared.preprocessing,
                statement: prepared.statement,
                witness: prepared.witness,
                advice: None,
            }
        }
        (Route::Public, Workload::Bigint { log_t, with_keccak }) => {
            let admission = fixture_admission(cell.configuration, ProgramMode::Public);
            let mut calls = vec![Call::MulMod(0, [21, 0, 0, 0], [37, 0, 0, 0])];
            if with_keccak {
                calls.push(Call::Keccak);
            }
            let prepared = bigint_fixture::trace_configured_calls(
                log_t,
                &calls,
                cell.configuration,
                &admission,
            );
            from_binary_prepared(prepared)
        }
        (Route::Committed | Route::AdvisedSingle, Workload::Records(population)) => {
            assert_eq!(
                cell.route == Route::AdvisedSingle,
                cell.configuration == MIXED
            );
            prepare_records(cell.configuration, population)
        }
        (Route::AdvisedSingle, Workload::AdvisedSingleGuest { log_t }) => {
            let row = rows::continuation_advice_benchmark(cell.configuration).unwrap();
            prepare_advised_single(&row, log_t)
        }
        (route, workload) => {
            panic!(
                "cell {}: unsupported single preparation for route {route:?} and workload {workload:?}",
                cell.id
            )
        }
    }
}

/// The configured guest admitted under `admission`, which selects the hash suite.
pub fn prepare_configured(cell: &MatrixCell, admission: &Admission) -> SingleFixture {
    from_binary_prepared(binary_fixture::prepare_with_scheme::<WhirBits>(
        cell.configuration,
        program_mode(cell.route),
        (),
        admission,
    ))
}

/// One panel of `population`'s records: the advised production row when the
/// configuration is mixed, a committed fixture row otherwise.
pub fn prepare_records(configuration: Configuration, population: Population) -> SingleFixture {
    if configuration == MIXED {
        let row = rows::scoped_eth_block(MIXED).unwrap();
        let traced = Traced::scoped(&row, population, false);
        return advised_fixture(
            traced.preprocessing,
            traced.statement,
            traced.execution,
            6,
            ADVICE,
        );
    }
    let memory = mixed_records::memory(false);
    from_binary_prepared(
        binary_fixture::prepare_elf_configured_with_scheme::<WhirBits>(
            &mixed_records::program(population, 1, memory),
            configuration,
            ProgramMode::Committed,
            &[],
            (),
            memory,
            Some(6),
            &fixture_admission(configuration, ProgramMode::Committed),
        ),
    )
}

pub fn prepare_continuation(cell: &MatrixCell) -> ContinuationFixture {
    let Route::ContinuationChunks { mode, log_t } = cell.route else {
        panic!("cell {}: expected ContinuationChunks route", cell.id);
    };
    let Workload::ContinuationLoop = cell.workload else {
        panic!("cell {}: expected ContinuationLoop workload", cell.id);
    };
    let words = [
        asm::auipc(2, 0),
        asm::addi(2, 2, -8),
        asm::addi(5, 2, 1000),
        asm::addi(1, 0, 1),
        asm::sd(5, 1, 0),
        asm::addi(3, 0, 72),
        asm::addi(4, 4, 1),
        asm::blt(4, 3, -4),
        asm::sd(5, 0, 0),
        asm::jolt_success(),
    ];
    let elf = build_elf64(&words, &[], StrtabOrder::GnuLd);
    let memory = MemoryConfig {
        max_input_size: 8,
        max_output_size: 8,
        max_trusted_advice_size: 0,
        max_untrusted_advice_size: 0,
        stack_size: 256,
        heap_size: 0x4000,
        program_size: None,
    };
    let program =
        preprocess_with_configuration(&elf, memory, DecodeMode::Strict, cell.configuration)
            .unwrap();
    let admission = Admission::chunk_fixture::<WhirBits>(cell.configuration, mode);
    let preprocessing = ProverPreprocessing::<WhirBits>::admitted(
        program.bytecode,
        program.image,
        MachineConfig {
            program: mode,
            ..MachineConfig::default()
        },
        (),
        &admission,
        program.entry_pc,
    )
    .unwrap();
    let metadata = preprocessing.verifier().program().metadata();
    let image_end = metadata.image_start + (1_u64 << metadata.geometry.log_image_words());
    let ram_start = (RAM_START_ADDRESS - metadata.lowest_address) / 8;
    let adapted_memory = MemoryConfig {
        program_size: Some(
            program
                .memory_config
                .program_size
                .unwrap_or(0)
                .max(8 * (image_end - ram_start)),
        ),
        ..program.memory_config
    };
    let mut output = segment_replay::trace_adapt(
        &elf,
        &[],
        &adapted_memory,
        DecodeMode::Strict,
        preprocessing.statics().bytecode.bytecode(),
        &preprocessing.image(),
        program.entry_pc,
    )
    .unwrap();
    assert!(!output.device.panic);
    let stall = *output.trace.facts.last().unwrap();
    let last_instruction = output
        .trace
        .facts
        .iter()
        .position(|fact| *fact == stall)
        .unwrap();
    output.trace.facts.truncate(last_instruction + 1);
    let chunk_cycles = 1usize << log_t;
    assert!(
        output.trace.facts.len() > 2 * chunk_cycles && output.trace.facts.len() <= 3 * chunk_cycles,
        "cell {}: expected ({}, {}] cycles for First/Middle/Last, got {}",
        cell.id,
        2 * chunk_cycles,
        3 * chunk_cycles,
        output.trace.facts.len()
    );
    ContinuationFixture {
        preprocessing,
        statement: Statement {
            continuation: None,
            device: output.device,
        },
        facts: output.trace.facts,
        log_t: TraceExponent::try_from(u64::from(log_t)).unwrap(),
    }
}

pub fn prepare_advised_chunks(cell: &MatrixCell) -> AdvisedChunkFixture {
    let Route::AdvisedChunks { log_t, max_chunks } = cell.route else {
        panic!("cell {}: expected AdvisedChunks route", cell.id);
    };
    let Workload::AdvisedDelayedRead {
        advice_len,
        delayed_chunks,
    } = cell.workload
    else {
        panic!("cell {}: expected AdvisedDelayedRead workload", cell.id);
    };
    let row = rows::continuation_advice_benchmark(cell.configuration).unwrap();
    let mut advice = vec![0u8; advice_len];
    for (idx, byte) in advice.iter_mut().enumerate() {
        *byte = 0x21u8.wrapping_add(idx as u8);
    }
    let config = MemoryConfig {
        max_input_size: 0,
        max_trusted_advice_size: 0,
        max_untrusted_advice_size: (advice.len() as u64).next_power_of_two().max(8),
        max_output_size: 32,
        stack_size: 256,
        heap_size: 0x1000,
        program_size: None,
    };
    let memory = MemoryLayout::try_new(&MemoryConfig {
        program_size: Some(0x1000),
        ..config
    })
    .unwrap();
    let high_word = (advice.len() - 1) / 8;
    let mut words = vec![asm::auipc(20, 0), asm::addi(6, 0, 3), 0x0263_03b3];
    words.resize(
        (delayed_chunks << log_t).max(words.len()),
        asm::addi(0, 0, 0),
    );
    emit_address(
        &mut words,
        20,
        memory.untrusted_advice_start + 8 * high_word as u64,
    );
    words.push(asm::ld(8, 20, 0));
    emit_address(&mut words, 20, memory.output_start);
    words.push(asm::sd(20, 8, 0));
    words.push(asm::jolt_success());

    let (preprocessing, statement, mut execution) =
        trace_advised_program(&row, config, &words, &advice, true);
    let mut expected = [0u8; 8];
    let tail = &advice[high_word * 8..];
    expected[..tail.len()].copy_from_slice(tail);
    assert_eq!(statement.device.outputs, expected);
    let stall = *execution.facts.last().unwrap();
    let last_instruction = execution
        .facts
        .iter()
        .position(|fact| *fact == stall)
        .unwrap();
    execution.facts.truncate(last_instruction + 1);

    AdvisedChunkFixture {
        preprocessing,
        statement,
        execution,
        log_t: TraceExponent::try_from(u64::from(log_t)).unwrap(),
        advice,
        max_chunks,
    }
}

/// `source`'s program registered in `mode` under scheme `S`.
pub fn preprocessing_in<S, T>(
    source: &ProverPreprocessing<T>,
    mode: ProgramMode,
) -> ProverPreprocessing<S>
where
    S: BitsCommitmentProver<ProverSetup = (), VerifierSetup = ()>,
    T: BitsCommitmentProver,
{
    ProverPreprocessing::new(
        Arc::clone(source.shared_bytecode().bytecode()),
        source.image(),
        MachineConfig {
            program: mode,
            ..source.verifier().config()
        },
        (),
        source.program().metadata().entry_pc,
    )
    .unwrap()
}

pub fn opposite_mode_preprocessing(
    source: &ProverPreprocessing<WhirBits>,
) -> ProverPreprocessing<WhirBits> {
    let opposite = match source.verifier().config().program {
        ProgramMode::Public => ProgramMode::Committed,
        ProgramMode::Committed => ProgramMode::Public,
    };
    preprocessing_in(source, opposite)
}

pub fn foreign_configuration_preprocessing(
    configuration: Configuration,
    mode: ProgramMode,
) -> ProverPreprocessing<WhirBits> {
    let admission = fixture_admission(configuration, mode);
    binary_fixture::prepare_with_scheme::<WhirBits>(configuration, mode, (), &admission)
        .preprocessing
}

fn program_mode(route: Route) -> ProgramMode {
    match route {
        Route::Public => ProgramMode::Public,
        Route::Committed => ProgramMode::Committed,
        other => panic!("expected Public or Committed route, got {other:?}"),
    }
}

fn from_binary_prepared(prepared: Prepared<WhirBits>) -> SingleFixture {
    SingleFixture {
        preprocessing: prepared.preprocessing,
        statement: prepared.statement,
        witness: prepared.witness,
        advice: None,
    }
}

fn prepare_interpreted(
    program: Program,
    log_t: u8,
    mode: ProgramMode,
    configuration: Configuration,
) -> SingleFixture {
    let (statement, source, witness) = program_fixture_under(program, log_t, mode, configuration);
    SingleFixture {
        preprocessing: preprocessing_in(&source, mode),
        statement,
        witness,
        advice: None,
    }
}

fn all_on_elf(configuration: Configuration) -> Vec<u8> {
    let mut words = binary_fixture::guest_words(configuration);
    let halt = words.pop().unwrap();
    words.extend([
        asm::addi(10, 0, 1),
        asm::slli(10, 10, 31),
        asm::addi(10, 10, 1024),
        asm::addi(11, 10, 256),
        asm::addi(12, 10, 512),
        KeccakCall::KeccakF.word(),
        halt,
    ]);
    build_elf64(&words, &[], StrtabOrder::GnuLd)
}

fn prepare_advised_single(row: &RegistrationDescriptor, log_t: u8) -> SingleFixture {
    let config = MemoryConfig {
        max_input_size: 0,
        max_output_size: 8,
        max_trusted_advice_size: 0,
        max_untrusted_advice_size: 32,
        stack_size: 256,
        heap_size: 0x1000,
        program_size: Some(0x1000),
    };
    let memory = MemoryLayout::try_new(&config).unwrap();
    let offset = |address: u64| i32::try_from(address as i64 - RAM_START_ADDRESS as i64).unwrap();
    let words = [
        asm::auipc(20, 0),
        asm::ld(6, 20, offset(memory.untrusted_advice_start)),
        asm::addi(7, 0, 3),
        0x0273_0433,
        asm::sd(20, 8, offset(memory.output_start)),
        asm::jolt_success(),
    ];
    let advice = 23_u64.to_le_bytes().to_vec();
    let (preprocessing, statement, execution) =
        trace_advised_program(row, config, &words, &advice, false);
    assert_eq!(statement.device.outputs, 69_u64.to_le_bytes());
    advised_fixture(preprocessing, statement, execution, log_t, 23)
}

/// Pads `execution` to `2^log_t` cycles and replays it from RAM holding `advice`.
fn advised_fixture(
    preprocessing: ProverPreprocessing<WhirBits>,
    statement: Statement,
    mut execution: Execution,
    log_t: u8,
    advice: u64,
) -> SingleFixture {
    let target_cycles = 1usize << log_t;
    assert!(execution.facts.len() <= target_cycles);
    let final_pc = execution.final_pc();
    let stall = CycleFacts::stall(preprocessing.bytecode(), final_pc).unwrap();
    execution.facts.resize(target_cycles, stall);
    let checked = CheckedInputs::of_statement(
        &preprocessing,
        &statement,
        TraceExponent::try_from(u64::from(log_t)).unwrap(),
        execution.log_K_ram.max(6),
        final_pc,
    )
    .unwrap();
    let memory = &statement.device.memory_layout;
    let advice_index = memory
        .remapped_word_address(memory.untrusted_advice_start)
        .unwrap();
    let initial_ram = [(advice_index, advice)]
        .into_iter()
        .chain(preprocessing.initial_ram(&checked))
        .collect();
    let witness = BinaryJoltWitness::from_facts_with_ports(
        checked.layout().clone(),
        preprocessing.statics().bytecode.clone(),
        &execution.facts,
        initial_ram,
        memory,
        &execution.ports,
        &execution.straddles,
    )
    .unwrap();
    SingleFixture {
        preprocessing,
        statement,
        witness,
        advice: Some(advice.to_le_bytes().to_vec()),
    }
}

fn trace_advised_program(
    descriptor: &RegistrationDescriptor,
    config: MemoryConfig,
    words: &[u32],
    bytes: &[u8],
    continuations: bool,
) -> (ProverPreprocessing<WhirBits>, Statement, Execution) {
    let elf = build_elf64(words, &[], StrtabOrder::GnuLd);
    let admission =
        Admission::admit(DescriptorPolicy::experimental(), &descriptor.encode()).unwrap();
    let (preprocessing, admitted) = ProverPreprocessing::<WhirBits>::new_advice_descriptor(
        &elf,
        config,
        DecodeMode::Strict,
        (),
        continuations,
        descriptor.fields().configuration,
        &admission,
    )
    .unwrap();
    let memory_config = admitted.memory_config();
    let memory = MemoryLayout::try_new(&memory_config).unwrap();
    let entry_pc = admitted.image().entry_address;
    let profile = preprocessing.bytecode().configuration().source_profile();
    let mut source = SourceTracerBackend::with_row_capacity(64)
        .with_profile(profile)
        .with_misaligned_accesses(true)
        .with_protected_words(admitted.protected_words().clone())
        .trace_keccak(
            &JoltProgram::from_elf_bytes_with_profile(elf, profile.base_isa()),
            TraceInputs::new(Vec::new(), bytes.to_vec(), Vec::new(), memory_config),
        )
        .unwrap();
    assert!(!source.device.panic);
    source.device.untrusted_advice.clear();
    let execution = adapt_with_keccak_records(
        preprocessing.bytecode(),
        &preprocessing.image(),
        &memory,
        entry_pc,
        source.trace,
    )
    .unwrap();
    let statement = Statement {
        continuation: None,
        device: source.device,
    };
    (preprocessing, statement, execution)
}

pub(crate) fn emit_address(words: &mut Vec<u32>, register: u8, address: u64) {
    let pc = RAM_START_ADDRESS + 4 * words.len() as u64;
    let offset = (address as i64 - pc as i64) as i32;
    let high = (offset + 0x800) >> 12;
    words.extend([
        asm::auipc(register, high),
        asm::addi(register, register, offset - (high << 12)),
    ]);
}
