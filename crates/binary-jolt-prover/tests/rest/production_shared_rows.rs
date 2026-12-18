#![expect(
    clippy::unwrap_used,
    reason = "the fixture requires valid guest and proof bytes"
)]

#[path = "../../benches/support/production_shared_rows.rs"]
mod fixture;
use binary_jolt_arith::integer::MOpcode;
use binary_jolt_arith::{Addon, Bytecode, Configuration, Layout, TraceExponent};
use binary_jolt_isa::{decode_elf_with_mode, DecodeMode};
use binary_jolt_prover::backend::BinaryJoltBackend;
use binary_jolt_prover::plane::BinaryJoltWitness;
use binary_jolt_prover::prover::{prove, ProverPreprocessing};
use binary_jolt_trace::{preprocess_with_configuration, trace_adapt};
use binary_jolt_verifier::admission::descriptor::rows;
use binary_jolt_verifier::admission::Admission as RegistrationAdmission;
use binary_jolt_verifier::admission::DescriptorPolicy;
use binary_jolt_verifier::program::{MachineConfig, ProgramMode};
use binary_jolt_verifier::statement::{CheckedInputs, Statement};
use binary_jolt_verifier::verifier::{verify, ByteAdmission, Single, VerifyRequest};
use binary_jolt_verifier::whir::WhirBits;
use common::{
    constants::RAM_START_ADDRESS,
    jolt_device::{MemoryConfig, MemoryLayout},
};
use fixture::{asm, COUNTS as ORIGINAL_COUNTS, LOG_T as ORIGINAL_LOG_T};
use tracer::emulator::elf_analyzer::test_elf::{build_elf64, StrtabOrder};

const SHARED_CONFIGURATION: Configuration = Configuration::RV64I
    .with(Addon::M)
    .with(Addon::Zicclsm)
    .with(Addon::Xkeccak);
const SHARED_COUNTS: [u64; MOpcode::ALL.len()] = {
    let mut counts = [0; MOpcode::ALL.len()];
    counts[MOpcode::REM as usize] = (1 << 25) + 1;
    counts[MOpcode::DIV as usize] = (1 << 24) + 1;
    counts[MOpcode::REMU as usize] = (1 << 23) + 1;
    counts
};

fn shared_guest() -> (Vec<u8>, [u8; 8]) {
    const UNROLL: i32 = 32;
    let memory = MemoryLayout::try_new(&MemoryConfig {
        program_size: Some(0),
        ..fixture::memory_config()
    })
    .unwrap();
    let mut words = vec![asm::auipc(20, 0), asm::addi(2, 0, -17), asm::addi(4, 0, 3)];
    for (opcode, function) in [(MOpcode::REM, 6), (MOpcode::DIV, 4), (MOpcode::REMU, 7)] {
        let count = SHARED_COUNTS[opcode as usize];
        assert_eq!(count % UNROLL as u64, 1);
        let iterations = i32::try_from(count / UNROLL as u64).unwrap();
        let upper = (iterations + 2048) >> 12;
        words.extend([
            asm::lui(7, upper),
            asm::addi(7, 7, iterations - (upper << 12)),
        ]);
        let operation = (1 << 25) | (4 << 20) | (2 << 15) | (function << 12) | (13 << 7) | 0x33;
        words.extend(std::iter::repeat_n(operation, UNROLL as usize));
        words.extend([
            asm::addi(7, 7, -1),
            asm::bne(7, 0, -4 * (UNROLL + 1)),
            operation,
        ]);
    }
    let offset = i32::try_from(memory.output_start as i64 - RAM_START_ADDRESS as i64).unwrap();
    words.extend([asm::sd(20, 13, offset), asm::jolt_success()]);
    (
        build_elf64(&words, &[], StrtabOrder::GnuLd),
        ((-17_i64 as u64) % 3).to_le_bytes(),
    )
}

/// Proves the T24 primary and T26 shared-row fixtures. Writes the T26 proof to
/// `BINARY_JOLT_SHARED_ROWS_PROOF`. `BENCHLOCK` names an exclusive benchmark lock.
///
/// ```sh
/// cargo nextest run --locked --release -p binary-jolt-prover \
///   --features test-utils --test rest --no-run
/// "$BENCHLOCK" -- \
///   env BINARY_JOLT_SHARED_ROWS_PROOF=/tmp/shared-rows-t26.bin \
///   cargo nextest run --locked --release -p binary-jolt-prover \
///   --features test-utils --test rest --run-ignored only \
///   --no-tests=fail -E 'test(=production_shared_rows::production_shared_rows_whole_cpu_proof)'
/// ```
#[test]
#[ignore = "run the documented locked command for the T24 and T26 CPU proofs"]
fn production_shared_rows_whole_cpu_proof() {
    let output = std::env::var_os("BINARY_JOLT_SHARED_ROWS_PROOF").unwrap();
    drop(prove_cpu_fixture(
        Configuration::RV64I.with(Addon::M),
        fixture::guest(),
        ORIGINAL_LOG_T,
        ORIGINAL_COUNTS,
        None,
    ));
    let bytes = prove_cpu_fixture(
        SHARED_CONFIGURATION,
        shared_guest(),
        26,
        SHARED_COUNTS,
        Some(9),
    );
    std::fs::write(output, bytes).unwrap();
}

fn prove_cpu_fixture(
    configuration: Configuration,
    (elf, expected_output): (Vec<u8>, [u8; 8]),
    log_t: u8,
    expected_counts: [u64; MOpcode::ALL.len()],
    expected_width: Option<usize>,
) -> Vec<u8> {
    const LOG_K: u8 = 20;
    let decode = DecodeMode::Strict;
    let mut program =
        preprocess_with_configuration(&elf, fixture::memory_config(), decode, configuration)
            .unwrap();
    let image = decode_elf_with_mode(&elf, &configuration.source_profile(), decode).unwrap();
    let memory = MemoryLayout::try_new(&program.memory_config).unwrap();
    let lowest = memory.get_lowest_address();
    program.memory_config.heap_size += (lowest + (8u64 << LOG_K)) - memory.heap_end;
    let layout = Layout::new_with_configuration(
        usize::from(LOG_K),
        usize::from(LOG_K),
        lowest,
        configuration,
    )
    .unwrap();
    let bytecode = Bytecode::preprocess(&image.instructions, &layout).unwrap();
    let row = rows::benchmark(configuration, 1).unwrap();
    let admission =
        RegistrationAdmission::admit(DescriptorPolicy::experimental(), &row.encode()).unwrap();
    let preprocessing = ProverPreprocessing::<WhirBits>::new_descriptor(
        bytecode,
        program.image,
        MachineConfig {
            program: ProgramMode::Public,
            ..MachineConfig::default()
        },
        (),
        row.digest(),
        &admission,
        program.entry_pc,
    )
    .unwrap();
    let traced = trace_adapt(
        &elf,
        &[],
        &program.memory_config,
        decode,
        preprocessing.bytecode(),
        &preprocessing.image(),
        program.entry_pc,
    )
    .unwrap();
    assert_eq!(traced.trace.log_T(), log_t);
    assert!(!traced.device.panic);
    assert_eq!(traced.device.outputs, expected_output);
    let final_pc = traced.trace.final_pc();
    let statement = Statement {
        device: traced.device,
        continuation: None,
    };
    let trace = TraceExponent::try_from(u64::from(log_t)).unwrap();
    let verifier = preprocessing.verifier();
    let header = CheckedInputs::of_statement(verifier, &statement, trace, LOG_K, final_pc).unwrap();
    let witness = BinaryJoltWitness::from_facts(
        header.layout().clone(),
        preprocessing.shared_bytecode().clone(),
        &traced.trace.facts,
        preprocessing.initial_ram(&header),
    )
    .unwrap();
    drop(traced.trace);
    witness.check_outputs(&header).unwrap();
    let counts = witness
        .integer_records()
        .unwrap()
        .counts()
        .map(|n| n as u64);
    assert_eq!(counts, expected_counts);
    let exponents = vec![0; verifier.program().metadata().families.len()];
    let checked = CheckedInputs::of_integer_header(
        verifier, &statement, trace, LOG_K, &exponents, final_pc, &counts,
    )
    .unwrap();
    let layout = checked.prepared_integer().unwrap().layout().unwrap();
    assert_eq!(layout.shared_width(), expected_width);
    let proof = prove(
        &preprocessing,
        &statement,
        &witness,
        &BinaryJoltBackend::optimized(),
    )
    .unwrap();
    drop(witness);
    verify(VerifyRequest::bytes(
        verifier,
        &statement,
        &proof,
        ByteAdmission::Execution,
        Single::default(),
    ))
    .unwrap();
    assert!(fixture::rejects_tampered_proof(
        verifier, &statement, &proof
    ));
    proof
}
