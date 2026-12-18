#![cfg(feature = "emulator")]
#![expect(
    clippy::unwrap_used,
    reason = "fixture failures fail the enclosing test"
)]

use binary_jolt_arith::TraceExponent;
use binary_jolt_isa::{DecodeMode, INSTRUCTION_BYTES};
use binary_jolt_prover::{
    backend::BinaryJoltBackend,
    commitment::transparent::TransparentBits,
    plane::BinaryJoltWitness,
    prover::{prove, ProverPreprocessing},
};
use binary_jolt_trace::{preprocess, trace_adapt};
use binary_jolt_verifier::program::MachineConfig;
use binary_jolt_verifier::statement::{CheckedInputs, Statement};
use binary_jolt_verifier::verifier::{verify, ByteAdmission, Single, VerifyRequest};
use common::jolt_device::MemoryConfig;
use tracer::emulator::elf_analyzer::test_elf::{build_elf64, StrtabOrder};

#[expect(
    dead_code,
    reason = "shared ISA encoder covers other instruction suites"
)]
#[path = "../../binary-jolt-arith/tests/suite/common/asm.rs"]
mod asm;

// keep: (b) standalone adaptation sized RAM from the image and accesses alone and rejected code above them
#[test]
fn standalone_adaptation_sizes_ram_to_hold_code_above_the_image() {
    let mut words = vec![asm::jal(0, 0x1000)];
    words.resize((0x1000 / INSTRUCTION_BYTES) as usize, 0);
    words.extend([asm::addi(0, 0, 0), asm::addi(0, 0, 0), asm::jolt_success()]);
    let config = MemoryConfig {
        max_input_size: 0,
        max_output_size: 0,
        max_trusted_advice_size: 0,
        max_untrusted_advice_size: 0,
        stack_size: 256,
        heap_size: 256,
        program_size: None,
    };
    let elf = build_elf64(&words, &[], StrtabOrder::GnuLd);
    let program = preprocess(&elf, config, DecodeMode::Strict).unwrap();
    let preprocessing = ProverPreprocessing::<TransparentBits>::new(
        program.bytecode,
        Vec::new(),
        MachineConfig::default(),
        (),
        program.entry_pc,
    )
    .unwrap();
    let bytecode = preprocessing.statics().bytecode.bytecode();
    let traced = trace_adapt(
        &elf,
        &[],
        &program.memory_config,
        DecodeMode::Strict,
        bytecode,
        &[],
        program.entry_pc,
    )
    .unwrap();
    let execution = traced.trace;
    let statement = Statement {
        continuation: None,
        device: traced.device,
    };
    let checked = CheckedInputs::of_statement(
        preprocessing.verifier(),
        &statement,
        TraceExponent::try_from(u64::from(execution.log_T())).unwrap(),
        execution.log_K_ram,
        execution.final_pc(),
    )
    .unwrap();
    let witness = BinaryJoltWitness::from_facts(
        checked.layout().clone(),
        preprocessing.statics().bytecode.clone(),
        &execution.facts,
        preprocessing.initial_ram(&checked),
    )
    .unwrap();
    let proof = prove(
        &preprocessing,
        &statement,
        &witness,
        &BinaryJoltBackend::optimized(),
    )
    .unwrap();
    verify(VerifyRequest::bytes(
        preprocessing.verifier(),
        &statement,
        &proof,
        ByteAdmission::Execution,
        Single::default(),
    ))
    .unwrap();
    let ram_end = bytecode.lowest_address() + (8 << execution.log_K_ram);
    assert!(ram_end >= bytecode.pc_base() + 4 * bytecode.extent());
}
