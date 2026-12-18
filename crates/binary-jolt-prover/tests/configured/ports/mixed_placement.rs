use super::{
    asm, build_elf64, call_program, load_address, memory_config, mul, prove, traced_fixture, Addon,
    BinaryJoltBackend, DecodeMode, ProgramMode, Statement, StrtabOrder, Traced, WhirBits,
    KECCAK_CALL,
};
use binary_jolt_arith::integer::MOpcode;
use binary_jolt_trace::preprocess_with_configuration;
use binary_jolt_verifier::proof::{inspect, inspect_checked};
use binary_jolt_verifier::verifier::{verify, ByteAdmission, Single, VerifyRequest};
use common::constants::RAM_START_ADDRESS;

use crate::segment_replay::trace_adapt;

fn verify_mixed_placement(log_T: u8, keccak_calls: u32, populations: &[(MOpcode, u32, u32)]) {
    let configuration = super::keccak().with(Addon::M);
    let mut words = call_program(&[KECCAK_CALL, KECCAK_CALL]);
    let halt = words.pop().unwrap();
    if keccak_calls > 2 {
        load_address(&mut words, 8, u64::from(keccak_calls - 2));
        words.extend([KECCAK_CALL, asm::addi(8, 8, -1), asm::bne(8, 0, -8)]);
        // A 64-row bytecode domain changes the native RAM split at T20
        // once the Keccak table has nine record bits.
        words.extend([asm::addi(0, 0, 0); 32]);
    }
    load_address(&mut words, 5, RAM_START_ADDRESS + 0x8000);
    words.extend([asm::sd(5, 10, 0), asm::addi(6, 0, 23), asm::addi(7, 0, 5)]);
    for &(_, instruction, count) in populations {
        load_address(&mut words, 8, u64::from(count));
        words.extend([instruction, asm::addi(8, 8, -1), asm::bne(8, 0, -8)]);
    }
    words.push(halt);

    let elf = build_elf64(&words, &[], StrtabOrder::GnuLd);
    let mut memory = memory_config();
    memory.heap_size = 0xa000;
    let program =
        preprocess_with_configuration(&elf, memory, DecodeMode::Strict, configuration).unwrap();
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
    assert_eq!(output.trace.ports.len(), keccak_calls as usize);
    assert_eq!(output.trace.log_K_ram, 13);
    let traced = Traced {
        entry_pc: program.entry_pc,
        statement: Statement {
            device: output.device,
            continuation: None,
        },
        bytecode: program.bytecode,
        image: program.image,
        execution: output.trace,
    };
    let traced = if traced.execution.log_T() < log_T {
        traced.padded(log_T)
    } else {
        traced
    };
    assert_eq!(traced.execution.log_T(), log_T);
    let (preprocessing, witness) = traced_fixture::<WhirBits>(&traced, ProgramMode::Public);
    let proof = prove(
        &preprocessing,
        &traced.statement,
        &witness,
        &BinaryJoltBackend::optimized(),
    )
    .unwrap_or_else(|error| panic!("admit mixed Keccak and RV64M placement: {error:?}"));
    let checked = inspect_checked(&proof, preprocessing.verifier(), &traced.statement).unwrap();
    assert_eq!(
        checked.layout().ram_ra() == witness.layout().ram_ra(),
        keccak_calls == 2,
        "only the larger Keccak table changes the native RAM split"
    );
    let widths: &[u8] = match log_T {
        16 | 17 => &[5, 4, 4],
        20 => &[4, 3, 3, 3],
        _ => panic!("unexpected mixed placement fixture"),
    };
    assert!(checked
        .layout()
        .ram_ra()
        .iter()
        .map(|chunk| chunk.bits())
        .eq(widths.iter().copied()));
    let mut expected = [0; MOpcode::ALL.len()];
    for &(opcode, _, count) in populations {
        expected[opcode as usize] = u64::from(count);
    }
    assert_eq!(
        inspect(&proof, preprocessing.verifier(), &traced.statement)
            .unwrap()
            .counts()
            .unwrap()
            .integer_counts,
        expected
    );
    verify(VerifyRequest::bytes(
        preprocessing.verifier(),
        &traced.statement,
        &proof,
        ByteAdmission::Execution,
        Single::default(),
    ))
    .unwrap();
}

// keep: (b) a T17 MUL guest proves with jointly selected Keccak RAM widths
#[test]
fn mixed_keccak_placement_verifies_with_mul_at_17() {
    verify_mixed_placement(17, 2, &[(MOpcode::MUL, mul(9, 6, 7), 32_768)]);
}

// keep: (b) a T20 MUL guest proves with jointly selected Keccak RAM widths
#[test]
fn mixed_keccak_placement_verifies_with_mul_at_20() {
    verify_mixed_placement(20, 257, &[(MOpcode::MUL, mul(9, 6, 7), 262_144)]);
}

// keep: (b) a T16 DIVU and REMW guest proves with jointly selected Keccak RAM widths
#[test]
fn mixed_keccak_placement_verifies_with_divu_and_remw_at_16() {
    let divu = mul(9, 6, 7) | 5 << 12;
    let remw = mul(9, 6, 7) | 6 << 12 | 0x08;
    verify_mixed_placement(
        16,
        2,
        &[(MOpcode::DIVU, divu, 4_096), (MOpcode::REMW, remw, 64)],
    );
}
