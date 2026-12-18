#![expect(
    clippy::unwrap_used,
    reason = "fixture setup and execution must succeed"
)]

use binary_jolt_arith::{Addon, Configuration};
use binary_jolt_isa::{gf128_product, BinaryMultiply, DecodeMode};
use binary_jolt_trace::preprocess_with_configuration;
use binary_jolt_tracer::{BinaryJoltProgram, SourceTracerBackend};
use common::{
    constants::RAM_START_ADDRESS,
    jolt_device::{MemoryConfig, MemoryLayout},
};
use jolt_program::execution::TraceInputs;
use jolt_riscv::JOLT_SUCCESS_WORD;
use tracer::emulator::elf_analyzer::test_elf::{build_elf64, StrtabOrder};

// keep: (a) Xgf128 reads all register-pair operands before writing the destination pair.
#[test]
fn gf128_alias_vectors_match_gf128_product() {
    let configuration = Configuration::RV64I.with(Addon::Xgf128);
    let mode = DecodeMode::Strict;
    let memory = MemoryConfig {
        program_size: Some(0),
        max_input_size: 48,
        max_output_size: 16,
        max_trusted_advice_size: 0,
        max_untrusted_advice_size: 0,
        stack_size: 4096,
        heap_size: 4096,
    };
    let layout = MemoryLayout::try_new(&memory).unwrap();
    let io_offset = |address: u64| (address.wrapping_sub(RAM_START_ADDRESS) as u32) & 0xfff;
    let base = 10_u32;
    let load =
        |rd: u32, address| (io_offset(address) << 20) | (base << 15) | (3 << 12) | (rd << 7) | 0x03;
    let store = |rs2: u32, address| {
        let imm = io_offset(address);
        ((imm >> 5) << 25) | (rs2 << 20) | (base << 15) | (3 << 12) | ((imm & 31) << 7) | 0x23
    };
    let registers = [2_u32, 4, 6];
    let values = [
        0x809a_7654_3210_fedc_8000_0000_0000_0001_u128,
        0x0000_0123_4567_89ab_e000_0000_0000_0002,
        0xcdef_89ab_4567_0123_ffff_0000_ffff_0000,
    ];
    let input: Vec<_> = values.into_iter().flat_map(u128::to_le_bytes).collect();
    let mut prefix = vec![(base << 7) | 0x17]; // auipc x10, 0
    prefix.extend((0_u32..6).map(|word| load(2 + word, layout.input_start + 8 * u64::from(word))));

    for (flavour, funct3) in [
        (BinaryMultiply::Fmul128, 0_u32),
        (BinaryMultiply::Fmacc128, 1),
        (BinaryMultiply::Fhorner128, 2),
    ] {
        for (pattern, roles) in [
            ("rd = rs1", [0, 0, 1]),
            ("rd = rs2", [1, 0, 1]),
            ("rs1 = rs2", [1, 0, 0]),
            ("all equal", [0, 0, 0]),
            ("none equal", [2, 0, 1]),
        ] {
            let [rd, rs1, rs2] = roles.map(|role| registers[role]);
            let [destination, left, right] = roles.map(|role| values[role]);
            let expected = match flavour {
                BinaryMultiply::Fmul128 => gf128_product(left, right),
                BinaryMultiply::Fmacc128 => destination ^ gf128_product(left, right),
                BinaryMultiply::Fhorner128 => gf128_product(destination, left) ^ right,
                _ => unreachable!(),
            };
            let mut words = prefix.clone();
            words.extend([
                (0x60_u32 << 25) | (rs2 << 20) | (rs1 << 15) | (funct3 << 12) | (rd << 7) | 0x0b,
                store(rd, layout.output_start),
                store(rd + 1, layout.output_start + 8),
                JOLT_SUCCESS_WORD,
            ]);
            let elf = build_elf64(&words, &[], StrtabOrder::GnuLd);
            let plan = preprocess_with_configuration(&elf, memory, mode, configuration).unwrap();
            let program =
                BinaryJoltProgram::from_elf_bytes_with_profile(elf, configuration.source_profile());
            let inputs =
                TraceInputs::new(input.clone(), Vec::new(), Vec::new(), plan.memory_config);
            let output = SourceTracerBackend::for_bytecode(&plan.bytecode, mode)
                .trace(&program, inputs)
                .unwrap();
            assert_eq!(
                output.device.outputs,
                expected.to_le_bytes(),
                "{flavour:?}, {pattern}"
            );
        }
    }
}
