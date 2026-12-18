#![cfg(feature = "emulator")]
#![expect(
    clippy::unwrap_used,
    reason = "fixture construction and tracing must succeed"
)]

use binary_jolt_arith::{
    bytecode::LoweringError, Addon, BaseWords, BitsBuilder, BytecodeError, Configuration,
    LaneWitness, Layout,
};
use binary_jolt_isa::{decode_instruction, DecodeMode};
use binary_jolt_isa::{BinaryJoltExtension, Profile};
use binary_jolt_trace::{preprocess_with_configuration, trace_adapt, AdapterError, Execution};
use common::{constants::RAM_START_ADDRESS, jolt_device::MemoryConfig};
use jolt_program::ProgramError;
use rayon::ThreadPoolBuilder;
use tracer::emulator::elf_analyzer::test_elf::{build_elf64, StrtabOrder};

#[expect(
    dead_code,
    reason = "the shared ISA encoder also contains unrelated instructions"
)]
#[path = "../../binary-jolt-arith/tests/suite/common/asm.rs"]
mod asm;

fn binary_word(opcode: u32, funct7: u32, funct3: u32, rd: u8, rs1: u8, rs2: u8) -> u32 {
    (funct7 << 25)
        | (u32::from(rs2) << 20)
        | (u32::from(rs1) << 15)
        | (funct3 << 12)
        | (u32::from(rd) << 7)
        | opcode
}

fn execute(words: &[u32], configuration: Configuration) -> Execution {
    let elf = build_elf64(words, &[], StrtabOrder::GnuLd);
    let config = MemoryConfig {
        max_input_size: 8,
        max_output_size: 8,
        max_trusted_advice_size: 0,
        max_untrusted_advice_size: 0,
        stack_size: 256,
        heap_size: 0x2000,
        program_size: None,
    };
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
    let layout = Layout::new_with_configuration(
        program.bytecode.log_K(),
        usize::from(output.trace.log_K_ram),
        program.bytecode.lowest_address(),
        configuration,
    )
    .unwrap();
    let bits = BitsBuilder::new(&layout, &program.bytecode).unwrap();
    for fact in &output.trace.facts {
        let row = &program.bytecode.rows()[fact.bytecode_index as usize];
        let committed = bits.bits_row(fact).unwrap();
        layout.check_one_hot(&committed).unwrap();
        let witness = LaneWitness::compute(&layout, row, &BaseWords::from_facts(fact), &committed);
        witness.lane_values().check().unwrap();
    }
    output.trace
}

#[test]
fn carryless_all_flavours_zero_destination_and_extension_combinations() {
    let words = [
        asm::addi(2, 0, -1),
        asm::addi(3, 0, 1),
        asm::slli(3, 3, 63),
        binary_word(0x33, 5, 1, 4, 2, 3),
        binary_word(0x33, 5, 3, 5, 2, 3),
        binary_word(0x33, 5, 2, 6, 2, 3),
        binary_word(0x33, 5, 1, 0, 2, 3),
        asm::jolt_success(),
    ];
    for configuration in Configuration::ALL
        .into_iter()
        .filter(|c| c.zbc() && !c.xkeccak())
    {
        let facts = execute(&words, configuration).facts;
        assert_eq!(facts[3].rd_post_value, 1 << 63);
        assert_eq!(facts[4].rd_post_value, (1 << 63) - 1);
        assert_eq!(facts[5].rd_post_value, u64::MAX);
        assert_eq!(facts[6].rd_post_value, 0);
    }
}

#[test]
fn pair_flavours_use_pre_instruction_words_under_register_aliasing() {
    // Frozen polynomial-basis vectors, including reduction of x^128 to 0x87.
    let cases = [
        (0, 2, 2, 2, 0x82, 0),
        (1, 4, 4, 6, 0x426, 0x18),
        (2, 2, 4, 2, 0x102, 2),
        (2, 2, 2, 4, 0x87, 2),
    ];
    for configuration in Configuration::ALL
        .into_iter()
        .filter(|c| c.xgf128() && !c.xkeccak())
    {
        for (flavour, rd, rs1, rs2, low, high) in cases {
            let words = [
                asm::addi(2, 0, 3),
                asm::addi(3, 0, 1),
                asm::addi(4, 0, 5),
                asm::addi(5, 0, 2),
                asm::addi(6, 0, 7),
                asm::addi(7, 0, 4),
                binary_word(0xb, 0x60, flavour, rd, rs1, rs2),
                asm::jolt_success(),
            ];
            let trace = execute(&words, configuration);
            assert_eq!(trace.source_rows, 7);
            assert_eq!(trace.facts[6].rd_post_value, low);
            assert_eq!(trace.facts[6].next_pc, RAM_START_ADDRESS + 28);
            assert_eq!(trace.gf_pairs.len(), 1);
            assert_eq!(trace.gf_pairs[0].cycle, 6);
            assert_eq!(trace.gf_pairs[0].rd_hi_post, high);
        }
    }
}

#[test]
fn binary_profiles_reject_other_custom_words_and_malformed_pairs() {
    let profile = Profile::RV64I
        .with(BinaryJoltExtension::Zbc)
        .with(BinaryJoltExtension::Xgf128);
    for funct7 in 0..128 {
        for funct3 in 0..8 {
            let word = binary_word(0xb, funct7, funct3, 2, 4, 6);
            assert_eq!(
                decode_instruction(word, RAM_START_ADDRESS, false, &profile).is_ok(),
                funct7 == 0x60 && funct3 < 3
            );
        }
    }
    for (rd, rs1, rs2) in [(3, 4, 6), (2, 0, 4), (2, 4, 31)] {
        let elf = build_elf64(
            &[binary_word(0xb, 0x60, 0, rd, rs1, rs2)],
            &[],
            StrtabOrder::GnuLd,
        );
        assert!(matches!(
            preprocess_with_configuration(
                &elf,
                MemoryConfig::default(),
                DecodeMode::Strict,
                Configuration::RV64I.with(Addon::Xgf128)
            ),
            Err(AdapterError::Bytecode(BytecodeError::Lowering(
                LoweringError::RegisterPair { .. }
            )))
        ));
    }
    for word in [
        binary_word(0x33, 5, 1, 0, 2, 3),
        binary_word(0xb, 0x60, 0, 2, 4, 6),
    ] {
        assert!(matches!(
            decode_instruction(word, RAM_START_ADDRESS, false, &Profile::RV64I),
            Err(ProgramError::IllegalSourceInstruction(_))
        ));
    }
}

#[test]
fn pair_execution_and_streaming_remain_stable_across_replay_chunks() {
    let mut words = vec![
        asm::addi(2, 0, 1),
        asm::addi(3, 0, 1),
        asm::addi(4, 0, 3),
        asm::addi(5, 0, 2),
        asm::addi(6, 0, 1),
        asm::addi(7, 0, 0),
        asm::addi(8, 0, 256),
        asm::slli(8, 8, 8),
    ];
    // A pair begins the next chunk after 2^18 rows, with live high operands.
    words.push(asm::addi(8, 8, 1));
    words.extend([asm::addi(0, 0, 0); 3]);
    words.extend([
        binary_word(0xb, 0x60, 2, 2, 4, 6),
        asm::addi(8, 8, -1),
        asm::addi(0, 0, 0),
        asm::bne(8, 0, -12),
        asm::jolt_success(),
    ]);
    let configuration = Configuration::RV64I
        .with(Addon::Xgf128)
        .with(Addon::Zbc)
        .with(Addon::M);
    let serial = ThreadPoolBuilder::new()
        .num_threads(1)
        .build()
        .unwrap()
        .install(|| execute(&words, configuration));
    let parallel = ThreadPoolBuilder::new()
        .num_threads(3)
        .build()
        .unwrap()
        .install(|| execute(&words, configuration));
    assert!(serial.gf_pairs.iter().any(|pair| pair.cycle == 1 << 18));
    assert_eq!(serial.facts, parallel.facts);
    assert_eq!(serial.gf_pairs, parallel.gf_pairs);
}
