//! One guest per continuation configuration, sized to end in a chosen chunk.
use binary_jolt_arith::{straddle::StraddleCycle, Configuration, CycleFacts, TraceExponent};
use binary_jolt_isa::DecodeMode;
use binary_jolt_prover::{prover::ProverPreprocessing, test_programs::asm};
use binary_jolt_trace::preprocess_with_configuration;
use binary_jolt_tracer::BinaryJoltProgram;
use binary_jolt_verifier::{
    admission::{descriptor::rows, Admission, DescriptorPolicy},
    hash_suite::HashSuite,
    program::{MachineConfig, ProgramMode},
    statement::Statement,
    whir::WhirBits,
};
use common::{constants::RAM_START_ADDRESS, jolt_device::MemoryConfig};
use tracer::emulator::elf_analyzer::test_elf::{build_elf64, StrtabOrder};

use crate::segment_replay::trace_adapt;

pub struct Fixture {
    pub preprocessing: ProverPreprocessing<WhirBits>,
    pub log_t: TraceExponent,
    pub statement: Statement,
    pub facts: Vec<CycleFacts>,
    pub straddles: Vec<StraddleCycle>,
    pub words: Vec<u32>,
    pub source: BinaryJoltProgram,
    pub memory: MemoryConfig,
}

impl Fixture {
    pub fn build(
        configuration: Configuration,
        mode: ProgramMode,
        log_T: u8,
        count: usize,
        suite: HashSuite,
        straddle_load: bool,
    ) -> Self {
        let config = MemoryConfig {
            max_input_size: 8,
            max_output_size: 8,
            max_trusted_advice_size: 0,
            max_untrusted_advice_size: 0,
            stack_size: 256,
            heap_size: 0x2000,
            program_size: Some(0),
        };
        let mut words = vec![asm::addi(0, 0, 0); 4];
        Self::address(&mut words, 5, RAM_START_ADDRESS + 0x1000);
        words.extend([asm::addi(6, 0, -1), asm::addi(7, 0, 3)]);
        let gf = configuration.xgf128();
        if gf {
            words.extend([asm::addi(14, 0, 5), asm::addi(15, 0, 2)]);
        }
        let cycles = 1_usize << log_T;
        let margin = if gf { 1 } else { 5 };
        let origin = match count {
            1 => cycles / 2,
            2 => cycles - margin,
            _ => 2 * cycles - margin,
        };
        Self::delay(&mut words, origin - if gf { 12 } else { 10 }, configuration);
        if gf {
            words.push(0xc0e3_050b); // FMUL128 x10:x11, x6:x7, x14:x15.
        }
        if configuration.zicclsm() {
            words.extend([
                asm::sw(5, 10, 3),
                asm::lw(13, 5, if straddle_load { 7 } else { 3 }),
            ]);
        } else {
            words.extend([asm::sd(5, 10, 0), asm::ld(13, 5, 0)]);
        }
        let accesses = if gf { 3 } else { 2 };
        let target = if count == 1 {
            cycles - cycles / 3
        } else {
            (count - 1) * cycles + cycles / 4
        };
        Self::delay(&mut words, target - origin - accesses, configuration);
        words.push(asm::jolt_success());
        let elf = build_elf64(&words, &[], StrtabOrder::GnuLd);
        let mut program =
            preprocess_with_configuration(&elf, config, DecodeMode::Strict, configuration).unwrap();
        if configuration.ap() {
            program.bytecode = program.bytecode.with_continuations().unwrap();
        }
        let mut output = trace_adapt(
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
        let final_pc = RAM_START_ADDRESS + 4 * (words.len() - 1) as u64;
        let stall_index = program.bytecode.index_of_pc(final_pc).unwrap() as u32;
        let real = output
            .trace
            .facts
            .iter()
            .position(|fact| fact.bytecode_index == stall_index)
            .unwrap();
        assert!(output.trace.facts[real..]
            .iter()
            .all(|fact| fact.bytecode_index == stall_index
                && fact.next_pc == final_pc
                && fact.rd_pre_value == fact.rd_post_value
                && fact.ram_pre_value == fact.ram_post_value));
        output.trace.facts.truncate(real);
        assert_eq!(output.trace.facts.len(), target);
        let descriptor = if configuration.m() {
            rows::fixture_for(
                configuration,
                if mode == ProgramMode::Public { 1 } else { 2 },
                suite,
            )
            .unwrap()
        } else {
            Admission::chunk_fixture::<WhirBits>(configuration, mode)
                .selected_row()
                .clone()
        };
        // Without advice the cutter checks the descriptor's full horizon.
        let policy = if straddle_load {
            DescriptorPolicy::with_continuations(descriptor.fields().statement_caps.chunk_count_max)
        } else {
            DescriptorPolicy::experimental()
        };
        let preprocessing = ProverPreprocessing::admitted(
            program.bytecode,
            program.image,
            MachineConfig {
                program: mode,
                ..MachineConfig::default()
            },
            (),
            &Admission::admit(policy, &descriptor.encode()).unwrap(),
            program.entry_pc,
        )
        .unwrap();
        Self {
            preprocessing,
            log_t: TraceExponent::try_from(u64::from(log_T)).unwrap(),
            statement: Statement {
                device: output.device,
                continuation: None,
            },
            facts: output.trace.facts,
            straddles: output.trace.straddles,
            words,
            source: BinaryJoltProgram::from_elf_bytes_with_profile(
                elf,
                configuration.source_profile(),
            ),
            memory: program.memory_config,
        }
    }

    fn address(words: &mut Vec<u32>, register: u8, address: u64) {
        let upper = (address + 0x800) & !0xfff;
        words.extend([
            asm::lui(register, (upper as u32 as i32) >> 12),
            asm::slli(register, register, 32),
            asm::srli(register, register, 32),
            asm::addi(register, register, (address as i64 - upper as i64) as i32),
        ]);
    }

    fn delay(words: &mut Vec<u32>, cycles: usize, configuration: Configuration) {
        let gf = configuration.xgf128();
        let stride = 5;
        let iterations = (cycles - 1) / stride;
        assert!((1..2048).contains(&iterations));
        if gf {
            words.extend([
                asm::addi(9, 0, iterations as i32),
                0xc0e3_050b,
                asm::addi(0, 0, 0),
                asm::addi(0, 0, 0),
                asm::addi(9, 9, -1),
                asm::bne(9, 0, -16),
            ]);
        } else {
            words.push(asm::addi(9, 0, iterations as i32));
            if configuration.m() {
                words.extend([
                    0x0273_0533, // MUL x10, x6, x7
                    0x0275_55b3, // DIVU x11, x10, x7
                    0x0275_7633, // REMU x12, x10, x7
                ]);
            } else {
                words.extend([asm::addi(10, 0, -3), asm::addi(0, 0, 0), asm::addi(0, 0, 0)]);
            }
            words.extend([asm::addi(9, 9, -1), asm::bne(9, 0, -16)]);
        }
        words.extend(std::iter::repeat_n(
            asm::addi(0, 0, 0),
            cycles - 1 - stride * iterations,
        ));
    }
}
