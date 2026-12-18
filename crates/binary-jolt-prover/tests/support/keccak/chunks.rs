//! Guests whose Keccak calls cross continuation cuts, checked against the fused expansion.
use super::asm;
use crate::{
    segment_columns::{assert_chunks_match_serial, expand_chunks},
    segment_replay::trace_adapt,
};
use binary_jolt_arith::{records::KeccakRecord, Addon, Configuration, CycleFacts, KeccakCall};
use binary_jolt_isa::{DecodeMode, PortCycle};
use binary_jolt_keccak::{Shape, Witness};
use binary_jolt_prover::{
    continuation::{chunk_execution_with_ports, ChunkBuilder, ChunkWitnesses},
    prover::ProverPreprocessing,
};
use binary_jolt_trace::preprocess_with_configuration;
use binary_jolt_tracer::{BinaryJoltProgram, SourceTracerBackend};
use binary_jolt_verifier::{
    admission::{descriptor::rows, Admission, DescriptorPolicy},
    program::{MachineConfig, ProgramMode},
    statement::{Statement, TraceExponent},
    whir::WhirBits,
};
use common::{constants::RAM_START_ADDRESS, jolt_device::MemoryConfig};
use jolt_program::execution::TraceInputs;
use tracer::emulator::elf_analyzer::test_elf::{build_elf64, StrtabOrder};

pub struct Fixture {
    pub preprocessing: ProverPreprocessing<WhirBits>,
    pub log_t: TraceExponent,
    pub statement: Statement,
    pub facts: Vec<CycleFacts>,
    pub ports: Vec<PortCycle>,
    pub source: BinaryJoltProgram,
    pub memory: MemoryConfig,
}

impl Fixture {
    pub fn compiled(elf: &[u8], input: u64, mode: ProgramMode) -> Self {
        let mut fixture = Self::trace(elf, &input.to_le_bytes(), mode, 6);
        fixture.log_t = TraceExponent::try_from(u64::from(
            fixture
                .facts
                .len()
                .next_power_of_two()
                .ilog2()
                .saturating_sub(2)
                .max(6) as u8,
        ))
        .unwrap();
        fixture
    }

    pub fn literal(start: usize, flavour: KeccakCall) -> Self {
        let mut words = Vec::new();
        Self::address(&mut words, 10, RAM_START_ADDRESS + 0x2000);
        words.extend([asm::addi(11, 10, 256), asm::addi(12, 10, 512)]);
        assert!(start >= words.len());
        words.resize(start, asm::addi(0, 0, 0));
        words.push(flavour.word());
        // Keep a successor without a call.
        words.extend(std::iter::repeat_n(asm::addi(0, 0, 0), 70));
        words.push(asm::jolt_success());
        let elf = build_elf64(&words, &[], StrtabOrder::GnuLd);
        Self::trace(&elf, &[], ProgramMode::Public, 6)
    }

    fn memory() -> MemoryConfig {
        MemoryConfig {
            max_input_size: 8,
            max_output_size: 8,
            max_trusted_advice_size: 0,
            max_untrusted_advice_size: 0,
            stack_size: 65536,
            heap_size: 0x4000,
            program_size: None,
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

    fn trace(elf: &[u8], input: &[u8], mode: ProgramMode, log_t: u8) -> Self {
        let configuration = Configuration::RV64I
            .with(Addon::M)
            .with(Addon::Zicclsm)
            .with(Addon::Xkeccak);
        let mut program =
            preprocess_with_configuration(elf, Self::memory(), DecodeMode::Strict, configuration)
                .unwrap();
        program.bytecode = program.bytecode.with_continuations().unwrap();
        let row = rows::fixture(
            configuration,
            match mode {
                ProgramMode::Public => 1,
                ProgramMode::Committed => 2,
            },
        )
        .unwrap();
        let preprocessing = ProverPreprocessing::<WhirBits>::new_descriptor(
            program.bytecode,
            program.image,
            MachineConfig {
                program: mode,
                ..MachineConfig::default()
            },
            (),
            row.digest(),
            &Admission::admit(DescriptorPolicy::experimental(), &row.encode()).unwrap(),
            program.entry_pc,
        )
        .unwrap();
        let metadata = preprocessing.verifier().program().metadata();
        let image_end = metadata.image_start + (1_u64 << metadata.geometry.log_image_words());
        let ram_start = (RAM_START_ADDRESS - metadata.lowest_address) / 8;
        let memory = MemoryConfig {
            program_size: Some(
                program
                    .memory_config
                    .program_size
                    .unwrap_or(0)
                    .max(8 * (image_end - ram_start)),
            ),
            ..program.memory_config
        };
        let mut output = trace_adapt(
            elf,
            input,
            &memory,
            DecodeMode::Strict,
            preprocessing.bytecode(),
            &preprocessing.image(),
            program.entry_pc,
        )
        .unwrap();
        assert!(!output.device.panic);
        let last = *output.trace.facts.last().unwrap();
        assert_eq!(
            preprocessing.bytecode().rows()[last.bytecode_index as usize].pc,
            last.next_pc
        );
        let terminal = output
            .trace
            .facts
            .iter()
            .rposition(|fact| fact.bytecode_index != last.bytecode_index)
            .map_or(0, |cycle| cycle + 1);
        assert!(output.trace.facts[terminal..]
            .iter()
            .all(|fact| fact.bytecode_index == last.bytecode_index
                && fact.next_pc == last.next_pc
                && fact.rd_pre_value == fact.rd_post_value
                && fact.ram_pre_value == fact.ram_post_value));
        output.trace.facts.truncate(terminal + 1);
        Self {
            preprocessing,
            log_t: TraceExponent::try_from(u64::from(log_t)).unwrap(),
            statement: Statement {
                continuation: None,
                device: output.device,
            },
            facts: output.trace.facts,
            ports: output.trace.ports,
            source: BinaryJoltProgram::from_elf_bytes_with_profile(
                elf.to_vec(),
                configuration.source_profile(),
            ),
            memory,
        }
    }

    pub fn chunks(&self) -> ChunkWitnesses {
        let serial = chunk_execution_with_ports(
            &self.preprocessing,
            &self.statement,
            self.log_t,
            &self.facts,
            &self.ports,
            None,
            &Default::default(),
        )
        .unwrap();
        let actual = expand_chunks(
            ChunkBuilder::new(
                &self.preprocessing,
                &self.statement,
                self.log_t,
                None,
                &Default::default(),
            )
            .unwrap(),
            &SourceTracerBackend::for_bytecode(self.preprocessing.bytecode(), DecodeMode::Strict),
            &self.source,
            TraceInputs::new(
                self.statement.device.inputs.clone(),
                Vec::new(),
                Vec::new(),
                self.memory,
            ),
            |_| {},
        );
        assert_chunks_match_serial(&actual, &serial.chunks);
        for chunk in &actual {
            if let Some(record) = chunk
                .witness
                .execution_records_for_test()
                .unwrap()
                .keccak
                .first()
            {
                let shape = Shape::new(Shape::MIN_LOG_INSTANCES, 12).unwrap();
                let call = chunk
                    .witness
                    .port_calls()
                    .iter()
                    .find(|call| call.cycle == record.cycle)
                    .unwrap();
                let input = KeccakRecord::input_from_ports(record.flavour().unwrap(), &call.ports);
                let (input, _) = input.split_first_chunk::<25>().unwrap();
                let expected = Witness::generate(shape, &[*input]).unwrap();
                assert!(expected
                    .committed()
                    .skip(32 * shape.n())
                    .step_by(shape.n())
                    .take(25)
                    .eq(record.s12.iter().copied().take(25)));
            }
        }
        serial
    }
}
