//! Committed MUL guest shared by the wire and advice tests.
use binary_jolt_arith::{integer::MOpcode, Addon, Configuration, CycleFacts, TraceExponent};
use binary_jolt_prover::{
    backend::BinaryJoltBackend,
    error::BinaryJoltProverError,
    plane::BinaryJoltWitness,
    prover::{prove_with_untrusted_advice, ProverPreprocessing},
    test_programs::asm,
};
use binary_jolt_verifier::{
    admission::{descriptor::rows, Admission, DescriptorPolicy},
    program::{MachineConfig, ProgramMode},
    statement::{CheckedInputs, Statement},
    whir::WhirBits,
};
use common::{
    constants::RAM_START_ADDRESS,
    jolt_device::{MemoryConfig, MemoryLayout},
};

pub(super) struct Fixture {
    pub(super) preprocessing: ProverPreprocessing<WhirBits>,
    pub(super) statement: Statement,
    pub(super) witness: BinaryJoltWitness,
}

pub(crate) fn address(words: &mut Vec<u32>, register: u8, address: u64) {
    let pc = RAM_START_ADDRESS + 4 * words.len() as u64;
    let offset = (address as i64 - pc as i64) as i32;
    let high = (offset + 0x800) >> 12;
    words.extend([
        asm::auipc(register, high),
        asm::addi(register, register, offset - (high << 12)),
    ]);
}

impl Fixture {
    pub(super) fn try_proof(&self, bytes: &[u8]) -> Result<Vec<u8>, BinaryJoltProverError> {
        prove_with_untrusted_advice(
            &self.preprocessing,
            &self.statement,
            &self.witness,
            &BinaryJoltBackend::optimized(),
            bytes,
        )
    }
    pub(super) fn proof(&self, bytes: &[u8]) -> Vec<u8> {
        self.try_proof(bytes).unwrap()
    }

    pub(super) fn mul(
        preprocessing: ProverPreprocessing<WhirBits>,
        statement: Statement,
        mut facts: Vec<CycleFacts>,
        trace_exponent: TraceExponent,
        log_ram: u8,
        final_pc: u64,
    ) -> Self {
        assert_eq!(statement.device.outputs, 69_u64.to_le_bytes());
        let stall = *facts.last().unwrap();
        facts.resize(trace_exponent.cycles(), stall);
        let memory = &statement.device.memory_layout;
        let counts = MOpcode::ALL.map(|opcode| u64::from(opcode == MOpcode::MUL));
        let checked = CheckedInputs::of_statement(
            &preprocessing,
            &statement,
            trace_exponent,
            log_ram.max(6),
            final_pc,
        )
        .unwrap()
        .with_integer_counts(&counts)
        .unwrap();
        let advice_index = memory
            .remapped_word_address(memory.untrusted_advice_start)
            .unwrap();
        let initial_ram = [(advice_index, 23)]
            .into_iter()
            .chain(preprocessing.initial_ram(&checked))
            .collect();
        let witness = BinaryJoltWitness::from_facts(
            checked.layout().clone(),
            preprocessing.statics().bytecode.clone(),
            &facts,
            initial_ram,
        )
        .unwrap();
        Fixture {
            preprocessing,
            statement,
            witness,
        }
    }
}

pub(super) fn mul_program() -> (MemoryConfig, [u32; 6]) {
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
        0x0273_0433, // mul x8, x6, x7
        asm::sd(20, 8, offset(memory.output_start)),
        asm::jolt_success(),
    ];
    (config, words)
}

pub(super) fn committed_m_advice_fixture(trace_exponent: TraceExponent) -> Fixture {
    use binary_jolt_isa::DecodeMode;
    use binary_jolt_trace::{
        preprocess_with_configuration, trace_source_into, FactEmissionError, IncrementalAdapter,
    };
    use jolt_program::execution::TraceInputs;
    use std::{convert::Infallible, num::NonZeroUsize};
    use tracer::emulator::elf_analyzer::test_elf::{build_elf64, StrtabOrder};

    let configuration = Configuration::RV64I.with(Addon::M);
    let descriptor = rows::advice_fixture(configuration).unwrap();
    let admission =
        Admission::admit(DescriptorPolicy::experimental(), &descriptor.encode()).unwrap();
    let (config, words) = mul_program();
    let memory = MemoryLayout::try_new(&config).unwrap();
    let elf = build_elf64(&words, &[], StrtabOrder::GnuLd);
    let program =
        preprocess_with_configuration(&elf, config, DecodeMode::Strict, configuration).unwrap();
    let mut facts = Vec::new();
    let adapter = IncrementalAdapter::new(
        &program.bytecode,
        &program.image,
        memory.clone(),
        program.entry_pc,
        |fact| {
            facts.push(fact);
            Ok::<_, FactEmissionError<Infallible>>(())
        },
    )
    .unwrap();
    let bytes = 23_u64.to_le_bytes();
    let mut execution = trace_source_into(
        elf,
        TraceInputs::new(
            Vec::new(),
            bytes.to_vec(),
            Vec::new(),
            program.memory_config,
        ),
        DecodeMode::Strict,
        &program.bytecode,
        NonZeroUsize::new(4).unwrap(),
        adapter,
    )
    .unwrap();
    assert!(!execution.device.panic);
    execution.device.untrusted_advice.clear();
    let preprocessing = ProverPreprocessing::<WhirBits>::new_descriptor(
        program.bytecode,
        program.image,
        MachineConfig {
            program: ProgramMode::Committed,
            ..MachineConfig::default()
        },
        (),
        descriptor.digest(),
        &admission,
        program.entry_pc,
    )
    .unwrap();
    Fixture::mul(
        preprocessing,
        Statement {
            continuation: None,
            device: execution.device,
        },
        facts,
        trace_exponent,
        execution.trace.log_K_ram,
        execution.trace.final_pc,
    )
}
