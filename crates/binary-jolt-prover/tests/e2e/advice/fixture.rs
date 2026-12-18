use super::{address, asm, support, Fixture};
use binary_jolt_arith::{Configuration, CycleFacts, TraceExponent};
use binary_jolt_prover::{plane::BinaryJoltWitness, prover::ProverPreprocessing};
use binary_jolt_verifier::admission::DescriptorPolicy;
use binary_jolt_verifier::verifier::ByteAdmission;
use binary_jolt_verifier::{
    admission::{descriptor::rows, Admission},
    advice::AdvicePolicy,
    error::BinaryJoltVerifierError,
    program::{MachineConfig, ProgramMode},
    statement::{CheckedInputs, Statement},
    verifier::{verify, Single, VerifyRequest},
    whir::WhirBits,
};
use common::{
    constants::RAM_START_ADDRESS,
    jolt_device::{JoltDevice, MemoryConfig, MemoryLayout},
};
use std::sync::Arc;
use support::{harness, replay::State};

impl Fixture {
    pub(super) fn new(
        bytes: &[u8],
        capacity: u64,
        log_t: u8,
        store: Option<i32>,
        terminate: bool,
    ) -> Self {
        Self::with_panic(bytes, capacity, log_t, store, terminate, false)
    }

    pub(super) fn with_panic(
        bytes: &[u8],
        capacity: u64,
        log_t: u8,
        store: Option<i32>,
        terminate: bool,
        panic: bool,
    ) -> Self {
        Self::with_program(
            bytes,
            MemoryConfig {
                max_input_size: 0,
                max_output_size: 64,
                max_trusted_advice_size: 0,
                max_untrusted_advice_size: capacity,
                stack_size: 0,
                heap_size: 0x2000,
                program_size: Some(0x1000),
            },
            log_t,
            terminate,
            panic,
            |_, words| {
                if let Some(offset) = store {
                    words.push(asm::sb(5, 0, offset));
                }
            },
        )
    }

    pub(super) fn with_program(
        bytes: &[u8],
        config: MemoryConfig,
        log_t: u8,
        terminate: bool,
        panic: bool,
        extend: impl FnOnce(&MemoryLayout, &mut Vec<u32>),
    ) -> Self {
        let capacity = config.max_untrusted_advice_size;
        let memory = MemoryLayout::try_new(&config).unwrap();
        let mut words = Vec::new();
        address(&mut words, 5, memory.untrusted_advice_start);
        address(&mut words, 6, memory.output_start);
        let image_end = memory.remapped_word_address(RAM_START_ADDRESS).unwrap() + 32;
        let log_ram = ((image_end - 1).ilog2() as u8 + 1).max(10);
        for byte in (0..capacity.min(32) as i32).step_by(8) {
            words.extend([asm::ld(7, 5, byte), asm::sd(6, 7, 32 + byte)]);
        }
        extend(&memory, &mut words);
        words.push(match (terminate, panic) {
            (_, true) => asm::ebreak(),
            (true, false) => asm::jolt_success(),
            (false, false) => asm::jal(0, 0),
        });
        let program: Vec<_> = words
            .iter()
            .enumerate()
            .map(|(i, &word)| (RAM_START_ADDRESS + 4 * i as u64, word))
            .collect();
        let (_, bytecode) = support::least_bytecode(
            &program,
            usize::from(log_ram),
            memory.get_lowest_address(),
            Configuration::RV64I,
        );
        let bytecode = Arc::new(bytecode);
        let image = words
            .chunks(2)
            .enumerate()
            .map(|(i, words)| {
                let value =
                    u64::from(words[0]) | (u64::from(words.get(1).copied().unwrap_or(0)) << 32);
                (
                    memory
                        .remapped_word_address(RAM_START_ADDRESS + 8 * i as u64)
                        .unwrap(),
                    value,
                )
            })
            .collect();
        let row = rows::advice_fixture(Configuration::RV64I).unwrap();
        let preprocessing = ProverPreprocessing::<WhirBits>::admitted(
            Arc::clone(&bytecode),
            image,
            MachineConfig {
                program: ProgramMode::Committed,
                ..MachineConfig::default()
            },
            (),
            &Admission::admit(DescriptorPolicy::experimental(), &row.encode()).unwrap(),
            RAM_START_ADDRESS,
        )
        .unwrap();
        let mut statement = Statement {
            continuation: None,
            device: JoltDevice {
                memory_layout: memory,
                outputs: vec![0; 64],
                panic,
                ..JoltDevice::default()
            },
        };
        let final_pc = program.last().unwrap().0;
        let checked = CheckedInputs::of_statement(
            &preprocessing,
            &statement,
            TraceExponent::try_from(u64::from(log_t)).unwrap(),
            log_ram,
            final_pc,
        )
        .unwrap();
        let layout = checked.layout().clone();
        let start = statement
            .device
            .memory_layout
            .remapped_word_address(statement.device.memory_layout.untrusted_advice_start)
            .unwrap();
        let mut initial_ram: Vec<_> = bytes
            .chunks(8)
            .enumerate()
            .map(|(i, bytes)| {
                let mut word = [0; 8];
                word[..bytes.len()].copy_from_slice(bytes);
                (start + i as u64, u64::from_le_bytes(word))
            })
            .filter(|&(_, value)| value != 0)
            .collect();
        initial_ram.extend(preprocessing.initial_ram(&checked));
        let mut initial = State::new(RAM_START_ADDRESS);
        for &(index, value) in &initial_ram {
            initial.set_ram_word(index, value);
        }
        let mut machine = harness::machine(&program, &layout, &initial);
        assert!(program.len() <= 1_usize << log_t);
        let mut facts: Vec<_> = (1..program.len())
            .map(|_| {
                let record = machine.step().unwrap();
                harness::facts(&record, bytecode.index_of_pc(record.pc).unwrap())
            })
            .collect();
        assert_eq!(machine.pc(), final_pc);
        let tail = if terminate || panic {
            CycleFacts::stall(&bytecode, final_pc).unwrap()
        } else {
            let record = machine.step().unwrap();
            assert_eq!(record.next_pc, final_pc);
            harness::facts(&record, bytecode.index_of_pc(record.pc).unwrap())
        };
        facts.resize(1_usize << log_t, tail);
        let output_start = statement
            .device
            .memory_layout
            .remapped_word_address(statement.device.memory_layout.output_start)
            .unwrap();
        statement.device.outputs = (0..8)
            .flat_map(|i| machine.ram_word(output_start + i).unwrap().to_le_bytes())
            .collect();
        let witness = BinaryJoltWitness::from_facts(
            layout,
            preprocessing.shared_bytecode().clone(),
            &facts,
            initial_ram,
        )
        .unwrap();
        Self {
            preprocessing,
            statement,
            witness,
        }
    }

    pub(super) fn verify(&self, proof: &[u8], role: Single) -> Result<(), BinaryJoltVerifierError> {
        verify(VerifyRequest::bytes(
            self.preprocessing.verifier(),
            &self.statement,
            proof,
            ByteAdmission::Execution,
            role,
        ))
    }

    pub(super) fn block_accepts(&self, proof: &[u8], expected_hash: &[u8; 32]) -> bool {
        !self.statement.device.panic
            && self.statement.device.outputs.get(32..64) == Some(expected_hash.as_slice())
            && self.verify(proof, Single(AdvicePolicy::Require)).is_ok()
    }
}
