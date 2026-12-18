//! An arithmetic result written through an alias of the read-only advice region.

use crate::prepare::emit_address as address;
use binary_jolt_arith::{Addon, Configuration, TraceExponent};
use binary_jolt_isa::BigintFlavour;
use binary_jolt_isa::DecodeMode;
use binary_jolt_prover::backend::BinaryJoltBackend;
use binary_jolt_prover::error::BinaryJoltProverError;
use binary_jolt_prover::plane::BinaryJoltWitness;
use binary_jolt_prover::prover::{prove, ProverPreprocessing};
use binary_jolt_prover::test_programs::asm;
use binary_jolt_trace::{preprocess_with_configuration, trace_adapt};
use binary_jolt_verifier::admission::DescriptorPolicy;
use binary_jolt_verifier::admission::{descriptor::rows, Admission};
use binary_jolt_verifier::program::{MachineConfig, ProgramMode};
use binary_jolt_verifier::statement::{CheckedInputs, Statement};
use binary_jolt_verifier::verifier::{verify, ByteAdmission, Single, VerifyRequest};
use binary_jolt_verifier::whir::WhirBits;
use common::constants::RAM_START_ADDRESS;
use common::jolt_device::{MemoryConfig, MemoryLayout};
use jolt_prover::ProverError;
use jolt_sumcheck::SumcheckError;
use tracer::emulator::elf_analyzer::test_elf::{build_elf64, StrtabOrder};

// keep: (e) a port write that changes a protected advice word fails memory.read
#[test]
fn bigint_protected_word_change_is_rejected() {
    let configuration = Configuration::RV64I.with(Addon::Xbigint);
    let descriptor = rows::fixture(configuration, 1).unwrap();
    let admission =
        Admission::admit(DescriptorPolicy::experimental(), &descriptor.encode()).unwrap();
    for multiplier in [0, 2] {
        let config = MemoryConfig {
            max_input_size: 0,
            max_output_size: 256,
            max_trusted_advice_size: 0,
            max_untrusted_advice_size: 256,
            stack_size: 256,
            heap_size: 0x2000,
            program_size: Some(0x1000),
        };
        let memory = MemoryLayout::try_new(&config).unwrap();
        let destination = memory.untrusted_advice_start;
        let destination_word = memory.remapped_word_address(destination).unwrap();
        let mut words = Vec::new();
        address(&mut words, 10, RAM_START_ADDRESS + 0x1000);
        address(&mut words, 11, RAM_START_ADDRESS + 0x1200);
        address(&mut words, 12, destination);
        words.extend([
            asm::addi(5, 0, multiplier),
            asm::sd(10, 5, 0),
            asm::addi(5, 0, 3),
            asm::sd(11, 5, 0),
            BigintFlavour::from_slot(0, false).unwrap().word(),
        ]);
        words.push(asm::jolt_success());
        let elf = build_elf64(&words, &[], StrtabOrder::GnuLd);
        let program =
            preprocess_with_configuration(&elf, config, DecodeMode::Strict, configuration).unwrap();
        let memory = MemoryLayout::try_new(&program.memory_config).unwrap();
        // Trace a write through a writable alias with the same word indices.
        let writable = MemoryConfig {
            max_output_size: memory.max_untrusted_advice_size + memory.max_output_size,
            max_untrusted_advice_size: 0,
            ..program.memory_config
        };
        let writable_layout = MemoryLayout::try_new(&writable).unwrap();
        assert_eq!(
            writable_layout.get_lowest_address(),
            memory.get_lowest_address()
        );
        assert_eq!(writable_layout.output_start, destination);
        let source = trace_adapt(
            &elf,
            &[],
            &writable,
            DecodeMode::Strict,
            &program.bytecode,
            &program.image,
            program.entry_pc,
        )
        .unwrap();
        let mut device = source.device;
        device.outputs = device
            .outputs
            .get(memory.max_untrusted_advice_size as usize..)
            .unwrap_or_default()
            .to_vec();
        device.memory_layout = memory.clone();
        let statement = Statement {
            continuation: None,
            device,
        };
        let preprocessing = ProverPreprocessing::<WhirBits>::new_descriptor(
            program.bytecode,
            program.image,
            MachineConfig {
                program: ProgramMode::Public,
                ..MachineConfig::default()
            },
            (),
            descriptor.digest(),
            &admission,
            program.entry_pc,
        )
        .unwrap();
        let execution = source.trace;
        let checked = CheckedInputs::of_statement(
            &preprocessing,
            &statement,
            TraceExponent::try_from(u64::from(execution.log_T())).unwrap(),
            execution.log_K_ram.max(10),
            execution.final_pc(),
        )
        .unwrap();
        assert_eq!(execution.ports.len(), 1);
        let call = execution.ports.first().unwrap();
        let output = &call.ports[2];
        assert_eq!(
            memory.remapped_word_address(output.first_address).unwrap(),
            destination_word
        );
        assert_eq!(
            output.xor_deltas.as_ref().unwrap()[0],
            multiplier as u64 * 3
        );
        let witness = BinaryJoltWitness::from_facts_with_ports(
            checked.layout().clone(),
            preprocessing.shared_bytecode().clone(),
            &execution.facts,
            preprocessing.initial_ram(&checked),
            &memory,
            &execution.ports,
            &execution.straddles,
        )
        .unwrap();
        let result = prove(
            &preprocessing,
            &statement,
            &witness,
            &BinaryJoltBackend::optimized(),
        );
        if multiplier == 0 {
            verify(VerifyRequest::bytes(
                preprocessing.verifier(),
                &statement,
                &result.unwrap(),
                ByteAdmission::Execution,
                Single::default(),
            ))
            .unwrap();
        } else {
            assert!(
                matches!(&result, Err(BinaryJoltProverError::Batch { batch: "memory.read", source })
                if matches!(source.as_ref(), BinaryJoltProverError::Prover(ProverError::Sumcheck(
                    SumcheckError::RoundCheckFailed { round: 0, .. }
                )))),
                "protected write did not fail the memory.read relation: {:?}",
                result.err()
            );
        }
    }
}
