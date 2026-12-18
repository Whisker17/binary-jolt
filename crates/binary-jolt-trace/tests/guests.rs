#![cfg(feature = "emulator")]
#![expect(
    clippy::unwrap_used,
    clippy::panic,
    reason = "fixture failures fail the enclosing test"
)]

use binary_jolt_arith::TraceExponent;
use std::collections::BTreeMap;
use std::path::PathBuf;

use binary_jolt_arith::LaneWitness;
use binary_jolt_isa::DecodeMode;
use binary_jolt_prover::{
    commitment::transparent::TransparentBits, plane::BinaryJoltWitness, prover::ProverPreprocessing,
};
use binary_jolt_trace::{adapt, preprocess, trace};
use binary_jolt_verifier::program::MachineConfig;
use binary_jolt_verifier::statement::{CheckedInputs, Statement};
use common::jolt_device::MemoryConfig;

#[test]
fn bare_rust_guests_pass_strict_decode_rows_and_outputs() {
    let fixtures =
        PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../binary-jolt-prover/tests/fixtures/real");
    for (name, input, expected) in [
        ("input-loop", 7_u64, 21_u64),
        ("byte-checksum", 0, 2016),
        ("recursion", 6, 22),
    ] {
        let elf = std::fs::read(fixtures.join(format!("{name}.elf"))).unwrap();
        let program = preprocess(
            &elf,
            MemoryConfig {
                max_input_size: 8,
                max_output_size: 8,
                max_trusted_advice_size: 0,
                max_untrusted_advice_size: 0,
                stack_size: 4096,
                heap_size: 4096,
                program_size: None,
            },
            DecodeMode::Strict,
        )
        .unwrap_or_else(|error| panic!("{name}: strict decode: {error}"));
        let (output, second_words) = trace(
            &elf,
            &input.to_le_bytes(),
            &program.memory_config,
            DecodeMode::Strict,
        )
        .unwrap_or_else(|error| panic!("{name}: trace: {error}"));
        assert!(!output.device.panic, "{name}");
        assert_eq!(output.device.outputs, expected.to_le_bytes(), "{name}");
        let preprocessing = ProverPreprocessing::<TransparentBits>::new(
            program.bytecode,
            program.image,
            MachineConfig::default(),
            (),
            program.entry_pc,
        )
        .unwrap();
        let execution = adapt(
            preprocessing.statics().bytecode.bytecode(),
            &preprocessing.image(),
            &output.device.memory_layout,
            program.entry_pc,
            output.trace.as_slice(),
            &second_words,
        )
        .unwrap();
        let statement = Statement {
            continuation: None,
            device: output.device,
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
        for (cycle, bits) in witness.bits().iter().enumerate() {
            let row = &witness.bytecode().rows()[witness.layout().bytecode_index(bits) as usize];
            let base = witness
                .cycle_words(cycle)
                .unwrap()
                .base_words(row.variant.unwrap().is_store(), witness.layout().inc(bits));
            witness.layout().check_one_hot(bits).unwrap();
            LaneWitness::compute(witness.layout(), row, &base, bits)
                .lane_values()
                .check()
                .unwrap_or_else(|error| panic!("{name}: row {cycle}: {error}"));
        }
        witness.check_outputs(&checked).unwrap();
        let final_bytes: BTreeMap<_, _> = output.final_memory.unwrap().bytes.into_iter().collect();
        for (index, &word) in witness
            .final_ram()
            .iter()
            .enumerate()
            .skip(checked.io().io_mask_end as usize)
        {
            let address = witness.layout().lowest_address() + 8 * index as u64;
            let expected = u64::from_le_bytes(std::array::from_fn(|offset| {
                final_bytes
                    .get(&(address + offset as u64))
                    .copied()
                    .unwrap_or(0)
            }));
            assert_eq!(word, expected, "{name}: final RAM word {index}");
        }
        for (source, fact) in output.trace.as_slice().iter().zip(&execution.facts) {
            assert_eq!(
                fact.bytecode_index as usize,
                preprocessing
                    .statics()
                    .bytecode
                    .bytecode()
                    .index_of_pc(source.pc())
                    .unwrap(),
                "{name}"
            );
        }
    }
}
