use super::{address, asm, Fixture};
use binary_jolt_arith::{Addon, Configuration, KeccakCall, TraceExponent};
use binary_jolt_isa::DecodeMode;
use binary_jolt_prover::{
    error::BinaryJoltProverError, plane::BinaryJoltWitness, prover::ProverPreprocessing,
};
use binary_jolt_trace::{adapt, adapt_with_keccak_records, preprocess_with_configuration};
use binary_jolt_tracer::SourceTracerBackend;
use binary_jolt_verifier::admission::DescriptorPolicy;
use binary_jolt_verifier::{
    admission::{descriptor::rows, Admission},
    advice::AdvicePolicy,
    program::{MachineConfig, ProgramMode},
    statement::{CheckedInputs, Statement},
    verifier::Single,
    whir::WhirBits,
};
use common::{
    constants::RAM_START_ADDRESS,
    jolt_device::{MemoryConfig, MemoryLayout},
};
use jolt_program::execution::{JoltProgram, TraceInputs};
use jolt_prover::ProverError;
use jolt_sumcheck::SumcheckError;
use std::num::NonZeroUsize;
use tracer::emulator::elf_analyzer::test_elf::{build_elf64, StrtabOrder};

enum Writes {
    Crossing { protected: bool },
    Family { protected: bool },
}

impl Writes {
    fn protected(&self) -> bool {
        match self {
            Self::Crossing { protected } | Self::Family { protected } => *protected,
        }
    }

    fn configuration(&self) -> Configuration {
        let configuration = Configuration::RV64I.with(Addon::Zicclsm);
        match self {
            Self::Crossing { .. } => configuration,
            Self::Family { .. } => configuration.with(Addon::Xkeccak),
        }
    }

    fn fixture(&self, bytes: &[u8], unchecked: bool, admission: &Admission) -> Fixture {
        let configuration = self.configuration();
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
        let mut words = Vec::new();
        match self {
            Self::Crossing { protected } => {
                let destination = if *protected {
                    memory.untrusted_advice_end - 1
                } else {
                    memory.output_start + 7
                };
                address(&mut words, 5, destination);
                if unchecked {
                    words.push(asm::addi(7, 0, 1));
                }
                words.push(asm::sd(5, if unchecked { 7 } else { 0 }, 0));
            }
            Self::Family { protected } => {
                address(
                    &mut words,
                    12,
                    if *protected {
                        memory.untrusted_advice_start + 128
                    } else {
                        memory.output_start
                    },
                );
                address(&mut words, 10, RAM_START_ADDRESS + 0x1000);
                address(&mut words, 11, RAM_START_ADDRESS + 0x1200);
                words.push(KeccakCall::Sha3_256_64.word());
            }
        }
        words.push(asm::jolt_success());
        let elf = build_elf64(&words, &[], StrtabOrder::GnuLd);
        let program =
            preprocess_with_configuration(&elf, config, DecodeMode::Strict, configuration).unwrap();
        let memory = MemoryLayout::try_new(&program.memory_config).unwrap();
        let source_config = if unchecked {
            // Forge otherwise valid physical writes through an equal-address
            // writable region. The verifier receives the original layout.
            let config = MemoryConfig {
                max_output_size: memory.max_untrusted_advice_size + memory.max_output_size,
                max_untrusted_advice_size: 0,
                ..program.memory_config
            };
            let source_memory = MemoryLayout::try_new(&config).unwrap();
            assert_eq!(
                source_memory.get_lowest_address(),
                memory.get_lowest_address()
            );
            assert_eq!(source_memory.output_start, memory.untrusted_advice_start);
            config
        } else {
            program.memory_config
        };
        let profile = configuration.source_profile();
        let mut backend = SourceTracerBackend::for_bytecode(&program.bytecode, DecodeMode::Strict)
            .with_streaming_rows(NonZeroUsize::new(256).unwrap())
            .with_misaligned_accesses(true);
        let protected = backend
            .clone()
            .with_protected_words(program.admit_advice_elf(&elf).unwrap());
        if unchecked {
            assert!(protected
                .trace_keccak(
                    &JoltProgram::from_elf_bytes_with_profile(elf.clone(), profile.base_isa()),
                    TraceInputs::new(
                        Vec::new(),
                        bytes.to_vec(),
                        Vec::new(),
                        program.memory_config
                    ),
                )
                .is_err());
        } else {
            backend = protected;
        }
        let mut source = backend
            .trace_keccak(
                &JoltProgram::from_elf_bytes_with_profile(elf, profile.base_isa()),
                TraceInputs::new(
                    Vec::new(),
                    if unchecked {
                        Vec::new()
                    } else {
                        bytes.to_vec()
                    },
                    Vec::new(),
                    source_config,
                ),
            )
            .unwrap();
        if unchecked {
            source.device.outputs = source
                .device
                .outputs
                .get(memory.max_untrusted_advice_size as usize..)
                .unwrap_or_default()
                .to_vec();
            source.device.memory_layout = memory.clone();
        }
        source.device.untrusted_advice.clear();
        let mut execution = match self {
            Self::Crossing { .. } => {
                assert_eq!(source.trace.second_words.len(), 1);
                let execution = adapt(
                    &program.bytecode,
                    &program.image,
                    &memory,
                    program.entry_pc,
                    &source.trace.rows,
                    &source.trace.second_words,
                )
                .unwrap();
                assert_eq!(execution.unaligned_accesses, 1);
                assert_eq!(execution.straddles.len(), 1);
                let straddle = execution.straddles.first().unwrap();
                assert_eq!(straddle.words.pre_words.len(), 2);
                assert_eq!(straddle.words.xor_deltas.as_ref().unwrap().len(), 2);
                execution
            }
            Self::Family { .. } => {
                assert_eq!(source.trace.ports.len(), 1);
                adapt_with_keccak_records(
                    &program.bytecode,
                    &program.image,
                    &memory,
                    program.entry_pc,
                    source.trace,
                )
                .unwrap()
            }
        };
        if configuration.xkeccak() {
            let stall = *execution.facts.last().unwrap();
            execution.facts.resize(1 << 12, stall);
        }
        let statement = Statement {
            continuation: None,
            device: source.device,
        };
        let preprocessing = ProverPreprocessing::<WhirBits>::admitted(
            program.bytecode,
            program.image,
            MachineConfig {
                program: ProgramMode::Committed,
                ..MachineConfig::default()
            },
            (),
            admission,
            program.entry_pc,
        )
        .unwrap();
        let checked = CheckedInputs::of_statement(
            &preprocessing,
            &statement,
            TraceExponent::try_from(u64::from(execution.log_T())).unwrap(),
            execution.log_K_ram.max(10),
            execution.final_pc(),
        )
        .unwrap();
        let protected = memory
            .remapped_word_address(memory.untrusted_advice_end - 1 - 7)
            .unwrap();
        let legal = memory.remapped_word_address(memory.output_start).unwrap();
        // A fused straddling store also writes the word after its fact's word.
        let writes: Vec<_> = execution
            .facts
            .iter()
            .filter(|fact| {
                preprocessing.bytecode().rows()[fact.bytecode_index as usize]
                    .variant
                    .is_some_and(|variant| variant.is_store())
            })
            .map(|fact| fact.ram_word_index)
            .chain(
                execution
                    .straddles
                    .iter()
                    .filter(|straddle| straddle.words.xor_deltas.is_some())
                    .map(|straddle| {
                        let low = memory
                            .remapped_word_address(straddle.words.first_address)
                            .unwrap();
                        assert_eq!(low, execution.facts[straddle.cycle].ram_word_index);
                        low + 1
                    }),
            )
            .collect();
        match self {
            Self::Crossing { protected: true } => {
                assert!(writes.contains(&protected));
                assert!(writes.contains(&legal));
            }
            Self::Crossing { protected: false } => {
                assert!(writes.contains(&legal));
                assert!(writes.contains(&(legal + 1)));
                assert!(!writes.iter().any(|index| *index < legal));
            }
            Self::Family { protected } => {
                assert_eq!(execution.ports.len(), 1);
                let call = execution.ports.first().unwrap();
                let output = call
                    .ports
                    .iter()
                    .find(|port| port.xor_deltas.is_some())
                    .unwrap();
                let index = memory.remapped_word_address(output.first_address).unwrap();
                assert_eq!(index < legal, *protected);
            }
        }
        let start = memory
            .remapped_word_address(memory.untrusted_advice_start)
            .unwrap();
        let initial_ram = bytes
            .chunks(8)
            .enumerate()
            .filter_map(|(index, chunk)| {
                let mut packed = [0; 8];
                packed[..chunk.len()].copy_from_slice(chunk);
                let value = u64::from_le_bytes(packed);
                (value != 0).then_some((start + index as u64, value))
            })
            .chain(preprocessing.initial_ram(&checked))
            .collect();
        let witness = BinaryJoltWitness::from_facts_with_ports(
            checked.layout().clone(),
            preprocessing.statics().bytecode.clone(),
            &execution.facts,
            initial_ram,
            &memory,
            &execution.ports,
            &execution.straddles,
        )
        .unwrap();
        Fixture {
            preprocessing,
            statement,
            witness,
        }
    }
}

// keep: (e) the read endpoint rejects changed protected words on both port types
#[test]
fn split_store_and_keccak_accept_preserved_protected_words_and_reject_changes() {
    // Published SHA3-256 of a 64-byte zero message, little-endian output lanes.
    let digest = [
        0x7e55_cc6f_aba1_0f07_u64,
        0x6967_191f_9442_4dd1,
        0x8d2a_04b9_1e55_4830,
        0xe081_5ed7_fb7a_050a,
    ];
    for write in [
        Writes::Crossing { protected: false },
        Writes::Crossing { protected: true },
        Writes::Family { protected: false },
        Writes::Family { protected: true },
    ] {
        let row = rows::advice_fixture(write.configuration()).unwrap();
        let admission = Admission::admit(DescriptorPolicy::experimental(), &row.encode()).unwrap();
        let mut bytes = vec![0; 8];
        if matches!(&write, Writes::Family { protected: true }) {
            bytes.resize(128, 0);
            bytes.extend(digest.iter().flat_map(|word| word.to_le_bytes()));
        }
        let fixture = write.fixture(&bytes, false, &admission);
        let proof = fixture.proof(&bytes);
        fixture
            .verify(&proof, Single(AdvicePolicy::Require))
            .unwrap();
        if write.protected() {
            // Zero suffix for Keccak, or a nonzero SB lane in a straddling SD.
            let bytes = [0; 8];
            let forged = write.fixture(&bytes, true, &admission);
            let proof = forged.try_proof(&bytes);
            // A fused straddling store writes through a RAM port, as a Keccak call does.
            assert!(
                matches!(&proof, Err(BinaryJoltProverError::Batch {batch: "memory.read", source})
                if matches!(source.as_ref(),
                    BinaryJoltProverError::Prover(ProverError::Sumcheck(
                        SumcheckError::RoundCheckFailed { round: 0, .. }
                    )))),
                "changing a protected word must fail the read endpoint check: {:?}",
                proof.err()
            );
        }
    }
}
