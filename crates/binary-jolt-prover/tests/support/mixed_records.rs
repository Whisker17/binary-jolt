//! Guests whose trace holds chosen numbers of M and Xbigint records.
use crate::{advised_trace::trace_advised_source, asm};
use binary_jolt_arith::{integer::MOpcode, Addon, Configuration, TraceExponent};
use binary_jolt_isa::{BigintFlavour, DecodeMode};
use binary_jolt_prover::{
    backend::BinaryJoltBackend,
    continuation::{ChunkBuilder, ChunkingError},
    prover::ProverPreprocessing,
};
use binary_jolt_trace::Execution;
use binary_jolt_verifier::{
    admission::{
        descriptor::RegistrationDescriptor, Admission, ContinuationPolicy, DescriptorPolicy,
    },
    advice::CheckedAdvisedExecution,
    bitz::piop::{BigintCounts, RecordCounts},
    continuation::Role,
    join::ChunkProof,
    statement::Statement,
    whir::WhirBits,
};
use common::{
    constants::RAM_START_ADDRESS,
    jolt_device::{MemoryConfig, MemoryLayout},
};
use jolt_program::execution::TraceInputs;
use std::num::NonZeroUsize;
use tracer::emulator::elf_analyzer::test_elf::{build_elf64, StrtabOrder};

/// The advice word an advised guest reads.
pub(crate) const ADVICE: u64 = 2;
const CHUNK_ROWS: usize = 64;
pub(crate) const MIXED: Configuration = Configuration::ALL_ON.with(Addon::Xbigint);

/// Live `MUL`, `MULH` and first two Xbigint flavour records per panel.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Population {
    pub(crate) m: [u64; 2],
    pub(crate) bigint: [u64; 2],
}

impl Population {
    fn emit(self, words: &mut Vec<u32>) {
        for (function, count) in [0, 1].into_iter().zip(self.m) {
            for _ in 0..count {
                // `mul`/`mulh x7, x2, x3`
                words.push(0x0231_03b3 | function << 12);
            }
        }
        for (flavour, count) in flavours().into_iter().zip(self.bigint) {
            for _ in 0..count {
                words.push(flavour.word());
            }
        }
    }

    pub(crate) fn m_counts(self) -> RecordCounts {
        let mut dense = RecordCounts::default();
        for (opcode, count) in [MOpcode::MUL, MOpcode::MULH].into_iter().zip(self.m) {
            dense[opcode as usize] = count;
        }
        dense
    }

    pub(crate) fn bigint_counts(self) -> BigintCounts {
        let mut dense = BigintCounts::default();
        for (flavour, count) in flavours().into_iter().zip(self.bigint) {
            dense[usize::from(flavour.index())] = count;
        }
        dense
    }
}

fn flavours() -> [BigintFlavour; 2] {
    [0, 1].map(|slot| BigintFlavour::from_slot(slot, false).unwrap())
}

pub(crate) fn memory(advised: bool) -> MemoryConfig {
    MemoryConfig {
        max_input_size: 0,
        max_output_size: 8,
        max_trusted_advice_size: 0,
        max_untrusted_advice_size: if advised { 8 } else { 0 },
        stack_size: 256,
        heap_size: 0x4000,
        program_size: Some(0x1000),
    }
}

pub(crate) fn program(population: Population, panels: usize, config: MemoryConfig) -> Vec<u8> {
    let advised = config.max_untrusted_advice_size != 0;
    let mut words = vec![
        asm::auipc(10, 2),
        asm::addi(11, 10, 32),
        asm::addi(12, 10, 64),
    ];
    if advised {
        let layout = MemoryLayout::try_new(&config).unwrap();
        let pc = RAM_START_ADDRESS + 4 * words.len() as u64;
        let offset = layout.untrusted_advice_start as i64 - pc as i64;
        words.extend([
            asm::auipc(20, 0),
            asm::ld(2, 20, i32::try_from(offset).unwrap()),
        ]);
    } else {
        words.push(asm::addi(2, 0, ADVICE as i32));
    }
    words.extend([asm::addi(3, 0, 7), asm::sd(10, 2, 0), asm::sd(11, 3, 0)]);
    for panel in 1..=panels {
        population.emit(&mut words);
        if panel < panels {
            assert!(words.len() < panel * CHUNK_ROWS);
            words.resize(panel * CHUNK_ROWS, asm::addi(0, 0, 0));
        }
    }
    if panels > 1 {
        // An empty population must still leave a row past the last full chunk for `Last`.
        words.push(asm::addi(0, 0, 0));
    }
    words.push(asm::jolt_success());
    build_elf64(&words, &[], StrtabOrder::GnuLd)
}

pub(crate) struct Traced {
    pub(crate) preprocessing: ProverPreprocessing<WhirBits>,
    pub(crate) statement: Statement,
    pub(crate) execution: Execution,
}

impl Traced {
    pub(crate) fn scoped(
        row: &RegistrationDescriptor,
        population: Population,
        joint: bool,
    ) -> Self {
        let config = memory(true);
        let elf = program(population, if joint { 3 } else { 1 }, config);
        let policy = DescriptorPolicy {
            continuation: ContinuationPolicy::Experimental {
                chunk_cap: row.fields().statement_caps.chunk_count_max,
            },
            ..DescriptorPolicy::release()
        };
        let (preprocessing, admitted) = ProverPreprocessing::new_advice_descriptor(
            &elf,
            config,
            DecodeMode::Strict,
            (),
            joint,
            MIXED,
            &Admission::admit(policy, &row.encode()).unwrap(),
        )
        .unwrap();
        assert_eq!(preprocessing.registration().unwrap(), Some(row));
        let entry_pc = admitted.image().entry_address;
        let mut source = trace_advised_source(
            elf,
            TraceInputs::new(
                Vec::new(),
                ADVICE.to_le_bytes().to_vec(),
                Vec::new(),
                admitted.memory_config(),
            ),
            &preprocessing,
            entry_pc,
            NonZeroUsize::new(32).unwrap(),
        );
        assert!(!source.device.panic);
        source.device.untrusted_advice.clear();
        Self {
            preprocessing,
            statement: Statement {
                device: source.device,
                continuation: None,
            },
            execution: source.trace,
        }
    }

    pub(crate) fn prove_joint(
        &self,
    ) -> Result<(Vec<ChunkProof>, CheckedAdvisedExecution), ChunkingError> {
        let parameters = Default::default();
        let execution = &self.execution;
        let mut builder = ChunkBuilder::new(
            &self.preprocessing,
            &self.statement,
            TraceExponent::literal::<6>(),
            None,
            &parameters,
        )?
        .with_untrusted_advice(&ADVICE.to_le_bytes(), 4)?
        .with_validated_trace_and_ports(
            &execution.facts,
            &execution.ports,
            &execution.straddles,
        )?;
        builder.queue_ports(&execution.ports, &execution.straddles)?;
        let backend = BinaryJoltBackend::optimized();
        let (mut builder, mut sealer) = builder.into_prover(&backend).into_parts();
        let mut chunks = Vec::new();
        for &fact in &execution.facts {
            if let Some(chunk) = builder.push_assembled(fact)? {
                chunks.push(sealer.prove_assembled(chunk, None)?.finish()?.chunk);
            }
        }
        let last = builder.finish_assembled(None)?;
        chunks.push(sealer.prove_assembled(last, None)?.finish()?.chunk);
        assert_eq!(
            chunks
                .iter()
                .map(|chunk| chunk.statement.continuation.as_ref().unwrap().role())
                .collect::<Vec<_>>(),
            [Role::First, Role::Middle, Role::Last],
        );
        Ok((chunks, sealer.advised_execution().unwrap().clone()))
    }
}
