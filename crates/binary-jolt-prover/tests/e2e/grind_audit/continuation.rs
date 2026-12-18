use crate::continuations::Fixture;
use binary_jolt_arith::{Addon, Configuration};
use binary_jolt_isa::DecodeMode;
use binary_jolt_prover::{
    backend::BinaryJoltBackend,
    continuation::{ChunkBuilder, ChunkWitnesses},
    prover::ProverPreprocessing,
};
use binary_jolt_verifier::{
    admission::{
        descriptor::rows::{self, RV64IM_ALL_XBIGINT},
        Admission, DescriptorPolicy,
    },
    advice::AdvicePolicy,
    hash_suite::HashSuite,
    join::{compose, ExecutionStatement, FlatDecoded, NoObserver},
    program::ProgramMode,
    statement::Statement,
    whir::WhirBits,
};
use common::jolt_device::MemoryConfig;
use tracer::emulator::elf_analyzer::test_elf::{build_elf64, StrtabOrder};

use crate::segment_replay::trace_adapt;

impl Fixture {
    pub(crate) fn grinding_gate(count: usize) -> (Self, ChunkWitnesses) {
        let configuration = Configuration::RV64I.with(Addon::M).with(Addon::Zicclsm);
        let fixture = Self::build(
            configuration,
            ProgramMode::Committed,
            10,
            count,
            HashSuite::Sha3_256,
            true,
        );
        let [load] = fixture.straddles.as_slice() else {
            unreachable!("expected exactly one straddle");
        };
        assert_eq!(load.cycle >> fixture.log_t.get(), count - 2);
        fixture.check_certified_execution(count);
        let parameters = fixture.preprocessing.registered_parameters().unwrap();
        let mut builder = ChunkBuilder::new(
            &fixture.preprocessing,
            &fixture.statement,
            fixture.log_t,
            None,
            &parameters,
        )
        .unwrap();
        builder.queue_ports(&[], &fixture.straddles).unwrap();
        let prepared = builder
            .with_validated_trace(&fixture.facts)
            .unwrap()
            .collect_chunks(&fixture.facts)
            .unwrap();
        (fixture, prepared)
    }

    // The phase recorder replays unadvised chunks. Check the same guest with
    // the certified block profile and its common advice context as well.
    fn check_certified_execution(&self, count: usize) {
        let elf = build_elf64(&self.words, &[], StrtabOrder::GnuLd);
        let row = rows::scoped_eth_block(RV64IM_ALL_XBIGINT).unwrap();
        let admission = Admission::admit(DescriptorPolicy::release(), &row.encode()).unwrap();
        let (p, admitted) = ProverPreprocessing::<WhirBits>::new_advice_descriptor(
            &elf,
            MemoryConfig {
                max_untrusted_advice_size: 8,
                ..self.memory
            },
            DecodeMode::Strict,
            (),
            true,
            row.fields().configuration,
            &admission,
        )
        .unwrap();
        let output = trace_adapt(
            &elf,
            &[],
            &admitted.memory_config(),
            DecodeMode::Strict,
            p.bytecode(),
            &p.image(),
            admitted.image().entry_address,
        )
        .unwrap();
        assert!(!output.device.panic);
        assert_eq!(output.trace.straddles, self.straddles);
        let execution = ExecutionStatement {
            statement: Statement {
                device: output.device,
                continuation: None,
            },
            n_max: count.try_into().unwrap(),
        };
        let parameters = p.registered_parameters().unwrap();
        let backend = BinaryJoltBackend::optimized();
        let facts = &output.trace.facts[..self.facts.len()];
        let mut builder =
            ChunkBuilder::new(&p, &execution.statement, self.log_t, None, &parameters)
                .unwrap()
                .with_untrusted_advice(&[0; 8], execution.n_max)
                .unwrap();
        builder.queue_ports(&[], &output.trace.straddles).unwrap();
        let mut prover = builder
            .with_validated_trace(facts)
            .unwrap()
            .into_prover(&backend);
        let mut chunks = Vec::new();
        let mut certificates = Vec::new();
        for proved in facts.iter().filter_map(|&fact| prover.push(fact).unwrap()) {
            chunks.push(proved.chunk);
            certificates.extend(proved.certificate);
        }
        let last = prover.finish().unwrap();
        chunks.push(last.chunk);
        certificates.extend(last.certificate);
        assert_eq!(chunks.len(), count);
        compose(
            FlatDecoded {
                policy: AdvicePolicy::Require,
                ..FlatDecoded::new(p.verifier(), &execution, &chunks, &certificates)
            },
            NoObserver,
        )
        .unwrap();
    }
}
