use super::{
    adapt_with_second_words, AdapterError, FactEmissionError, IncrementalAdapter, IncrementalError,
    CHUNK_ROWS, ORDINARY,
};
use crate::preprocess_with_configuration;
use binary_jolt_arith::{Addon, Configuration};
use binary_jolt_isa::{DecodeMode, SecondWord, SourceTraceRow};
use binary_jolt_tracer::SourceTracerBackend;
use common::{
    constants::RAM_START_ADDRESS,
    jolt_device::{MemoryConfig, MemoryLayout},
};
use jolt_program::execution::{JoltProgram, TraceInputs};
use jolt_riscv::JOLT_SUCCESS_WORD;
use std::convert::Infallible;
use tracer::emulator::elf_analyzer::test_elf::{build_elf64, StrtabOrder};

#[test]
fn incremental_zicclsm_matches_collecting_expansion_across_source_and_consumer_cuts() {
    let elf = build_elf64(
        &[
            0x0000_3297,
            0x0012_8293,
            0x0550_0313,
            0x0000_43b7,
            0x0002_b403,
            0x0002_b003,
            0x0062_b023,
            0xfff3_8393,
            0xfe03_98e3,
            JOLT_SUCCESS_WORD,
        ],
        &[],
        StrtabOrder::GnuLd,
    );
    let config = MemoryConfig {
        program_size: Some(4096),
        heap_size: 8192,
        stack_size: 4096,
        max_input_size: 8,
        max_output_size: 8,
        max_trusted_advice_size: 0,
        max_untrusted_advice_size: 0,
    };
    let source = JoltProgram::from_elf_bytes_with_profile(
        elf.clone(),
        Configuration::RV64I.source_profile().base_isa(),
    );
    let (execution, second_words) = SourceTracerBackend::default()
        .with_misaligned_accesses(true)
        .trace_with_second_words(
            &source,
            TraceInputs::new(Vec::new(), Vec::new(), Vec::new(), config),
        )
        .unwrap();
    assert!(execution.trace.len() > 4 * CHUNK_ROWS);
    assert!(second_words.len() > CHUNK_ROWS);
    for configuration in ORDINARY.map(|base| base.with(Addon::Zicclsm)) {
        let program =
            preprocess_with_configuration(&elf, config, DecodeMode::Strict, configuration).unwrap();
        let memory = MemoryLayout::try_new(&config).unwrap();
        let last = execution.trace.len() - 1;
        for (rows, words, entry) in [
            (
                execution.trace.as_slice(),
                second_words.as_slice(),
                RAM_START_ADDRESS,
            ),
            (
                &[] as &[SourceTraceRow],
                &[] as &[SecondWord],
                RAM_START_ADDRESS,
            ),
            (
                &execution.trace[last..],
                &[] as &[SecondWord],
                execution.trace[last].pc(),
            ),
            (
                &execution.trace[..3],
                &[] as &[SecondWord],
                RAM_START_ADDRESS,
            ),
        ] {
            let expected = adapt_with_second_words(
                &program.bytecode,
                &program.image,
                &memory,
                entry,
                rows,
                words,
            );
            for chunk_rows in [CHUNK_ROWS - 1, CHUNK_ROWS, CHUNK_ROWS + 1] {
                let mut emitted = Vec::new();
                let mut consumer_chunk = Vec::new();
                let result = {
                    let mut sink = IncrementalAdapter::new(
                        &program.bytecode,
                        &program.image,
                        memory.clone(),
                        entry,
                        |fact| {
                            consumer_chunk.push(fact);
                            if consumer_chunk.len() == 1024 {
                                emitted.append(&mut consumer_chunk);
                            }
                            Ok::<_, FactEmissionError<Infallible>>(())
                        },
                    )
                    .unwrap();
                    for (index, chunk) in rows.chunks(chunk_rows).enumerate() {
                        let start = index * chunk_rows;
                        let records: Vec<_> = words
                            .iter()
                            .copied()
                            .filter(|word| {
                                (start..start + chunk.len()).contains(&(word.row as usize))
                            })
                            .collect();
                        sink.convert_with_second_words(chunk, &records).unwrap();
                        let buffer = &sink.slow.as_ref().unwrap().adapter.facts;
                        assert_eq!(buffer.as_slice(), []);
                        assert!(buffer.capacity() <= (20 * chunk_rows).next_power_of_two());
                    }
                    sink.finish()
                };
                emitted.append(&mut consumer_chunk);
                match (&expected, result) {
                    (Ok(expected), Ok(summary)) => {
                        assert_eq!(
                            emitted, expected.facts,
                            "{configuration}, chunk={chunk_rows}"
                        );
                        assert_eq!(summary.log_K_ram, expected.log_K_ram);
                        assert_eq!(summary.padded_rows, expected.facts.len());
                        assert_eq!(summary.final_pc, expected.final_pc());
                    }
                    (Err(expected), Err(IncrementalError::Adapter(actual))) => {
                        assert_eq!(
                            std::mem::discriminant(expected),
                            std::mem::discriminant(&actual)
                        );
                        assert!(matches!(actual, AdapterError::NoStall { .. }));
                        assert_eq!(emitted.len(), rows.len());
                    }
                    _ => panic!("streaming and collecting outcomes differ for {configuration}"),
                }
            }
        }
    }
}
