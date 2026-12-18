#![cfg(feature = "emulator")]
#![expect(
    clippy::unwrap_used,
    reason = "fixture construction and tracing must succeed"
)]

use std::{convert::Infallible, io::Error, num::NonZeroUsize};

use binary_jolt_isa::{
    DecodeMode, SecondWord, SourceExecutionError, SourceTraceError, SourceTraceRow,
};
use binary_jolt_trace::{preprocess, trace, trace_source_into};
use binary_jolt_tracer::{SourceChunk, SourceChunkSink, SourceSinkError};
use common::jolt_device::{MemoryConfig, MemoryLayout, MemoryLayoutError};
use jolt_program::execution::{ExecutionDimensions, TraceError, TraceInputs};
use tracer::emulator::elf_analyzer::test_elf::{build_elf64, StrtabOrder};

#[expect(dead_code, reason = "the shared ISA encoder serves other fixtures")]
#[path = "../../binary-jolt-arith/tests/suite/common/asm.rs"]
mod asm;

#[derive(Default)]
struct Rows {
    rows: Vec<SourceTraceRow>,
    second_words: Vec<SecondWord>,
}

impl SourceChunkSink for Rows {
    type Output = Self;
    type Error = Infallible;

    fn push(&mut self, chunk: SourceChunk) -> Result<(), Self::Error> {
        self.rows.extend(chunk.rows);
        self.second_words.extend(chunk.second_words);
        Ok(())
    }

    fn finish(self, _: ExecutionDimensions) -> Result<Self, Self::Error> {
        Ok(self)
    }
}

fn memory() -> MemoryConfig {
    MemoryConfig {
        max_input_size: 8,
        max_output_size: 8,
        max_trusted_advice_size: 32,
        max_untrusted_advice_size: 32,
        stack_size: 256,
        heap_size: 0x2000,
        program_size: Some(0x1000),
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

#[test]
fn source_advice_reads_full_partial_zero_suffix_and_capacity_edge() {
    let config = memory();
    let layout = MemoryLayout::try_new(&config).unwrap();
    for trusted in [false, true] {
        let start = if trusted {
            layout.trusted_advice_start
        } else {
            layout.untrusted_advice_start
        };
        let mut words = Vec::new();
        address(&mut words, 5, start);
        words.extend([
            asm::ld(6, 5, 0),
            asm::ld(7, 5, 8),
            asm::ld(8, 5, 16),
            asm::lbu(9, 5, 31),
            asm::jolt_success(),
        ]);
        let elf = build_elf64(&words, &[], StrtabOrder::GnuLd);
        let program = preprocess(&elf, config, DecodeMode::Strict).unwrap();
        for full_capacity in [false, true] {
            let mut trusted_bytes = vec![
                0x11, 0x22, 0x33, 0x44, 0x55, 0x66, 0x77, 0x88, 0x99, 0xaa, 0xbb,
            ];
            let mut untrusted_bytes = vec![
                0x80, 0x70, 0x60, 0x50, 0x40, 0x30, 0x20, 0x10, 0x21, 0x43, 0x65,
            ];
            if full_capacity {
                trusted_bytes.resize(32, 0xcc);
                untrusted_bytes.resize(32, 0xee);
            }
            let inputs = TraceInputs::new(
                Vec::new(),
                untrusted_bytes,
                trusted_bytes,
                program.memory_config,
            );
            let output = trace_source_into(
                elf.clone(),
                inputs,
                DecodeMode::Strict,
                &program.bytecode,
                NonZeroUsize::new(3).unwrap(),
                Rows::default(),
            )
            .unwrap();
            let values: Vec<_> = output
                .trace
                .rows
                .iter()
                .filter_map(|row| {
                    row.registers()
                        .rd
                        .filter(|write| (6..=9).contains(&write.register))
                        .map(|write| write.post_value)
                })
                .collect();
            let expected = match (trusted, full_capacity) {
                (true, false) => [0x8877_6655_4433_2211, 0x00bb_aa99, 0, 0],
                (false, false) => [0x1020_3040_5060_7080, 0x0065_4321, 0, 0],
                (true, true) => [
                    0x8877_6655_4433_2211,
                    0xcccc_cccc_ccbb_aa99,
                    0xcccc_cccc_cccc_cccc,
                    0xcc,
                ],
                (false, true) => [
                    0x1020_3040_5060_7080,
                    0xeeee_eeee_ee65_4321,
                    0xeeee_eeee_eeee_eeee,
                    0xee,
                ],
            };
            assert_eq!(values, expected);
        }
    }
}

#[test]
fn source_advice_accepts_preserving_stores_and_rejects_value_changes() {
    let config = memory();
    let layout = MemoryLayout::try_new(&config).unwrap();
    for (start, expected) in [
        (layout.trusted_advice_start, u64::from_le_bytes([29; 8])),
        (layout.untrusted_advice_start, u64::from_le_bytes([17; 8])),
    ] {
        for source_register in [6, 0] {
            let mut words = Vec::new();
            address(&mut words, 5, start);
            words.extend([
                asm::ld(6, 5, 0),
                asm::sd(5, source_register, 0),
                asm::ld(7, 5, 0),
                asm::jolt_success(),
            ]);
            let elf = build_elf64(&words, &[], StrtabOrder::GnuLd);
            let program = preprocess(&elf, config, DecodeMode::Strict).unwrap();
            let result = trace_source_into(
                elf,
                TraceInputs::new(Vec::new(), vec![17; 8], vec![29; 8], program.memory_config),
                DecodeMode::Strict,
                &program.bytecode,
                NonZeroUsize::new(3).unwrap(),
                Rows::default(),
            );
            if source_register == 0 {
                assert!(matches!(
                    result,
                    Err(SourceSinkError::Trace(SourceExecutionError::Source(
                        SourceTraceError::OutOfBounds { address, .. }
                    ))) if address == start
                ));
            } else {
                let reads: Vec<_> = result
                    .unwrap()
                    .trace
                    .rows
                    .iter()
                    .filter_map(|row| row.registers().rd)
                    .filter(|write| matches!(write.register, 6 | 7))
                    .map(|write| (write.register, write.post_value))
                    .collect();
                assert_eq!(reads, [(6, expected), (7, expected)]);
            }
        }
    }
}

#[test]
fn source_advice_rejects_oversized_streams_and_fifo_tape() {
    let elf = build_elf64(&[asm::jolt_success()], &[], StrtabOrder::GnuLd);
    let program = preprocess(&elf, memory(), DecodeMode::Strict).unwrap();
    for (input, untrusted, trusted, region) in [
        (vec![0; 9], Vec::new(), Vec::new(), "Input"),
        (Vec::new(), vec![0; 33], Vec::new(), "Untrusted advice"),
        (Vec::new(), Vec::new(), vec![0; 33], "Trusted advice"),
    ] {
        let error = trace_source_into(
            elf.clone(),
            TraceInputs::new(input, untrusted, trusted, program.memory_config),
            DecodeMode::Strict,
            &program.bytecode,
            NonZeroUsize::new(3).unwrap(),
            Rows::default(),
        );
        assert!(
            matches!(error, Err(SourceSinkError::Trace(SourceExecutionError::Trace(TraceError::MemoryLayout(
            MemoryLayoutError::IoTooLong { region: actual, .. }
        )))) if actual == region)
        );
    }
    let error = trace_source_into(
        elf.clone(),
        TraceInputs::new(Vec::new(), Vec::new(), Vec::new(), program.memory_config)
            .with_advice_tape(Some(vec![1])),
        DecodeMode::Strict,
        &program.bytecode,
        NonZeroUsize::new(3).unwrap(),
        Rows::default(),
    );
    assert!(matches!(
        error,
        Err(SourceSinkError::Trace(SourceExecutionError::Trace(
            TraceError::Backend(_)
        )))
    ));
    let invalid = MemoryConfig {
        max_trusted_advice_size: 24,
        ..program.memory_config
    };
    let error = trace_source_into(
        elf,
        TraceInputs::new(Vec::new(), Vec::new(), Vec::new(), invalid),
        DecodeMode::Strict,
        &program.bytecode,
        NonZeroUsize::new(3).unwrap(),
        Rows::default(),
    );
    assert!(matches!(
        error,
        Err(SourceSinkError::Trace(SourceExecutionError::Trace(
            TraceError::MemoryLayout(MemoryLayoutError::InvalidTrustedAdviceSize { size: 24 })
        )))
    ));
}

/// A push makes the result a sink error, so matching a trace error also checks
/// that the caller received no rows.
struct RejectChunks;

impl SourceChunkSink for RejectChunks {
    type Output = ();
    type Error = Error;

    fn push(&mut self, _: SourceChunk) -> Result<(), Self::Error> {
        Err(Error::other("unexpected source rows"))
    }

    fn finish(self, _: ExecutionDimensions) -> Result<(), Self::Error> {
        Ok(())
    }
}

#[test]
fn source_rejects_an_elf_larger_than_the_program_region() {
    let elf = build_elf64(&[asm::jolt_success(); 2], &[], StrtabOrder::GnuLd);
    let program = preprocess(&elf, memory(), DecodeMode::Strict).unwrap();
    for size in [4, 7] {
        let config = MemoryConfig {
            program_size: Some(size),
            ..program.memory_config
        };
        let result = trace_source_into(
            elf.clone(),
            TraceInputs::new(vec![], vec![], vec![], config),
            DecodeMode::Strict,
            &program.bytecode,
            NonZeroUsize::MIN,
            RejectChunks,
        );
        assert!(matches!(
            result,
            Err(SourceSinkError::Trace(SourceExecutionError::Trace(
                TraceError::Backend("decoded ELF exceeds the configured program region")
            )))
        ));
    }
}

#[test]
fn source_rejects_an_unrepresentable_streaming_window() {
    let elf = build_elf64(&[asm::jolt_success()], &[], StrtabOrder::GnuLd);
    let program = preprocess(&elf, memory(), DecodeMode::Strict).unwrap();
    let result = trace_source_into(
        elf,
        TraceInputs::new(vec![], vec![], vec![], program.memory_config),
        DecodeMode::Strict,
        &program.bytecode,
        NonZeroUsize::MAX,
        RejectChunks,
    );
    assert!(matches!(
        result,
        Err(SourceSinkError::Trace(SourceExecutionError::Trace(
            TraceError::Backend("cannot reserve source chunk rows")
        )))
    ));
}

#[test]
fn source_absent_advice_matches_the_legacy_trace() {
    for reserved in [0, 32] {
        let config = MemoryConfig {
            max_trusted_advice_size: reserved,
            max_untrusted_advice_size: reserved,
            ..memory()
        };
        let layout = MemoryLayout::try_new(&config).unwrap();
        let mut words = Vec::new();
        address(&mut words, 5, layout.input_start);
        words.extend([asm::ld(6, 5, 0), asm::jolt_success()]);
        let elf = build_elf64(&words, &[], StrtabOrder::GnuLd);
        let program = preprocess(&elf, config, DecodeMode::Strict).unwrap();
        let public = [0x5a; 8];
        let (legacy, second_words) =
            trace(&elf, &public, &program.memory_config, DecodeMode::Strict).unwrap();
        let current = trace_source_into(
            elf,
            TraceInputs::new(
                public.to_vec(),
                Vec::new(),
                Vec::new(),
                program.memory_config,
            ),
            DecodeMode::Strict,
            &program.bytecode,
            NonZeroUsize::new(3).unwrap(),
            Rows::default(),
        )
        .unwrap();
        assert_eq!(current.trace.rows, legacy.trace);
        assert_eq!(current.trace.second_words, second_words);
        assert_eq!(current.dimensions, legacy.dimensions);
        assert_eq!(current.device, legacy.device);
        assert_eq!(current.final_memory, legacy.final_memory);
        assert_eq!(current.advice_tape, legacy.advice_tape);
    }
}
