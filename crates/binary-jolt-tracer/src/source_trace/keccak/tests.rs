use binary_jolt_arith::{records::KeccakRecord, Addon, KeccakCall};
use binary_jolt_isa::{PortCall, PortWords};
use common::jolt_device::MemoryConfig;
use std::cell::Cell;

use super::*;
use tracer::emulator::elf_analyzer::test_elf::{build_elf64, StrtabOrder};

#[expect(
    dead_code,
    reason = "the shared ISA encoder serves other instruction suites"
)]
#[path = "../../../../binary-jolt-arith/tests/suite/common/asm.rs"]
mod asm;

const ENTRY: u64 = 0x8000_0000;
fn profile() -> Profile {
    Configuration::RV64I.with(Addon::Xkeccak).source_profile()
}

#[test]
fn published_zero_permutation() {
    // XKCP KeccakF-1600-IntermediateValues, zero-input permutation.
    let expected_output = [
        0xf1258f7940e1dde7,
        0x84d5ccf933c0478a,
        0xd598261ea65aa9ee,
        0xbd1547306f80494d,
        0x8b284e056253d057,
        0xff97a42d7f8e6fd4,
        0x90fee5a0a44647c4,
        0x8c5bda0cd6192e76,
        0xad30a6f71b19059c,
        0x30935ab7d08ffc64,
        0xeb5aa93f2317d635,
        0xa9a6e6260d712103,
        0x81a57c16dbcf555f,
        0x43b831cd0347c826,
        0x01f22f1a11a5569f,
        0x05e5635a21d9ae61,
        0x64befef28cc970f2,
        0x613670957bc46611,
        0xb87c5a554fd00ecb,
        0x8c3ee88a1ccf32c8,
        0x940c7922ae3a2614,
        0x1841f924a2c509e4,
        0x16f53526e70465c2,
        0x75f644e97f30a13b,
        0xeaf1ff7b5ceca249,
    ];
    let output = KeccakRecord::port_output(
        KeccakCall::KeccakF,
        &[PortWords {
            first_address: ENTRY,
            pre_words: vec![0; 25],
            xor_deltas: None,
        }],
    );
    assert_eq!(&output[..25], &expected_output);
    assert_eq!(&output[25..], &[0; 7]);
}

#[test]
fn record_api_refuses_unregistered_calls_and_accepts_empty_call_set() {
    let config = MemoryConfig {
        program_size: Some(0x1000),
        heap_size: 0x4000,
        stack_size: 0x1000,
        max_input_size: 8,
        max_output_size: 0x1000,
        max_trusted_advice_size: 8,
        max_untrusted_advice_size: 8,
    };
    let inputs = TraceInputs::new(vec![], vec![], vec![], config);
    let program = JoltProgram::from_elf_bytes_with_profile(
        build_elf64(&[asm::jolt_success()], &[], StrtabOrder::GnuLd),
        profile().base_isa(),
    );
    let output = SourceTracerBackend::default()
        .with_profile(profile())
        .trace_keccak(&program, inputs.clone())
        .unwrap();
    assert!(output.trace.rows.is_empty());
    assert!(output.trace.ports.is_empty());
    assert_eq!(output.trace.records, Some(ExecutionRecords::default()));
    let flavour = KeccakCall::KeccakF;
    let program = JoltProgram::from_elf_bytes_with_profile(
        build_elf64(
            &[flavour.word(), asm::jolt_success()],
            &[],
            StrtabOrder::GnuLd,
        ),
        profile().base_isa(),
    );
    assert!(matches!(
        SourceTracerBackend::default()
            .with_profile(profile())
            .trace_keccak(&program, inputs.clone()),
        Err(SourceExecutionError::Source(
            SourceTraceError::UnsupportedInstruction { .. }
        ))
    ));
    assert!(matches!(
        SourceTracerBackend::default()
            .with_profile(profile())
            .trace(&program, inputs),
        Err(SourceExecutionError::Source(
            SourceTraceError::UnsupportedInstruction { .. }
        ))
    ));
}

#[test]
fn fallible_observer_stops_at_row_budget_before_later_keccak_calls() {
    let flavour = KeccakCall::KeccakF;
    let program = JoltProgram::from_elf_bytes_with_profile(
        build_elf64(
            &[
                asm::addi(10, 0, 1),
                asm::slli(10, 10, 31),
                asm::addi(10, 10, 1024),
                flavour.word(),
                flavour.word(),
                flavour.word(),
                asm::jolt_success(),
            ],
            &[],
            StrtabOrder::GnuLd,
        ),
        profile().base_isa(),
    );
    let config = MemoryConfig {
        program_size: Some(0x1000),
        heap_size: 0x4000,
        stack_size: 0x1000,
        max_input_size: 8,
        max_output_size: 0x1000,
        max_trusted_advice_size: 8,
        max_untrusted_advice_size: 8,
    };
    let inputs = TraceInputs::new(vec![], vec![], vec![], config);
    let backend = SourceTracerBackend {
        port_calls: Some(
            (0..3)
                .map(|call| (ENTRY + 12 + 4 * call, MemoryCall::Keccak(flavour)))
                .collect(),
        ),
        ..SourceTracerBackend::default().with_profile(profile())
    };
    let limit = 4;
    let mut visited = 0;
    let mut delivered = 0;
    let result = backend.try_execute_keccak_observed_with_ports(
        &program,
        inputs,
        |cycle, _, _| {
            assert_eq!(cycle, visited);
            visited += 1;
            if cycle == limit {
                Err(SourceExecutionError::Trace(TraceError::Backend(
                    "test row budget exhausted",
                )))
            } else {
                Ok(())
            }
        },
        |_| delivered += 1,
    );
    assert!(matches!(
        result,
        Err(SourceExecutionError::Trace(TraceError::Backend(
            "test row budget exhausted"
        )))
    ));
    assert_eq!(visited, limit + 1);
    assert_eq!(delivered, 1);
}

// keep: (a) the observer delivers port records in source order before the next row
#[test]
fn keccak_observer_streams_port_records_in_source_order() {
    let flavour = KeccakCall::KeccakF;
    let program = JoltProgram::from_elf_bytes_with_profile(
        build_elf64(
            &[
                asm::addi(10, 0, 1),
                asm::slli(10, 10, 31),
                asm::addi(10, 10, 1024),
                flavour.word(),
                asm::addi(5, 0, 7),
                flavour.word(),
                asm::jolt_success(),
            ],
            &[],
            StrtabOrder::GnuLd,
        ),
        profile().base_isa(),
    );
    let config = MemoryConfig {
        program_size: Some(0x1000),
        heap_size: 0x1000,
        stack_size: 0x1000,
        max_input_size: 0,
        max_output_size: 0,
        max_trusted_advice_size: 0,
        max_untrusted_advice_size: 0,
    };
    let backend = SourceTracerBackend {
        port_calls: Some(vec![
            (ENTRY + 12, MemoryCall::Keccak(flavour)),
            (ENTRY + 20, MemoryCall::Keccak(flavour)),
        ]),
        ..SourceTracerBackend::default().with_profile(profile())
    };
    let next = Cell::new(0);
    let mut cycles = Vec::new();
    let observed: TraceOutput<()> = backend
        .try_execute_keccak_observed_with_ports(
            &program,
            TraceInputs::new(vec![], vec![], vec![], config),
            |cycle, _, _| {
                assert_eq!(cycle, next.get());
                next.set(cycle + 1);
                Ok(())
            },
            |record| {
                assert_eq!(next.get(), record.cycle + 1);
                assert_eq!(record.call, PortCall::Keccak(flavour));
                assert_eq!(record.ports[0].first_address, ENTRY + 1024);
                cycles.push(record.cycle);
            },
        )
        .unwrap();
    assert_eq!(cycles, [3, 5], "port records in source order");
    assert_eq!(observed.dimensions.trace_length, 6);
}

#[cfg(feature = "trace-timing")]
#[test]
fn bounded_observer_preserves_rows_second_words_records_and_final_state() {
    let compiled = include_bytes!("../../../../binary-jolt-trace/tests/fixtures/keccak.elf");
    let straddling = build_elf64(
        &[
            asm::addi(10, 0, 1),
            asm::slli(10, 10, 31),
            asm::addi(10, 10, 1024),
            asm::sd(10, 0, 7),
            KeccakCall::KeccakF.word(),
            asm::jolt_success(),
        ],
        &[],
        StrtabOrder::GnuLd,
    );
    for (elf, straddle) in [(compiled.as_slice(), false), (straddling.as_slice(), true)] {
        let mut configuration = Configuration::RV64I.with(Addon::Xkeccak);
        if straddle {
            configuration = configuration.with(Addon::Zicclsm);
        }
        let prepared = binary_jolt_trace::preprocess_with_configuration(
            elf,
            MemoryConfig {
                max_input_size: 8,
                max_output_size: 8,
                max_trusted_advice_size: 0,
                max_untrusted_advice_size: 0,
                stack_size: 65536,
                heap_size: 4096,
                program_size: None,
            },
            DecodeMode::Strict,
            configuration,
        )
        .unwrap();
        let backend = SourceTracerBackend::for_bytecode(&prepared.bytecode, DecodeMode::Strict);
        let program = JoltProgram::from_elf_bytes_with_profile(
            elf.to_vec(),
            configuration.source_profile().base_isa(),
        );
        let inputs = TraceInputs::new(
            7_u64.to_le_bytes().to_vec(),
            vec![],
            vec![],
            prepared.memory_config,
        );
        let expected = backend.trace_keccak(&program, inputs.clone()).unwrap();
        let mut rows = Vec::new();
        let mut seconds = Vec::new();
        let mut calls = Vec::new();
        let next = Cell::new(0);
        // Capacity overflow would fail immediately if observation inherited
        // the collecting path's full-trace capacity hint.
        let observed = SourceTracerBackend {
            row_capacity: usize::MAX,
            ..backend
        }
        .try_execute_keccak_observed_with_ports(
            &program,
            inputs,
            |cycle, row, second| {
                assert_eq!(cycle, next.get());
                next.set(cycle + 1);
                rows.push(row);
                if let Some(second) = second {
                    seconds.push(second);
                }
                Ok(())
            },
            |record| calls.push(record),
        )
        .unwrap();
        assert_eq!(rows, expected.trace.rows);
        assert_eq!(seconds, expected.trace.second_words);
        assert_eq!(!seconds.is_empty(), straddle);
        assert_eq!(calls, expected.trace.ports);
        assert_eq!(observed.dimensions, expected.dimensions);
        assert_eq!(observed.device, expected.device);
        assert_eq!(observed.final_memory, expected.final_memory);
        assert_eq!(observed.advice_tape, expected.advice_tape);
    }
}
