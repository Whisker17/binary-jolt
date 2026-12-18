use super::*;
use binary_jolt_arith::{BitsBuilder, BitsRow};
use binary_jolt_isa::SourceExecutionError;
use binary_jolt_prover::{
    key::StaticBytecode,
    plane::{IncrementalReplay, IncrementalReplayError},
};
use binary_jolt_trace::{adapt_into, trace_adapt_into, FactEmissionError, IncrementalError};
use std::convert::Infallible;
use std::io::{Error, ErrorKind};

#[test]
fn production_incremental_tracer_replays_canonical_rows_on_one_and_four_threads() {
    let fixture = Fixture::new(chunked_loop(&[asm::jolt_success()]));
    let elf = fixture.elf();
    let program = preprocess(&elf, fixture.config, fixture.mode).unwrap();
    let layout = Layout::new(
        program.bytecode.log_K(),
        10,
        program.bytecode.lowest_address(),
    )
    .unwrap();
    let bytecode = StaticBytecode::new(program.bytecode.clone()).unwrap();
    let source_rows = 5 + 3 * (48 << 12);
    for pool in pools() {
        pool.install(|| {
            let mut replay =
                IncrementalReplay::new(layout.clone(), bytecode.clone(), program.image.clone(), 20)
                    .unwrap();
            let mut emitted = 0;
            let mut submit = |offset, words: [u64; 6], _digits, bits: BitsRow| {
                assert_eq!(offset, emitted);
                emitted += 1;
                if offset == 5 {
                    assert_eq!(words, [0, DATA, 0, 0, ENTRY + 24, 0]);
                    let fact = CycleFacts {
                        bytecode_index: 5,
                        rs2_value: DATA,
                        ram_word_index: 516,
                        next_pc: ENTRY + 24,
                        ..CycleFacts::default()
                    };
                    assert_eq!(
                        bits,
                        BitsBuilder::new(&layout, &program.bytecode)
                            .unwrap()
                            .bits_row(&fact)
                            .unwrap()
                    );
                }
                let boundary = match offset {
                    131_071 => Some([152_919, 0, 0, 0, ENTRY + 20, 0]),
                    131_072 => Some([0, DATA, 0, 0, ENTRY + 24, 0]),
                    262_143 => Some([109_229, 0, 109_229, 0, ENTRY + 28, 1]),
                    262_144 => Some([109_228, 0, 0, 0, ENTRY + 20, 0]),
                    524_287 => Some([21_847, 0, 0, 0, ENTRY + 20, 0]),
                    524_288 => Some([0, DATA, 0, 0, ENTRY + 24, 0]),
                    _ => None,
                };
                if let Some(expected) = boundary {
                    assert_eq!(words, expected);
                }
                if offset >= source_rows {
                    assert_eq!(words, [0, 0, 0, 0, ENTRY + 32, 0]);
                }
                Ok::<_, Infallible>(())
            };
            let output = trace_adapt_into(
                &elf,
                &[],
                &program.memory_config,
                fixture.mode,
                &program.bytecode,
                &program.image,
                program.entry_pc,
                |fact| {
                    replay.push(fact, &mut submit).map_err(|error| match error {
                        IncrementalReplayError::Replay(_) => {
                            FactEmissionError::Semantic(Error::other(error))
                        }
                        _ => FactEmissionError::Destination(Error::other(error)),
                    })
                },
            )
            .unwrap();
            assert_eq!(output.trace.source_rows, source_rows);
            assert_eq!(output.trace.padded_rows, 1 << 20);
            assert_eq!(output.trace.log_K_ram, 10);
            assert_eq!(output.trace.final_pc, ENTRY + 32);
            let witness = replay.finish(output.trace.final_pc, &mut submit).unwrap();
            assert_eq!(emitted, 1 << 20);
            assert_eq!(witness.cycle_count(), 1 << 20);
            assert_eq!(witness.final_ram()[516], 0);
            assert_eq!(witness.variant_cycles().iter().sum::<u64>(), 1 << 20);
            assert_eq!(witness.variant_cycles()[Variant::LD.index()], 48 << 12);
            assert_eq!(
                witness.variant_cycles()
                    [layout.configuration().selector(Variant::SUCCESS).unwrap()],
                ((1_usize << 20) - source_rows) as u64
            );
        });
    }
}

#[test]
fn production_incremental_trace_fault_wins_deferred_semantics_but_not_resource_failure() {
    let fixture = Fixture::new(chunked_loop(&[asm::ecall(), asm::jolt_success()]));
    let elf = fixture.elf();
    let program = preprocess(&elf, fixture.config, fixture.mode).unwrap();
    for pool in pools() {
        let mut calls = 0;
        let output = pool.install(|| {
            trace_adapt_into(
                &elf,
                &[],
                &program.memory_config,
                fixture.mode,
                &program.bytecode,
                &program.image,
                program.entry_pc,
                |_| {
                    calls += 1;
                    Err(FactEmissionError::Semantic(Error::other(
                        "deferred operand failure",
                    )))
                },
            )
        });
        assert!(
            matches!(output, Err(IncrementalError::Adapter(AdapterError::Trace(SourceExecutionError::Source(
            SourceTraceError::UnsupportedInstruction {pc, kind:Kind::ECALL})))) if pc == ENTRY+32)
        );
        assert_eq!(calls, 1);
        let mut calls = 0;
        let output = pool.install(|| {
            trace_adapt_into(
                &elf,
                &[],
                &program.memory_config,
                fixture.mode,
                &program.bytecode,
                &program.image,
                program.entry_pc,
                |_| {
                    calls += 1;
                    Err(FactEmissionError::Destination(Error::new(
                        ErrorKind::OutOfMemory,
                        "pinned slot",
                    )))
                },
            )
        });
        assert!(
            matches!(output, Err(IncrementalError::Consumer(error)) if error.kind() == ErrorKind::OutOfMemory)
        );
        assert_eq!(calls, 1);
    }
    let clean = Fixture::new(vec![asm::jolt_success()]);
    let elf = clean.elf();
    let program = preprocess(&elf, clean.config, clean.mode).unwrap();
    assert!(
        matches!(trace_adapt_into(&elf, &[], &program.memory_config, clean.mode,
        &program.bytecode, &program.image, program.entry_pc, |_| Err(FactEmissionError::Semantic(Error::other("earliest")))),
        Err(IncrementalError::Consumer(error)) if error.to_string() == "earliest")
    );
}

#[test]
fn incremental_adapter_rejects_a_missing_stall_before_emitting_padding() {
    let prepared = Fixture::new(vec![
        asm::auipc(1, 0),
        asm::addi(1, 1, 8),
        asm::jalr(1, 1, 0),
        asm::jolt_success(),
    ])
    .prepare();
    let mut delivered = 0;
    let result = adapt_into(
        prepared.preprocessing.statics().bytecode.bytecode(),
        &prepared.preprocessing.image(),
        &prepared.output.device.memory_layout,
        ENTRY,
        &prepared.output.trace.as_slice()[..3],
        |_| {
            delivered += 1;
            Ok::<_, FactEmissionError<Infallible>>(())
        },
    );
    assert!(
        matches!(result, Err(IncrementalError::Adapter(AdapterError::NoStall { cycle: 3, pc })) if pc == ENTRY + 8)
    );
    assert_eq!(delivered, 3);
}
