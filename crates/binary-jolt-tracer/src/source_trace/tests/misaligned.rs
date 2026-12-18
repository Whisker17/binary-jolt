use crate::source_trace::CallRecords;
use binary_jolt_isa::SecondWord;
use common::constants::STACK_CANARY_SIZE;

use super::*;
use crate::source_trace::RowSink;

const INITIAL: [u8; 16] = [
    0x10, 0x92, 0x34, 0xb6, 0x58, 0xda, 0x7c, 0xfe, 0x81, 0x23, 0xc5, 0x67, 0xe9, 0x4b, 0xad, 0x0f,
];
const STORED: u64 = 0x8765_4321_fedc_ba98;

#[test]
fn source_memory_pairs_preserve_bytes_at_ram_boundaries() {
    let forms = [
        (false, 0, 1, true, 6),
        (false, 4, 1, false, 6),
        (false, 1, 2, true, 6),
        (false, 5, 2, false, 6),
        (false, 2, 4, true, 6),
        (false, 6, 4, false, 6),
        (false, 3, 8, false, 6),
        (false, 4, 1, false, 0),
        (false, 5, 2, false, 0),
        (false, 6, 4, false, 0),
        (false, 3, 8, false, 0),
        (true, 0, 1, false, 6),
        (true, 1, 2, false, 6),
        (true, 2, 4, false, 6),
        (true, 3, 8, false, 6),
    ];
    for high in [false, true] {
        for (store, funct3, width, signed, rd) in forms {
            for offset in 0..8 {
                let mut fixture = Fixture::new();
                fixture.words = vec![
                    if store {
                        s(funct3, 5, 6, offset as i32)
                    } else {
                        i(0x03, funct3, rd, 5, offset as i32)
                    },
                    HALT,
                ];
                let program = fixture.program();
                let mut execution =
                    SourceExecution::new(&program, fixture.inputs, DecodeMode::Strict).unwrap();
                let cpu = &mut execution.cpu;
                let layout = &cpu.ram.jolt_device.memory_layout;
                let address = if high {
                    layout.heap_end - 16
                } else {
                    layout.stack_end + STACK_CANARY_SIZE
                };
                cpu.ram.source_misaligned_accesses = true;
                cpu.ram.store_doubleword_raw(
                    address,
                    u64::from_le_bytes(INITIAL[..8].try_into().unwrap()),
                );
                cpu.ram.store_doubleword_raw(
                    address + 8,
                    u64::from_le_bytes(INITIAL[8..].try_into().unwrap()),
                );
                cpu.write_register(5, address as i64);
                cpu.write_register(6, STORED as i64);
                let mut rows = Vec::new();
                let mut second_words = Vec::new();
                execution
                    .program
                    .run_steps(
                        cpu,
                        &mut execution.dimensions,
                        RowSink::WithSecondWords {
                            rows: &mut rows,
                            second_words: &mut second_words,
                            calls: &mut CallRecords::default(),
                        },
                        Some(1),
                    )
                    .unwrap();
                assert_eq!(rows.len(), 1);
                let row = rows[0];
                let mut expected = INITIAL;
                if store {
                    expected[offset..offset + width]
                        .copy_from_slice(&STORED.to_le_bytes()[..width]);
                } else {
                    let mut loaded = [0; 8];
                    loaded[..width].copy_from_slice(&INITIAL[offset..offset + width]);
                    if signed && loaded[width - 1] & 0x80 != 0 {
                        loaded[width..].fill(0xff);
                    }
                    assert_eq!(
                        row.rd_post_value(),
                        if rd == 0 {
                            0
                        } else {
                            u64::from_le_bytes(loaded)
                        }
                    );
                }
                assert_eq!(row.ram_address(), address);
                assert_eq!(
                    row.ram_pre_value(),
                    u64::from_le_bytes(INITIAL[..8].try_into().unwrap())
                );
                assert_eq!(
                    row.ram_post_value(),
                    u64::from_le_bytes(expected[..8].try_into().unwrap())
                );
                let expected_second = (offset + width > 8).then_some(SecondWord {
                    row: 0,
                    pre_value: u64::from_le_bytes(INITIAL[8..].try_into().unwrap()),
                    post_value: u64::from_le_bytes(expected[8..].try_into().unwrap()),
                });
                assert_eq!(
                    second_words,
                    expected_second.into_iter().collect::<Vec<_>>()
                );
                assert_eq!(
                    cpu.ram.load_doubleword_raw(address),
                    u64::from_le_bytes(expected[..8].try_into().unwrap())
                );
                assert_eq!(
                    cpu.ram.load_doubleword_raw(address + 8),
                    u64::from_le_bytes(expected[8..].try_into().unwrap())
                );
                assert_eq!(cpu.read_register(0), 0);
            }
        }
    }
}

#[test]
fn source_straddles_past_ram_fail_before_store() {
    for store in [false, true] {
        for (funct3, width) in [(1, 2), (2, 4), (3, 8)] {
            let mut fixture = Fixture::new();
            let address = fixture.layout().heap_end - 1;
            fixture.address(5, address);
            fixture.words.push(if store {
                s(funct3, 5, 0, 0)
            } else {
                i(0x03, funct3, 0, 5, 0)
            });
            let program = fixture.program();
            let error = SourceTracerBackend::default()
                .with_misaligned_accesses(true)
                .trace_with_second_words(&program, fixture.inputs.clone())
                .unwrap_err();
            assert!(
                matches!(error, SourceExecutionError::Source(SourceTraceError::OutOfBounds { address: actual, .. }) if actual == address)
            );
            let error = SourceTracerBackend::default()
                .trace_with_second_words(&program, fixture.inputs)
                .unwrap_err();
            assert!(
                matches!(error, SourceExecutionError::Source(SourceTraceError::MisalignedAccess { width: actual, .. }) if actual == width)
            );
        }
    }
}

#[test]
fn source_second_words_follow_absolute_rows_in_parallel_chunks() {
    let mut fixture = Fixture::new();
    let address = fixture.layout().stack_end + STACK_CANARY_SIZE;
    fixture.address(5, address);
    fixture.addi(6, 0, 0, 0, -1, u64::MAX);
    for _ in 0..5 {
        fixture.words.extend([s(3, 5, 6, 1), i(0x03, 3, 7, 5, 1)]);
    }
    fixture.words.push(HALT);
    let program = fixture.program();
    for pool in TRACE_POOLS.iter() {
        let (output, second_words) = pool.install(|| {
            SourceTracerBackend::with_chunk_size(0, 3)
                .with_misaligned_accesses(true)
                .trace_with_second_words(&program, fixture.inputs.clone())
                .unwrap()
        });
        assert_eq!(second_words.len(), 10);
        for (index, word) in second_words.iter().enumerate() {
            assert_eq!(word.row, (5 + index) as u64);
            assert_eq!(word.pre_value, if index == 0 { 0 } else { 0xff });
            assert_eq!(word.post_value, 0xff);
            if index % 2 == 1 {
                assert_eq!(output.trace[word.row as usize].rd_post_value(), u64::MAX);
            }
        }
    }
}

#[test]
fn source_straddling_load_below_io_is_out_of_bounds() {
    let mut fixture = Fixture::new();
    let address = 0x101f;
    fixture.address(5, address);
    let pc = fixture.pc();
    fixture.words.extend([i(0x03, 1, 6, 5, 0), HALT]);
    let result = SourceTracerBackend::default()
        .with_misaligned_accesses(true)
        .trace_with_second_words(&fixture.program(), fixture.inputs);
    assert!(matches!(
        result,
        Err(SourceExecutionError::Source(error)) if error == SourceTraceError::OutOfBounds { pc, address }
    ));
}
