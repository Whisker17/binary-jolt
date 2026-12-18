use super::*;
use crate::source_trace::ram::{AccessWidth, RamWords};
use crate::source_trace::segment::{RecordDomains, SegmentError};
use binary_jolt_arith::family::capacity::RecordType;
use binary_jolt_isa::SecondWord;
use common::protected_words::ProtectedWords;

#[test]
fn advised_stores_preserve_protected_words_and_reject_changes() {
    let mut fixture = Fixture::new();
    fixture.words = vec![s(3, 5, 6, 0), HALT];
    fixture.inputs.inputs = DATA.to_le_bytes().to_vec();
    fixture.inputs.trusted_advice = DATA.to_le_bytes().to_vec();
    fixture.inputs.untrusted_advice = DATA.to_le_bytes().to_vec();
    let memory = fixture.layout();
    let mask = ProtectedWords::new(&memory, ENTRY, 2, memory.max_ram_k().unwrap() as u64).unwrap();
    for address in [
        memory.input_start,
        memory.trusted_advice_start,
        memory.untrusted_advice_start,
        ENTRY,
        memory.stack_end,
    ] {
        let mut execution = SourceExecution::new(
            &fixture.program(),
            fixture.inputs.clone(),
            DecodeMode::Strict,
        )
        .unwrap();
        let cpu = &mut execution.cpu;
        cpu.ram.source_protected_words = Some(mask.clone());
        let before = cpu
            .ram
            .load_observed_with_second_word(address, AccessWidth::Doubleword, None)
            .0;
        cpu.write_register(5, address as i64);
        cpu.write_register(6, before as i64);
        let mut rows = Vec::new();
        execution.step(&mut rows).unwrap();
        assert_eq!(rows[0].ram_access(), write(address, before, before));
        let cpu = &mut execution.cpu;
        let device = cpu.ram.jolt_device.clone();
        cpu.update_pc(ENTRY);
        cpu.write_register(6, (before ^ 1) as i64);
        let error = execution.step(&mut rows).unwrap_err();
        let cpu = &mut execution.cpu;
        assert_eq!(rows.len(), 1);
        assert_eq!(error, SourceTraceError::OutOfBounds { pc: ENTRY, address });
        assert_eq!(
            cpu.ram
                .load_observed_with_second_word(address, AccessWidth::Doubleword, None)
                .0,
            before
        );
        assert_eq!(cpu.ram.jolt_device, device);
    }
}

#[test]
fn advised_straddling_store_checks_the_second_word_before_mutation() {
    let mut fixture = Fixture::new();
    fixture.words = vec![s(3, 5, 6, 0), HALT];
    let memory = fixture.layout();
    let mut execution =
        SourceExecution::new(&fixture.program(), fixture.inputs, DecodeMode::Strict).unwrap();
    let cpu = &mut execution.cpu;
    cpu.ram.source_misaligned_accesses = true;
    cpu.ram.source_protected_words =
        Some(ProtectedWords::new(&memory, ENTRY, 2, memory.max_ram_k().unwrap() as u64).unwrap());
    let address = memory.stack_end - 1;
    let first = cpu.ram.load_doubleword_raw(address & !7);
    let second = cpu.ram.load_doubleword_raw(memory.stack_end);
    cpu.write_register(5, address as i64);
    cpu.write_register(6, 0x101);
    let mut rows = Vec::new();
    let error = execution.step(&mut rows).unwrap_err();
    let cpu = &mut execution.cpu;
    assert!(rows.is_empty());
    assert_eq!(error, SourceTraceError::OutOfBounds { pc: ENTRY, address });
    assert_eq!(cpu.ram.load_doubleword_raw(address & !7), first);
    assert_eq!(cpu.ram.load_doubleword_raw(memory.stack_end), second);
}

// keep: (b) a straddling store updates both the I/O gap and the first RAM word
#[test]
fn gap_to_ram_store_writes_each_byte_to_its_region() {
    let mut f = Fixture::new();
    f.text_sections = Some(TextSections {
        first_address: ENTRY + 8,
        split: 5,
        second_address: ENTRY + 28,
    });
    f.address(5, ENTRY - 1);
    f.addi(6, 0, 0, 0, 0x271, 0x271);
    f.words.extend([s(1, 5, 6, 0), HALT]);
    let program = f.program();
    for pool in TRACE_POOLS.iter() {
        let (output, second_words) = pool.install(|| {
            SourceTracerBackend::with_chunk_size(0, TEST_CHUNK)
                .with_misaligned_accesses(true)
                .trace_with_second_words(&program, f.inputs.clone())
                .unwrap()
        });
        assert_eq!(
            output.trace.last().unwrap().ram_access(),
            write(ENTRY - 8, 0, 0x71 << 56)
        );
        assert_eq!(
            second_words,
            [SecondWord {
                row: 5,
                pre_value: 0,
                post_value: 2,
            }]
        );
        let memory = output.final_memory.unwrap().bytes;
        assert!(memory.contains(&(ENTRY - 1, 0x71)));
        assert!(memory.contains(&(ENTRY, 2)));
        assert!(output.device.outputs.is_empty());
    }
}

#[test]
fn loads() {
    let cases: &[(u32, &[u64])] = &[
        (
            0,
            &[
                0xffff_ffff_ffff_ff81,
                0xffff_ffff_ffff_ff92,
                0xffff_ffff_ffff_ffa3,
                0xffff_ffff_ffff_ffb4,
                0xffff_ffff_ffff_ffc5,
                0xffff_ffff_ffff_ffd6,
                0xffff_ffff_ffff_ffe7,
                0xffff_ffff_ffff_fff8,
            ],
        ),
        (4, &[0x81, 0x92, 0xa3, 0xb4, 0xc5, 0xd6, 0xe7, 0xf8]),
        (
            1,
            &[
                0xffff_ffff_ffff_9281,
                0xffff_ffff_ffff_b4a3,
                0xffff_ffff_ffff_d6c5,
                0xffff_ffff_ffff_f8e7,
            ],
        ),
        (5, &[0x9281, 0xb4a3, 0xd6c5, 0xf8e7]),
        (2, &[0xffff_ffff_b4a3_9281, 0xffff_ffff_f8e7_d6c5]),
        (6, &[0xb4a3_9281, 0xf8e7_d6c5]),
        (3, &[DATA]),
    ];
    for &(funct3, values) in cases {
        let width = 8 / values.len();
        for (offset, &value) in values.iter().enumerate() {
            let mut f = Fixture::new();
            f.inputs.inputs = DATA.to_le_bytes().to_vec();
            let base = f.layout().input_start;
            f.address(5, base);
            f.emit(
                i(0x03, funct3, 6, 5, (offset * width) as i32),
                registers(Some((5, base)), None, Some((6, 0, value))),
                read(base, DATA),
            );
            f.halt();
            f.complete();
        }
        let mut f = Fixture::new();
        f.inputs.inputs = DATA.to_le_bytes().to_vec();
        let base = f.layout().input_start;
        f.address(5, base);
        f.emit(
            i(0x03, funct3, 0, 5, 0),
            registers(Some((5, base)), None, Some((0, 0, 0))),
            read(base, DATA),
        );
        f.halt();
        f.complete();
    }
    for (funct3, post) in [(0, 0xffff_ffff_ffff_ff81), (3, 0xf8e7_d6c5_b4a3_9281)] {
        let (mut f, base) = initialized_heap();
        assert_eq!(base, 0x8000_4070);
        f.emit(
            i(0x03, funct3, 5, 5, 0),
            registers(Some((5, 0x8000_4070)), None, Some((5, 0x8000_4070, post))),
            read(0x8000_4070, 0xf8e7_d6c5_b4a3_9281),
        );
        f.halt();
        f.complete();
    }
}

fn initialized_heap() -> (Fixture, u64) {
    let mut f = Fixture::new();
    f.inputs.inputs = DATA.to_le_bytes().to_vec();
    let layout = f.layout();
    let base = layout.heap_end - 16;
    f.address(5, base);
    f.address(6, layout.input_start);
    f.emit(
        i(0x03, 3, 7, 6, 0),
        registers(Some((6, layout.input_start)), None, Some((7, 0, DATA))),
        read(layout.input_start, DATA),
    );
    f.emit(
        s(3, 5, 7, 0),
        registers(Some((5, base)), Some((7, DATA)), None),
        write(base, 0, DATA),
    );
    f.addi(8, 0, 0, 0, -1, u64::MAX);
    (f, base)
}

#[test]
fn stores() {
    let cases: &[(u32, &[u64])] = &[
        (
            0,
            &[
                0xf8e7_d6c5_b4a3_92ff,
                0xf8e7_d6c5_b4a3_ff81,
                0xf8e7_d6c5_b4ff_9281,
                0xf8e7_d6c5_ffa3_9281,
                0xf8e7_d6ff_b4a3_9281,
                0xf8e7_ffc5_b4a3_9281,
                0xf8ff_d6c5_b4a3_9281,
                0xffe7_d6c5_b4a3_9281,
            ],
        ),
        (
            1,
            &[
                0xf8e7_d6c5_b4a3_ffff,
                0xf8e7_d6c5_ffff_9281,
                0xf8e7_ffff_b4a3_9281,
                0xffff_d6c5_b4a3_9281,
            ],
        ),
        (2, &[0xf8e7_d6c5_ffff_ffff, 0xffff_ffff_b4a3_9281]),
        (3, &[u64::MAX]),
    ];
    for &(funct3, posts) in cases {
        let width = 8 / posts.len();
        for (offset, &post) in posts.iter().enumerate() {
            let (mut f, base) = initialized_heap();
            f.emit(
                s(funct3, 5, 8, (offset * width) as i32),
                registers(Some((5, base)), Some((8, u64::MAX)), None),
                write(base, DATA, post),
            );
            f.halt();
            f.complete();
        }
    }
    let (mut f, base) = initialized_heap();
    f.emit(
        s(0, 5, 8, 1),
        registers(Some((5, base)), Some((8, u64::MAX)), None),
        write(base, DATA, 0xf8e7_d6c5_b4a3_ff81),
    );
    f.emit(
        s(1, 5, 8, 0),
        registers(Some((5, base)), Some((8, u64::MAX)), None),
        write(base, 0xf8e7_d6c5_b4a3_ff81, 0xf8e7_d6c5_b4a3_ffff),
    );
    f.halt();
    f.complete();
    for (funct3, offset, post) in [(0, 1, 0xf8e7_d6c5_b4a3_7081), (3, 0, 0x0000_0000_8000_4070)] {
        let (mut f, base) = initialized_heap();
        assert_eq!(base, 0x8000_4070);
        f.emit(
            s(funct3, 5, 5, offset),
            registers(Some((5, 0x8000_4070)), Some((5, 0x8000_4070)), None),
            write(0x8000_4070, 0xf8e7_d6c5_b4a3_9281, post),
        );
        f.halt();
        f.complete();
    }
}

#[test]
fn end_of_ram() {
    for (funct3, width) in [(0, 1), (4, 1), (1, 2), (5, 2), (2, 4), (6, 4), (3, 8)] {
        for rd in [6, 0] {
            let mut f = Fixture::new();
            let address = f.layout().heap_end - width;
            f.address(5, address);
            f.emit(
                i(0x03, funct3, rd, 5, 0),
                registers(Some((5, address)), None, Some((rd, 0, 0))),
                read(address & !7, 0),
            );
            f.halt();
            f.complete();
        }
    }
    for (funct3, width, post) in [
        (0, 1, 0x0100_0000_0000_0000),
        (1, 2, 0x0001_0000_0000_0000),
        (2, 4, 0x0000_0001_0000_0000),
        (3, 8, 1),
    ] {
        let mut f = Fixture::new();
        let address = f.layout().heap_end - width;
        f.address(5, address);
        f.addi(6, 0, 0, 0, 1, 1);
        f.emit(
            s(funct3, 5, 6, 0),
            registers(Some((5, address)), Some((6, 1)), None),
            write(address & !7, 0, post),
        );
        f.halt();
        f.complete();
    }
}

#[test]
fn ram_bounds_include_load_and_store() {
    let mut f = Fixture::new();
    let store_address = f.layout().heap_end - 24;
    let load_address = f.layout().heap_end - 8;
    f.address(5, store_address);
    f.emit(
        i(0x03, 3, 6, 5, 16),
        registers(Some((5, store_address)), None, Some((6, 0, 0))),
        read(load_address, 0),
    );
    f.addi(7, 0, 0, 0, 1, 1);
    f.emit(
        s(3, 5, 7, 0),
        registers(Some((5, store_address)), Some((7, 1)), None),
        write(store_address, 0, 1),
    );
    f.halt();
    let output = f.complete();
    assert_eq!(
        output.dimensions.ram_bounds.min().unwrap().get(),
        store_address
    );
    assert_eq!(
        output.dimensions.ram_bounds.max().unwrap().get(),
        load_address
    );
}

#[test]
fn misalignment() {
    for (opcode, funct3, width) in [
        (0x03, 1, 2),
        (0x03, 5, 2),
        (0x03, 2, 4),
        (0x03, 6, 4),
        (0x03, 3, 8),
        (0x23, 1, 2),
        (0x23, 2, 4),
        (0x23, 3, 8),
    ] {
        for offset in (1..8).filter(|offset| offset % width != 0) {
            let mut f = Fixture::new();
            let address = f.layout().heap_end - 16;
            f.address(5, address);
            let pc = f.pc();
            f.words.push(if opcode == 0x03 {
                i(opcode, funct3, 6, 5, offset)
            } else {
                s(funct3, 5, 6, offset)
            });
            f.halt();
            f.error(SourceTraceError::MisalignedAccess {
                pc,
                address: address + offset as u64,
                width: width as u8,
            });
        }
    }
}

#[test]
fn out_of_bounds_memory_access() {
    let layout = Fixture::new().layout();
    for mode in [DecodeMode::Strict, DecodeMode::DataHoles] {
        for (address, store) in [
            (layout.heap_end, false),
            (layout.heap_end, true),
            (layout.stack_end, true),
            (layout.input_start, true),
            (layout.trusted_advice_start, true),
            (layout.untrusted_advice_start, true),
            (0, true),
        ] {
            let mut f = Fixture::new();
            f.decode_mode = mode;
            f.address(5, address);
            let pc = f.pc();
            f.words.push(if store {
                s(0, 5, 0, 0)
            } else {
                i(0x03, 0, 0, 5, 0)
            });
            f.words.push(HALT);
            f.error(SourceTraceError::OutOfBounds { pc, address });
        }
    }
    let mut f = Fixture::new();
    let address = f.layout().heap_end + 1;
    f.address(5, address);
    let pc = f.pc();
    f.words.push(i(0x03, 3, 0, 5, 0));
    f.error(SourceTraceError::MisalignedAccess {
        pc,
        address,
        width: 8,
    });
}

#[test]
fn loads_below_io_window_are_out_of_bounds() {
    let lowest = Fixture::new().layout().get_lowest_address();
    for address in [lowest - 8, 0x1020, 0x0200_0000] {
        let mut f = Fixture::new();
        f.address(5, address);
        let pc = f.pc();
        f.words.push(i(0x03, 0, 6, 5, 0));
        f.halt();
        f.error(SourceTraceError::OutOfBounds { pc, address });
    }
}

// keep: (c) the tohost cap bounds RAM allocation even for a huge admitted heap.
#[test]
fn tohost_backing_skips_the_unused_heap() {
    let mut fixture = Fixture::new();
    fixture.inputs.memory_config.heap_size = 1 << 47;
    let ram = RamWords::from_admitted_image(&fixture.layout(), &[], true).unwrap();
    assert_eq!(ram.flat_parts().0.len() as u64, DEFAULT_HEAP_SIZE / 8);
    assert_eq!(ram.access_bytes(), DEFAULT_HEAP_SIZE);
}

// keep: (c) serial execution and an admitted-image scout share the tohost access limit.
#[test]
fn access_past_riscv_tests_allocation() {
    // A `tohost` symbol sizes RAM for riscv-tests rather than from the layout.
    for store in [false, true] {
        let mut f = Fixture::new();
        f.symbols.push(TestSymbol {
            name: "tohost",
            value: ENTRY + 0x80,
            info: 0x10,
            size: 8,
        });
        f.inputs.memory_config.heap_size = 2 * DEFAULT_HEAP_SIZE;
        let address = ENTRY + DEFAULT_HEAP_SIZE;
        assert!(address < f.layout().heap_end);
        f.address(5, address);
        let pc = f.pc();
        f.words.push(if store {
            s(0, 5, 0, 0)
        } else {
            i(0x03, 0, 0, 5, 0)
        });
        f.words.push(HALT);
        let word = f.layout().remapped_word_address(address).unwrap();
        let start = RecordDomains::new(Vec::new(), [0; RecordType::STRADDLE_CLASSES], 1).unwrap();
        let mut scout = SourceTracerBackend::default()
            .start_scout_with_ram(&f.program(), f.inputs.clone(), start, Some(&[(word, 29)]))
            .unwrap();
        assert!(scout.next_segment().unwrap().is_some());
        assert!(matches!(
            scout.next_segment(),
            Err(SegmentError::Step(SourceTraceError::OutOfBounds { pc: fault_pc, address: fault }))
                if fault_pc == pc && fault == address
        ));
        f.error(SourceTraceError::OutOfBounds { pc, address });
    }
}

/// `MemoryLayout::try_new` rounds `heap_end` up to a doubleword, so an odd program
/// size gives an aligned end, and a subword access at that end is out of bounds.
#[test]
fn subword_access_past_heap_end_of_odd_sized_program() {
    for mode in [DecodeMode::Strict, DecodeMode::DataHoles] {
        for store in [false, true] {
            let mut f = Fixture::new();
            f.decode_mode = mode;
            f.inputs.memory_config.program_size = Some(0xfff);
            let address = f.layout().heap_end;
            assert_eq!(address & 7, 0);
            f.address(5, address);
            let pc = f.pc();
            f.words.push(if store {
                s(0, 5, 0, 0)
            } else {
                i(0x03, 0, 0, 5, 0)
            });
            f.words.push(HALT);
            f.error(SourceTraceError::OutOfBounds { pc, address });
        }
    }
}

// keep: (b) an aligned halfword within one word can still touch the stack canary
#[test]
fn partial_word_store_cannot_change_the_first_canary_byte() {
    let mut f = Fixture::new();
    f.inputs.memory_config.program_size = Some(0xfff);
    let address = f.layout().stack_end - 1;
    assert_eq!(address & 7, 6);
    f.address(5, address);
    f.addi(6, 0, 0, 0, 0x171, 0x171);
    let pc = f.pc();
    f.words.push(s(1, 5, 6, 0));
    f.words.push(HALT);
    f.error(SourceTraceError::OutOfBounds { pc, address });
}
