use common::constants::STACK_CANARY_SIZE;

use super::*;
use crate::transpile::Context;

// keep: (a) the callback wrapper turns a Rust unwind into a nonzero status and a stored error
#[test]
fn callback_wrapper_converts_an_unwind_into_a_status_and_stored_error() {
    let mut fixture = Fixture::new();
    fixture.words.push(HALT);
    let program = fixture.program();
    let mut execution = SourceExecution::new(&program, fixture.inputs, DecodeMode::Strict).unwrap();
    let mut context = Context {
        program: &execution.program,
        cpu: &mut execution.cpu,
        dimensions: &mut execution.dimensions,
        error: None,
    };
    let status = context.callback(|_| std::panic::resume_unwind(Box::new("callback failure")));
    assert_ne!(status, 0);
    assert!(matches!(
        context.error,
        Some(TranspileError::CallbackPanicked)
    ));
}

#[test]
fn transpile_identity_and_output_capacity_refuse_before_unsafe_writes() {
    let mut f = Fixture::new();
    f.words.extend([
        immediate(0x13, 0, 1, 0, 17),
        immediate(0x13, 0, 2, 1, -3),
        HALT,
    ]);
    let program = f.program();
    let expected = compare(&program, &f.inputs);
    let native = TranspiledProgram::compile(&program, DecodeMode::Strict).unwrap();
    let canary = *expected.trace.last().unwrap();
    let mut window = vec![MaybeUninit::new(canary); expected.trace.len() + 2];
    let short = expected.trace.len() - 1;
    let error = native
        .emit_into(&program, f.inputs.clone(), &mut window[1..=short])
        .unwrap_err();
    assert!(
        matches!(error, TranspileError::Buffer { capacity, required } if capacity == short && required > short)
    );
    compare_rows(&initialized_rows(&window[..1], 1), &[canary]);
    compare_rows(&initialized_rows(&window[short + 1..], 2), &[canary; 2]);
    compare_rows(
        &initialized_rows(&window[1..], short),
        &expected.trace[..short],
    );
    let error = native
        .emit_into(&program, f.inputs.clone(), &mut [])
        .unwrap_err();
    assert!(matches!(
        error,
        TranspileError::Buffer {
            capacity: 0,
            required: 1
        }
    ));

    let mut other = Fixture::new();
    other.address(5, other.layout().input_start);
    other.words.extend([immediate(0x03, 0, 0, 5, 0), HALT]);
    let other_program = other.program();
    assert!(matches!(
        native.execute(&other_program, other.inputs.clone()),
        Err(TranspileError::Identity)
    ));
    assert!(matches!(
        stream(&native, &other_program, &other.inputs, 128, |_| {}),
        Err(TranspileError::Identity)
    ));
    window.fill(MaybeUninit::new(canary));
    assert!(matches!(
        native.emit_into(&other_program, other.inputs.clone(), &mut window),
        Err(TranspileError::Identity)
    ));
}

#[test]
fn transpile_transport_literals_and_malformed_windows() {
    let mut boundary = RegisterBoundary {
        registers: [0; 31],
        pc: 0x8877_6655_4433_2211,
        ram_zero: 7,
        memory_count: 9,
        row: None,
    };
    boundary.registers[0] = 0x0807_0605_0403_0201;
    boundary.registers[30] = 0xff;
    let bytes = boundary.encode();
    assert_eq!(bytes.len(), 272);
    assert_eq!(&bytes[..8], &[1, 2, 3, 4, 5, 6, 7, 8]);
    assert_eq!(&bytes[240..248], &[255, 0, 0, 0, 0, 0, 0, 0]);
    assert_eq!(
        &bytes[248..256],
        &[0x11, 0x22, 0x33, 0x44, 0x55, 0x66, 0x77, 0x88]
    );
    assert_eq!(
        &bytes[256..272],
        &[7, 0, 0, 0, 0, 0, 0, 0, 9, 0, 0, 0, 0, 0, 0, 0]
    );
    assert_eq!(RegisterBoundary::decode(&bytes).unwrap(), boundary);
    let header = WindowHeader {
        expanded: false,
        first_row: 1024,
        rows: 1,
        chunk_rows: 1024,
        first_chunk: 1,
        chunks: 1,
        log_base: 9,
        log_count: 1,
    };
    let encoded = header.encode();
    assert_eq!(
        &encoded[..16],
        &[1, 0, 0, 0, 0, 0, 0, 0, 0, 4, 0, 0, 0, 0, 0, 0]
    );
    assert_eq!(WindowHeader::decode(&encoded).unwrap(), header);
    let mut boundaries = bytes.clone();
    boundary.memory_count = 10;
    boundaries.extend(boundary.encode());
    let mut values = vec![0x55; 8];
    values.extend([0; 8]);
    assert!(TraceLogWindow::decode(&encoded, &boundaries, &values).is_ok());
    let mut bad = encoded;
    bad[0] = 2;
    assert!(TraceLogWindow::decode(&bad, &boundaries, &values).is_err());
    assert!(TraceLogWindow::decode(&encoded, &boundaries[..271], &values).is_err());
    assert!(TraceLogWindow::decode(&encoded, &boundaries, &values[..8]).is_err());
    values[15] = 1;
    assert!(TraceLogWindow::decode(&encoded, &boundaries, &values).is_err());
    values[15] = 0;
    boundaries[264] = 8;
    assert!(TraceLogWindow::decode(&encoded, &boundaries, &values).is_err());
    assert!(TraceLogConfig::with_geometry(1 << 25, 1 << 20, 8192, 8192).is_err());
    assert!(TraceLogConfig::with_geometry(1 << 25, 1 << 20, usize::MAX, 8192).is_err());
    let policy = TraceLogConfig::new(1 << 25, 1 << 20).unwrap();
    assert_eq!(
        (
            policy.chunk_rows(),
            policy.window_chunks(),
            policy.slot_bytes()
        ),
        (2048, 8192, 136_446_296)
    );
    assert!(policy.transport_capacity() <= 288 << 20);
    let small = TraceLogConfig::new(1 << 22, 1 << 20).unwrap();
    assert_eq!((small.chunk_rows(), small.window_chunks()), (1024, 4096));
}

#[test]
fn transpile_stream_maximum_density_zero_logs_and_forced_backpressure() {
    for loads in [false, true] {
        let mut f = Fixture::new();
        f.inputs.memory_config.program_size = Some(0x10000);
        if loads {
            f.address(31, f.layout().input_start);
        }
        f.words.extend(std::iter::repeat_n(
            if loads {
                immediate(0x03, 3, 0, 31, 0)
            } else {
                immediate(0x13, 0, 0, 0, 0)
            },
            4096,
        ));
        f.words.extend([immediate(0x13, 0, 0, 0, 0), HALT]);
        let program = f.program();
        let native = TranspiledProgram::compile(&program, DecodeMode::Strict).unwrap();
        let mut pointers = Vec::new();
        let mut rows = 0;
        let mut log = 0;
        let mut full_density = 0;
        let layout = f.layout();
        let ram_words =
            ((layout.heap_end - layout.get_lowest_address()) as usize / 8).next_power_of_two();
        let config = TraceLogConfig::with_geometry(8192, ram_words, 1024, 1).unwrap();
        let output = stream_config(&native, &program, &f.inputs, config, |window| {
            let segments = window.segments();
            pointers.push(segments[0].as_ptr() as usize);
            if pointers.len() == 1 {
                let before = segments.map(<[u8]>::to_vec);
                // Hold the first slot while the producer fills the second and
                // waits for a returned slot; no third buffer exists.
                std::thread::sleep(Duration::from_millis(30));
                assert_eq!(segments, before.each_ref().map(Vec::as_slice));
            }
            rows += window.header.rows;
            log += window.header.log_count;
            if window.header.rows == 1024 && window.header.log_count == 1024 {
                full_density += 1;
            }
            if !loads {
                assert_eq!(window.header.log_count, 0);
                assert!(window.old_words().next().is_none());
            } else {
                assert!(window
                    .old_words()
                    .all(|value| value == 0x8123_4567_9001_ff80));
            }
        })
        .unwrap();
        assert_eq!(rows as usize, f.words.len() - 1);
        assert_eq!(log, if loads { 4096 } else { 0 });
        assert_eq!(output.trace.windows, 5);
        assert_eq!(pointers[0], pointers[2]);
        assert_eq!(pointers[1], pointers[3]);
        assert_ne!(pointers[0], pointers[1]);
        assert_eq!(output.trace.value_bytes, log * 8);
        if loads {
            assert_eq!(full_density, 3);
        }
    }
}

#[test]
#[expect(clippy::large_stack_arrays)]
fn transpile_stream_cancellation_fault_and_row_limit_reject_prefix() {
    let mut f = Fixture::new();
    f.inputs.memory_config.program_size = Some(0x10000);
    f.words.extend([immediate(0x13, 0, 0, 0, 0); 8192]);
    f.words.push(store(3, 0, 0, 0));
    f.words.push(HALT);
    let program = f.program();
    let native = TranspiledProgram::compile(&program, DecodeMode::Strict).unwrap();
    let config = TraceLogConfig::with_geometry(16384, 1 << 14, 1024, 1).unwrap();
    let mut a = vec![0; config.slot_bytes()];
    let mut b = a.clone();
    let error = native
        .timed_trace_log(&program, f.inputs.clone(), config, [&mut a, &mut b], |_| {
            Err(TranspileError::Consumer)
        })
        .unwrap_err();
    assert!(matches!(error, TranspileError::Consumer));
    let mut consumed = 0;
    let error = native
        .timed_trace_log(&program, f.inputs.clone(), config, [&mut a, &mut b], |_| {
            consumed += 1;
            Ok(())
        })
        .unwrap_err();
    assert!(matches!(
        error,
        TranspileError::Trace(SourceExecutionError::Source(
            SourceTraceError::OutOfBounds { address: 0, .. }
        ))
    ));
    assert!(consumed >= 1);
    let mut f = Fixture::new();
    f.words.extend([immediate(0x13, 0, 1, 1, 1), jump(0, -4)]);
    let program = f.program();
    let native = TranspiledProgram::compile(&program, DecodeMode::Strict).unwrap();
    assert!(matches!(
        stream(&native, &program, &f.inputs, 1024, |_| {}),
        Err(TranspileError::RowLimit(1024))
    ));
    let mut f = Fixture::new();
    f.address(1, f.pc() + 4 * INSTRUCTION_BYTES);
    let pc = f.pc();
    f.words.push(immediate(0x67, 0, 0, 1, 0));
    let program = f.program();
    let native = TranspiledProgram::compile(&program, DecodeMode::Strict).unwrap();
    assert!(matches!(
        stream(&native, &program, &f.inputs, 1024, |_| {}),
        Err(TranspileError::Trace(SourceExecutionError::Source(
            SourceTraceError::EndedWithoutHalt { pc: found }
        ))) if found == pc
    ));
}

// keep: (b) an aligned native store must check the last byte against the canary.
#[test]
fn native_aligned_halfword_rejects_a_partial_canary_word() {
    let mut f = Fixture::new();
    f.inputs.memory_config.program_size = Some(0xfff);
    let address = f.layout().stack_end - 1;
    f.address(1, address);
    f.words.push(immediate(0x13, 0, 2, 0, 0x171));
    let pc = f.pc();
    f.words.push(store(1, 1, 2, 0));
    f.error(SourceTraceError::OutOfBounds { pc, address });
}

/// Program size 0xfff starts the canary at the last byte of a doubleword, so
/// its first doubleword has seven bytes below it and its last one byte above it.
fn canary_fixture() -> Fixture {
    let mut f = Fixture::new();
    f.inputs.memory_config.program_size = Some(0xfff);
    f
}

fn store_byte(f: &mut Fixture, address: u64, value: i32) -> u64 {
    f.address(1, address);
    f.words.push(immediate(0x13, 0, 2, 0, value));
    let pc = f.pc();
    f.words.push(store(0, 1, 2, 0));
    pc
}

// keep: (b) a store outside the canary must not change its first doubleword
#[test]
fn ordinary_store_cannot_change_a_neighboring_lane_of_the_first_canary_word() {
    let canary = canary_fixture().layout().stack_end;
    assert_eq!(canary & 7, 7);
    for address in canary & !7..canary {
        let mut f = canary_fixture();
        let pc = store_byte(&mut f, address, 0x71);
        f.error(SourceTraceError::OutOfBounds { pc, address });
    }
}

// keep: (b) a store outside the canary must not change its last doubleword
#[test]
fn ordinary_store_cannot_change_a_neighboring_lane_of_the_last_canary_word() {
    let canary_end = canary_fixture().layout().stack_end + STACK_CANARY_SIZE;
    assert_eq!(canary_end & 7, 7);
    for address in canary_end..canary_end.next_multiple_of(8) {
        let mut f = canary_fixture();
        let pc = store_byte(&mut f, address, 0x71);
        f.error(SourceTraceError::OutOfBounds { pc, address });
    }
}

// keep: (b) the canary doublewords accept unchanged stores, and their neighbors any store
#[test]
fn stores_beside_the_canary_words_and_unchanged_lane_stores_succeed() {
    let mut f = canary_fixture();
    let canary = f.layout().stack_end;
    let canary_end = canary + STACK_CANARY_SIZE;
    store_byte(&mut f, (canary & !7) - 1, 0x71);
    store_byte(&mut f, canary_end.next_multiple_of(8), 0x71);
    for address in (canary & !7..canary).chain(canary_end..canary_end.next_multiple_of(8)) {
        store_byte(&mut f, address, 0);
    }
    f.check();
}

#[test]
fn transpile_fast_and_checked_ram_share_allocation() {
    let mut f = Fixture::new();
    let address = ENTRY + 0x1800;
    f.address(1, address);
    f.words
        .extend([store(3, 1, 2, 0), immediate(0x03, 3, 3, 1, 0), HALT]);
    let program = f.program();
    let native = TranspiledProgram::compile(&program, DecodeMode::Strict).unwrap();
    let mut execution = native.initialize(&program, f.inputs).unwrap();
    let cpu = &mut execution.cpu;
    let (ptr, len) = cpu.ram.data.native_flat_parts();
    let index = ((address - ENTRY) / 8) as usize;
    assert!(index < len);
    // SAFETY: this live allocation is not replaced, and raw accesses do not
    // overlap references used by the checked memory operation.
    unsafe {
        ptr.add(index).write(0x0123_4567_89ab_cdef);
    }
    let (access, loaded) = native.program.memory_access(cpu, 5, address, 0).unwrap();
    assert_eq!(loaded, Some(0x0123_4567_89ab_cdef));
    assert_eq!(
        access,
        RamAccess::Read(RamRead {
            address,
            value: 0x0123_4567_89ab_cdef
        })
    );
    native
        .program
        .memory_access(cpu, 4, address, 0xfedc_ba98_7654_3210)
        .unwrap();
    // SAFETY: same allocation, after the checked mutable borrow has ended.
    assert_eq!(unsafe { ptr.add(index).read() }, 0xfedc_ba98_7654_3210);
}

#[test]
fn transpile_value_log_matches_literal_and_canonical_old_doublewords() {
    let mut f = Fixture::new();
    f.address(31, f.layout().output_start);
    f.words.extend([
        immediate(0x13, 0, 1, 0, -1),
        store(3, 31, 1, 0),
        store(0, 31, 0, 7),
        immediate(0x03, 0, 0, 31, 7),
        store(1, 31, 0, 2),
        immediate(0x03, 3, 2, 31, 0),
        HALT,
    ]);
    let program = f.program();
    let expected = ThreadPoolBuilder::new()
        .num_threads(1)
        .build()
        .unwrap()
        .install(|| SourceTracerBackend::default().trace(&program, f.inputs.clone()))
        .unwrap();
    let prepared = binary_jolt_trace::preprocess(
        program.elf_bytes(),
        f.inputs.memory_config,
        DecodeMode::Strict,
    )
    .unwrap();
    let canonical = binary_jolt_trace::adapt(
        &prepared.bytecode,
        &prepared.image,
        &expected.device.memory_layout,
        prepared.entry_pc,
        &expected.trace,
        &[],
    )
    .unwrap();
    let native = TranspiledProgram::compile(&program, DecodeMode::Strict).unwrap();
    let mut old = Vec::new();
    let output = stream(&native, &program, &f.inputs, 128, |window| {
        old.extend(window.old_words());
    })
    .unwrap();
    assert_eq!(
        old,
        [
            0,
            u64::MAX,
            0x00ff_ffff_ffff_ffff,
            0x00ff_ffff_ffff_ffff,
            0x00ff_ffff_0000_ffff
        ]
    );
    let facts: Vec<_> = canonical
        .facts
        .iter()
        .zip(&expected.trace)
        .filter(|(_, row)| !matches!(row.ram_access(), RamAccess::NoOp))
        .map(|(facts, _)| facts.ram_pre_value)
        .collect();
    assert_eq!(old, facts);
    assert_eq!(
        &output.device.outputs[..8],
        &0x00ff_ffff_0000_ffffu64.to_le_bytes()
    );
    assert_eq!(output.trace.value_bytes, 40);
}

#[test]
fn transpile_ram_zero_control_history_survives_boundaries_and_final_handoff() {
    let mut f = Fixture::new();
    f.inputs = TraceInputs::new(
        Vec::new(),
        Vec::new(),
        Vec::new(),
        MemoryConfig {
            program_size: Some(0x4000),
            max_input_size: 0,
            max_output_size: 16,
            max_trusted_advice_size: 0,
            max_untrusted_advice_size: 0,
            stack_size: 0x1000,
            heap_size: 0x2000,
        },
    );
    let layout = f.layout();
    assert_eq!(layout.get_lowest_address(), layout.output_start);
    for address in [layout.output_start + 1, layout.io_end + 1] {
        f.address(1, address);
        f.words
            .extend([immediate(0x13, 0, 2, 0, 0x5a), store(0, 1, 2, 0)]);
    }
    f.words.extend([immediate(0x13, 0, 0, 0, 0); 2048]);
    f.address(1, ENTRY - 1);
    f.words
        .extend([immediate(0x13, 0, 2, 0, 0x7b), store(0, 1, 2, 0)]);
    let output = f.check();
    assert!(!output.device.panic);
    assert_eq!(output.device.outputs, [0, 0x5a]);
}

#[test]
fn device_trace_trace_log_chunk_geometry_matches_expansion_range() {
    for chunk in [1024, 2048, 4096, 8192] {
        assert!(TraceLogConfig::with_geometry(1 << 25, 1 << 20, chunk, 1).is_ok());
    }
    // One lane keeps every other limit valid, isolating the parser's chunk bound.
    for chunk in [512, 16384] {
        assert!(TraceLogConfig::with_geometry(1 << 25, 1 << 20, chunk, 1).is_err());
    }
}
