#![expect(
    clippy::unwrap_used,
    reason = "fixture failures fail the enclosing test"
)]

use std::{collections::HashMap, sync::LazyLock};

use binary_jolt_arith::{
    family::capacity::RecordType, records::ExecutionRecords, straddle::Pair, Bytecode,
};
use binary_jolt_isa::DecodeMode;
use binary_jolt_prover::continuation::RecordBudget;
use binary_jolt_trace::{AdapterError, Execution};
use binary_jolt_tracer::{
    segment::{Fragment, SegmentError, SegmentStart},
    transpile::{NativeSegmentOptions, NativeSegmentProgram},
    BinaryJoltProgram, KeccakTrace, SourceTracerBackend,
};
use common::{jolt_device::MemoryConfig, protected_words::ProtectedWords};
use jolt_program::execution::{JoltProgram, TraceInputs, TraceOutput};
use jolt_riscv::RamAccess;
use rayon::{ThreadPool, ThreadPoolBuilder};

pub(crate) static SERIAL: LazyLock<ThreadPool> =
    LazyLock::new(|| ThreadPoolBuilder::new().num_threads(1).build().unwrap());

pub(crate) fn assert_replays(
    backend: &SourceTracerBackend,
    program: &JoltProgram,
    inputs: TraceInputs,
    bytecode: &Bytecode,
    mode: DecodeMode,
    protected: Option<ProtectedWords>,
) {
    let _ = record_and_assert_replays(backend, program, inputs, bytecode, mode, protected);
}

pub(crate) fn record_and_assert_replays(
    backend: &SourceTracerBackend,
    program: &JoltProgram,
    inputs: TraceInputs,
    bytecode: &Bytecode,
    mode: DecodeMode,
    protected: Option<ProtectedWords>,
) -> TraceOutput<KeccakTrace> {
    let serial = SERIAL
        .install(|| backend.trace_keccak(program, inputs.clone()))
        .unwrap();
    assert_recorded_replays(backend, program, inputs, bytecode, mode, protected, &serial);
    serial
}

pub(crate) fn assert_recorded_replays(
    backend: &SourceTracerBackend,
    program: &JoltProgram,
    inputs: TraceInputs,
    bytecode: &Bytecode,
    mode: DecodeMode,
    protected: Option<ProtectedWords>,
    serial: &TraceOutput<KeccakTrace>,
) {
    let rows = bytecode.rows();
    let domains = RecordBudget::unlimited(rows, bytecode.configuration().xbigint())
        .unwrap()
        .scout_record_domains(rows)
        .unwrap();
    let count = domains.count();
    let straddles = domains.straddles();
    let starts: HashMap<_, _> = domains.starts().iter().copied().collect();
    let guest = BinaryJoltProgram::from_elf_bytes_with_profile(
        program.elf_bytes().to_vec(),
        bytecode.configuration().source_profile(),
    );
    let native = NativeSegmentProgram::compile(
        &guest,
        mode,
        bytecode,
        protected,
        &domains,
        NativeSegmentOptions::default(),
    )
    .unwrap();
    let mut native = native.start(inputs.clone()).unwrap();
    let mut scout = backend.start_scout(program, inputs, domains).unwrap();
    let expander = scout.expander();
    let mut replay_records = ExecutionRecords::default();
    let layout = &serial.device.memory_layout;
    let lowest = layout.get_lowest_address();
    let mut next_row = 0;
    let mut output_len = 0;
    let mut second_words = serial.trace.second_words.as_slice();
    let mut ports = serial.trace.ports.as_slice();
    loop {
        let entry = SegmentStart {
            output_len,
            panicked: scout.panicked(),
            entry: 0,
        };
        let Some(segment) = scout.next_segment().unwrap() else {
            break;
        };
        let next = native.next_segment().unwrap();
        assert_eq!(next, Some(segment), "native scout census at row {next_row}");
        assert_eq!(
            native.segment_start(),
            Some(entry),
            "segment entry at row {next_row}"
        );
        assert_eq!(native.segment_start(), scout.segment_start());
        assert_eq!(native.undo(), scout.undo());
        assert_eq!(native.cursor(), scout.cursor());
        assert_eq!(native.data().checkpoints, scout.data().checkpoints);
        assert_eq!(native.data().record_counts, scout.data().record_counts);
        assert_eq!(native.data().tape_origin, scout.data().tape_origin);
        assert_eq!(native.data().tape, scout.data().tape);
        assert_eq!(native.data().ports, scout.data().ports);
        assert_eq!(native.data().post_words, scout.data().post_words);
        assert_eq!(native.take_dirty_pages(), scout.take_dirty_pages());
        let fragment = Fragment::from_segment(&segment, native.data()).unwrap();
        let tape = fragment.tape;
        let port_records = fragment.ports;
        let post_words = fragment.post_words;
        let tape_cursor = fragment.entry.tape_cursor;
        let end = usize::try_from(fragment.exit.row).unwrap();
        let rows = &serial.trace.rows[next_row..end];
        let second_count = second_words.partition_point(|word| word.row < end as u64);
        let (segment_second, rest) = second_words.split_at(second_count);
        second_words = rest;
        let port_count = ports.partition_point(|port| port.cycle < end);
        let (segment_ports, rest) = ports.split_at(port_count);
        ports = rest;
        let mut expected_rows = rows.iter();
        let mut expected_second_words = segment_second.iter();
        let mut expected_ports = segment_ports.iter();
        expander
            .visit(fragment, Some(&mut replay_records), |replay, _| {
                assert_eq!(Some(&replay.row), expected_rows.next());
                if let Some(word) = replay.second_word {
                    assert_eq!(Some(&word), expected_second_words.next());
                }
                if let Some(port) = replay.port {
                    assert_eq!(Some(&port), expected_ports.next());
                }
                Ok::<_, SegmentError>(())
            })
            .unwrap();
        assert!(expected_rows.next().is_none());
        assert!(expected_second_words.next().is_none());
        assert!(expected_ports.next().is_none());
        assert_eq!(port_records.len(), port_count);
        for (record, call) in port_records.iter().zip(segment_ports) {
            assert_eq!(record.cycle, call.cycle as u64);
            let start = usize::try_from(record.post_start).unwrap();
            let count = usize::try_from(record.post_count).unwrap();
            let expected = call
                .ports
                .iter()
                .filter_map(|port| Some(port.pre_words.iter().zip(port.xor_deltas.as_ref()?)));
            assert!(post_words[start..][..count]
                .iter()
                .copied()
                .eq(expected.flatten().map(|(old, delta)| old ^ delta)));
        }

        let mut expected_tape = Vec::new();
        let mut undo = Vec::new();
        let mut observe = |address, value, store| {
            if store {
                undo.push((
                    (address - lowest) / 8,
                    tape_cursor + expected_tape.len() as u64,
                ));
            }
            expected_tape.push(value);
        };
        let output = layout.output_start..layout.output_end;
        let mut extend_output = |address: u64, width| {
            let end = address.saturating_add(width).min(output.end);
            if address < output.end && end > output.start {
                output_len = output_len.max((end - output.start) as usize);
            }
        };
        let mut expected_counts = vec![0; count];
        let mut seconds = segment_second.iter().peekable();
        let mut calls = segment_ports.iter().peekable();
        for (cycle, row) in (next_row..end).zip(rows) {
            let access = row.ram_access();
            if let Some(call) = calls.next_if(|call| call.cycle == cycle) {
                for port in &call.ports {
                    let store = port.xor_deltas.is_some();
                    for (lane, &value) in port.pre_words.iter().enumerate() {
                        let address = port.first_address + lane as u64 * 8;
                        observe(address, value, store);
                        if store {
                            extend_output(address, 8);
                        }
                    }
                }
            }
            let second = seconds.next_if(|word| word.row == cycle as u64);
            match access {
                RamAccess::NoOp => {}
                RamAccess::Read(read) => observe(read.address, read.value, false),
                RamAccess::Write(write) => {
                    observe(write.address, write.pre_value, true);
                    if output.contains(&write.address)
                        || second.is_some() && output.contains(&(write.address + 8))
                    {
                        let code = &bytecode.rows()[bytecode.index_of_pc(row.pc()).unwrap()];
                        let width = code.variant.unwrap().access().unwrap().width;
                        let address = row.rs1_value().wrapping_add(code.source_imm(lowest));
                        extend_output(address, u64::from(width));
                    }
                }
            }
            let domain = if let Some(word) = second {
                let store = matches!(access, RamAccess::Write(_));
                observe(row.ram_address() + 8, word.pre_value, store);
                let code = &bytecode.rows()[bytecode.index_of_pc(row.pc()).unwrap()];
                let kind = code
                    .variant
                    .unwrap()
                    .line_for(bytecode.configuration())
                    .access
                    .unwrap()
                    .kind
                    .unwrap();
                let offset = (row.rs1_value().wrapping_add(code.source_imm(lowest)) & 7) as u8;
                let class = RecordType::straddle(Pair { kind, offset })
                    .unwrap()
                    .straddle_index()
                    .unwrap();
                Some(straddles[class])
            } else {
                starts.get(&row.pc()).copied().flatten()
            };
            if let Some(domain) = domain {
                expected_counts[usize::from(domain)] += 1;
            }
        }
        assert_eq!(tape, expected_tape);
        assert!(
            native
                .undo()
                .iter()
                .map(|word| (
                    word.word,
                    word.tape_index as u64 + native.data().tape_origin
                ))
                .eq(undo),
            "native scout undo at row {next_row}"
        );
        assert_eq!(segment.census.rows, rows.len() as u64);
        assert_eq!(segment.census.tape_words, tape.len() as u64);
        assert_eq!(segment.census.ports, port_count as u64);
        assert_eq!(segment.census.straddles, second_count as u64);
        let record_start = usize::try_from(segment.census.record_start).unwrap();
        assert_eq!(
            &scout.data().record_counts[record_start..][..count],
            expected_counts
        );
        next_row = end;
        scout.clear_data();
        native.clear_data();
    }
    assert_eq!(next_row, serial.trace.rows.len());
    assert_eq!(second_words, []);
    assert_eq!(ports, []);
    assert_eq!(serial.trace.records, Some(replay_records));
    assert!(native.next_segment().unwrap().is_none());
    assert_eq!(native.panicked(), scout.panicked());
    assert_eq!(output_len, serial.device.outputs.len());
    assert_eq!(native.device().outputs, serial.device.outputs);
}

pub(crate) fn trace_adapt(
    elf: &[u8],
    input: &[u8],
    memory: &MemoryConfig,
    mode: DecodeMode,
    bytecode: &Bytecode,
    image: &[(u64, u64)],
    entry: u64,
) -> Result<TraceOutput<Execution>, AdapterError> {
    let output = SERIAL.install(|| {
        binary_jolt_trace::trace_adapt(elf, input, memory, mode, bytecode, image, entry)
    })?;
    assert_elf_replays(elf, input, memory, mode, bytecode);
    Ok(output)
}

pub(crate) fn assert_elf_replays(
    elf: &[u8],
    input: &[u8],
    memory: &MemoryConfig,
    mode: DecodeMode,
    bytecode: &Bytecode,
) {
    let profile = bytecode.configuration().source_profile();
    assert_replays(
        &SourceTracerBackend::for_bytecode(bytecode, mode),
        &JoltProgram::from_elf_bytes_with_profile(elf.to_vec(), profile.base_isa()),
        TraceInputs::new(input.to_vec(), Vec::new(), Vec::new(), *memory),
        bytecode,
        mode,
        None,
    );
}
