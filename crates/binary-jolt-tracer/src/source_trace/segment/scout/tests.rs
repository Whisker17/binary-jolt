use std::collections::BTreeSet;

use binary_jolt_arith::{layout::TRACE_ROW_WORDS, records::ExecutionRecords, MemoryCall};
use binary_jolt_isa::{
    BigintFlavour, BinaryJoltExtension as Extension, KeccakCall, Profile, SecondWord,
    SourceExecutionError, SourceTraceRow,
};
use common::{constants::RAM_START_ADDRESS, jolt_device::MemoryConfig};
use jolt_riscv::{RamAccess, JOLT_SUCCESS_WORD};
use num_bigint::BigUint;
use rand::{rngs::StdRng, Rng, SeedableRng};
use tracer::emulator::elf_analyzer::test_elf::{build_elf64, StrtabOrder};

use super::super::super::{CallRecords, RowSink};
use super::super::PortRecord;
use super::*;

const NOP: u32 = 0x13;
const EBREAK: u32 = 0x0010_0073;

fn program(words: &[u32]) -> JoltProgram {
    JoltProgram::from_elf_bytes(build_elf64(words, &[], StrtabOrder::GnuLd))
}

fn inputs() -> TraceInputs {
    TraceInputs {
        memory_config: MemoryConfig {
            program_size: Some(8192),
            stack_size: 4096,
            heap_size: 1 << 18,
            max_output_size: 64,
            ..MemoryConfig::default()
        },
        ..TraceInputs::default()
    }
}

// keep: (c) direct writers either fill all assigned slots or return a geometry error.
#[test]
fn expansion_columns_reject_bad_geometry_and_cover_every_sheet() {
    let scout = SourceTracerBackend::default()
        .start_scout(
            &program(&[JOLT_SUCCESS_WORD]),
            inputs(),
            no_scalar_domains(),
        )
        .unwrap();
    let expander = scout.expander();
    for sheets in [1, 2] {
        let _ = expander
            .init_columns(1, sheets, vec![(1, ())], None, |_, (), out| {
                let result = if sheets == 1 {
                    out.push_two([0; TRACE_ROW_WORDS], 0u8, [0; 4], [0; 4])
                } else {
                    out.push_one([0; TRACE_ROW_WORDS], 0u8, [0; 4])
                };
                assert!(matches!(result, Err(SegmentError::Geometry)));
                out.push([1; TRACE_ROW_WORDS], 2, [[3; 4], [4; 4]])
            })
            .unwrap();
    }
    let mut rng = StdRng::seed_from_u64(91);
    let pad = ([7; TRACE_ROW_WORDS], 8, [[9; 4], [10; 4]]);
    for _ in 0..64 {
        let cycles = rng.gen_range(0..8);
        let sheets = rng.gen_range(0..4);
        let assigned = rng.gen_range(0..8);
        let written = rng.gen_range(0..8);
        let actual = expander.init_columns(
            cycles,
            sheets,
            vec![(assigned, written)],
            Some(pad),
            |_, written, out| {
                for _ in 0..written {
                    out.push([1; TRACE_ROW_WORDS], 2, [[3; 4], [4; 4]])?;
                }
                Ok::<_, SegmentError>(())
            },
        );
        if !(1..=2).contains(&sheets) || assigned > cycles || assigned != written {
            assert!(matches!(actual, Err(SegmentError::Geometry)));
        } else {
            let ((words, digits, bits), _) = actual.unwrap();
            assert!(words
                .iter()
                .all(
                    |word| word.iter().copied().eq((0..cycles).map(|r| if r < written {
                        1
                    } else {
                        7
                    }))
                ));
            assert!(digits
                .into_iter()
                .eq((0..cycles).map(|r| if r < written { 2 } else { 8 })));
            assert!(bits
                .iter()
                .copied()
                .eq((0..sheets).flat_map(|s| (0..cycles)
                    .map(move |r| { [s as u64 + if r < written { 3 } else { 9 }; 4] }))));
        }
    }
}

fn no_scalar_domains() -> RecordDomains {
    RecordDomains::new(Vec::new(), [0; RecordType::STRADDLE_CLASSES], 1).unwrap()
}

// keep: (c) admitted RAM indices either construct the requested image or return a typed error.
#[test]
fn scout_initial_ram_checks_word_indices() {
    let program = program(&[NOP, JOLT_SUCCESS_WORD]);
    let backend = SourceTracerBackend::default();
    let layout = JoltDevice::new(&inputs().memory_config).memory_layout;
    let first = layout.remapped_word_address(RAM_START_ADDRESS).unwrap();
    let words = u64::try_from(layout.max_ram_k().unwrap()).unwrap();
    let mut rng = StdRng::seed_from_u64(220);
    let indices = [0, first - 1, first, words - 1, words, u64::MAX]
        .into_iter()
        .chain((0..32).map(|_| rng.gen()));
    assert!(backend
        .start_scout_with_ram(
            &program,
            inputs(),
            no_scalar_domains(),
            Some(&[(first + 1, 1), (first, 2)])
        )
        .is_err());
    for index in indices {
        let image = [(index, 29)];
        let actual =
            backend.start_scout_with_ram(&program, inputs(), no_scalar_domains(), Some(&image));
        if index >= words {
            assert!(matches!(actual, Err(SegmentError::Execution(_))));
        } else {
            assert_eq!(
                actual
                    .unwrap()
                    .final_ram(words as usize)
                    .skip(index as usize)
                    .find_first(|_| true),
                Some(if index < first { 0 } else { 29 })
            );
        }
    }
}

#[derive(Default)]
struct SerialRows {
    rows: Vec<SourceTraceRow>,
    second_words: Vec<SecondWord>,
}

fn replay(
    expander: &FragmentExpander,
    fragment: Fragment<'_>,
) -> Result<Vec<SourceTraceRow>, SegmentError> {
    let mut rows = Vec::new();
    expander.visit(
        fragment,
        Some(&mut ExecutionRecords::default()),
        |row, _| {
            rows.push(row.row);
            Ok::<_, SegmentError>(())
        },
    )?;
    Ok(rows)
}

fn trace(execution: &mut SourceExecution, calls: &mut CallRecords) -> SerialRows {
    let mut rows = SerialRows::default();
    assert!(!execution
        .program
        .run_steps(
            &mut execution.cpu,
            &mut execution.dimensions,
            RowSink::WithSecondWords {
                rows: &mut rows.rows,
                second_words: &mut rows.second_words,
                calls,
            },
            None,
        )
        .unwrap());
    rows
}

fn store(funct3: u32, pointer: u32, value: u32, offset: u32) -> u32 {
    ((offset >> 5) << 25)
        | (value << 20)
        | (pointer << 15)
        | (funct3 << 12)
        | ((offset & 31) << 7)
        | 0x23
}

// keep: (c) a GF call at the boundary fits in one row and the final partial segment replays
#[test]
fn replay_keeps_a_gf_call_at_the_nominal_boundary() {
    let mut words = vec![0x0030_0113, 0x0010_0193, 0x0050_0213, 0x0020_0293];
    words.resize(SEGMENT_ROWS - 1, NOP);
    let origin = RAM_START_ADDRESS + 4 * words.len() as u64;
    words.extend([0xc041_040b, NOP, JOLT_SUCCESS_WORD]);
    let backend =
        SourceTracerBackend::default().with_profile(Profile::RV64I.with(Extension::Xgf128));
    let program = program(&words);
    let mut serial = backend.start_execution(&program, inputs()).unwrap();
    let reference = trace(&mut serial, &mut CallRecords::default());
    let starts = [(origin, Some(0))];
    let domains = RecordDomains::new(
        starts.to_vec(),
        std::array::from_fn(|i| if i < RecordType::LOAD_CLASSES { 1 } else { 2 }),
        3,
    )
    .unwrap();
    let mut scout = backend.start_scout(&program, inputs(), domains).unwrap();
    assert_eq!(scout.longest_unaligned_run(), 0);
    let first = scout.next_segment().unwrap().unwrap();
    let fragment = Fragment::from_segment(&first, scout.data()).unwrap();
    assert_eq!(fragment.exit.pc, origin + 4);
    assert_eq!(fragment.exit.row, SEGMENT_ROWS as u64);
    assert_eq!(scout.data().record_counts, [1, 0, 0]);
    assert_eq!(
        replay(&scout.expander(), fragment).unwrap(),
        reference.rows[..SEGMENT_ROWS]
    );
    let rest = scout.next_segment().unwrap().unwrap();
    let fragment = Fragment::from_segment(&rest, scout.data()).unwrap();
    assert_eq!(rest.census.rows, 1);
    assert_eq!(
        replay(&scout.expander(), fragment).unwrap(),
        reference.rows[SEGMENT_ROWS..]
    );
    assert!(scout.next_segment().unwrap().is_none());
}

fn cut_word(cut: &CutState, word: u64) -> Option<u64> {
    cut.ram
        .nonzero_words()
        .find_map(|(index, value)| (index == word).then_some(value))
}

// keep: (c) tape replay cuts before RAM and I/O writes while live state keeps the terminal bytes and panic
#[test]
fn boundary_replay_leaves_live_ram_io_gap_output_and_latch_at_segment_end() {
    let mut words = vec![
        NOP,
        store(3, 5, 6, 0),
        0x0000_0293, // addi x5, x0, 0
        store(0, 7, 6, 0),
        store(0, 8, 6, 0),
        store(0, 8, 6, 7),
    ];
    words.resize(SEGMENT_ROWS, NOP);
    words.push(EBREAK);
    let backend = SourceTracerBackend::default();
    let program = program(&words);
    let mut serial = backend.start_execution(&program, inputs()).unwrap();
    let mut scout = backend
        .start_scout(&program, inputs(), no_scalar_domains())
        .unwrap();
    let layout = &serial.cpu.ram.jolt_device.memory_layout;
    let high = layout.heap_end - 8;
    let gap = layout.io_end;
    let output = layout.output_start;
    let lowest = layout.get_lowest_address();
    for cpu in [&mut scout.execution.cpu, &mut serial.cpu] {
        for (index, value) in [(5, high), (6, 1), (7, gap), (8, output)] {
            cpu.write_register(index, value as i64);
        }
        cpu.ram.jolt_device.outputs.push(0x80);
        cpu.ram.io_gap.store_doubleword(gap, 0x1234);
    }
    let reference = trace(&mut serial, &mut CallRecords::default());
    let _ = scout.cut_state();
    let segment = scout.next_segment().unwrap().unwrap();
    let terminal = scout.checkpoint();
    let mut bad_address = Fragment::from_segment(&segment, scout.data()).unwrap();
    bad_address.entry.registers[4] = u64::MAX - 5;
    assert!(matches!(
        replay(&scout.expander(), bad_address),
        Err(SegmentError::Step(SourceTraceError::OutOfBounds { .. }))
    ));

    let mut rows = 0;
    let mut cuts = Vec::new();
    scout
        .replay_boundary(&segment, |row, boundary| {
            assert_eq!(row.row, reference.rows[rows]);
            rows += 1;
            if rows == 2 || rows == 5 {
                cuts.push(boundary.cut_at((rows - 1) as u64)?);
            }
            Ok::<_, SegmentError>(())
        })
        .unwrap()
        .unwrap();
    assert_eq!(rows, reference.rows.len());
    assert_eq!(scout.checkpoint(), terminal);
    assert_eq!(scout.device(), &serial.cpu.ram.jolt_device);
    assert_eq!(scout.device().outputs, [1, 0, 0, 0, 0, 0, 0, 1]);
    assert!(scout.panicked());
    let cpu = &scout.execution.cpu;
    assert_eq!(cpu.read_register(5), 0);
    for address in [high, gap] {
        assert_eq!(
            cpu.ram.peek_doubleword_raw(address),
            serial.cpu.ram.peek_doubleword_raw(address)
        );
    }

    let high_word = (high - lowest) / 8;
    let gap_word = (gap - lowest) / 8;
    let output_word = (output - lowest) / 8;
    let (data, mut versions) = scout.take_boundary_data();
    let [first, second] = cuts.try_into().ok().unwrap();
    let first = versions.publish(&first, &data.tape).unwrap();
    let second = versions.publish(&second, &data.tape).unwrap();
    assert_eq!(first.checkpoint.row, 1);
    assert_eq!(first.checkpoint.registers[4], high);
    assert_eq!(cut_word(&first, high_word), None);
    assert_eq!(cut_word(&first, gap_word), Some(0x1234));
    assert_eq!(cut_word(&first, output_word), Some(0x80));
    assert_eq!(second.checkpoint.row, 4);
    assert_eq!(second.checkpoint.registers[4], 0);
    assert_eq!(cut_word(&second, high_word), Some(1));
    assert_eq!(cut_word(&second, gap_word), Some(0x1201));
    assert_eq!(cut_word(&second, output_word), Some(0x80));
    assert_eq!((first.output_len, first.panicked), (1, false));
    assert_eq!((second.output_len, second.panicked), (1, false));
}

// keep: (c) a Keccak store in the output region advances output length at the cut.
#[test]
fn boundary_replay_tracks_port_writes_to_output() {
    let program = program(&[NOP, KeccakCall::KeccakF.word(), NOP, EBREAK]);
    let mut backend =
        SourceTracerBackend::default().with_profile(Profile::RV64I.with(Extension::Xkeccak));
    backend.port_calls = Some(vec![(
        RAM_START_ADDRESS + 4,
        MemoryCall::Keccak(KeccakCall::KeccakF),
    )]);
    let mut inputs = inputs();
    inputs.memory_config.max_output_size = 256;
    let mut serial = backend.start_execution(&program, inputs.clone()).unwrap();
    let mut scout = backend
        .start_scout(&program, inputs, no_scalar_domains())
        .unwrap();
    let layout = &serial.cpu.ram.jolt_device.memory_layout;
    let output_start = layout.output_start;
    let output_word = (output_start - layout.get_lowest_address()) / 8;
    for cpu in [&mut scout.execution.cpu, &mut serial.cpu] {
        cpu.write_register(10, output_start as i64);
    }
    let mut calls = CallRecords::default();
    let _ = trace(&mut serial, &mut calls);
    let expected = &serial.cpu.ram.jolt_device.outputs;
    assert_eq!(expected.len(), 200);

    let _ = scout.cut_state();
    let segment = scout.next_segment().unwrap().unwrap();
    let mut cuts = Vec::new();
    scout
        .replay_boundary(&segment, |row, boundary| {
            if let Some(port) = row.port {
                assert_eq!(port, calls.ports[0]);
                cuts.push(boundary.cut_at(1)?);
            } else if row.row.pc() == RAM_START_ADDRESS + 8 {
                cuts.push(boundary.cut_at(2)?);
            }
            Ok::<_, SegmentError>(())
        })
        .unwrap()
        .unwrap();
    let (data, mut versions) = scout.take_boundary_data();
    let [before, after] = cuts.try_into().ok().unwrap();
    let before = versions.publish(&before, &data.tape).unwrap();
    let after = versions.publish(&after, &data.tape).unwrap();
    assert_eq!(before.output_len, 0);
    assert_eq!(cut_word(&before, output_word), None);
    assert_eq!(after.output_len, expected.len());
    assert_eq!(
        cut_word(&after, output_word),
        Some(u64::from_le_bytes(expected[..8].try_into().unwrap()))
    );
    assert_eq!(&scout.device().outputs, expected);
}

// keep: (c) later stores on one page stay dirty across several cuts and repeated stores undo in reverse
#[test]
fn boundary_versions_keep_later_stores_dirty() {
    let mut words = vec![store(3, 5, 0, 0)];
    words.resize(SEGMENT_ROWS, NOP);
    words.extend([
        NOP,
        store(3, 5, 6, 8),
        store(0, 8, 6, 7),
        store(3, 5, 6, 0),
        store(3, 5, 0, 8),
        store(0, 8, 6, 0),
        EBREAK,
    ]);
    let mut scout = SourceTracerBackend::default()
        .start_scout(&program(&words), inputs(), no_scalar_domains())
        .unwrap();
    let cpu = &mut scout.execution.cpu;
    let layout = &cpu.ram.jolt_device.memory_layout;
    let lowest = layout.get_lowest_address();
    let page_bytes = 32 * 1024;
    let page = (layout.heap_end - lowest) / page_bytes - 1;
    let neighbor = lowest + page * page_bytes;
    let high_word = (neighbor - lowest) / 8 + 1;
    let output_word = (layout.output_start - lowest) / 8;
    for (index, value) in [(5, neighbor), (6, 1), (8, layout.output_start)] {
        cpu.write_register(index, value as i64);
    }
    let initial = scout.cut_state();
    let _ = scout.next_segment().unwrap().unwrap();
    let prefix_words = scout.data().tape.len();
    let segment = scout.next_segment().unwrap().unwrap();
    let end = scout.checkpoint();
    let mut cuts = Vec::new();
    let mut rows = 0;
    scout
        .replay_boundary(&segment, |_, boundary| {
            rows += 1;
            if [2, 4, 6].contains(&rows) {
                cuts.push(boundary.cut_at(SEGMENT_ROWS as u64 + rows - 1)?);
            }
            Ok::<_, SegmentError>(())
        })
        .unwrap()
        .unwrap();

    assert_eq!(scout.checkpoint(), end);
    assert_eq!(scout.device().outputs, [1, 0, 0, 0, 0, 0, 0, 1]);
    assert!(scout.panicked());
    let (data, mut versions) = scout.take_boundary_data();
    let [first, second, third] = cuts.try_into().ok().unwrap();
    let tape = &data.tape[prefix_words..];
    for len in 0..tape.len() {
        assert!(matches!(
            versions.publish(&first, &tape[..len]),
            Err(SegmentError::Geometry)
        ));
    }
    let oversized = vec![0; data.tape.len() + 1];
    assert!(matches!(
        versions.publish(&first, &oversized),
        Err(SegmentError::Geometry)
    ));
    let first = versions.publish(&first, tape).unwrap();
    let second = versions.publish(&second, tape).unwrap();
    let third = versions.publish(&third, tape).unwrap();
    assert_eq!(initial.ram.nonzero_extent(), first.ram.nonzero_extent());
    assert_eq!(second.ram.nonzero_extent(), high_word + 1);
    assert_eq!(third.ram.nonzero_extent(), high_word);
    let terminal = scout.cut_state();
    assert_eq!(
        [&first, &second, &third, &terminal].map(|cut| (
            cut_word(cut, high_word - 1),
            cut_word(cut, high_word),
            cut_word(cut, output_word),
            cut.output_len,
            cut.panicked,
        )),
        [
            (None, None, None, 0, false),
            (None, Some(1), Some(1 << 56), 8, false),
            (Some(1), None, Some(1 << 56), 8, false),
            (Some(1), None, Some((1 << 56) | 1), 8, true),
        ]
    );
    assert_eq!(second.ram.nonzero_words().last(), Some((high_word, 1)));
}

// keep: (c) caller cut geometry yields an aligned observed point or a typed error
#[test]
fn boundary_cut_geometry_is_checked() {
    let program = program(&[0xc041_040b, JOLT_SUCCESS_WORD]);
    let mut scout = SourceTracerBackend::default()
        .with_profile(Profile::RV64I.with(Extension::Xgf128))
        .start_scout(&program, inputs(), no_scalar_domains())
        .unwrap();
    let _ = scout.cut_state();
    let segment = scout.next_segment().unwrap().unwrap();
    scout
        .replay_boundary(&segment, |_, boundary| {
            let mut rng = StdRng::seed_from_u64(5);
            for row in [3, u64::MAX].into_iter().chain((0..256).map(|_| rng.gen())) {
                assert!(matches!(boundary.cut_at(row), Err(SegmentError::Geometry)));
            }
            assert_eq!(boundary.cut_at(0)?.checkpoint().row, 0);
            assert_eq!(boundary.cut_at(1)?.checkpoint().row, 1);
            Ok::<_, SegmentError>(())
        })
        .unwrap()
        .unwrap();
}

// keep: (c) census sums, port output, tape and second words agree with serial trace accesses
#[test]
fn census_over_multiple_segments_includes_a_keccak_call_and_straddling_store() {
    let call = KeccakCall::KeccakFXor;
    let mut words = vec![call.word(), store(3, 5, 6, 7)];
    words.resize(SEGMENT_ROWS, NOP);
    words.extend([store(3, 5, 0, 0), JOLT_SUCCESS_WORD]);
    let program = program(&words);
    let mut backend = SourceTracerBackend::default()
        .with_profile(Profile::RV64I.with(Extension::Xkeccak))
        .with_misaligned_accesses(true);
    backend.port_calls = Some(vec![(
        RAM_START_ADDRESS,
        MemoryCall::Keccak(KeccakCall::KeccakFXor),
    )]);
    let mut serial = backend.start_execution(&program, inputs()).unwrap();
    let mut scout = backend
        .start_scout(
            &program,
            inputs(),
            RecordDomains::new(
                vec![(RAM_START_ADDRESS, Some(0))],
                std::array::from_fn(|i| if i < RecordType::LOAD_CLASSES { 1 } else { 2 }),
                3,
            )
            .unwrap(),
        )
        .unwrap();
    let layout = &serial.cpu.ram.jolt_device.memory_layout;
    let heap_end = layout.heap_end;
    let lowest = layout.get_lowest_address();
    for cpu in [&mut scout.execution.cpu, &mut serial.cpu] {
        cpu.write_register(5, (heap_end - 512) as i64);
        cpu.write_register(6, -1);
        cpu.write_register(10, (heap_end - 200) as i64);
        cpu.write_register(11, (heap_end - 400) as i64);
    }
    let mut calls = CallRecords::default();
    let reference = trace(&mut serial, &mut calls);
    let expander = scout.expander();
    let mut expected_rows = reference.rows.iter();
    let mut expected_seconds = reference.second_words.iter();
    let mut expected_ports = calls.ports.iter();
    let mut sums = Census::default();
    while let Some(segment) = scout.next_segment().unwrap() {
        let fragment = Fragment::from_segment(&segment, scout.data()).unwrap();
        expander
            .visit(
                fragment,
                Some(&mut ExecutionRecords::default()),
                |row, _| {
                    assert_eq!(Some(&row.row), expected_rows.next());
                    if let Some(second) = row.second_word {
                        assert_eq!(Some(&second), expected_seconds.next());
                    }
                    if let Some(port) = row.port {
                        assert_eq!(Some(&port), expected_ports.next());
                    }
                    Ok::<_, SegmentError>(())
                },
            )
            .unwrap();
        let count = segment.census;
        sums.rows += count.rows;
        sums.tape_words += count.tape_words;
        sums.ports += count.ports;
        sums.straddles += count.straddles;
        sums.highest_word = sums.highest_word.max(count.highest_word);
        for (total, delta) in sums.nonzero_delta.iter_mut().zip(count.nonzero_delta) {
            *total += delta;
        }
    }
    assert!(expected_rows.next().is_none());
    assert!(expected_seconds.next().is_none());
    assert!(expected_ports.next().is_none());

    let mut expected = Census::default();
    let mut tape = Vec::new();
    let mut dirty = BTreeSet::new();
    let mut access = |address: u64, before: u64, written: Option<u64>| {
        let index = (address - lowest) / 8;
        expected.highest_word = expected.highest_word.max(index);
        tape.push(before);
        if let Some(value) = written {
            let _ = dirty.insert(index / 4096);
            expected.nonzero_delta[index.bit_width() as usize] +=
                i64::from(value != 0) - i64::from(before != 0);
        }
    };
    let mut second = reference.second_words.iter().peekable();
    let mut ports = calls.ports.iter().peekable();
    let mut expected_post = Vec::new();
    for (cycle, row) in reference.rows.iter().enumerate() {
        if let Some(port) = ports.next_if(|port| port.cycle == cycle) {
            expected.ports += 1;
            for port in &port.ports {
                for (lane, &old) in port.pre_words.iter().enumerate() {
                    let value = port.xor_deltas.as_ref().map(|deltas| old ^ deltas[lane]);
                    expected_post.extend(value);
                    access(port.first_address + 8 * lane as u64, old, value);
                }
            }
        }
        if let RamAccess::Write(write) = row.ram_access() {
            access(write.address, write.pre_value, Some(write.post_value));
            if let Some(second) = second.next_if(|word| word.row == cycle as u64) {
                expected.straddles += 1;
                access(write.address + 8, second.pre_value, Some(second.post_value));
            }
        }
    }
    expected.rows = reference.rows.len() as u64;
    expected.tape_words = tape.len() as u64;
    assert_eq!(tape.len(), 42 + 2 + 1);
    assert_eq!(scout.data().tape, tape);
    assert_eq!(scout.data().post_words, expected_post);
    assert_eq!(scout.data().record_counts, [1, 0, 1, 0, 0, 0]);
    assert_eq!(sums, expected);
    let pages = scout.take_dirty_pages();
    assert_eq!(pages.len(), dirty.len());
    assert_eq!(pages.into_iter().collect::<BTreeSet<_>>(), dirty);

    let first = &scout.data().checkpoints[0];
    let exit = scout.data().checkpoints[1];
    for record in [
        PortRecord {
            cycle: 1,
            post_start: 0,
            post_count: 25,
        },
        PortRecord {
            cycle: 0,
            post_start: u64::MAX,
            post_count: 25,
        },
        PortRecord {
            cycle: 0,
            post_start: 0,
            post_count: 24,
        },
    ] {
        let bad = Fragment {
            entry: *first,
            exit,
            tape: &scout.data().tape[..44],
            ports: &[record],
            post_words: &scout.data().post_words,
        };
        assert!(matches!(
            replay(&scout.expander(), bad),
            Err(SegmentError::PortOutput { row: 0 })
        ));
    }
}

// keep: (c) caller-supplied offsets and row ranges return a typed error or replay without panicking
#[test]
fn fragment_geometry_and_end_state_are_checked() {
    let backend = SourceTracerBackend::default();
    let mut scout = backend
        .start_scout(
            &program(&[NOP, JOLT_SUCCESS_WORD]),
            inputs(),
            no_scalar_domains(),
        )
        .unwrap();
    let segment = scout.next_segment().unwrap().unwrap();
    let mut fragment = Fragment::from_segment(&segment, scout.data()).unwrap();
    fragment.exit.registers[31] ^= 1;
    assert!(matches!(
        replay(&scout.expander(), fragment),
        Err(SegmentError::ExitMismatch { row: 1 })
    ));
    assert!(RecordDomains::new(
        Vec::new(),
        std::array::from_fn(|i| u8::from(i >= RecordType::LOAD_CLASSES)),
        1
    )
    .is_err());
    let mut rng = StdRng::seed_from_u64(17);
    for count in 0..=257 {
        let mut fragment = Fragment::from_segment(&segment, scout.data()).unwrap();
        fragment.exit.row = rng.gen_range(0..=2048);
        let fits = fragment.exit.row <= SEGMENT_ROWS as u64;
        assert_eq!(
            matches!(
                replay(&scout.expander(), fragment),
                Err(SegmentError::Geometry)
            ),
            !fits
        );

        let mut fragment = Fragment::from_segment(&segment, scout.data()).unwrap();
        fragment.exit.tape_cursor = rng.gen_range(0..=3);
        let fits = fragment.exit.tape_cursor == 0;
        assert_eq!(replay(&scout.expander(), fragment).is_ok(), fits);

        let arbitrary = Segment {
            entry: rng.gen(),
            ..segment
        };
        assert!(matches!(
            Fragment::from_segment(&arbitrary, scout.data()),
            Err(SegmentError::Geometry)
        ));

        let domain = rng.gen_range(0..64);
        let starts = [(RAM_START_ADDRESS, Some(domain))];
        let domains = RecordDomains::new(
            starts.to_vec(),
            std::array::from_fn(|i| u8::from(i >= RecordType::LOAD_CLASSES)),
            count,
        );
        assert_eq!(
            domains.is_ok(),
            count <= 256 && usize::from(domain.max(1)) < count
        );
    }
}

// keep: (c) a refused instruction leaves the preceding segment prefix replayable
#[test]
fn partial_segment_preserves_the_state_before_a_refused_row() {
    let cases = [
        (SourceTracerBackend::default(), 0x0000_00ef, true),
        (
            SourceTracerBackend::default().with_profile(Profile::RV64I.with(Extension::Xgf128)),
            0xc041_048b,
            false,
        ),
    ];
    for (backend, refused, self_jump) in cases {
        let mut scout = backend
            .start_scout(&program(&[NOP, refused]), inputs(), no_scalar_domains())
            .unwrap();
        let segment = scout.next_segment().unwrap().unwrap();
        let fragment = Fragment::from_segment(&segment, scout.data()).unwrap();
        assert_eq!(fragment.exit.pc, RAM_START_ADDRESS + 4);
        assert_eq!(fragment.exit.registers[0], 0);
        assert_eq!(replay(&scout.expander(), fragment).unwrap().len(), 1);
        let error = scout.next_segment().unwrap_err();
        if self_jump {
            assert!(matches!(
                error,
                SegmentError::Step(SourceTraceError::EndedWithoutHalt { .. })
            ));
        } else {
            assert!(matches!(
                error,
                SegmentError::Step(SourceTraceError::UnsupportedInstruction { .. })
            ));
        }
    }
}

// keep: (c) replay uses the scout's port post-words to update checkpoint word zero
#[test]
fn port_output_at_word_zero_is_compared_at_exit() {
    let call = KeccakCall::KeccakF;
    let mut backend =
        SourceTracerBackend::default().with_profile(Profile::RV64I.with(Extension::Xkeccak));
    backend.port_calls = Some(vec![(
        RAM_START_ADDRESS,
        MemoryCall::Keccak(KeccakCall::KeccakF),
    )]);
    let mut inputs = inputs();
    inputs.memory_config.max_input_size = 0;
    inputs.memory_config.max_trusted_advice_size = 0;
    inputs.memory_config.max_untrusted_advice_size = 0;
    inputs.memory_config.max_output_size = 256;
    let mut scout = backend
        .start_scout(
            &program(&[call.word(), JOLT_SUCCESS_WORD]),
            inputs,
            no_scalar_domains(),
        )
        .unwrap();
    let first = scout.lowest_address;
    scout.execution.cpu.write_register(10, first as i64);
    let segment = scout.next_segment().unwrap().unwrap();
    let expander = scout.expander();
    let mut slab = scout.take_data();
    let fragment = Fragment::from_segment(&segment, &slab).unwrap();
    assert_ne!(fragment.exit.word_zero, 0);
    let mut records = ExecutionRecords::default();
    expander
        .visit(fragment, Some(&mut records), |_, _| {
            Ok::<_, SegmentError>(())
        })
        .unwrap();
    let mut midpoint = [0; 25];
    crate::source_trace::port_tests::keccak_vectors::permute_rounds(&mut midpoint, 0..12);
    assert_eq!(records.keccak[0].s12[..25], midpoint);
    let mut missing = Fragment::from_segment(&segment, &slab).unwrap();
    missing.tape = &[];
    missing.exit.tape_cursor = missing.entry.tape_cursor;
    assert!(matches!(
        replay(&expander, missing),
        Err(SegmentError::TapeExhausted)
    ));

    let mut bad_address = Fragment::from_segment(&segment, &slab).unwrap();
    bad_address.entry.registers[9] = u64::MAX - 7;
    assert!(matches!(
        replay(&expander, bad_address),
        Err(SegmentError::Step(SourceTraceError::OutOfBounds { .. }))
    ));

    slab.post_words[0] ^= 1;
    let fragment = Fragment::from_segment(&segment, &slab).unwrap();
    assert!(matches!(
        expander.visit(fragment, Some(&mut ExecutionRecords::default()), |_, _| {
            Ok::<_, SegmentError>(())
        }),
        Err(SegmentError::ExitMismatch { row: 1 })
    ));
}

// keep: (c) recorded expansion recovers the quotient and slack for every modular arithmetic flavour.
#[test]
fn expansion_records_bigint_quotient_and_slack() {
    let integer = |words: &[u64]| {
        BigUint::from_bytes_le(
            &words
                .iter()
                .flat_map(|word| word.to_le_bytes())
                .collect::<Vec<_>>(),
        )
    };
    let operands = [[u64::MAX; 4], [7, 3, 0, 0], [0; 4]];
    for flavour in BigintFlavour::all() {
        let mut backend =
            SourceTracerBackend::default().with_profile(Profile::RV64I.with(Extension::Xbigint));
        backend.port_calls = Some(vec![(RAM_START_ADDRESS, MemoryCall::Bigint(flavour))]);
        let mut scout = backend
            .start_scout(
                &program(&[flavour.word(), JOLT_SUCCESS_WORD]),
                inputs(),
                no_scalar_domains(),
            )
            .unwrap();
        let cpu = &mut scout.execution.cpu;
        let base = cpu.ram.jolt_device.memory_layout.heap_end - 0x200;
        for (slot, words) in operands.iter().enumerate() {
            let address = base + 32 * slot as u64;
            cpu.write_register(10 + slot, address as i64);
            for (lane, &word) in words.iter().enumerate() {
                cpu.ram
                    .store_doubleword_raw(address + 8 * lane as u64, word);
            }
        }
        let segment = scout.next_segment().unwrap().unwrap();
        let fragment = Fragment::from_segment(&segment, scout.data()).unwrap();
        let mut records = ExecutionRecords::default();
        scout
            .expander()
            .visit(fragment, Some(&mut records), |_, _| {
                Ok::<_, SegmentError>(())
            })
            .unwrap();
        let [record] = records.bigint.as_slice() else {
            panic!("expected one bigint record");
        };
        let modulus = integer(&flavour.modulus());
        let a = integer(&operands[0]);
        let c = integer(record.outputs.result());
        let numerator = if flavour.is_inverse() {
            a * &c - 1_u8
        } else {
            a * integer(&operands[1]) - &c
        };
        assert_eq!(integer(record.outputs.quotient()) * &modulus, numerator);
        assert_eq!(integer(record.outputs.slack()) + c + 1_u8, modulus);
    }
}

// keep: (c) inadmissible caller layouts and compressed text profiles produce typed errors
#[test]
fn scout_checks_input_geometry_before_loading_the_elf() {
    let program = program(&[NOP, JOLT_SUCCESS_WORD]);
    let mut rng = StdRng::seed_from_u64(19);
    for _ in 0..64 {
        let mut inputs = inputs();
        inputs.memory_config.program_size = Some(u64::MAX - u64::from(rng.gen::<u16>()));
        assert!(SourceTracerBackend::default()
            .start_scout(&program, inputs, no_scalar_domains())
            .is_err());
    }
    let mut elf = program.elf_bytes().to_vec();
    elf[5] = 2;
    let wrong_endian = JoltProgram::from_elf_bytes(elf);
    assert!(matches!(
        SourceTracerBackend::default().start_scout(&wrong_endian, inputs(), no_scalar_domains()),
        Err(SegmentError::ElfEncoding),
    ));
    let mut mach_o = vec![0; 32];
    mach_o[..16].copy_from_slice(&[0xcf, 0xfa, 0xed, 0xfe, 2, 1, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0]);
    assert!(matches!(
        SourceTracerBackend::default().start_scout(
            &JoltProgram::from_elf_bytes(mach_o),
            inputs(),
            no_scalar_domains(),
        ),
        Err(SegmentError::ElfEncoding),
    ));
    let mut inputs = inputs();
    inputs.memory_config.program_size = Some(1);
    assert!(SourceTracerBackend::default()
        .start_scout(&program, inputs.clone(), no_scalar_domains())
        .is_err());
    assert!(matches!(
        SourceTracerBackend::default()
            .with_profile(Profile::RV64IMC)
            .start_scout(&program, inputs, no_scalar_domains()),
        Err(SegmentError::Compressed)
    ));
}

// keep: (c) the riscv-tests backing cap applies before an ELF section is loaded
#[test]
fn scout_checks_the_riscv_tests_backing_before_loading() {
    use common::constants::DEFAULT_HEAP_SIZE;
    use tracer::emulator::elf_analyzer::test_elf::TestSymbol;

    let address = RAM_START_ADDRESS + DEFAULT_HEAP_SIZE;
    let mut elf = build_elf64(
        &[JOLT_SUCCESS_WORD],
        &[TestSymbol {
            name: "tohost",
            value: address,
            info: 0x10,
            size: 8,
        }],
        StrtabOrder::GnuLd,
    );
    let sections = u64::from_le_bytes(elf[40..48].try_into().unwrap()) as usize;
    // ELF64 entry and the first (text) section's sh_addr.
    elf[24..32].copy_from_slice(&address.to_le_bytes());
    elf[sections + 80..sections + 88].copy_from_slice(&address.to_le_bytes());
    let program = JoltProgram::from_elf_bytes(elf);
    let mut inputs = inputs();
    inputs.memory_config.program_size = Some(DEFAULT_HEAP_SIZE + 4096);
    assert!(matches!(
        SourceTracerBackend::default().start_scout(&program, inputs, no_scalar_domains()),
        Err(SegmentError::Execution(SourceExecutionError::Source(
            SourceTraceError::OutOfBounds { address: rejected, .. },
        ))) if rejected == address
    ));
}

// keep: (c) scout initialization checks the file ranges of every ELF symbol table the loader reads
#[test]
fn scout_checks_each_elf_symbol_table() {
    use jolt_program::execution::TraceError;

    let mut elf = build_elf64(&[JOLT_SUCCESS_WORD], &[], StrtabOrder::GnuLd);
    let sections = u64::from_le_bytes(elf[40..48].try_into().unwrap()) as usize;
    let mut extra = elf[sections + 128..sections + 192].to_vec();
    extra[24..32].copy_from_slice(&((elf.len() + 64) as u64).to_le_bytes());
    elf[60..62].copy_from_slice(&6_u16.to_le_bytes());
    elf.extend(extra);
    let program = JoltProgram::from_elf_bytes(elf);
    assert!(matches!(
        SourceTracerBackend::default().start_scout(&program, inputs(), no_scalar_domains()),
        Err(SegmentError::Execution(SourceExecutionError::Trace(
            TraceError::Backend("ELF symbol data extends past the image")
        )))
    ));
}
