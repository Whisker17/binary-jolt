use std::num::NonZeroU64;

use crate::segment::{
    Checkpoint, CutState, RecordDomains, Scout, ScoutProducer, SegmentError, PAGE_WORDS,
};
use binary_jolt_arith::{family::capacity::RecordType, Addon, Bytecode, Configuration};
use binary_jolt_trace::preprocess_with_configuration;
use blake3::Hash;

use super::*;
use crate::transpile::{
    base_packets::release::BaseKey, release::release_key, NativeBaseProgram, NativeSegmentOptions,
    NativeSegmentProgram, Optimization,
};

#[test]
fn base_packet_reads_advice_words_and_zero_padded_tail() {
    let mut fixture = Fixture::new();
    fixture.inputs.memory_config.max_untrusted_advice_size = 16;
    let word = 0x8007_0605_0403_0201_u64;
    fixture.inputs.untrusted_advice = [word.to_le_bytes().as_slice(), &[0xab]].concat();
    let base = fixture.layout().untrusted_advice_start;
    fixture.address(10, base);
    fixture
        .words
        .extend([immediate(3, 0, 11, 10, 7), immediate(3, 3, 12, 10, 8), HALT]);
    let config = Configuration::RV64I;
    let mode = DecodeMode::DataHoles;
    let elf = build_elf64(&fixture.words, &[], StrtabOrder::GnuLd);
    let prepared =
        preprocess_with_configuration(&elf, fixture.inputs.memory_config, mode, config).unwrap();
    let program = BinaryJoltProgram::from_elf_bytes_with_profile(elf, config.source_profile());
    fixture.inputs.memory_config = prepared.memory_config;
    let native = NativeBaseProgram::compile(&program, mode, &prepared.bytecode, None).unwrap();
    let mut capture = native
        .start_capture(&program, fixture.inputs, CHUNK)
        .unwrap();
    let packet = capture.next_packet(CHUNK).unwrap().unwrap();
    assert_eq!(packet.old_words(), &[word, 0xab]);
    assert_eq!(packet.end().registers[11], (-128_i64) as u64);
    assert_eq!(packet.end().registers[12], 0xab);
    let bounds = capture.finish().unwrap().dimensions.ram_bounds;
    assert_eq!(bounds.min().map(NonZeroU64::get), Some(base));
    assert_eq!(bounds.max().map(NonZeroU64::get), Some(base + 8));
}

#[test]
fn base_packet_resumes_after_native_backward_edge_at_exact_budget() {
    let mut fixture = Fixture::new();
    fixture.words.extend([
        immediate(0x13, 0, 2, 0, 600),
        immediate(0x13, 0, 1, 1, 1),
        branch(1, 1, 2, -4),
        HALT,
    ]);
    let configuration = Configuration::RV64I;
    let elf = build_elf64(&fixture.words, &[], StrtabOrder::GnuLd);
    let mode = DecodeMode::DataHoles;
    let preprocessed =
        preprocess_with_configuration(&elf, fixture.inputs.memory_config, mode, configuration)
            .unwrap();
    let program =
        BinaryJoltProgram::from_elf_bytes_with_profile(elf, configuration.source_profile());
    fixture.inputs.memory_config = preprocessed.memory_config;
    let compiler = b"fixed compiler identity";
    assert_eq!(
        BaseKey::new(&program, mode, &preprocessed.bytecode).with_compiler(compiler),
        release_key(
            b"jolt-native-base-release-v1\0",
            blake3::hash(program.elf_bytes()),
            Hash::from_hex("68ba0b607cde21b2bb4f021acca565b9214c05037e35a94aafb0c3b4266a2cbd")
                .unwrap(),
            compiler,
            Optimization::O0,
        )
    );
    let native = NativeBaseProgram::compile(&program, mode, &preprocessed.bytecode, None).unwrap();
    let mut execution = native
        .start_capture(&program, fixture.inputs, CHUNK)
        .unwrap();

    let first = execution.next_packet(1031).unwrap().unwrap();
    assert_eq!(first.end().source_row, 1031);
    assert_eq!(first.end().pc, ENTRY + 4);
    assert_eq!(first.end().registers[1], 515);
    assert!(!first.reached_guest_end());

    let last = execution.next_packet(1024).unwrap().unwrap();
    assert_eq!(first.end(), last.start());
    assert_eq!(last.end().source_row, 1 + 2 * 600);
    assert_eq!(last.end().pc, ENTRY + 12);
    assert_eq!(last.end().registers[1], 600);
    assert!(last.reached_guest_end());
}

pub(in crate::transpile) fn scout_cuts<const N: usize>(
    program: &BinaryJoltProgram,
    mode: DecodeMode,
    bytecode: &Bytecode,
    inputs: TraceInputs,
    rows: [usize; N],
) -> (CutState, [CutState; N], Scout) {
    let domains = RecordDomains::new(
        Vec::new(),
        std::array::from_fn(|i| u8::from(i >= RecordType::LOAD_CLASSES)),
        2,
    )
    .unwrap();
    let native = NativeSegmentProgram::compile(
        program,
        mode,
        bytecode,
        None,
        &domains,
        NativeSegmentOptions::default(),
    )
    .unwrap();
    let mut scout = native.start(inputs).unwrap();
    assert_eq!(scout.producer(), ScoutProducer::Native);
    let initial = scout.cut_state();
    let segment = scout.next_segment().unwrap().unwrap();
    let mut points = Vec::new();
    let mut row = 0;
    scout
        .replay_boundary(&segment, |_, replay| {
            row += 1;
            if rows.get(points.len()) == Some(&row) {
                points.push(replay.cut_at(row as u64)?);
            }
            Ok::<_, SegmentError>(())
        })
        .unwrap()
        .unwrap();
    let (data, mut versions) = scout.take_boundary_data();
    let cuts = std::array::from_fn(|i| versions.publish(&points[i], &data.tape).unwrap());
    assert!(scout.next_segment().unwrap().is_none());
    (initial, cuts, scout)
}

pub(in crate::transpile) fn registers(checkpoint: &Checkpoint) -> [u64; 32] {
    let mut registers = [0; 32];
    registers[1..].copy_from_slice(&checkpoint.registers[..31]);
    registers
}

pub(in crate::transpile) fn word_at(state: &CutState, lowest: u64, address: u64) -> u64 {
    state
        .ram
        .words_from(((address - lowest) / 8) as usize)
        .first()
        .copied()
        .unwrap_or_default()
}

// keep: (c) fixed guest stores and packet capture check the RAM at a replayed cut
#[test]
fn base_packet_scout_publishes_live_ram_across_a_page_boundary() {
    let mut fixture = Fixture::new();
    fixture.inputs.memory_config.heap_size = 1 << 16;
    let limit = ENTRY + (1 << 15);
    fixture.address(10, limit - 1);
    fixture
        .words
        .extend([immediate(0x13, 0, 11, 0, 0x123), store(3, 10, 11, 0)]);
    fixture.words.extend([0x13; 80]);
    fixture
        .words
        .extend([immediate(3, 3, 12, 10, 0), store(3, 10, 0, 0), HALT]);
    let seam = fixture.words.len() - 3;
    let config = Configuration::RV64I.with(Addon::Zicclsm);
    let mode = DecodeMode::DataHoles;
    let elf = build_elf64(&fixture.words, &[], StrtabOrder::GnuLd);
    let preprocessed =
        preprocess_with_configuration(&elf, fixture.inputs.memory_config, mode, config).unwrap();
    let program = BinaryJoltProgram::from_elf_bytes_with_profile(elf, config.source_profile());
    fixture.inputs.memory_config = preprocessed.memory_config;
    let artifact = NativeBaseProgram::compile_profiled_binary(
        &program,
        mode,
        &preprocessed.bytecode,
        &[ENTRY],
    )
    .unwrap();
    // SAFETY: this test loads bytes produced immediately above for this image.
    let (native, _) = unsafe {
        NativeBaseProgram::preload(
            &program,
            mode,
            &preprocessed.bytecode,
            fixture.inputs.memory_config,
            None,
            &artifact.bytes,
        )
    }
    .unwrap();
    let mut capture = native
        .start_preloaded(fixture.inputs.clone(), CHUNK)
        .unwrap();
    let (initial, [cut], mut scout) = scout_cuts(
        &program,
        mode,
        &preprocessed.bytecode,
        fixture.inputs,
        [seam],
    );
    let boundary = capture.next_packet(seam).unwrap().unwrap().end();
    assert_eq!(boundary.pc, cut.checkpoint.pc);
    assert_eq!(boundary.adapted_row as u64, cut.checkpoint.row);
    assert_eq!(boundary.registers, registers(&cut.checkpoint));
    assert_eq!(boundary.ram_zero, cut.checkpoint.word_zero);
    let lowest = preprocessed.bytecode.lowest_address();
    let terminal = scout.cut_state();
    for state in [&initial, &terminal] {
        assert_eq!(word_at(state, lowest, limit - 8), 0);
        assert_eq!(word_at(state, lowest, limit), 0);
    }
    assert_eq!(word_at(&cut, lowest, limit - 8), 0x2300_0000_0000_0000);
    assert_eq!(word_at(&cut, lowest, limit), 1);
    let last = capture.next_packet(3).unwrap().unwrap();
    assert_eq!(last.end().registers[12], 0x123);
    assert_eq!(last.end().registers, registers(&terminal.checkpoint));
    assert!(last.reached_guest_end());
}

// keep: (c) refreshing two pages preserves the older version and the high word.
#[test]
fn published_pages_preserve_both_sides_of_a_boundary_store() {
    let mut fixture = Fixture::new();
    fixture.inputs.memory_config.heap_size = 1 << 17;
    let lowest = fixture.layout().get_lowest_address();
    let page_bytes = 8 * PAGE_WORDS;
    let limit = lowest + ((ENTRY - lowest) / page_bytes + 2) * page_bytes;
    fixture.address(10, limit - 8);
    fixture
        .words
        .extend([immediate(0x13, 0, 11, 0, 7), store(3, 10, 11, 0)]);
    let seam = fixture.words.len();
    fixture.words.extend([
        immediate(0x13, 0, 11, 0, 9),
        store(3, 10, 11, 8),
        immediate(0x13, 0, 11, 0, 8),
        store(3, 10, 11, 0),
        HALT,
    ]);
    let mode = DecodeMode::Strict;
    let program = fixture.program();
    let prepared = preprocess_with_configuration(
        program.elf_bytes(),
        fixture.inputs.memory_config,
        mode,
        Configuration::RV64I,
    )
    .unwrap();
    fixture.inputs.memory_config = prepared.memory_config;
    let (_, [first, second], _) = scout_cuts(
        &program,
        mode,
        &prepared.bytecode,
        fixture.inputs,
        [seam, fixture.words.len() - 1],
    );
    assert_eq!(lowest, prepared.bytecode.lowest_address());
    assert_eq!(word_at(&first, lowest, limit - 8), 7);
    assert_eq!(word_at(&first, lowest, limit), 0);
    assert_eq!(word_at(&second, lowest, limit - 8), 8);
    assert_eq!(word_at(&second, lowest, limit), 9);
    assert_eq!(second.ram.nonzero_extent(), (limit - lowest) / 8 + 1);
}

// keep: (a) the scout rejects images and copy destinations outside the RAM domain.
#[test]
fn page_publication_enforces_ram_capacity() {
    let mut fixture = Fixture::new();
    fixture.words.push(HALT);
    let program = fixture.program();
    let backend = SourceTracerBackend::default();
    let start = |index| {
        backend.start_scout_with_ram(
            &program,
            fixture.inputs.clone(),
            RecordDomains::new(
                Vec::new(),
                std::array::from_fn(|i| u8::from(i >= RecordType::LOAD_CLASSES)),
                2,
            )
            .unwrap(),
            Some(&[(index, 1)]),
        )
    };
    let words = fixture.layout().max_ram_k().unwrap();
    assert!(start(words as u64).is_err());
    let state = start(words as u64 - 1).unwrap().cut_state();
    assert!(state.ram.copy_into(&mut vec![0; words - 1]).is_err());
    let mut full = vec![0; words];
    state.ram.copy_into(&mut full).unwrap();
    assert_eq!(full.last(), Some(&1));
}

// keep: (a) Base preload checks guest identity before exposing cut facts.
#[test]
fn preloaded_base_cut_facts_keep_transient_ram_zero() {
    let configuration = Configuration::RV64I.with(Addon::Zicclsm);
    let mut fixture = Fixture::new();
    let address = ENTRY + 0x2000;
    fixture.address(10, address);
    let addi = fixture.words.len();
    fixture.words.extend([
        immediate(0x13, 0, 13, 0, 1),
        store(3, 10, 13, 8),
        0x8001_0737, // lui x14, 0x80010
    ]);
    // The final straddle is the last instruction in its generated region.
    fixture.words.resize(255, immediate(0x13, 0, 0, 0, 0));
    let origin = ENTRY + 4 * fixture.words.len() as u64;
    fixture.words.extend([store(2, 10, 14, 7), HALT]);
    let elf = build_elf64(&fixture.words, &[], StrtabOrder::GnuLd);
    let mode = DecodeMode::DataHoles;
    let prepared =
        preprocess_with_configuration(&elf, fixture.inputs.memory_config, mode, configuration)
            .unwrap();
    let program =
        BinaryJoltProgram::from_elf_bytes_with_profile(elf, configuration.source_profile());
    fixture.inputs.memory_config = prepared.memory_config;

    let artifact = NativeBaseProgram::compile_binary(&program, mode, &prepared.bytecode).unwrap();
    assert_eq!(&artifact.bytes[..artifact.key.len()], &artifact.key);
    let load = |mode| {
        // SAFETY: the fixture compiled these bytes locally for this image and CPU.
        unsafe {
            NativeBaseProgram::preload(
                &program,
                mode,
                &prepared.bytecode,
                prepared.memory_config,
                None,
                &artifact.bytes,
            )
        }
    };
    let (native, preload) = load(mode).unwrap();
    assert!(preload.translation.compile.is_zero());
    assert!(matches!(
        load(DecodeMode::Strict),
        Err(TranspileError::Identity)
    ));
    fixture.words[addi] = immediate(0x13, 0, 13, 0, 2);
    let changed = build_elf64(&fixture.words, &[], StrtabOrder::GnuLd);
    let changed_bytecode =
        preprocess_with_configuration(&changed, prepared.memory_config, mode, configuration)
            .unwrap()
            .bytecode;
    let changed =
        BinaryJoltProgram::from_elf_bytes_with_profile(changed, configuration.source_profile());
    assert!(matches!(
        // SAFETY: locally compiled code with the same ABI, differing only in an ADDI immediate.
        unsafe {
            NativeBaseProgram::preload(
                &changed,
                mode,
                &changed_bytecode,
                prepared.memory_config,
                None,
                &artifact.bytes,
            )
        },
        Err(TranspileError::Identity)
    ));
    let (other, _) = load(mode).unwrap();

    let mut wrong_inputs = fixture.inputs.clone();
    wrong_inputs.memory_config.heap_size += 8;
    assert!(native.start_preloaded(wrong_inputs, CHUNK).is_err());

    let second_word = (address + 8 - prepared.bytecode.lowest_address()) / 8;
    let mut transitions = Vec::new();
    let mut straddle_cursor = None;
    let mut rows = 0;
    let source_rows = fixture.words.len() - 1;
    let mut execution = native.start_preloaded(fixture.inputs, source_rows).unwrap();
    let packet = execution.next_packet(source_rows).unwrap().unwrap();
    assert!(packet.reached_guest_end());
    assert!(matches!(
        other.visit_cut_facts(&packet, |_, _| panic!("packet belongs to another producer")),
        Err(TranspileError::Identity)
    ));
    native
        .visit_cut_facts(&packet, |fact, cursor| {
            let row = prepared.bytecode.rows()[fact.bytecode_index as usize];
            rows += 1;
            if fact.ram_word_index == second_word {
                transitions.push((fact.ram_pre_value, fact.ram_post_value));
            }
            if row.pc == origin {
                assert_eq!(fact.next_pc, origin + 4);
                assert_eq!(fact.ram_word_index + 1, second_word);
                straddle_cursor = cursor;
            }
            Ok(())
        })
        .unwrap();
    assert_eq!(rows, source_rows);
    assert_eq!(transitions, [(0, 1)]);
    let cursor = straddle_cursor.unwrap();
    assert_eq!(cursor.source_row, source_rows);
    assert_eq!(cursor.adapted_row, source_rows);
    assert_eq!(cursor.second_words, 1);
    assert_eq!(cursor.old_words, 2);
    let live = execution.checkpoint().unwrap();
    let reconstructed = native.cut_checkpoint(&packet, cursor).unwrap();
    for checkpoint in [live, reconstructed] {
        assert_eq!(checkpoint.cursor, cursor);
        assert_eq!(checkpoint.pc, origin + 4);
        assert_eq!(checkpoint.registers, packet.end().registers);
        assert_eq!(checkpoint.ram_zero, packet.end().ram_zero);
    }
    assert!(execution.next_packet(1).unwrap().is_none());
    let output = execution.finish().unwrap();
    assert_eq!(output.dimensions.trace_length, source_rows);
}

#[test]
fn base_packet_capture_reports_an_entry_halt_without_executing_rows() {
    let configuration = Configuration::RV64I.with(Addon::Zicclsm);
    let mut fixture = Fixture::new();
    let mode = DecodeMode::Strict;
    let elf = build_elf64(&[HALT], &[], StrtabOrder::GnuLd);
    let prepared =
        preprocess_with_configuration(&elf, fixture.inputs.memory_config, mode, configuration)
            .unwrap();
    let program =
        BinaryJoltProgram::from_elf_bytes_with_profile(elf, configuration.source_profile());
    fixture.inputs.memory_config = prepared.memory_config;
    let native = NativeBaseProgram::compile(&program, mode, &prepared.bytecode, None).unwrap();

    let mut packets = Vec::new();
    let output = native
        .capture(&program, fixture.inputs, 1, 0, |packet| {
            packets.push(packet);
            Ok(())
        })
        .unwrap();
    let [packet] = &packets[..] else {
        panic!("expected one terminal packet");
    };
    assert!(packet.reached_guest_end());
    assert_eq!(packet.start(), packet.end());
    assert_eq!(packet.end().pc, ENTRY);
    assert_eq!(output.dimensions.trace_length, 0);
    assert!(!output.device.panic);
}

// keep: (e) prepared segment key bound to one domain table rejects a smaller domain table without populating the process cache
#[test]
fn prepared_segment_key_rejects_smaller_domain_table_without_caching() {
    let configuration = Configuration::RV64I;
    let fixture = Fixture::new();
    let mode = DecodeMode::DataHoles;
    let elf = build_elf64(
        &[immediate(0x13, 0, 5, 0, 0x12d), HALT],
        &[],
        StrtabOrder::GnuLd,
    );
    let prepared =
        preprocess_with_configuration(&elf, fixture.inputs.memory_config, mode, configuration)
            .unwrap();
    let program =
        BinaryJoltProgram::from_elf_bytes_with_profile(elf, configuration.source_profile());
    let larger =
        RecordDomains::new(vec![(ENTRY, Some(2))], [0; RecordType::STRADDLE_CLASSES], 3).unwrap();
    let smaller = RecordDomains::new(Vec::new(), [0; RecordType::STRADDLE_CLASSES], 1).unwrap();
    let options = NativeSegmentOptions::default();
    let key = NativeSegmentProgram::prepare_key(
        &program,
        mode,
        &prepared.bytecode,
        None,
        larger,
        options,
    )
    .unwrap();
    assert!(matches!(
        NativeSegmentProgram::warm_disk_cached_with_key(
            &key,
            &program,
            mode,
            &prepared.bytecode,
            None,
            &smaller,
            options,
        ),
        Err(TranspileError::Identity)
    ));
    assert!(matches!(
        NativeSegmentProgram::load_disk_cached_with_key(
            &key,
            &program,
            mode,
            &prepared.bytecode,
            None,
            &smaller,
            options,
        ),
        Err(TranspileError::Identity)
    ));
    let cached =
        |domains| NativeSegmentProgram::cached(&program, mode, &prepared.bytecode, None, domains);
    assert!(cached(key.domains()).is_none());
    assert!(cached(&smaller).is_none());
}

// keep: (b) joined loader threads hashing >= 65,536 rows never deadlock when every global Rayon worker is blocked
#[test]
fn prepare_key_on_joined_os_thread_does_not_deadlock_saturated_global_rayon_pool() {
    use std::{
        sync::{mpsc, Arc, Barrier},
        thread,
        time::Duration,
    };

    const LARGE_ROWS: usize = 65_536;
    let configuration = Configuration::RV64I;
    let fixture = Fixture::new();
    let mode = DecodeMode::DataHoles;
    let mut words = vec![0x0000_0013_u32; LARGE_ROWS - 1];
    words.push(HALT);
    let elf = build_elf64(&words, &[], StrtabOrder::GnuLd);
    let prepared =
        preprocess_with_configuration(&elf, fixture.inputs.memory_config, mode, configuration)
            .unwrap();
    assert!(prepared.bytecode.decoded_rows().len() >= LARGE_ROWS);
    assert_eq!(
        BaseKey::plan_hash_with_workers(mode, &prepared.bytecode, 1),
        BaseKey::plan_hash_with_workers(mode, &prepared.bytecode, 4)
    );
    let program = Arc::new(BinaryJoltProgram::from_elf_bytes_with_profile(
        elf,
        configuration.source_profile(),
    ));
    let bytecode = Arc::new(prepared.bytecode);
    let domains =
        Arc::new(RecordDomains::new(Vec::new(), [0; RecordType::STRADDLE_CLASSES], 1).unwrap());

    let workers = rayon::current_num_threads();
    let barrier = Arc::new(Barrier::new(workers));
    let (tx, rx) = mpsc::sync_channel(1);
    let _ = thread::spawn(move || {
        let completed = rayon::broadcast(|_| {
            let _ = barrier.wait();
            thread::scope(|scope| {
                let handle = scope.spawn(|| {
                    NativeSegmentProgram::prepare_key(
                        &program,
                        mode,
                        &*bytecode,
                        None,
                        Arc::clone(&domains),
                        NativeSegmentOptions::default(),
                    )
                });
                handle.join().unwrap().unwrap().domains().starts().len()
            })
        });
        let _ = tx.send(completed.len());
    });
    let completed = rx.recv_timeout(Duration::from_secs(15)).unwrap();
    assert_eq!(completed, workers);
}
