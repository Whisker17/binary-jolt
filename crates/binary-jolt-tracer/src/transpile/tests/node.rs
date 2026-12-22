use std::sync::Arc;

use binary_jolt_arith::{integer::MOpcode, Addon, Configuration, KeccakCall};
use binary_jolt_trace::preprocess_with_configuration;
use common::protected_words::ProtectedWords;

use super::*;
use crate::transpile::{
    compile_node_binary, execute_fresh_node, execute_node, preload_node_binary,
    preload_node_binary_with_memory, NativeNodeProgram, NativeNodeRequest, NATIVE_NODE_LANE_ROWS,
};

#[test]
fn native_node_rejects_an_unaligned_pc() {
    let mut fixture = Fixture::new();
    fixture.words.push(jump(0, 2));
    let mode = DecodeMode::Strict;
    let program = fixture.program();
    let preprocessed = preprocess_with_configuration(
        program.elf_bytes(),
        fixture.inputs.memory_config,
        mode,
        Configuration::RV64I,
    )
    .unwrap();
    fixture.inputs.memory_config = preprocessed.memory_config;
    assert!(matches!(
        execute_node(
            &program,
            NativeNodeRequest {
                inputs: fixture.inputs,
                bytecode: &preprocessed.bytecode,
                decode: mode,
                protected_words: None,
                max_source_rows: CHUNK,
            }
        ),
        Err(TranspileError::Trace(SourceExecutionError::Source(
            SourceTraceError::PcOutsideProgram { pc }
        ))) if pc == ENTRY + 2
    ));
}

#[test]
fn native_node_ram_keeps_old_words_and_checks_protected_stores() {
    let mut fixture = Fixture::new();
    let address = ENTRY + 0x2000;
    fixture.address(10, address);
    let write_pc = fixture.pc() + 4;
    fixture.words.extend([
        immediate(0x13, 0, 11, 0, -2),
        store(3, 10, 11, 0),
        immediate(3, 0, 12, 10, 7),
        HALT,
    ]);
    let decode = DecodeMode::Strict;
    let program = fixture.program();
    let preprocessed = preprocess_with_configuration(
        program.elf_bytes(),
        fixture.inputs.memory_config,
        decode,
        Configuration::RV64I,
    )
    .unwrap();
    fixture.inputs.memory_config = preprocessed.memory_config;
    let layout = fixture.layout();
    let request = |protected_words| NativeNodeRequest {
        inputs: fixture.inputs.clone(),
        bytecode: &preprocessed.bytecode,
        decode,
        protected_words,
        max_source_rows: CHUNK,
    };
    let output = execute_node(&program, request(None)).unwrap();
    assert_eq!(output.trace.words(), &[0, u64::MAX - 1]);
    assert_eq!(output.dimensions.ram_bounds.max().unwrap().get(), address);
    assert_eq!(
        output.trace.checkpoints().last().unwrap().registers[12],
        u64::MAX
    );

    let protected =
        ProtectedWords::new(&layout, address, 1, layout.max_ram_k().unwrap() as u64).unwrap();
    assert!(matches!(
        execute_node(&program, request(Some(protected))),
        Err(TranspileError::Trace(SourceExecutionError::Source(SourceTraceError::OutOfBounds {
            pc,
            address: rejected,
        }))) if rejected == address && pc == write_pc
    ));
}

#[test]
fn native_node_rejects_stores_that_change_code() {
    let mut fixture = Fixture::new();
    let address = ENTRY;
    fixture.address(10, address);
    let pc = fixture.pc();
    fixture.words.push(store(3, 10, 0, 0));
    fixture.words.push(HALT);
    let decode = DecodeMode::Strict;
    let program = fixture.program();
    let preprocessed = preprocess_with_configuration(
        program.elf_bytes(),
        fixture.inputs.memory_config,
        decode,
        Configuration::RV64I,
    )
    .unwrap();
    fixture.inputs.memory_config = preprocessed.memory_config;
    let request = NativeNodeRequest {
        inputs: fixture.inputs,
        bytecode: &preprocessed.bytecode,
        decode,
        protected_words: None,
        max_source_rows: CHUNK,
    };
    assert!(matches!(
        execute_node(&program, request),
        Err(TranspileError::Trace(SourceExecutionError::Source(SourceTraceError::StoreToProgramText {
            pc: fault_pc, address: fault_address,
        }))) if fault_pc == pc && fault_address == address
    ));
}

#[test]
fn fresh_node_rewrites_footer_and_checks_padded_m_count() {
    let configuration = Configuration::RV64I.with(Addon::M);
    let mut fixture = Fixture::new();
    let mut target = [0_u64; MOpcode::ALL.len()];
    target[MOpcode::MUL as usize] = 2;
    fixture.inputs.untrusted_advice = target.into_iter().flat_map(u64::to_le_bytes).collect();
    fixture.inputs.memory_config.max_untrusted_advice_size =
        fixture.inputs.untrusted_advice.len().next_power_of_two() as u64;
    let layout = fixture.layout();
    fixture.address(10, layout.untrusted_advice_start);
    fixture.words.extend([
        immediate(3, 3, 12, 10, 0),
        immediate(0x13, 0, 13, 0, 2),
        register(0x33, 0, 1, 15, 12, 13),
        branch(0, 12, 13, 8),
        register(0x33, 0, 1, 15, 12, 13),
        HALT,
    ]);
    let elf = build_elf64(&fixture.words, &[], StrtabOrder::GnuLd);
    let decode = DecodeMode::Strict;
    let preprocessed =
        preprocess_with_configuration(&elf, fixture.inputs.memory_config, decode, configuration)
            .unwrap();
    let program =
        BinaryJoltProgram::from_elf_bytes_with_profile(elf, configuration.source_profile());
    fixture.inputs.memory_config = preprocessed.memory_config;
    let request = NativeNodeRequest {
        inputs: fixture.inputs,
        bytecode: &preprocessed.bytecode,
        decode,
        protected_words: None,
        max_source_rows: CHUNK,
    };
    let output = execute_fresh_node(&program, request, target).unwrap();
    assert_eq!(output.trace.m_counts, target);
    let pass = output.trace.calibration.unwrap();
    assert_eq!(pass.natural_m_counts[MOpcode::MUL as usize], 1);
    assert_eq!(&output.device.untrusted_advice[..8], &1_u64.to_le_bytes());
}

// keep: (a) release preload checks the guest image before using its cached translation.
#[test]
fn node_release_artifact_loads_without_compilation_and_checks_identity() {
    let mut fixture = Fixture::new();
    let layout = fixture.layout();
    fixture.address(10, layout.output_start);
    let addi = fixture.words.len();
    fixture
        .words
        .extend([immediate(0x13, 0, 11, 0, 47), store(3, 10, 11, 0), HALT]);
    let decode = DecodeMode::Strict;
    let program = fixture.program();
    let preprocessed = preprocess_with_configuration(
        program.elf_bytes(),
        fixture.inputs.memory_config,
        decode,
        Configuration::RV64I,
    )
    .unwrap();
    fixture.inputs.memory_config = preprocessed.memory_config;
    let bytecode = &preprocessed.bytecode;
    let artifact = compile_node_binary(&program, bytecode, decode).unwrap();
    assert!(matches!(
        // SAFETY: these are our locally compiled bytes. The decode mismatch
        // is rejected before loading code.
        unsafe { preload_node_binary(&program, bytecode, DecodeMode::DataHoles, &artifact.bytes) },
        Err(TranspileError::Identity)
    ));
    // SAFETY: the artifact was built just above for this exact request and host.
    let loaded = unsafe {
        preload_node_binary_with_memory(
            &program,
            bytecode,
            decode,
            fixture.inputs.memory_config,
            &artifact.bytes,
        )
    }
    .unwrap();
    assert!(loaded.translation.compile.is_zero());
    fixture.words[addi] = immediate(0x13, 0, 11, 0, 48);
    let changed = fixture.program();
    let changed_bytecode = preprocess_with_configuration(
        changed.elf_bytes(),
        preprocessed.memory_config,
        decode,
        Configuration::RV64I,
    )
    .unwrap()
    .bytecode;
    assert!(matches!(
        // SAFETY: locally compiled code with the same ABI, differing only in an ADDI immediate.
        unsafe { preload_node_binary(&changed, &changed_bytecode, decode, &artifact.bytes) },
        Err(TranspileError::Identity)
    ));
    let actual = execute_node(
        &program,
        NativeNodeRequest {
            inputs: fixture.inputs,
            bytecode,
            decode,
            protected_words: None,
            max_source_rows: CHUNK,
        },
    )
    .unwrap();
    assert_eq!(actual.device.outputs, 47_u64.to_le_bytes());
    assert!(actual.trace.translation.generate.is_zero());
    assert!(actual.trace.translation.compile.is_zero());
    assert!(actual.trace.translation.load.is_zero());
}

// keep: (c) Node replay and compact lanes across a port call match the interpreter and FIPS 202.
#[test]
fn native_node_executes_a_registered_port_call_in_replay_and_compact_modes() {
    const STATE_WORDS: usize = 25;
    // FIPS 202 Keccak-f[1600] on zero state.
    const FIRST_WORD: u64 = 0xf125_8f79_40e1_dde7;
    const LAST_WORD: u64 = 0xeaf1_ff7b_5cec_a249;
    let configuration = Configuration::RV64I.with(Addon::Xkeccak);
    let mut fixture = Fixture::new();
    let layout = fixture.layout();
    let state_address = ENTRY + 0x2000;
    let store_offset = 256;
    let gap = layout.output_end;
    fixture.address(10, state_address);
    fixture.address(11, layout.untrusted_advice_start);
    fixture
        .words
        .extend([immediate(3, 3, 12, 11, 0), store(3, 10, 12, store_offset)]);
    let call_row = NATIVE_NODE_LANE_ROWS - 1;
    fixture.words.resize(call_row, immediate(0x13, 0, 0, 0, 0));
    fixture.words.push(KeccakCall::KeccakF.word());
    fixture.address(13, layout.output_start);
    fixture.address(14, gap);
    fixture.words.extend([
        store(3, 13, 12, 0),
        immediate(0x13, 0, 15, 0, 1),
        store(3, 14, 15, 0),
        HALT,
    ]);
    let elf = build_elf64(&fixture.words, &[], StrtabOrder::GnuLd);
    let decode = DecodeMode::Strict;
    let preprocessed =
        preprocess_with_configuration(&elf, fixture.inputs.memory_config, decode, configuration)
            .unwrap();
    let program = Arc::new(BinaryJoltProgram::from_elf_bytes_with_profile(
        elf,
        configuration.source_profile(),
    ));
    fixture.inputs.memory_config = preprocessed.memory_config;
    let layout = fixture.layout();
    let bytecode = &preprocessed.bytecode;
    let interpreter = SourceTracerBackend::for_bytecode(bytecode, decode)
        .trace(&program, fixture.inputs.clone())
        .unwrap();

    let replay = execute_node(
        &program,
        NativeNodeRequest {
            inputs: fixture.inputs.clone(),
            bytecode,
            decode,
            protected_words: None,
            max_source_rows: CHUNK,
        },
    )
    .unwrap();
    assert_eq!(replay.device, interpreter.device);
    assert_eq!(replay.final_memory, interpreter.final_memory);
    let expanded = replay.trace.expand_keccak().unwrap();
    compare_rows(&expanded.rows, &interpreter.trace);
    let mut observed = Vec::new();
    SourceTracerBackend::for_bytecode(bytecode, decode)
        .try_execute_keccak_observed_with_ports(
            &program,
            fixture.inputs.clone(),
            |_, _, _| Ok(()),
            |record| observed.push(record),
        )
        .unwrap();
    assert_eq!(expanded.ports, observed);
    let [call] = &expanded.ports[..] else {
        panic!("one port record");
    };
    assert_eq!(call.cycle, call_row);
    let state = &call.ports[0];
    assert_eq!(state.first_address, state_address);
    assert_eq!(
        state.pre_words[0] ^ state.xor_deltas.as_ref().unwrap()[0],
        FIRST_WORD
    );

    let artifact = compile_node_binary(&program, bytecode, decode).unwrap();
    // SAFETY: the local compiler produced these bytes for this program and host.
    let native = unsafe {
        NativeNodeProgram::preload(
            program,
            bytecode,
            decode,
            preprocessed.memory_config,
            &artifact.bytes,
        )
    }
    .unwrap();
    let mut output = native
        .execute_compact(fixture.inputs, None, 2 * NATIVE_NODE_LANE_ROWS)
        .unwrap();
    assert_eq!(output.device, interpreter.device);
    assert_eq!(
        output.trace.final_pc,
        interpreter.trace.last().unwrap().next_pc()
    );
    {
        let mut lanes = output.trace.compact_lanes().unwrap();
        assert_eq!(lanes.len(), 2);
        let first = lanes.next().unwrap();
        let last = lanes.next().unwrap();
        assert_eq!(first.start.source_row, 0);
        assert_eq!(first.start.ram_zero, 0x81ef);
        assert_eq!(first.old_words, &[0xcdab, 0]);
        assert_eq!(first.end.source_row, call_row + 1);
        assert_eq!(first.end.pc, interpreter.trace[call_row].next_pc());
        assert_eq!(first.end, last.start);
        assert!(!first.reached_guest_end);
        assert!(last.reached_guest_end);
        assert_eq!(last.end.source_row, interpreter.dimensions.trace_length);
        assert_eq!(last.old_words, &[0, 0]);
    }

    let words = layout.max_ram_k().unwrap();
    let ram = output
        .trace
        .take_compact_final_ram(&layout, words, &output.device)
        .unwrap();
    for (address, expected) in [
        (layout.trusted_advice_start, 0x81ef),
        (layout.untrusted_advice_start, 0xcdab),
        (layout.input_start, 0x8123_4567_9001_ff80),
        (layout.output_start, 0xcdab),
        (gap, 1),
        (state_address, FIRST_WORD),
        (state_address + ((STATE_WORDS - 1) * 8) as u64, LAST_WORD),
        (state_address + store_offset as u64, 0xcdab),
    ] {
        assert_eq!(
            ram[layout.remapped_word_address(address).unwrap() as usize],
            expected
        );
    }
}

// keep: (c) native node replay matches the portable tracer across the full node ISA and row cap
#[test]
fn native_node_replay_matches_interpreter_for_full_node_isa() {
    let configuration = Configuration::ALL_ON.with(Addon::Xbigint);
    let mut fixture = Fixture::new();
    let layout = fixture.layout();
    let scratch = ENTRY + 0x2000;
    let state = ENTRY + 0x2200;
    fixture.address(10, state);
    fixture.address(11, scratch);
    fixture.address(13, layout.output_start);
    fixture.words.extend([
        // Populate two adjacent RAM words, exercise in-word unaligned and cross-word straddles.
        immediate(0x13, 0, 14, 0, 0x123),
        immediate(0x13, 0, 15, 0, 0x456),
        register(0x33, 0, 1, 16, 14, 15),    // mul
        register(0x33, 3, 1, 17, 14, 15),    // mulhu
        store(3, 11, 16, 0),                 // sd aligned
        store(3, 11, 15, 8),                 // sd aligned
        store(2, 11, 14, 2),                 // sw unaligned in-word
        store(3, 11, 16, 5),                 // sd straddle across words 0 and 1
        immediate(3, 2, 18, 11, 2),          // lw unaligned in-word
        immediate(3, 3, 19, 11, 5),          // ld straddle across words 0 and 1
        register(0x33, 1, 5, 20, 18, 19),    // clmul (Zbc)
        register(0x33, 3, 5, 21, 18, 19),    // clmulh (Zbc)
        register(0x0b, 0, 0x60, 22, 16, 18), // fmul128 (Xgf128 pair x22..23)
        register(0x0b, 1, 0x60, 22, 18, 20), // fmacc128 (Xgf128 pair x22..23)
        KeccakCall::KeccakF.word(),          // Xkeccak port call at x10 = state
        immediate(3, 3, 24, 10, 0),          // ld keccak output word 0
        register(0x33, 4, 0, 25, 22, 24),    // xor
        register(0x33, 4, 0, 25, 25, 20),    // xor
        store(3, 13, 25, 0),                 // output word
        HALT,
    ]);
    let elf = build_elf64(&fixture.words, &[], StrtabOrder::GnuLd);
    let decode = DecodeMode::DataHoles;
    let preprocessed =
        preprocess_with_configuration(&elf, fixture.inputs.memory_config, decode, configuration)
            .unwrap();
    let program = Arc::new(BinaryJoltProgram::from_elf_bytes_with_profile(
        elf,
        configuration.source_profile(),
    ));
    fixture.inputs.memory_config = preprocessed.memory_config;
    let bytecode = &preprocessed.bytecode;

    let expected = SourceTracerBackend::for_bytecode(bytecode, decode)
        .trace_keccak(&program, fixture.inputs.clone())
        .unwrap();
    let rows = expected.dimensions.trace_length;
    let unsharded = execute_node(
        &program,
        NativeNodeRequest {
            inputs: fixture.inputs.clone(),
            bytecode,
            decode,
            protected_words: None,
            max_source_rows: rows,
        },
    )
    .unwrap();
    assert_eq!(unsharded.device, expected.device);
    assert_eq!(unsharded.dimensions, expected.dimensions);
    let unsharded_keccak = unsharded.trace.into_keccak().unwrap();
    compare_rows(&unsharded_keccak.rows, &expected.trace.rows);
    assert_eq!(unsharded_keccak.second_words, expected.trace.second_words);
    assert_eq!(unsharded_keccak.ports, expected.trace.ports);
    assert_eq!(unsharded_keccak.gf_pairs, expected.trace.gf_pairs);
    assert_eq!(unsharded_keccak.records, expected.trace.records);

    let native =
        NativeNodeProgram::compile_cached(Arc::clone(&program), bytecode, decode, None).unwrap();
    assert!(matches!(
        native.execute_keccak_replay(bytecode, fixture.inputs.clone(), None, rows - 1, true),
        Err(TranspileError::RowLimit(cap)) if cap == rows - 1
    ));

    let (output, m_counts, final_pc) = native
        .execute_keccak_replay(bytecode, fixture.inputs, None, rows, true)
        .unwrap();
    assert!(output.final_memory.is_none());
    assert_eq!(output.device, expected.device);
    assert_eq!(output.dimensions, expected.dimensions);
    assert_eq!(final_pc, expected.trace.rows.last().unwrap().next_pc());
    assert_eq!(m_counts[MOpcode::MUL as usize], 1);
    assert_eq!(m_counts[MOpcode::MULHU as usize], 1);
    compare_rows(&output.trace.rows, &expected.trace.rows);
    assert_eq!(output.trace.second_words, expected.trace.second_words);
    assert!(!output.trace.second_words.is_empty());
    assert_eq!(output.trace.ports, expected.trace.ports);
    assert_eq!(output.trace.gf_pairs, expected.trace.gf_pairs);
    assert_eq!(output.trace.records, expected.trace.records);
}

// keep: (c) packet boundaries preserve absolute rows, output writes and the exact halt budget
#[test]
fn sharded_replay_spans_multiple_packets() {
    let mut fixture = Fixture::new();
    fixture.chunk_loop((CHUNK / 3 + 1) as u32);
    fixture.words.push(HALT);
    let program = Arc::new(fixture.program());
    let mode = DecodeMode::Strict;
    let prepared = preprocess_with_configuration(
        program.elf_bytes(),
        fixture.inputs.memory_config,
        mode,
        Configuration::RV64I,
    )
    .unwrap();
    fixture.inputs.memory_config = prepared.memory_config;
    let code = &prepared.bytecode;
    let expected = SourceTracerBackend::for_bytecode(code, mode)
        .trace_keccak(&program, fixture.inputs.clone())
        .unwrap();
    let limit = expected.dimensions.trace_length;
    assert!(limit > CHUNK);
    let node = NativeNodeProgram::compile_cached(program, code, mode, None).unwrap();
    let (actual, _, pc) = node
        .execute_keccak_replay(code, fixture.inputs, None, limit, true)
        .unwrap();
    assert_eq!(actual.device, expected.device);
    assert_eq!(actual.dimensions, expected.dimensions);
    assert_eq!(pc, expected.trace.rows.last().unwrap().next_pc());
    compare_rows(&actual.trace.rows, &expected.trace.rows);
}

// keep: (b) both packet backends require a lowered extension only when it executes
#[test]
fn sharded_extension_index_is_checked_on_execution() {
    use crate::transpile::{base_packets::NodeReplay, NativeBaseProgram};

    let mut fixture = Fixture::new();
    fixture.address(10, fixture.layout().untrusted_advice_start);
    fixture
        .words
        .extend([immediate(3, 4, 11, 10, 0), branch(0, 11, 0, 8)]);
    let pc = fixture.pc();
    let hole = fixture.words.len();
    fixture.words.push(u32::MAX);
    fixture.chunk_loop((CHUNK / 3 + 1) as u32);
    fixture.words.push(HALT);
    let config = Configuration::RV64I.with(Addon::Zbc);
    let mode = DecodeMode::DataHoles;
    let prepared = preprocess_with_configuration(
        fixture.program().elf_bytes(),
        fixture.inputs.memory_config,
        mode,
        config,
    )
    .unwrap();
    let code = &prepared.bytecode;
    assert_eq!(code.index_of_pc(pc), None);
    fixture.inputs.memory_config = prepared.memory_config;
    fixture.words[hole] = register(0x33, 1, 5, 12, 10, 11); // clmul
    let program = BinaryJoltProgram::from_elf_bytes_with_profile(
        build_elf64(&fixture.words, &[], StrtabOrder::GnuLd),
        config.source_profile(),
    );
    let native = NativeBaseProgram::compile(&program, mode, code, None).unwrap();
    let replay = NodeReplay::prepare(&program, code, mode, None).unwrap();
    let limit = 2 * CHUNK;
    let mut inputs = fixture.inputs;
    inputs.untrusted_advice[0] = 0;
    let mut capture = native
        .start_capture(&program, inputs.clone(), limit)
        .unwrap();
    let mut count = 0;
    replay
        .capture(&program, code, inputs.clone(), limit, |packet| {
            let expected = capture.next_packet(CHUNK)?.unwrap();
            assert_eq!(packet.start(), expected.start());
            assert_eq!(packet.end(), expected.end());
            assert_eq!(packet.old_words(), expected.old_words());
            assert_eq!(packet.second_words(), expected.second_words());
            assert_eq!(packet.reached_guest_end(), expected.reached_guest_end());
            count += 1;
            Ok(())
        })
        .unwrap();
    assert_eq!(count, 2);
    inputs.untrusted_advice[0] = 1;
    for result in [
        native.capture(&program, inputs.clone(), CHUNK, limit, |_| Ok(())),
        replay.capture(&program, code, inputs, limit, |_| Ok(())),
    ] {
        assert!(matches!(
            result,
            Err(TranspileError::TraceLog(
                "invalid native base extension capture"
            ))
        ));
    }
}

// keep: (c) a disk hit must read fresh advice and a damaged artifact must be rebuilt.
#[test]
fn sharded_node_disk_cache_reloads_code_with_fresh_advice() {
    use std::{env, fs};

    use crate::transpile::{
        base_packets::release::{BaseKey, NodeArtifact},
        create_temp_dir, NativeBaseProgram,
    };

    let dir = create_temp_dir(&env::temp_dir(), "node-cache").unwrap();
    let root = dir.0.canonicalize().unwrap();
    let mut fixture = Fixture::new();
    fixture.address(10, fixture.layout().untrusted_advice_start);
    fixture.words.extend([immediate(3, 3, 11, 10, 0), HALT]);
    let program = fixture.program();
    let mode = DecodeMode::DataHoles;
    let prepared = preprocess_with_configuration(
        program.elf_bytes(),
        fixture.inputs.memory_config,
        mode,
        Configuration::RV64I,
    )
    .unwrap();
    fixture.inputs.memory_config = prepared.memory_config;
    let bytecode = &prepared.bytecode;
    let base = BaseKey::new(&program, mode, bytecode);
    let run = |word: u64, hit: bool| {
        let artifact = NodeArtifact::in_dir(&root, base, blake3::hash(&[0])).unwrap();
        let native =
            NativeBaseProgram::compile_node(&program, mode, bytecode, None, Some(&artifact))
                .unwrap();
        assert_eq!(native.timings().compile.is_zero(), hit);
        let mut inputs = fixture.inputs.clone();
        inputs.untrusted_advice = word.to_le_bytes().to_vec();
        let mut capture = native.start_capture(&program, inputs, CHUNK).unwrap();
        let packet = capture.next_packet(CHUNK).unwrap().unwrap();
        assert_eq!(packet.end().registers[11], word);
        assert_eq!(
            capture.finish().unwrap().dimensions.trace_length,
            fixture.words.len() - 1
        );
    };
    run(7, false);
    run(11, true);
    let path = root.read_dir().unwrap().next().unwrap().unwrap().path();
    let mut bytes = fs::read(&path).unwrap();
    *bytes.last_mut().unwrap() ^= 0x01;
    fs::write(path, bytes).unwrap();
    run(13, false);
    run(17, true);
}

// keep: (b) cold sharded compilation runs on an independent pool so a 1-worker global pool never deadlocks
#[test]
fn sharded_node_compile_does_not_deadlock_a_one_worker_global_pool() {
    use rayon::ThreadPoolBuilder;
    use std::{
        sync::{mpsc, Barrier},
        time::Duration,
    };

    let _ = ThreadPoolBuilder::new().num_threads(1).build_global();
    let mut fixture = Fixture::new();
    fixture
        .words
        .extend([immediate(0x13, 0, 11, 0, 0x357), HALT]);
    let decode = DecodeMode::Strict;
    let program = Arc::new(fixture.program());
    let preprocessed = preprocess_with_configuration(
        program.elf_bytes(),
        fixture.inputs.memory_config,
        decode,
        Configuration::RV64I,
    )
    .unwrap();
    fixture.inputs.memory_config = preprocessed.memory_config;
    let bytecode = Arc::new(preprocessed.bytecode);
    let inputs = fixture.inputs;
    let barrier = Arc::new(Barrier::new(2));
    let (tx, rx) = mpsc::channel();

    let worker_program = Arc::clone(&program);
    let worker_bytecode = Arc::clone(&bytecode);
    let worker_inputs = inputs.clone();
    let worker_barrier = Arc::clone(&barrier);
    rayon::spawn(move || {
        let _ = worker_barrier.wait();
        let result =
            NativeNodeProgram::compile_cached(worker_program, &worker_bytecode, decode, None)
                .and_then(|native| {
                    native.execute_keccak_replay(&worker_bytecode, worker_inputs, None, CHUNK, true)
                })
                .map(|(output, _, _)| output.dimensions.trace_length);
        let _ = tx.send(result);
    });

    let _ = barrier.wait();
    let main_native =
        NativeNodeProgram::compile_cached(Arc::clone(&program), &bytecode, decode, None).unwrap();
    let (main_out, _, _) = main_native
        .execute_keccak_replay(&bytecode, inputs, None, CHUNK, true)
        .unwrap();
    let worker_rows = rx.recv_timeout(Duration::from_secs(30)).unwrap().unwrap();
    assert_eq!(main_out.dimensions.trace_length, 1);
    assert_eq!(worker_rows, main_out.dimensions.trace_length);
}

// keep: (b) same-key rayon::join inside a 1-worker global pool never deadlocks via compile handoff
#[test]
fn sharded_node_same_key_join_does_not_deadlock_a_one_worker_global_pool() {
    use rayon::ThreadPoolBuilder;
    use std::{sync::mpsc, time::Duration};

    let _ = ThreadPoolBuilder::new().num_threads(1).build_global();
    let mut fixture = Fixture::new();
    fixture
        .words
        .extend([immediate(0x13, 0, 11, 0, 0x419), HALT]);
    let decode = DecodeMode::Strict;
    let program = Arc::new(fixture.program());
    let preprocessed = preprocess_with_configuration(
        program.elf_bytes(),
        fixture.inputs.memory_config,
        decode,
        Configuration::RV64I,
    )
    .unwrap();
    fixture.inputs.memory_config = preprocessed.memory_config;
    let bytecode = Arc::new(preprocessed.bytecode);
    let inputs = fixture.inputs;
    let (tx, rx) = mpsc::sync_channel(1);
    rayon::spawn(move || {
        let run = || {
            let native =
                NativeNodeProgram::compile_cached(Arc::clone(&program), &bytecode, decode, None)
                    .unwrap();
            let (out, _, _) = native
                .execute_keccak_replay(&bytecode, inputs.clone(), None, CHUNK, true)
                .unwrap();
            out.dimensions.trace_length
        };
        let (left, right) = rayon::join(run, run);
        let _ = tx.send((left, right));
    });
    let (left, right) = rx.recv_timeout(Duration::from_secs(30)).unwrap();
    assert_eq!((left, right), (1, 1));
}

// keep: (b) sharded node cache keys separate incompatible memory layout base addresses in both orders
#[test]
fn sharded_node_cache_separates_memory_layout_bases() {
    let decode = DecodeMode::Strict;
    let run_order = |salt: i32, capacities: [u64; 2]| {
        let mut fixture = Fixture::new();
        fixture.words.extend([
            immediate(0x13, 0, 11, 0, salt),
            immediate(0x13, 0, 12, 11, 1),
            immediate(0x13, 0, 13, 12, 2),
            HALT,
        ]);
        let program = Arc::new(fixture.program());
        let variants: Vec<_> = capacities
            .into_iter()
            .map(|max_input_size| {
                let mut config = fixture.inputs.memory_config;
                config.max_input_size = max_input_size;
                let preprocessed = preprocess_with_configuration(
                    program.elf_bytes(),
                    config,
                    decode,
                    Configuration::RV64I,
                )
                .unwrap();
                let mut inputs = fixture.inputs.clone();
                inputs.memory_config = preprocessed.memory_config;
                (preprocessed.bytecode, inputs)
            })
            .collect();
        assert_ne!(
            variants[0].0.lowest_address(),
            variants[1].0.lowest_address()
        );
        for (bytecode, inputs) in &variants {
            let expected = SourceTracerBackend::for_bytecode(bytecode, decode)
                .trace_keccak(&program, inputs.clone())
                .unwrap();
            let native =
                NativeNodeProgram::compile_cached(Arc::clone(&program), bytecode, decode, None)
                    .unwrap();
            let (actual, _, _) = native
                .execute_keccak_replay(bytecode, inputs.clone(), None, CHUNK, true)
                .unwrap();
            assert_eq!(actual.dimensions, expected.dimensions);
            compare_rows(&actual.trace.rows, &expected.trace.rows);
        }
    };
    run_order(17, [8, 65_536]);
    run_order(29, [65_536, 8]);
}

// keep: (b) sharded replay enforces stricter execution-time protected_words identically to portable tracing
#[test]
fn sharded_node_replay_enforces_requested_protected_words() {
    let mut fixture = Fixture::new();
    let address = ENTRY + 0x2000;
    fixture.address(10, address);
    let write_pc = fixture.pc() + 4;
    fixture.words.extend([
        immediate(0x13, 0, 11, 0, -2),
        store(3, 10, 11, 0),
        immediate(3, 0, 12, 10, 7),
        HALT,
    ]);
    let decode = DecodeMode::Strict;
    let program = Arc::new(fixture.program());
    let preprocessed = preprocess_with_configuration(
        program.elf_bytes(),
        fixture.inputs.memory_config,
        decode,
        Configuration::RV64I,
    )
    .unwrap();
    fixture.inputs.memory_config = preprocessed.memory_config;
    let layout = fixture.layout();
    let bytecode = &preprocessed.bytecode;
    let protected =
        ProtectedWords::new(&layout, address, 1, layout.max_ram_k().unwrap() as u64).unwrap();

    // Compiled unprotected, then replayed with a stricter protection mask.
    let unprotected =
        NativeNodeProgram::compile_cached(Arc::clone(&program), bytecode, decode, None).unwrap();
    assert!(matches!(
        unprotected.execute_keccak_replay(
            bytecode,
            fixture.inputs.clone(),
            Some(protected.clone()),
            CHUNK,
            true,
        ),
        Err(TranspileError::Trace(SourceExecutionError::Source(
            SourceTraceError::OutOfBounds {
                pc,
                address: rejected,
            }
        ))) if pc == write_pc && rejected == address
    ));
    let (ok_unprotected, _, _) = unprotected
        .execute_keccak_replay(bytecode, fixture.inputs.clone(), None, CHUNK, true)
        .unwrap();
    assert_eq!(
        ok_unprotected.dimensions.trace_length,
        fixture.words.len() - 1
    );

    // Compiled and replayed with the same matching protection mask.
    let bound = NativeNodeProgram::compile_cached(
        Arc::clone(&program),
        bytecode,
        decode,
        Some(protected.clone()),
    )
    .unwrap();
    assert!(matches!(
        bound.execute_keccak_replay(
            bytecode,
            fixture.inputs,
            Some(protected),
            CHUNK,
            true,
        ),
        Err(TranspileError::Trace(SourceExecutionError::Source(
            SourceTraceError::OutOfBounds {
                pc,
                address: rejected,
            }
        ))) if pc == write_pc && rejected == address
    ));
}
