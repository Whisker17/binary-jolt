use super::*;

#[test]
#[should_panic(expected = "source rows differ")]
fn transpile_poisoned_comparison_rejects_execute_only_emitter() {
    let mut f = Fixture::new();
    f.words.extend([immediate(0x13, 0, 1, 0, 17), HALT]);
    let program = f.program();
    let pool = ThreadPoolBuilder::new().num_threads(1).build().unwrap();
    let expected = pool
        .install(|| SourceTracerBackend::default().trace(&program, f.inputs.clone()))
        .unwrap();
    let mut native = TranspiledProgram::compile(&program, DecodeMode::Strict).unwrap();
    let mut window: Vec<_> = expected
        .trace
        .iter()
        .copied()
        .map(MaybeUninit::new)
        .collect();
    poison_rows(&mut window);
    // Execute-only reaches the same endpoints without writing the destination.
    native.library.emit = Some(native.library.execute);
    native.emit_into(&program, f.inputs, &mut window).unwrap();
    compare_rows(
        &initialized_rows(&window, expected.trace.len()),
        &expected.trace,
    );
}

#[test]
fn transpile_all_admitted_rv64i_kinds_and_aliases() {
    let mut f = Fixture::new();
    f.words.extend([
        immediate(0x13, 0, 1, 0, -1),
        immediate(0x13, 0, 2, 0, 33),
        0x8000_01b7,
        0xffff_f217,
    ]);
    for funct3 in [0, 2, 3, 4, 6, 7] {
        for value in [-2048, -1, 0, 2047] {
            f.words.push(immediate(0x13, funct3, 4, 1, value));
        }
    }
    for opcode in [0x13, 0x1b] {
        for shift in [0, 1, 31] {
            for (funct3, upper) in [(1, 0), (5, 0), (5, 0x400)] {
                f.words.push(immediate(opcode, funct3, 4, 1, upper | shift));
            }
        }
    }
    for shift in [32, 63] {
        for (funct3, upper) in [(1, 0), (5, 0), (5, 0x400)] {
            f.words.push(immediate(0x13, funct3, 4, 1, upper | shift));
        }
    }
    f.words.push(immediate(0x1b, 0, 4, 1, -2048));
    for funct3 in 0..8 {
        f.words.push(register(0x33, funct3, 0, 4, 1, 2));
        if matches!(funct3, 0 | 5) {
            f.words.push(register(0x33, funct3, 0x20, 4, 1, 2));
        }
    }
    for funct3 in [0, 1, 5] {
        f.words.push(register(0x3b, funct3, 0, 4, 1, 2));
        if matches!(funct3, 0 | 5) {
            f.words.push(register(0x3b, funct3, 0x20, 4, 1, 2));
        }
    }
    for funct3 in [0, 1, 4, 5, 6, 7] {
        for (rs1, rs2) in [(1, 1), (1, 2), (2, 1)] {
            f.words
                .extend([branch(funct3, rs1, rs2, 8), immediate(0x13, 0, 4, 4, 1)]);
        }
    }
    f.words.extend([jump(5, 8), immediate(0x13, 0, 4, 0, 0)]);
    let target = f.pc() + 5 * INSTRUCTION_BYTES;
    f.address(6, target | 1);
    f.words.push(immediate(0x67, 0, 6, 6, 0));
    f.words.push(0x0000_000f);
    f.words.extend([jump(0, 12), 0x0000_0073, 0x0010_0073]);
    let output = f.layout().output_start;
    f.address(31, output);
    for funct3 in 0..4 {
        f.words.push(store(funct3, 31, 1, 0));
    }
    for funct3 in 0..7 {
        f.words.push(immediate(0x03, funct3, 4, 31, 0));
    }
    f.words.extend([
        immediate(0x13, 0, 0, 1, 7),
        register(0x33, 0, 0, 1, 1, 1),
        immediate(0x03, 3, 0, 31, 0),
    ]);
    let program = f.program();
    let decoded = decode_elf(program.elf_bytes(), &program.profile()).unwrap();
    let kinds: Vec<_> = decoded.instructions.iter().map(|row| row.kind()).collect();
    let admitted = [
        Kind::LUI,
        Kind::AUIPC,
        Kind::JAL,
        Kind::JALR,
        Kind::BEQ,
        Kind::BNE,
        Kind::BLT,
        Kind::BGE,
        Kind::BLTU,
        Kind::BGEU,
        Kind::LB,
        Kind::LH,
        Kind::LW,
        Kind::LD,
        Kind::LBU,
        Kind::LHU,
        Kind::LWU,
        Kind::SB,
        Kind::SH,
        Kind::SW,
        Kind::SD,
        Kind::ADDI,
        Kind::SLTI,
        Kind::SLTIU,
        Kind::XORI,
        Kind::ORI,
        Kind::ANDI,
        Kind::SLLI,
        Kind::SRLI,
        Kind::SRAI,
        Kind::ADD,
        Kind::SUB,
        Kind::SLL,
        Kind::SLT,
        Kind::SLTU,
        Kind::XOR,
        Kind::SRL,
        Kind::SRA,
        Kind::OR,
        Kind::AND,
        Kind::FENCE,
        Kind::ADDIW,
        Kind::SLLIW,
        Kind::SRLIW,
        Kind::SRAIW,
        Kind::ADDW,
        Kind::SUBW,
        Kind::SLLW,
        Kind::SRLW,
        Kind::SRAW,
        Kind::ECALL,
        Kind::EBREAK,
    ];
    assert_eq!(admitted.len(), 52);
    for kind in admitted {
        assert!(kinds.contains(&kind), "fixture omits {kind:?}");
    }
    f.check();
}

#[test]
fn transpile_random_arithmetic_memory_and_forward_branches() {
    for seed in 0..8 {
        let mut rng = StdRng::seed_from_u64(0x9641_0000 + seed);
        let mut f = Fixture::new();
        for rd in 1..31 {
            f.words
                .push(immediate(0x13, 0, rd, 0, rng.gen_range(-2048..2048)));
        }
        f.address(31, f.layout().output_start);
        for _ in 0..192 {
            let rd = rng.gen_range(0..31);
            let rs1 = rng.gen_range(0..31);
            let rs2 = rng.gen_range(0..31);
            match rng.gen_range(0..6) {
                0 => {
                    let funct3 = [0, 2, 3, 4, 6, 7][rng.gen_range(0..6)];
                    f.words
                        .push(immediate(0x13, funct3, rd, rs1, rng.gen_range(-2048..2048)));
                }
                1 => {
                    let funct3 = rng.gen_range(0..8);
                    let funct7 = if matches!(funct3, 0 | 5) && rng.gen() {
                        0x20
                    } else {
                        0
                    };
                    f.words.push(register(0x33, funct3, funct7, rd, rs1, rs2));
                }
                2 => {
                    let funct3 = [0, 1, 5][rng.gen_range(0..3)];
                    let funct7 = if matches!(funct3, 0 | 5) && rng.gen() {
                        0x20
                    } else {
                        0
                    };
                    f.words.push(register(0x3b, funct3, funct7, rd, rs1, rs2));
                }
                3 => {
                    let funct3 = rng.gen_range(0..4);
                    let offset = rng.gen_range(0..(64 >> funct3)) << funct3;
                    f.words.push(store(funct3, 31, rs2, offset));
                }
                4 => {
                    let funct3 = rng.gen_range(0..7);
                    let width_log = funct3 & 3;
                    let offset = rng.gen_range(0..(64 >> width_log)) << width_log;
                    f.words.push(immediate(0x03, funct3, rd, 31, offset));
                }
                _ => {
                    let funct3 = [0, 1, 4, 5, 6, 7][rng.gen_range(0..6)];
                    f.words
                        .extend([branch(funct3, rs1, rs2, 8), immediate(0x13, 0, rd, rs1, -1)]);
                }
            }
        }
        f.check();
    }
}

#[test]
fn one_compiled_program_gives_each_memory_layout_its_own_ram() {
    let mut f = Fixture::new();
    let mut large = f.inputs.clone();
    large.memory_config.heap_size = 0x10000;
    // The last heap word of the larger layout, outside the smaller one's RAM.
    f.address(31, MemoryLayout::new(&large.memory_config).heap_end - 8);
    f.words.extend([store(3, 31, 31, 0), HALT]);
    let program = f.program();
    let native = TranspiledProgram::compile(&program, DecodeMode::Strict).unwrap();
    let pool = ThreadPoolBuilder::new().num_threads(1).build().unwrap();
    for inputs in [&f.inputs, &large] {
        let expected =
            pool.install(|| SourceTracerBackend::default().trace(&program, inputs.clone()));
        let actual = native.execute(&program, inputs.clone());
        match expected {
            Ok(expected) => compare_metadata(&actual.unwrap(), &expected),
            Err(_) => assert!(actual.is_err()),
        }
    }
    assert!(SourceTracerBackend::default()
        .trace(&program, f.inputs.clone())
        .is_err());
}

#[test]
fn transpile_value_log_subwords_io_and_io_gap() {
    let mut f = Fixture::new();
    let layout = f.layout();
    f.inputs.advice_tape = Some(vec![9, 8, 7, 6]);
    f.words.push(immediate(0x13, 0, 1, 0, -1));
    f.address(31, layout.output_start);
    for (funct3, offset) in [(0, 7), (1, 2), (2, 0), (0, 15), (3, 16)] {
        f.words.push(store(funct3, 31, 1, offset));
    }
    for (funct3, offset) in [(0, 7), (1, 2), (2, 0), (4, 7), (5, 2), (6, 0), (3, 16)] {
        f.words.push(immediate(0x03, funct3, 0, 31, offset));
    }
    f.address(29, ENTRY + 0x1800);
    for (funct3, offset) in [(0, 7), (1, 2), (2, 0), (3, 8)] {
        f.words.push(store(funct3, 29, 1, offset));
    }
    for (funct3, offset) in [(0, 7), (1, 2), (2, 0), (3, 8), (4, 7), (5, 2), (6, 0)] {
        f.words.push(immediate(0x03, funct3, 4, 29, offset));
    }
    for address in [
        layout.input_start,
        layout.trusted_advice_start,
        layout.untrusted_advice_start,
    ] {
        f.address(30, address);
        f.words.push(immediate(0x03, 3, 2, 30, 0));
    }
    for address in [layout.io_end + 1, ENTRY - 1] {
        f.address(30, address);
        f.words
            .extend([store(0, 30, 1, 0), immediate(0x03, 4, 7, 30, 0)]);
    }
    let output = f.check();
    assert!(!output.device.panic);
    assert_eq!(
        &output.device.outputs[..8],
        &[255, 255, 255, 255, 0, 0, 0, 255]
    );
}

#[test]
fn transpile_canonical_faults_and_precedence() {
    let mut f = Fixture::new();
    f.words.push(0x0000_0073);
    f.error(SourceTraceError::UnsupportedInstruction {
        pc: ENTRY,
        kind: Kind::ECALL,
    });
    let mut f = Fixture::new();
    f.words.push(0x0010_0073);
    let output = f.check();
    assert!(output.trace.is_empty());
    assert!(output.device.panic);
    let layout = Fixture::new().layout();
    for address in [ENTRY + 1, layout.io_end + 1, layout.heap_end + 1, u64::MAX] {
        let mut f = Fixture::new();
        if address == u64::MAX {
            f.words.push(immediate(0x13, 0, 5, 0, -1));
        } else {
            f.address(5, address);
        }
        let pc = f.pc();
        f.words.push(store(3, 5, 0, 0));
        f.error(SourceTraceError::MisalignedAccess {
            pc,
            address,
            width: 8,
        });
    }
    for funct3 in 0..4 {
        let mut f = Fixture::new();
        f.address(5, ENTRY);
        let pc = f.pc();
        f.words.push(store(funct3, 5, 0, 0));
        f.error(SourceTraceError::StoreToProgramText { pc, address: ENTRY });
    }
    for (address, write) in [
        (layout.heap_end, false),
        (layout.heap_end, true),
        (layout.stack_end, true),
        (layout.input_start, true),
        (layout.trusted_advice_start, true),
        (layout.untrusted_advice_start, true),
        (0, true),
    ] {
        let mut f = Fixture::new();
        f.address(5, address);
        let pc = f.pc();
        f.words.push(if write {
            store(0, 5, 0, 0)
        } else {
            immediate(0x03, 0, 0, 5, 0)
        });
        f.error(SourceTraceError::OutOfBounds { pc, address });
    }
    let mut f = Fixture::new();
    f.words.push(jump(0, 2));
    f.error(SourceTraceError::PcOutsideProgram { pc: ENTRY + 2 });
}

#[test]
fn transpile_unreachable_system_instructions_and_mutating_self_jalr() {
    let mut f = Fixture::new();
    f.words.extend([jump(0, 12), 0x0000_0073, 0x0010_0073]);
    let target = f.pc() + 4 * INSTRUCTION_BYTES;
    f.address(5, target);
    f.words.push(immediate(0x67, 0, 5, 5, 0));
    // The first JALR stalls but overwrites its own base with its link; the
    // repeated instruction must run again and then leave the PC.
    f.words.push(immediate(0x13, 0, 6, 5, 0));
    let output = f.check();
    assert_eq!(
        output.trace.iter().filter(|row| row.pc() == target).count(),
        2
    );
}

#[test]
fn transpile_chunk_edge_branch_and_value_log() {
    let mut f = Fixture::new();
    f.chunk_loop(87_380);
    let output = f.check();
    assert_eq!(output.trace.len(), CHUNK + 3);
    let edge = &output.trace[CHUNK - 1];
    assert_eq!(edge.pc(), ENTRY + 9 * INSTRUCTION_BYTES);
    assert_eq!(edge.next_pc(), ENTRY + 7 * INSTRUCTION_BYTES);
    assert_eq!(output.trace[CHUNK].pc(), edge.next_pc());
    assert_eq!(output.trace[CHUNK + 1].ram_pre_value(), 1);
    assert_eq!(output.trace[CHUNK + 1].ram_post_value(), 0);
}

#[test]
fn transpile_fault_at_first_instruction_after_full_chunk() {
    let mut f = Fixture::new();
    f.chunk_loop(87_379);
    let pc = f.pc();
    f.words.push(store(3, 0, 0, 0));
    f.error_with_capacity(SourceTraceError::OutOfBounds { pc, address: 0 }, CHUNK + 1);
}

#[test]
fn transpile_reachable_compressed_nop_padding_keeps_instruction_indices() {
    let mut f = Fixture::new();
    f.words.push(jump(0, 129 * INSTRUCTION_BYTES as i32));
    f.words.extend([immediate(0x13, 0, 0, 0, 0); 256]);
    f.words.push(immediate(0x13, 0, 1, 0, 17));
    f.words.extend([immediate(0x13, 0, 0, 0, 0); 32]);
    let output = f.check();
    assert_eq!(output.trace[1].instruction_index(), 129);
    assert_eq!(output.trace[128].instruction_index(), 256);
    assert_eq!(output.trace[129].instruction_index(), 257);
    assert_eq!(output.trace[130].instruction_index(), 258);
}

#[test]
fn transpile_text_guard_covers_padding_after_the_last_instruction() {
    let address = ENTRY + 28;
    for rs2 in [0, 2] {
        let mut f = Fixture::new();
        f.address(1, address);
        f.words.push(immediate(0x13, 0, 2, 0, 17));
        let pc = f.pc();
        f.words.push(store(2, 1, rs2, 0));
        // The last instruction starts at +24 and shares its word with +28.
        if rs2 == 0 {
            f.check();
        } else {
            f.error(SourceTraceError::StoreToProgramText { pc, address });
        }
    }
}

#[test]
fn source_rejects_a_value_changing_store_into_a_data_hole() {
    let mut f = Fixture::new();
    f.address(1, ENTRY + 8 * INSTRUCTION_BYTES);
    f.words.extend([
        immediate(0x13, 0, 2, 0, 17),
        store(2, 1, 2, 0),
        jump(0, 12),
        u32::MAX,
        u32::MAX,
        HALT,
    ]);
    let result = SourceTracerBackend::default()
        .with_decode_mode(DecodeMode::DataHoles)
        .trace(&f.program(), f.inputs);
    assert!(matches!(
        result,
        Err(SourceExecutionError::Source(SourceTraceError::StoreToProgramText { pc, address }))
            if pc == ENTRY + 20 && address == ENTRY + 32
    ));
}

#[test]
fn source_and_native_reject_fetches_into_data_holes() {
    let mut f = Fixture::new();
    f.words.push(jump(0, 32));
    f.words.resize(9, u32::MAX);
    f.words.push(HALT);
    let faulting = f.program();
    let pool = ThreadPoolBuilder::new().num_threads(1).build().unwrap();
    let error = pool
        .install(|| {
            SourceTracerBackend::default()
                .with_decode_mode(DecodeMode::DataHoles)
                .trace(&faulting, f.inputs.clone())
        })
        .unwrap_err();
    assert!(matches!(
        &error,
        SourceExecutionError::Source(SourceTraceError::PcOutsideProgram { pc }) if *pc == ENTRY + 32
    ));
    let native = TranspiledProgram::compile(&faulting, DecodeMode::DataHoles).unwrap();
    let TranspileError::Trace(actual) = native.execute(&faulting, f.inputs).unwrap_err() else {
        panic!("native execution did not return the source fetch error");
    };
    assert_eq!(format!("{actual}"), format!("{error}"));

    assert!(matches!(
        stream(&native, &faulting, &Fixture::new().inputs, 128, |_| {}),
        Err(TranspileError::TraceLog(_))
    ));
}

// keep: (a) native execution runs a registered port call between generated regions.
#[test]
fn transpile_executes_native_segments_around_registered_keccak_port_call() {
    use binary_jolt_arith::{Addon, Configuration, KeccakCall};
    use binary_jolt_trace::preprocess_with_configuration;

    let mut fixture = Fixture::new();
    fixture.address(10, ENTRY + 0x800);
    fixture.address(11, fixture.layout().output_start);
    let target = 256;
    let jump_index = fixture.words.len();
    fixture
        .words
        .push(jump(0, 4 * (target - jump_index) as i32));
    fixture.words.resize(target, 0x13);
    fixture.words.extend([
        KeccakCall::KeccakF.word(),
        immediate(0x03, 3, 12, 10, 0),
        store(3, 11, 12, 0),
        HALT,
    ]);
    let configuration = Configuration::RV64I.with(Addon::Xkeccak);
    let elf = build_elf64(&fixture.words, &[], StrtabOrder::GnuLd);
    let lowered = preprocess_with_configuration(
        &elf,
        fixture.inputs.memory_config,
        DecodeMode::Strict,
        configuration,
    )
    .unwrap();
    let program =
        BinaryJoltProgram::from_elf_bytes_with_profile(elf, configuration.source_profile());
    let native =
        TranspiledProgram::compile_execution(&program, DecodeMode::Strict, &lowered.bytecode, None)
            .unwrap();
    let binary = native.execution_binary().unwrap();
    drop(native);
    // SAFETY: the binary was just compiled above for this program and ABI.
    let native = unsafe {
        TranspiledProgram::load_execution_binary(
            &program,
            DecodeMode::Strict,
            &lowered.bytecode,
            None,
            &binary,
        )
    }
    .unwrap();
    assert_eq!(native.timings().compile, Duration::ZERO);
    let result = native.execute(&program, fixture.inputs).unwrap();
    assert_eq!(
        result.dimensions.trace_length,
        jump_index + fixture.words.len() - target
    );
    // First lane of the published Keccak-f[1600] permutation of the zero state.
    assert_eq!(
        result.device.outputs,
        0xf125_8f79_40e1_dde7_u64.to_le_bytes()
    );
}
