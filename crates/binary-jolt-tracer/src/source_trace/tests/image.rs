use super::*;

#[test]
fn gate() {
    let mut f = Fixture::new();
    f.words.extend([0x0000_0073, HALT]);
    f.error(SourceTraceError::UnsupportedInstruction {
        pc: ENTRY,
        kind: Kind::ECALL,
    });
    let mut f = Fixture::new();
    f.emit_to(
        j(0, 8),
        registers(None, None, Some((0, 0, 0))),
        RamAccess::NoOp,
        ENTRY + 8,
    );
    f.words.push(0x0000_0073);
    f.halt();
    f.complete();
    let mut f = Fixture::new();
    f.emit(0x0ff0_000f, RegisterState::default(), RamAccess::NoOp);
    f.halt();
    f.complete();
    for (word, compressed) in [(0x0262_83b3, false), (0x0000_0085, true)] {
        let mut f = Fixture::new();
        f.words.extend([word, HALT]);
        let program = JoltProgram::from_elf_bytes(f.program().elf_bytes().to_vec());
        let error = SourceTracerBackend::default()
            .trace(&program, f.inputs)
            .unwrap_err();
        if compressed {
            assert!(matches!(
                error,
                SourceExecutionError::Trace(TraceError::Program(
                    ProgramError::IllegalCompressedInstruction { address: ENTRY }
                ))
            ));
        } else {
            assert!(matches!(
                error,
                SourceExecutionError::Trace(TraceError::Program(
                    ProgramError::IllegalSourceInstruction(Kind::MUL)
                ))
            ));
        }
    }
    let error = SourceTracerBackend::default()
        .trace(&JoltProgram::default(), TraceInputs::default())
        .unwrap_err();
    assert!(matches!(
        error,
        SourceExecutionError::Trace(TraceError::MissingElfBytes)
    ));
}

#[test]
fn fetch() {
    for (words, pc) in [
        (vec![0, HALT], ENTRY),
        (vec![0x0010_0093, 0, HALT], ENTRY + 4),
        (vec![0x0010_0093], ENTRY + 4),
        (vec![j(0, -4), HALT], ENTRY - 4),
        (vec![j(0, 12), HALT], ENTRY + 12),
    ] {
        let mut f = Fixture::new();
        f.words = words;
        f.error(SourceTraceError::PcOutsideProgram { pc });
    }
}

#[test]
fn text_stores() {
    // Four address-building words, then the store at +16 and the halt at +24.
    for (funct3, address, rejected) in [
        (3, ENTRY + 24, true),
        (0, ENTRY + 27, false),
        (2, ENTRY, true),
        (2, ENTRY + 28, false),
        (0, ENTRY + 28, false),
    ] {
        let mut f = Fixture::new();
        f.address(5, address);
        let pc = f.pc();
        f.emit(
            s(funct3, 5, 0, 0),
            registers(Some((5, address)), Some((0, 0)), None),
            write(address & !7, u64::from(HALT), u64::from(HALT)),
        );
        f.addi(6, 0, 0, 0, 1, 1);
        f.halt();
        if rejected {
            f.error(SourceTraceError::StoreToProgramText { pc, address });
        } else {
            f.complete();
        }
    }
}

#[test]
fn sparse_text_stores() {
    // The protected interval covers the gap between the two text sections.
    for (address, pre, rejected) in [
        (0x8000_0040, u64::from(HALT) << 32, true),
        (0x8000_0000, 0, false),
        (0x8000_0048, 0, false),
        (0x8000_0038, 0, true),
    ] {
        let mut f = Fixture::new();
        f.text_sections = Some(TextSections {
            first_address: 0x8000_0008,
            split: 7,
            second_address: 0x8000_0044,
        });
        f.address(5, address);
        f.addi(6, 0, 0, 0, 1, 1);
        f.emit(
            s(3, 5, 6, 0),
            registers(Some((5, address)), Some((6, 1)), None),
            write(address, pre, 1),
        );
        f.emit_to(
            0x0240_006f,
            registers(None, None, Some((0, 0, 0))),
            RamAccess::NoOp,
            0x8000_0044,
        );
        f.halt();
        let program = f.program();
        let image =
            decode_elf(program.elf_bytes(), &Configuration::RV64I.source_profile()).unwrap();
        assert_eq!(
            image
                .instructions
                .iter()
                .map(|instruction| instruction.row().address)
                .collect::<Vec<_>>(),
            [
                0x8000_0008,
                0x8000_000c,
                0x8000_0010,
                0x8000_0014,
                0x8000_0018,
                0x8000_001c,
                0x8000_0020,
                0x8000_0044,
            ],
        );
        if rejected {
            f.error(SourceTraceError::StoreToProgramText {
                pc: 0x8000_001c,
                address,
            });
        } else {
            f.complete();
        }
    }
}

#[test]
fn text_span() {
    let instructions = [
        Instruction::decode(HALT, ENTRY, false).unwrap(),
        Instruction::decode(HALT, ENTRY + (1 << 28), false).unwrap(),
    ];
    assert!(matches!(
        InstructionTable::new(&instructions),
        Err(SourceTraceError::ProgramTextTooLarge { span: 0x1000_0004 })
    ));
}

#[test]
fn data_words_inside_executable_sections() {
    let mut f = Fixture::new();
    f.decode_mode = DecodeMode::DataHoles;
    f.words = vec![
        0x0000_0297,
        0x0102_b303,
        0x0000_0013,
        0x00c0_006f,
        0x8000_0018,
        0,
        HALT,
    ];
    f.expected = vec![
        SourceTraceRow::new(
            0,
            ENTRY,
            ENTRY + 4,
            registers(None, None, Some((5, 0, ENTRY))),
            RamAccess::NoOp,
        ),
        SourceTraceRow::new(
            1,
            ENTRY + 4,
            ENTRY + 8,
            registers(Some((5, ENTRY)), None, Some((6, 0, ENTRY + 24))),
            read(ENTRY + 16, ENTRY + 24),
        ),
        SourceTraceRow::new(
            2,
            ENTRY + 8,
            ENTRY + 12,
            registers(Some((0, 0)), None, Some((0, 0, 0))),
            RamAccess::NoOp,
        ),
        SourceTraceRow::new(
            3,
            ENTRY + 12,
            ENTRY + 24,
            registers(None, None, Some((0, 0, 0))),
            RamAccess::NoOp,
        ),
    ];
    f.complete();
}

#[test]
fn fetching_a_data_hole_fails() {
    let mut f = Fixture::new();
    f.decode_mode = DecodeMode::DataHoles;
    f.words = vec![
        0x0000_0297,
        0x0102_b303,
        0x0000_0013,
        0x0000_0013,
        0x8000_0018,
        0,
        HALT,
    ];
    f.error(SourceTraceError::PcOutsideProgram { pc: ENTRY + 16 });
}

#[test]
fn default_decode_mode_rejects_data_in_executable_sections() {
    let mut f = Fixture::new();
    f.words = vec![
        0x0000_0297,
        0x0102_b303,
        0x0000_0013,
        0x00c0_006f,
        0x8000_0018,
        0,
        HALT,
    ];
    let program = f.program();
    for backend in [
        SourceTracerBackend::default(),
        SourceTracerBackend::with_row_capacity(5),
    ] {
        assert!(matches!(
            backend.trace(&program, f.inputs.clone()),
            Err(SourceExecutionError::Trace(TraceError::Program(ProgramError::IllegalCompressedInstruction {
                address
            }))) if address == ENTRY + 16
        ));
    }
}

#[test]
fn an_image_containing_only_a_data_pointer_has_no_entry_instruction() {
    let mut f = Fixture::new();
    f.decode_mode = DecodeMode::DataHoles;
    f.words = vec![0x8000_0010, 0];
    f.backend_error(SourceTraceError::PcOutsideProgram { pc: 0x8000_0000 });
}

#[test]
fn value_changing_store_to_a_data_hole_is_rejected() {
    let mut f = Fixture::new();
    f.decode_mode = DecodeMode::DataHoles;
    f.words = vec![
        0x0000_0297,
        0x0052_b823,
        0x0102_b303,
        0x00c0_006f,
        0x8000_0018,
        0,
        0x0000_006f,
    ];
    f.error(SourceTraceError::StoreToProgramText {
        pc: ENTRY + 4,
        address: ENTRY + 16,
    });
}

#[test]
fn a_store_overlapping_a_hole_and_an_instruction_is_rejected() {
    let mut f = Fixture::new();
    f.decode_mode = DecodeMode::DataHoles;
    f.words = vec![
        0x0000_0297,
        0x0052_b823,
        0x0102_b303,
        0x00c0_006f,
        0x8000_0018,
        0x0000_0013,
        0x0000_006f,
    ];
    f.backend_error(SourceTraceError::StoreToProgramText {
        pc: 0x8000_0004,
        address: 0x8000_0010,
    });
}

#[test]
fn a_later_note_over_text_must_match_loaded_ram() {
    for mode in [DecodeMode::Strict, DecodeMode::DataHoles] {
        let mut f = Fixture::new();
        f.decode_mode = mode;
        f.words = vec![0x0080_006f, 0, 0x0000_006f];
        f.extra_section = Some(ExtraSection {
            section_type: 7,
            address: 0x8000_0004,
            bytes: vec![0x13, 0, 0, 0],
        });
        f.backend_error(SourceTraceError::ImageMismatch {
            address: 0x8000_0004,
        });
    }
}

#[test]
fn a_zero_note_over_zero_text_reaches_the_halt() {
    for mode in [DecodeMode::Strict, DecodeMode::DataHoles] {
        let mut f = Fixture::new();
        f.decode_mode = mode;
        f.words = vec![0x0080_006f, 0, HALT];
        f.extra_section = Some(ExtraSection {
            section_type: 7,
            address: 0x8000_0004,
            bytes: vec![0, 0, 0, 0],
        });
        f.expected = vec![SourceTraceRow::new(
            0,
            0x8000_0000,
            0x8000_0008,
            registers(None, None, Some((0, 0, 0))),
            RamAccess::NoOp,
        )];
        f.complete();
    }
}

#[test]
fn a_later_loadable_section_over_zero_text_reaches_the_halt() {
    for mode in [DecodeMode::Strict, DecodeMode::DataHoles] {
        let mut f = Fixture::new();
        f.decode_mode = mode;
        f.words = vec![0x0080_006f, 0, HALT];
        f.extra_section = Some(ExtraSection {
            section_type: 1,
            address: 0x8000_0004,
            bytes: vec![0x13, 0, 0, 0],
        });
        f.expected = vec![SourceTraceRow::new(
            0,
            0x8000_0000,
            0x8000_0008,
            registers(None, None, Some((0, 0, 0))),
            RamAccess::NoOp,
        )];
        let output = f.complete();
        assert_eq!(
            output.final_memory.unwrap().bytes,
            [
                (ENTRY, 0x6f),
                (ENTRY + 2, 0x80),
                (ENTRY + 4, 0x13),
                (ENTRY + 8, 0x5b),
                (ENTRY + 9, 0x30),
            ],
        );
    }
}

#[test]
fn a_loadable_section_at_index_zero_is_ram_outside_the_decoded_image() {
    for mode in [DecodeMode::Strict, DecodeMode::DataHoles] {
        let mut f = Fixture::new();
        f.decode_mode = mode;
        f.words = vec![0x0000_006f];
        let mut elf = f.program().elf_bytes().to_vec();
        let shoff = u64::from_le_bytes(elf[40..48].try_into().unwrap()) as usize;
        let text_offset = elf[shoff + 64 + 24..shoff + 64 + 32].to_vec();
        elf[shoff + 4..shoff + 8].copy_from_slice(&1u32.to_le_bytes());
        elf[shoff + 16..shoff + 24].copy_from_slice(&0x8000_0100u64.to_le_bytes());
        elf[shoff + 24..shoff + 32].copy_from_slice(&text_offset);
        elf[shoff + 32..shoff + 40].copy_from_slice(&1u64.to_le_bytes());
        let profile = Configuration::RV64I.source_profile();
        let image = decode_elf_with_mode(&elf, &profile, mode).unwrap();
        assert_eq!(
            image.memory_init,
            [
                (0x8000_0000, 0x6f),
                (0x8000_0001, 0),
                (0x8000_0002, 0),
                (0x8000_0003, 0),
            ],
        );
        let emulator = create_emulator(
            &elf,
            None,
            &f.inputs.inputs,
            &f.inputs.untrusted_advice,
            &f.inputs.trusted_advice,
            &f.inputs.memory_config,
            None,
        );
        assert_eq!(emulator.get_cpu().mmu.memory.memory.get_byte(0x100), 0x6f);
        let program = JoltProgram::from_elf_bytes_with_profile(elf, profile.base_isa());
        assert!(matches!(
            SourceExecution::new(&program, f.inputs, mode),
            Err(SourceExecutionError::Source(
                SourceTraceError::ImageMismatch {
                    address: 0x8000_0100,
                }
            ))
        ));
    }
}

#[test]
fn a_later_note_over_data_holes_must_match_loaded_ram() {
    let mut f = Fixture::new();
    f.decode_mode = DecodeMode::DataHoles;
    f.words = vec![
        0x0000_0297,
        0x0102_b303,
        0x0000_0013,
        0x00c0_006f,
        0x8000_0018,
        0,
        0x0000_006f,
    ];
    f.extra_section = Some(ExtraSection {
        section_type: 7,
        address: 0x8000_0010,
        bytes: vec![0xff; 8],
    });
    f.backend_error(SourceTraceError::ImageMismatch {
        address: 0x8000_0010,
    });
}

#[test]
fn decoded_bytes_outside_ram_are_compared_with_zero() {
    for mode in [DecodeMode::Strict, DecodeMode::DataHoles] {
        let mut f = Fixture::new();
        f.decode_mode = mode;
        f.halt();
        f.extra_section = Some(ExtraSection {
            section_type: 7,
            address: 0x8001_0000,
            bytes: vec![0x42],
        });
        f.backend_error(SourceTraceError::ImageMismatch {
            address: 0x8001_0000,
        });
        f.extra_section.as_mut().unwrap().bytes[0] = 0;
        f.complete();
    }
}
