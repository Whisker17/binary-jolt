use super::{
    check_static_rows, exit_code, exit_shift, variant_code, BytecodeView, BytecodeViewError,
    CycleSource, DigitWord, HostTraceColumns, TraceBuffers, TraceBuildError, TraceColumn,
    TraceShape, TraceView,
};
use crate::residency::CpuResidency;
use crate::source::layout::TraceLayout;
use binary_jolt_arith::{
    Addon, Bytecode, BytecodeRow, Configuration, KindSelector, Layout, LoweringInstruction, Mode,
    Variant,
};
use jolt_program::image::decode::decode_instruction;
use jolt_riscv::RV64IMAC_JOLT;
use std::convert::Infallible;
use std::sync::Arc;

/// `add x3, x5, x6`, `addi x7, x5, 10`, and an optional XGF128 multiply.
fn program(layout: &Layout) -> Bytecode {
    let instructions = [(0x0062_81b3, 0x100), (0x00a2_8393, 0x104)]
        .map(|(word, pc)| decode_instruction(word, pc, false, RV64IMAC_JOLT).unwrap());
    if layout.configuration().xgf128() {
        let [add, addi] = instructions.map(LoweringInstruction::Source);
        let multiply = LoweringInstruction::Family {
            pc: 0x108,
            mode: Mode::Gf(0),
            rs1: 4,
            rs2: 6,
            rd: 2,
        };
        return Bytecode::preprocess_descriptors(&[add, addi, multiply], layout).unwrap();
    }
    Bytecode::preprocess(&instructions, layout).unwrap()
}

fn view(layout: &Layout) -> Arc<BytecodeView> {
    Arc::new(BytecodeView::from_bytecode(&(), &program(layout)).unwrap())
}

fn columns<D: DigitWord>(cycles: usize) -> HostTraceColumns<D> {
    HostTraceColumns::allocate(cycles).unwrap()
}

/// Builds through `try_from_host`, after checking that `try_from_buffers` gives
/// the same verdict on the same columns.
fn build<D: DigitWord>(
    layout: &Layout,
    host: HostTraceColumns<D>,
    bytecode: Arc<BytecodeView>,
) -> Result<TraceView<D>, TraceBuildError<Infallible>> {
    let layout = Arc::new(TraceLayout::new(layout));
    let buffers = TraceBuffers::<D, CpuResidency> {
        words: host.words.clone(),
        digits: host.digits.clone(),
    };
    let adopted = TraceView::try_from_buffers(Arc::clone(&layout), buffers, Arc::clone(&bytecode));
    let built = TraceView::<D, CpuResidency>::try_from_host(&(), layout, host, bytecode);
    assert_eq!(adopted.as_ref().err(), built.as_ref().err());
    built
}

#[test]
fn shared_relayout_preserves_host_buffers_and_whole_indices() {
    let layout = Layout::new(5, 13, 0)
        .unwrap()
        .with_read_address_counts(2, 4)
        .unwrap();
    let selected = layout.with_read_address_counts(1, 3).unwrap();
    let indices = [(0_u64, 0_u64), (31, 8191), (17, 0x1234), (3, 0x1111)];
    let mut host = columns::<u64>(indices.len());
    for (cycle, &(bytecode, ram)) in indices.iter().enumerate() {
        host.digits[cycle] = bytecode | (ram << 5) | ((Variant::ADD.index() as u64) << 27);
        for (word, column) in host.words.iter_mut().enumerate() {
            column[cycle] = 100 * word as u64 + cycle as u64;
        }
    }
    let original = build(&layout, host, view(&layout)).unwrap();
    let selected = original
        .with_shared_layout(Arc::new(TraceLayout::new(&selected)))
        .unwrap();
    assert!(original.shares_columns_with(&selected));
    assert_eq!(
        original.digit_buffer().as_ptr(),
        selected.digit_buffer().as_ptr()
    );
    for word in 0..TraceLayout::TRACE_WORDS {
        let old = original.word_buffer(word).unwrap();
        let new = selected.word_buffer(word).unwrap();
        assert_eq!(old.as_ptr(), new.as_ptr());
        assert_eq!(old, new);
    }
    assert_eq!(original.layout().bytecode_chunks().len(), 2);
    assert_eq!(original.layout().ram_chunks().len(), 4);
    assert_eq!(selected.layout().bytecode_chunks().len(), 1);
    assert_eq!(selected.layout().ram_chunks().len(), 3);
    for trace in [&original, &selected] {
        let packed = trace.as_slice().fields();
        for (cycle, &(bytecode, ram)) in indices.iter().enumerate() {
            let digits = trace.digit_buffer()[cycle];
            assert_eq!(
                packed.read(packed.fields().bytecode_index(), digits),
                bytecode
            );
            assert_eq!(packed.read(packed.fields().ram_index(), digits), ram);
            assert_eq!(trace.bytecode_index(cycle), bytecode as usize);
            for (columns, chunks, expected) in [
                (
                    trace.layout().bytecode_chunks(),
                    trace.layout().layout().bytecode_ra(),
                    bytecode,
                ),
                (
                    trace.layout().ram_chunks(),
                    trace.layout().layout().ram_ra(),
                    ram,
                ),
            ] {
                let (whole, _) = columns.iter().zip(chunks).fold(
                    (0_u64, 0),
                    |(whole, shift), (&column, chunk)| {
                        let digit = trace.digit(column, cycle).unwrap() as u64;
                        (whole | (digit << shift), shift + u32::from(chunk.bits()))
                    },
                );
                assert_eq!(whole, expected);
            }
        }
    }
    for incompatible in [
        Layout::new(6, 13, 0).unwrap(),
        Layout::new(5, 14, 0).unwrap(),
        Layout::new_with_configuration(5, 13, 0, Configuration::RV64I.with(Addon::M)).unwrap(),
        Layout::new(5, 13, 8).unwrap(),
    ] {
        assert_eq!(
            original
                .with_shared_layout(Arc::new(TraceLayout::new(&incompatible)))
                .err(),
            Some(TraceBuildError::RelayoutGeometry)
        );
    }
}

#[test]
fn rowless_trace_shape_uses_replay_structural_errors() {
    let layout = Layout::new(1, 1, 0).unwrap();
    for cycles in [0, 3] {
        let shape = TraceShape::<u64>::new(Arc::new(TraceLayout::new(&layout)), cycles, 2);
        let rows = build(&layout, columns::<u64>(cycles), view(&layout));
        assert_eq!(shape.err(), rows.err());
    }
    let wide = Layout::new(24, 26, 0).unwrap();
    assert!(matches!(
        TraceShape::<u64>::new(Arc::new(TraceLayout::new(&wide)), 4, 2),
        Err(TraceBuildError::PackedWidth {
            required: 65,
            available: 64
        })
    ));
    assert!(matches!(
        TraceShape::<u128>::new(Arc::new(TraceLayout::new(&wide)), 4, 2),
        Err(TraceBuildError::BytecodeRows {
            index_bits: 24,
            found: 2
        })
    ));
}

#[test]
fn bytecode_view_rejects_every_nondefault_configuration() {
    for configuration in Configuration::ALL
        .into_iter()
        .filter(|&configuration| configuration != Configuration::RV64I)
    {
        let layout = Layout::new_with_configuration(11, 6, 0, configuration).unwrap();
        assert!(matches!(
            BytecodeView::<CpuResidency>::from_bytecode(&(), &program(&layout)),
            Err(BytecodeViewError::Configuration { configuration: found }) if found == configuration
        ));
    }
}

/// A configured view's mirror keeps its configuration, the bytecode rows'
/// words, variants and wide register column, and an empty `u16` register column.
#[test]
fn configured_bytecode_view_mirrors_every_row() {
    for configuration in Configuration::ALL
        .into_iter()
        .filter(|&configuration| configuration != Configuration::RV64I)
    {
        let layout = Layout::new_with_configuration(11, 6, 0, configuration).unwrap();
        let bytecode = program(&layout);
        let mirror = BytecodeView::host(&bytecode)
            .unwrap()
            .mirror::<CpuResidency>(&())
            .unwrap();
        assert_eq!(mirror.configuration(), configuration);
        assert_eq!(mirror.rows(), bytecode.rows().len());
        assert_eq!(mirror.register_buffer().as_slice(), []);
        assert_eq!(
            mirror.wide_register_buffer().map(Vec::len),
            Some(bytecode.rows().len())
        );
        let width = configuration.log_register_count();
        for (index, row) in bytecode.rows().iter().enumerate() {
            assert_eq!(mirror.word(TraceLayout::imm(), index), Some(row.imm));
            assert_eq!(mirror.word(TraceLayout::pc(), index), Some(row.pc));
            assert_eq!(
                mirror.word(TraceLayout::fall_through_pc(), index),
                Some(row.fall_through_pc)
            );
            assert_eq!(
                mirror.word(TraceLayout::pc_plus_imm(), index),
                Some(row.pc_plus_imm)
            );
            assert_eq!(mirror.variant(index), row.variant);
            assert_eq!(
                mirror.register_word(index),
                Some(
                    u32::from(row.rs1)
                        | (u32::from(row.rs2) << width)
                        | (u32::from(row.rd) << (2 * width))
                        | (u32::from(row.variant.is_some() && row.exit)
                            << exit_shift(configuration))
                )
            );
        }
    }
}

/// The register word of each row packed from its fields at `width` bits,
/// with or without the canonical Exit flag, a variant and Exit, above
/// them at `3 * width`: at the configuration's own width, [`exit_shift`].
fn packed(bytecode: &Bytecode, width: usize, exit: bool) -> Vec<u32> {
    bytecode
        .rows()
        .iter()
        .map(|row| {
            u32::from(row.rs1)
                | (u32::from(row.rs2) << width)
                | (u32::from(row.rd) << (2 * width))
                | (u32::from(exit && row.variant.is_some() && row.exit) << (3 * width))
        })
        .collect()
}

/// Whether `view` and `host` agree in configuration, rows and every column.
fn same_columns(view: &BytecodeView, host: &BytecodeView) -> bool {
    view.configuration() == host.configuration()
        && view.rows() == host.rows()
        && (0..TraceLayout::BYTECODE_WORDS).all(|i| view.word_buffer(i) == host.word_buffer(i))
        && view.register_buffer() == host.register_buffer()
        && view.wide_register_buffer() == host.wide_register_buffer()
        && view.variant_buffer() == host.variant_buffer()
        && view.exit_buffer() == host.exit_buffer()
}

/// A view adopted from wide buffers equals the configured host view column by
/// column, the Exit table included, when its registers are the rows' fields
/// at the configuration's width with the canonical Exit flag and its Exit
/// table is [`exit_code`] of each row. The views differ when the register width
/// is wrong, the PAD Exit flag is omitted, or one Exit entry is flipped.
#[test]
fn wide_buffers_adopt_the_configured_host_view() {
    for configuration in Configuration::ALL
        .into_iter()
        .filter(|&configuration| configuration != Configuration::RV64I)
    {
        let layout = Layout::new_with_configuration(11, 6, 0, configuration).unwrap();
        let bytecode = program(&layout);
        let bytecode = if configuration.ap() {
            bytecode.with_continuations().unwrap()
        } else {
            bytecode
        };
        let host = BytecodeView::host(&bytecode).unwrap();
        let exits = bytecode.rows().iter().map(exit_code).collect::<Vec<_>>();
        let adopt = |registers: Vec<u32>, exits: Vec<u8>| {
            BytecodeView::<CpuResidency>::try_from_wide_buffers(
                &(),
                configuration,
                std::array::from_fn(|i| host.word_buffer(i).unwrap().clone()),
                registers,
                host.variant_buffer().clone(),
                exits,
            )
            .unwrap()
        };
        let width = configuration.log_register_count();
        assert_eq!(exit_shift(configuration), 3 * width as u32);
        let registers = packed(&bytecode, width, true);
        assert!(
            same_columns(&adopt(registers.clone(), exits.clone()), &host),
            "{configuration}"
        );
        let mut flipped = exits.clone();
        flipped[0] ^= 1;
        assert!(
            !same_columns(&adopt(registers, flipped), &host),
            "{configuration}"
        );
        assert!(
            !same_columns(
                &adopt(packed(&bytecode, width + 1, true), exits.clone()),
                &host
            ),
            "{configuration}"
        );
        if configuration.ap() {
            assert!(
                !same_columns(&adopt(packed(&bytecode, width, false), exits), &host),
                "{configuration}"
            );
        }
    }
}

/// `rv64i` and every column whose length is not the variants' power-of-two
/// row count are refused.
#[test]
fn wide_buffers_refuse_rv64i_and_mismatched_columns() {
    let configuration = Configuration::RV64I.with(Addon::Zicclsm);
    let layout = Layout::new_with_configuration(11, 6, 0, configuration).unwrap();
    let host = BytecodeView::host(&program(&layout)).unwrap();
    let rows = host.rows();
    let adopt = |configuration, lengths: [usize; 7]| {
        let column = |i: usize| vec![0_u64; lengths[i]];
        BytecodeView::<CpuResidency>::try_from_wide_buffers(
            &(),
            configuration,
            [column(0), column(1), column(2), column(3)],
            vec![0_u32; lengths[4]],
            vec![0_u8; lengths[5]],
            vec![0_u8; lengths[6]],
        )
        .err()
    };
    assert_eq!(
        adopt(Configuration::RV64I, [rows; 7]),
        Some(BytecodeViewError::Configuration {
            configuration: Configuration::RV64I
        })
    );
    assert_eq!(adopt(configuration, [rows; 7]), None);
    for column in 0..7 {
        let mut lengths = [rows; 7];
        lengths[column] -= 1;
        assert_eq!(
            adopt(configuration, lengths),
            Some(BytecodeViewError::BufferShape),
            "{column}"
        );
    }
    for rows in [1, 3] {
        assert_eq!(
            adopt(configuration, [rows; 7]),
            Some(BytecodeViewError::BufferShape)
        );
    }
}

/// The packed register words carry only canonical Exit: under every
/// configuration other than `rv64i`, each row's bit at [`exit_shift`] is the
/// canonical Exit table's entry, a variant and Exit, so a row without a
/// variant whose `exit` field is set packs to zero, in the host view and in
/// its mirror.
#[test]
fn wide_register_words_carry_only_canonical_exit() {
    for configuration in Configuration::ALL
        .into_iter()
        .filter(|&configuration| configuration != Configuration::RV64I)
    {
        let layout = Layout::new_with_configuration(11, 6, 0, configuration).unwrap();
        let mut rows = program(&layout).rows().to_vec();
        let valid = rows.iter().position(|row| row.variant.is_some()).unwrap();
        let invalid = rows.iter().position(|row| row.variant.is_none()).unwrap();
        rows[valid].exit = true;
        rows[invalid] = BytecodeRow {
            exit: true,
            ..BytecodeRow::default()
        };
        let bytecode = Bytecode::with_rows_for_test(rows, &layout);
        let canonical = bytecode
            .rows()
            .iter()
            .map(|row| row.variant.is_some() && row.exit)
            .collect::<Vec<_>>();
        assert!(canonical[valid] && bytecode.rows()[invalid].exit && !canonical[invalid]);
        let host = BytecodeView::host(&bytecode).unwrap();
        let words = host.wide_register_buffer().unwrap();
        let exits = words
            .iter()
            .map(|word| (word >> exit_shift(configuration)) & 1 == 1)
            .collect::<Vec<_>>();
        assert_eq!(exits, canonical, "{configuration}");
        assert_eq!(words[invalid], 0, "{configuration}");
        let table = host.exit_buffer().unwrap();
        assert_eq!(
            table.iter().map(|&exit| exit == 1).collect::<Vec<_>>(),
            exits,
            "{configuration}"
        );
        let mirror = host.mirror::<CpuResidency>(&()).unwrap();
        assert_eq!(
            mirror.wide_register_buffer(),
            Some(words),
            "{configuration}"
        );
    }
}

/// The shared static oracle over the host view and its mirror under every
/// configuration other than `rv64i`: one Exit byte per row, set exactly on a
/// row with a variant and `exit`, such as PAD.
/// The fixture also has valid non-exit rows and padding. An `rv64i` view
/// from either constructor has no Exit column.
#[test]
fn a_configured_view_carries_each_rows_fetchable_exit() {
    for configuration in Configuration::ALL
        .into_iter()
        .filter(|&configuration| configuration != Configuration::RV64I)
    {
        let layout = Layout::new_with_configuration(11, 6, 0, configuration).unwrap();
        let bytecode = program(&layout);
        let bytecode = if configuration.ap() {
            bytecode.with_continuations().unwrap()
        } else {
            bytecode
        };
        let rows = bytecode.rows();
        let host = BytecodeView::host(&bytecode).unwrap();
        let mirror = host.mirror::<CpuResidency>(&()).unwrap();
        for view in [&host, &mirror] {
            let exits = view.exit_buffer().unwrap();
            assert_eq!(
                check_static_rows(rows, view.variant_buffer(), exits),
                Ok(()),
                "{configuration}"
            );
        }
        assert_eq!(host.exit_buffer(), mirror.exit_buffer());
        assert_eq!(
            rows.iter()
                .filter(|row| row.variant.is_some() && row.exit)
                .count(),
            usize::from(configuration.ap()),
            "{configuration}"
        );
        assert!(rows.iter().any(|row| row.variant.is_some() && !row.exit));
        assert!(rows.iter().any(|row| row.variant.is_none()));
    }
    let rv64i = program(&Layout::new(11, 6, 0).unwrap());
    let host = BytecodeView::host(&rv64i).unwrap();
    assert!(host.exit_buffer().is_none());
    assert!(host
        .mirror::<CpuResidency>(&())
        .unwrap()
        .exit_buffer()
        .is_none());
    let [imm, fall_through, pc_plus_imm, pc] = host.words.clone();
    let adopted = BytecodeView::<CpuResidency>::try_from_buffers(
        [imm, fall_through, pc_plus_imm, pc],
        host.registers.clone(),
        host.variants.clone(),
    )
    .unwrap();
    assert!(adopted.exit_buffer().is_none());
}

/// A row without a variant is no exit whatever its `exit` field, so the Exit
/// byte never marks a row no cycle may fetch.
#[test]
fn a_row_without_a_variant_has_no_exit_byte() {
    let valid = BytecodeRow {
        variant: Some(Variant::ALL[0]),
        ..BytecodeRow::default()
    };
    for (row, code) in [
        (BytecodeRow::default(), 0),
        (
            BytecodeRow {
                exit: true,
                ..BytecodeRow::default()
            },
            0,
        ),
        (valid, 0),
        (
            BytecodeRow {
                exit: true,
                ..valid
            },
            1,
        ),
    ] {
        assert_eq!(exit_code(&row), code);
        assert_eq!(
            check_static_rows(&[row], &[variant_code(row.variant)], &[code]),
            Ok(())
        );
        assert_eq!(
            check_static_rows(&[row], &[variant_code(row.variant)], &[1 - code]),
            Err(0)
        );
    }
    assert_eq!(check_static_rows(&[valid], &[1], &[]), Err(1));
}

#[test]
fn bytecode_view_packs_words_registers_and_variants() {
    let layout = Layout::new(1, 1, 0).unwrap();
    let bytecode = view(&layout);
    assert_eq!(bytecode.rows(), 2);
    assert_eq!(bytecode.word(TraceLayout::pc(), 1), Some(0x104));
    assert_eq!(
        bytecode.word(TraceLayout::fall_through_pc(), 0),
        Some(0x104)
    );
    assert_eq!(bytecode.word(TraceLayout::imm(), 1), Some(10));
    assert_eq!(bytecode.word(TraceLayout::BYTECODE_WORDS, 0), None);
    // rs1 | rs2 << 5 | rd << 10 for `add x3, x5, x6`.
    assert_eq!(bytecode.registers[0], 5 | (6 << 5) | (3 << 10));
    assert_eq!(bytecode.registers[1], 5 | (7 << 10));
    assert_eq!(bytecode.variant(0), Some(Variant::ADD));
    assert_eq!(bytecode.variant(1), Some(Variant::ADD));
    assert_eq!(bytecode.variant(2), None);
}

// keep: (d) packed bytecode decodes the wire discriminant across retired slots
#[test]
fn bytecode_view_decodes_success_and_refuses_retired_discriminants() {
    let layout = Layout::new(1, 1, 0).unwrap();
    let mut bytecode = BytecodeView::<CpuResidency>::from_bytecode(&(), &program(&layout)).unwrap();
    bytecode.variants.copy_from_slice(&[51, 48]);
    assert_eq!(bytecode.variant(0), Some(Variant::SUCCESS));
    assert_eq!(bytecode.variant(1), None);
}

#[test]
fn try_from_host_reports_structural_faults_in_order() {
    let layout = Layout::new(1, 1, 0).unwrap();
    let bytecode = view(&layout);
    let mut short_word = columns::<u64>(4);
    short_word.words[2].truncate(3);
    short_word.digits.truncate(3);
    assert_eq!(
        build(&layout, short_word, Arc::clone(&bytecode)).unwrap_err(),
        TraceBuildError::BufferLength {
            column: TraceColumn::Word(2),
            expected: 4,
            found: 3
        }
    );
    let mut short_digits = columns::<u64>(4);
    short_digits.digits.truncate(3);
    assert_eq!(
        build(&layout, short_digits, Arc::clone(&bytecode)).unwrap_err(),
        TraceBuildError::BufferLength {
            column: TraceColumn::Digits,
            expected: 4,
            found: 3
        }
    );
    for cycles in [0, 3] {
        assert_eq!(
            build(&layout, columns::<u64>(cycles), Arc::clone(&bytecode)).unwrap_err(),
            TraceBuildError::CycleCount { cycles }
        );
    }
    let wide = Layout::new(24, 26, 0).unwrap();
    assert_eq!(
        build(&wide, columns::<u64>(4), Arc::clone(&bytecode)).unwrap_err(),
        TraceBuildError::PackedWidth {
            required: 65,
            available: 64
        }
    );
    assert_eq!(
        build(&wide, columns::<u128>(4), Arc::clone(&bytecode)).unwrap_err(),
        TraceBuildError::BytecodeRows {
            index_bits: 24,
            found: 2
        }
    );
    assert!(build(&layout, columns::<u64>(4), bytecode).is_ok());
}

#[test]
fn allocation_rejects_unrepresentable_byte_lengths() {
    let cycles = isize::MAX as usize / 16 + 1;
    assert_eq!(
        HostTraceColumns::<u128>::allocate(cycles).err(),
        Some(TraceBuildError::AllocationSize {
            cycles,
            element_size: 16
        })
    );
    let cycles = isize::MAX as usize / 8 + 1;
    assert_eq!(
        HostTraceColumns::<u64>::allocate(cycles).err(),
        Some(TraceBuildError::AllocationSize {
            cycles,
            element_size: 8
        })
    );
}

#[test]
fn chunks_partition_the_columns() {
    let mut host = columns::<u128>(8);
    let chunks = host.columns_mut().unwrap().into_chunks(3);
    assert_eq!(
        chunks
            .iter()
            .map(|chunk| chunk.cycles())
            .collect::<Vec<_>>(),
        [3, 3, 2]
    );
    for (chunk_index, mut chunk) in chunks.into_iter().enumerate() {
        for offset in 0..chunk.cycles() {
            let cycle = (3 * chunk_index + offset) as u64;
            chunk.write(offset, [cycle, 1, 2, 3, 4, 5], u128::from(cycle) << 64);
        }
        chunk.set_word(4, 0, 40 + chunk_index as u64);
    }
    assert_eq!(host.words[0], [0, 1, 2, 3, 4, 5, 6, 7]);
    assert_eq!(host.words[4], [40, 4, 4, 41, 4, 4, 42, 4]);
    assert_eq!(host.digits[7], 7 << 64);
    host.digits.truncate(7);
    assert_eq!(
        host.columns_mut().err(),
        Some(TraceBuildError::BufferLength {
            column: TraceColumn::Digits,
            expected: 8,
            found: 7
        })
    );
}

/// Layout `(1, 1)`: bytecode index bit 0, RAM index bit 1, position bits
/// 2..8, flags at bits 8, 9 and 10, variant from bit 11.
fn literal_digits<D: DigitWord>() {
    let layout = Layout::new(1, 1, 0).unwrap();
    let mut host = columns::<D>(4);
    let word = |index: u64, ram: u64, pos: u64, flags: u64, variant: Variant| {
        D::from_u64(
            index | (ram << 1) | (pos << 2) | (flags << 8) | ((variant.index() as u64) << 11),
        )
    };
    host.digits[0] = word(1, 1, 0b011_101, 0b101, Variant::ADD);
    host.digits[1] = word(0, 0, 0b110_010, 0b010, Variant::ADD);
    host.words[TraceLayout::next_pc()][1] = 0x104;
    host.words[TraceLayout::next_pc()][3] = 0x10c;
    let trace = build(&layout, host, view(&layout)).unwrap();
    let columns = trace.layout();
    let kinds = |variant: Variant| {
        [
            (columns.shift_kind(), KindSelector::Shift),
            (columns.access_kind(), KindSelector::Access),
            (columns.key_kind(), KindSelector::Key),
            (columns.branch(), KindSelector::Branch),
            (columns.store(), KindSelector::Store),
        ]
        .map(|(column, selector)| (column, variant.kind_digit(selector)))
    };
    let mut addi = vec![
        (columns.bytecode_chunk(0).unwrap(), Some(1)),
        (columns.ram_chunk(0).unwrap(), Some(1)),
        (columns.pos(0).unwrap(), Some(5)),
        (columns.pos(1).unwrap(), Some(3)),
        (columns.variant(), Some(Variant::ADD.index())),
        (columns.keys_differ(), Some(0)),
        (columns.should_branch(), None),
        (columns.jalr_low_bit(), Some(0)),
        (columns.rs1(), Some(5)),
        // ADDI names no `rs2`, so its bytecode row stores register 0.
        (columns.rs2(), Some(0)),
        (columns.rd(), Some(7)),
    ];
    addi.extend(kinds(Variant::ADD));
    let mut add = vec![
        (columns.bytecode_chunk(0).unwrap(), Some(0)),
        (columns.ram_chunk(0).unwrap(), Some(0)),
        (columns.pos(0).unwrap(), Some(2)),
        (columns.pos(1).unwrap(), Some(6)),
        (columns.variant(), Some(Variant::ADD.index())),
        (columns.keys_differ(), None),
        (columns.should_branch(), Some(0)),
        (columns.jalr_low_bit(), None),
        (columns.rs1(), Some(5)),
        (columns.rs2(), Some(6)),
        (columns.rd(), Some(3)),
    ];
    add.extend(kinds(Variant::ADD));
    let width = trace.digit_columns();
    assert_eq!(addi.len(), width);
    assert_eq!(add.len(), width);

    let mut expected = vec![0_u16; 3 * width];
    for (cycle, digits) in [&addi, &add].into_iter().enumerate() {
        for &(column, digit) in digits {
            assert_eq!(
                trace.digit(column, cycle),
                digit,
                "cycle {cycle} column {column}"
            );
            expected[cycle * width + column] = digit.map_or(0, |digit| digit as u16 + 1);
        }
    }
    for column in 0..width {
        assert_eq!(trace.digit(column, 2), trace.digit(column, 3));
    }
    let mut out = vec![u16::MAX; 3 * width];
    trace.digits(0..3, &mut out);
    assert_eq!(out[..2 * width], expected[..2 * width]);
    // Cycles past the trace decode as absent.
    let mut out = vec![u16::MAX; 2 * width];
    trace.digits(3..5, &mut out);
    assert!(out[width..].iter().all(|&slot| slot == 0));
    for prefix in [3, width - 4] {
        let mut out = vec![u16::MAX; 2 * prefix];
        trace.digits_prefix(0..2, prefix, &mut out);
        let expected: Vec<_> = expected
            .chunks_exact(width)
            .take(2)
            .flat_map(|row| row[..prefix].to_vec())
            .collect();
        assert_eq!(out, expected, "prefix {prefix}");
    }
    assert_eq!(
        trace.row_digit(columns.variant(), 1),
        Some(Variant::ADD.index())
    );
    assert_eq!(trace.row_digit(columns.rd(), 0), Some(3));
    assert_eq!(trace.row_digit(columns.pos(0).unwrap(), 0), None);
    assert_eq!(trace.bytecode_index(0), 1);
    assert_eq!(trace.trace_word(TraceLayout::next_pc(), 1), 0x104);
    assert_eq!(trace.trace_word(TraceLayout::TRACE_WORDS, 1), 0);
    let next_pc = TraceLayout::next_pc();
    let mut block = [u64::MAX; 4];
    trace.trace_word_block(next_pc, 0, &mut block);
    assert_eq!(block, [0, 0x104, 0, 0x10c]);
    trace.trace_word_block(next_pc, 2, &mut block);
    assert_eq!(block, [0, 0x10c, 0, 0]);
    for (word, start) in [(TraceLayout::TRACE_WORDS, 0), (next_pc, usize::MAX - 1)] {
        block.fill(u64::MAX);
        trace.trace_word_block(word, start, &mut block);
        assert_eq!(block, [0; 4]);
    }
    assert_eq!(trace.bytecode_word(TraceLayout::pc(), 1), 0x104);
}

#[test]
fn trace_view_serves_literal_digits_at_both_widths() {
    literal_digits::<u64>();
    literal_digits::<u128>();
}
