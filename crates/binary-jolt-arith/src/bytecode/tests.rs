use jolt_program::image::decode::decode_instruction;
use jolt_riscv::{
    NormalizedOperands, SourceInstruction, SourceInstructionKind as Kind, SourceInstructionRow,
    RV64IMAC_JOLT,
};

use crate::{Addon, Layout, LayoutError, Variant};

use super::*;

pub(super) fn decode(word: u32, pc: u64) -> SourceInstruction {
    decode_instruction(word, pc, false, RV64IMAC_JOLT).unwrap()
}

// keep: (e) PC range rejects oversized and wrapping geometry
#[test]
fn configuration_pc_range_bound_checks_extent() {
    for configuration in Configuration::ALL {
        let log = configuration.max_log_bytecode();
        assert_eq!(
            Bytecode::check_aperture(0, 1_u64 << log, log, configuration),
            Ok(())
        );
        assert!(matches!(
            Bytecode::check_aperture(0, (1_u64 << log) + 1, log, configuration),
            Err(ApertureError::Extent { .. })
        ));
        assert_eq!(
            Bytecode::check_aperture(0, 0, log + 1, configuration),
            Err(ApertureError::Dimension { log_K: log + 1 })
        );
        assert!(matches!(
            Bytecode::check_aperture(u64::MAX - 3, 1, 1, configuration),
            Err(ApertureError::BaseOverflow { .. })
        ));
    }
}

// keep: (d) literal RV64I words decode to specified wire rows
#[test]
fn literal_decoded_rows_and_column_widths() {
    assert_eq!(
        BytecodeColumn::ALL
            .into_iter()
            .map(BytecodeColumn::width)
            .sum::<usize>(),
        417
    );
    assert_eq!(BYTECODE_ROW_BITS, 417);
    let fixtures: [(u32, Variant, u8, u8, u8, i64, i64); 22] = [
        (0xfff2_8193, Variant::ADD, 5, 0, 3, -1, 0xff),
        (0x4072_d193, Variant::SRA, 0, 5, 3, 7, 0x107),
        (0x4072_d19b, Variant::SRAW, 0, 5, 3, 7, 0x107),
        (
            0x8000_01b7,
            Variant::ADD,
            0,
            0,
            3,
            -0x8000_0000,
            -0x7fff_ff00,
        ),
        (
            0x8000_0197,
            Variant::AUIPC,
            0,
            0,
            3,
            -0x8000_0000,
            -0x7fff_ff00,
        ),
        (0xff82_8183, Variant::LB, 0, 5, 3, -0x1008, -0xf08),
        (0xfe62_bc23, Variant::SD, 0, 5, 6, -0x1008, -0xf08),
        (0xfe62_8ce3, Variant::BEQ, 5, 6, 0, -8, 0xf8),
        (0xff9f_f1ef, Variant::JAL, 0, 0, 3, -8, 0xf8),
        (0xff9f_f06f, Variant::JAL_X0, 0, 0, 0, -8, 0xf8),
        (0x0072_8067, Variant::JALR_X0, 0, 5, 0, 7, 0x107),
        (0xff82_8003, Variant::LOAD1_X0, 0, 5, 0, -0x1008, -0xf08),
        (0xff82_9003, Variant::LOAD2_X0, 0, 5, 0, -0x1008, -0xf08),
        (0xff82_a003, Variant::LOAD4_X0, 0, 5, 0, -0x1008, -0xf08),
        (0xff82_b003, Variant::LOAD8_X0, 0, 5, 0, -0x1008, -0xf08),
        (0xff82_c003, Variant::LOAD1_X0, 0, 5, 0, -0x1008, -0xf08),
        (0xff82_d003, Variant::LOAD2_X0, 0, 5, 0, -0x1008, -0xf08),
        (0xff82_e003, Variant::LOAD4_X0, 0, 5, 0, -0x1008, -0xf08),
        (0x0000_000f, Variant::NOOP, 0, 0, 0, 0, 0x100),
        (0x0000_0073, Variant::ECALL, 0, 0, 0, 0, 0x100),
        (0x0010_0073, Variant::EBREAK, 0, 0, 0, 0, 0x100),
        (0x0000_305b, Variant::SUCCESS, 0, 0, 0, 0, 0x100),
    ];
    for (word, variant, rs1, rs2, rd, imm, pc_plus_imm) in fixtures {
        assert_eq!(
            BytecodeRow::from_source(&decode(word, 0x100), 0x1000).unwrap(),
            BytecodeRow {
                variant: Some(variant),
                pc: 0x100,
                imm: imm as u64,
                fall_through_pc: 0x104,
                pc_plus_imm: pc_plus_imm as u64,
                rs1,
                rs2,
                rd,
                ..BytecodeRow::default()
            }
        );
    }
    let row = BytecodeRow::from_source(&decode(0x0062_81b3, 0x100), 0).unwrap();
    assert_eq!(
        BytecodeColumn::ALL.map(|column| row.column(column)),
        [1, 1, 0x100, 0, 0x104, 0x100, 32, 64, 8]
    );
}

// keep: (d) discarded destinations preserve source selectors in wire rows
#[test]
fn every_alu_x0_keeps_source_selectors() {
    type Selectors = (u8, u8, u64);
    // Operand order in the row: shifts read the shifted value from rs2.
    let (register, shift) = ((5, 6, 0), (6, 5, 0));
    let (immediate, shift_immediate) = ((5, 0, 7), (0, 5, 7));
    let upper = (0, 0, 0x7000);
    #[rustfmt::skip]
    let groups: [(&[u32], Selectors); 5] = [
        (&[
            0x0062_8033, 0x4062_8033, 0x0062_f033, 0x0062_e033, 0x0062_c033, 0x0062_a033,
            0x0062_b033, 0x0062_803b, 0x4062_803b,
        ], register),
        (&[
            0x0062_9033, 0x0062_d033, 0x4062_d033, 0x0062_903b, 0x0062_d03b, 0x4062_d03b,
        ], shift),
        (&[
            0x0072_8013, 0x0072_f013, 0x0072_e013, 0x0072_c013, 0x0072_a013, 0x0072_b013,
            0x0072_801b,
        ], immediate),
        (&[
            0x0072_9013, 0x0072_d013, 0x4072_d013, 0x0072_901b, 0x0072_d01b, 0x4072_d01b,
        ], shift_immediate),
        (&[0x0000_7037, 0x0000_7017], upper),
    ];
    for (words, (rs1, rs2, imm)) in groups {
        for &word in words {
            assert_eq!(
                BytecodeRow::from_source(&decode(word, 0x100), 0).unwrap(),
                BytecodeRow {
                    variant: Some(Variant::NOOP),
                    pc: 0x100,
                    imm,
                    fall_through_pc: 0x104,
                    pc_plus_imm: 0x100 + imm,
                    rs1,
                    rs2,
                    ..BytecodeRow::default()
                },
                "{word:#x}"
            );
        }
    }
}

// keep: (d) invalid rows have the canonical zero encoding
#[test]
fn invalid_wire_row_is_all_zero() {
    let row = BytecodeRow {
        variant: None,
        pc: u64::MAX,
        imm: 1,
        fall_through_pc: 2,
        pc_plus_imm: 3,
        rs1: 5,
        rs2: 6,
        rd: 7,
        ..BytecodeRow::default()
    };
    assert_eq!(
        BytecodeColumn::ALL.map(|column| row.column(column)),
        [0, 0, 0, 0, 0, 0, 0, 0, 0]
    );
    assert_eq!(
        BytecodeRow::from_source(&decode(0x0262_81b3, 0x100), 0).unwrap(),
        BytecodeRow::default()
    );
    let compressed = decode_instruction(0x0062_81b3, 0x100, true, RV64IMAC_JOLT).unwrap();
    assert_eq!(
        BytecodeRow::from_source(&compressed, 0).unwrap(),
        BytecodeRow::default()
    );
}

// keep: (e) preprocessing checks capacity and public PC inputs
#[test]
fn preprocessing_capacity_padding_and_public_pc_checks() {
    let layout = Layout::new(3, 1, 0).unwrap();
    let instructions = [
        decode(0x0000_0013, 0x100),
        decode(0x0000_0013, 0x104),
        decode(0x1002_a1af, 0x108),
        decode(0x0000_0013, 0x10c),
        decode(0x0000_0013, 0x110),
    ];
    let code = Bytecode::preprocess(&instructions, &layout).unwrap();
    assert_eq!(code.rows().len(), 8);
    assert_eq!(code.log_K(), 3);
    assert_eq!(code.pc_base(), 0x100);
    assert_eq!(code.extent(), 5);
    assert_eq!(code.decoded_rows().len(), 5);
    assert_eq!(code.lowest_address(), 0);
    for (pc, index) in [(0x100, 0), (0x104, 1), (0x10c, 3), (0x110, 4)] {
        assert_eq!(code.index_of_pc(pc), Some(index));
        assert_eq!(code.final_pc_index(pc), Ok(index));
    }
    assert_eq!(code.index_of_pc(0x108), None);
    assert_eq!(code.index_of_pc(0), None);
    assert_eq!(
        code.rows().iter().skip(5).copied().collect::<Vec<_>>(),
        [BytecodeRow::default(); 3]
    );
    assert_eq!(
        code.final_pc_index(0x108),
        Err(BytecodeError::FinalPcNotInBytecode { final_pc: 0x108 })
    );
    assert_eq!(
        Bytecode::preprocess(&[decode(0x0000_0013, 6)], &layout).unwrap_err(),
        BytecodeError::PcNotMultipleOfFour { index: 0, pc: 6 }
    );
    assert_eq!(
        Bytecode::preprocess(
            &[
                decode(0x1002_a1af, 8),
                decode(0x0000_0013, 8),
                decode(0x0000_0013, 4),
                decode(0x0000_0013, 8),
            ],
            &Layout::new(1, 1, 0).unwrap(),
        )
        .unwrap_err(),
        BytecodeError::DuplicatePc {
            first: 1,
            second: 3,
            pc: 8
        }
    );
    let small = Layout::new(2, 1, 0).unwrap();
    assert_eq!(
        Bytecode::preprocess(&instructions, &small).unwrap_err(),
        BytecodeError::PcRange(ApertureError::Extent { extent: 5, rows: 4 })
    );
    assert_eq!(
        Bytecode::preprocess(&[], &small).unwrap_err(),
        BytecodeError::EmptyProgram
    );
}

// keep: (e) dense bytecode rejects a wrapped PC range
#[test]
fn dense_profile_uses_valid_pc_extent_and_nonwrapping_pc_range() {
    let layout = Layout::new(3, 1, 0).unwrap();
    for base in [4, (1_u64 << 32) - 4, u64::MAX - 31] {
        let compressed = decode_instruction(0x0000_0013, base + 4, true, RV64IMAC_JOLT).unwrap();
        let instructions = [
            decode(0x0000_0013, base + 16),
            decode(0x1002_a1af, 0),
            compressed,
            decode(0x0000_0013, base),
            decode(0x1002_a1af, base + 8),
            decode(0x1002_a1af, u64::MAX),
            decode(0x1002_a1af, u64::MAX),
            decode(0x1002_a1af, u64::MAX),
            decode(0x1002_a1af, u64::MAX),
        ];
        let code = Bytecode::preprocess(&instructions, &layout).unwrap();
        assert_eq!(code.pc_base(), base);
        assert_eq!(code.extent(), 5);
        assert_eq!(code.decoded_rows().len(), 5);
        for index in 0..8 {
            let pc = base + 4 * index;
            let valid = index == 0 || index == 4;
            assert_eq!(code.pc_at_index(index as usize), Some(pc));
            assert_eq!(code.index_of_pc(pc), valid.then_some(index as usize));
            if valid {
                assert_eq!(code.rows()[index as usize].pc, pc);
                assert_eq!(
                    code.rows()[index as usize].fall_through_pc,
                    pc.wrapping_add(INSTRUCTION_BYTES)
                );
            } else {
                assert_eq!(code.rows()[index as usize], BytecodeRow::default());
            }
            for low in 1..4 {
                assert_eq!(code.index_of_pc(pc + low), None);
            }
        }
        assert_eq!(code.index_of_pc(base - 4), None);
        assert_eq!(code.index_of_pc(base.wrapping_add(32)), None);
        assert_eq!(code.pc_at_index(8), None);
        assert_eq!(code.pc_at_index(usize::MAX), None);
    }
    assert_eq!(
        Bytecode::preprocess(&[decode(0x1002_a1af, 0)], &layout).unwrap_err(),
        BytecodeError::EmptyProgram
    );
    assert_eq!(
        Bytecode::preprocess(&[decode(0x0000_0013, 4), decode(0x0000_0013, 36)], &layout)
            .unwrap_err(),
        BytecodeError::PcRange(ApertureError::Extent { extent: 9, rows: 8 })
    );
    assert_eq!(
        Bytecode::preprocess(&[decode(0x0000_0013, u64::MAX - 27)], &layout).unwrap_err(),
        BytecodeError::PcRange(ApertureError::BaseOverflow {
            pc_base: u64::MAX - 27,
            rows: 8
        })
    );
    let last = Bytecode::preprocess(
        &[
            decode(0x0000_0013, u64::MAX - 31),
            decode(0x0000_0013, u64::MAX - 3),
        ],
        &layout,
    )
    .unwrap();
    assert_eq!(last.rows()[7].fall_through_pc, 0);
    assert_eq!(last.index_of_pc(u64::MAX - 3), Some(7));
    assert_eq!(last.index_of_pc(0), None);
}

// keep: (b) parallel lowering joins all workers and distinguishes worker panics
#[test]
fn parallel_lowering_joins_all_workers_and_reports_panic() {
    let layout = Layout::new(4, 1, 0).unwrap();
    let with_panic = [
        decode(0x0000_0013, 0x102),
        decode(0x0000_0013, 0x104),
        decode(0x0000_0013, 0x108),
        decode(0x0000_0013, 0x10c),
    ];
    let err = Bytecode::lower_source_rows_parallel(&with_panic, 2, |index, inst, _| {
        assert!(index != 2, "injected lowering panic");
        BytecodeRow::from_source(inst, layout.lowest_address())
            .map_err(|source| BytecodeError::Row { index, source })
    })
    .unwrap_err();
    assert_eq!(err, BytecodeError::WorkerPanicked);

    let multi_err = [
        decode(0x0000_0013, 0x102),
        decode(0x0000_0013, 0x104),
        decode(0x0000_0013, 0x106),
        decode(0x0000_0013, 0x10c),
    ];
    let err = Bytecode::lower_source_rows_parallel(&multi_err, 2, |index, inst, _| {
        BytecodeRow::from_source(inst, layout.lowest_address())
            .map_err(|source| BytecodeError::Row { index, source })
    })
    .unwrap_err();
    assert_eq!(
        err,
        BytecodeError::PcNotMultipleOfFour {
            index: 0,
            pc: 0x102
        }
    );
}

// keep: (b) preprocess_image reports DuplicatePc before oversized layout extent
#[test]
fn preprocess_image_reports_duplicate_pc_before_oversized_extent() {
    let far_pc = 0x100 + (1_u64 << Configuration::RV64I.max_log_bytecode()) * INSTRUCTION_BYTES;
    let instructions = [
        decode(0x0000_0013, 0x100),
        decode(0x0000_0013, 0x100),
        decode(0x0000_0013, far_pc),
    ];
    assert_eq!(
        Bytecode::preprocess_image(&instructions, 0, Configuration::RV64I).unwrap_err(),
        ImageBytecodeError::Bytecode(BytecodeError::DuplicatePc {
            first: 0,
            second: 1,
            pc: 0x100,
        })
    );
    assert_eq!(
        Bytecode::preprocess_image(&instructions[1..], 0, Configuration::RV64I).unwrap_err(),
        ImageBytecodeError::Layout(LayoutError::LogSizeOutOfRange {
            name: "log_K_bytecode",
            log_size: Configuration::RV64I.max_log_bytecode() + 1,
        })
    );
}

// keep: (b) sorted-image parallel passes return WorkerPanicked instead of falling back or unwinding
#[test]
fn sorted_image_worker_panic_returns_error_in_both_passes() {
    use std::{
        panic::{catch_unwind, AssertUnwindSafe},
        sync::atomic::{AtomicUsize, Ordering},
    };

    const COUNT: usize = 16_384;
    let instructions: Vec<SourceInstruction> = (0..COUNT)
        .map(|i| decode(0x0000_0013, 0x1000 + (i as u64) * INSTRUCTION_BYTES))
        .collect();

    let seen_sort = AtomicUsize::new(0);
    let sort_panic = catch_unwind(AssertUnwindSafe(|| {
        Bytecode::try_preprocess_sorted_image_with(
            &instructions,
            0,
            Configuration::RV64I,
            2,
            |_, prev| {
                let _ = seen_sort.fetch_add(1, Ordering::AcqRel);
                assert!(prev.is_none(), "injected sorted-check panic");
                false
            },
            Bytecode::source_row,
        )
    }))
    .unwrap();
    assert_eq!(seen_sort.load(Ordering::Acquire), 2);
    assert_eq!(
        sort_panic.unwrap_err(),
        ImageBytecodeError::Bytecode(BytecodeError::WorkerPanicked)
    );

    let seen_place = AtomicUsize::new(0);
    let place_panic = catch_unwind(AssertUnwindSafe(|| {
        Bytecode::try_preprocess_sorted_image_with(
            &instructions,
            0,
            Configuration::RV64I,
            2,
            Bytecode::check_sorted_chunk,
            |index, inst, layout, ops| {
                if index == 0 || index == COUNT / 2 {
                    let _ = seen_place.fetch_add(1, Ordering::AcqRel);
                }
                assert_ne!(index, COUNT / 2, "injected placement panic");
                Bytecode::source_row(index, inst, layout, ops)
            },
        )
    }))
    .unwrap();
    assert_eq!(seen_place.load(Ordering::Acquire), 2);
    assert_eq!(
        place_panic.unwrap_err(),
        ImageBytecodeError::Bytecode(BytecodeError::WorkerPanicked)
    );
}

mod immediates;
mod lowering;
