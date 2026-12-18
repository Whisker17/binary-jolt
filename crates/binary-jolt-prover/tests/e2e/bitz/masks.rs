//! Every integer mask, with the committed record cells read back from the trace root.
use std::collections::BTreeSet;

use binary_jolt_arith::{integer::MOpcode, Addon, BitsRow, Configuration};
use binary_jolt_prover::{prover::family_commitment, test_programs::asm};
use binary_jolt_verifier::program::ProgramMode;

use super::{
    fixture::{binary_word, guest_words},
    support::{
        checked, counts,
        guest::{finish, immediate, instruction, isa, operands, prepare, OPERANDS},
        roundtrip, Prepared, MODES, RV64IM,
    },
};

fn edges(configuration: Configuration, mode: ProgramMode) -> Prepared {
    let mut words = guest_words(configuration);
    words.truncate(words.len() - 1);
    let mut expected = 5u64;
    for (lhs, rhs) in OPERANDS {
        immediate(&mut words, 2, lhs);
        immediate(&mut words, 4, rhs);
        for opcode in MOpcode::ALL {
            words.extend([
                instruction(opcode, 0),
                instruction(opcode, 10),
                asm::add(11, 11, 10),
            ]);
            expected = expected.wrapping_add(isa(opcode, lhs, rhs));
        }
    }
    if configuration.zicclsm() {
        words.push(asm::add(11, 11, 19));
        expected = expected.wrapping_add(7);
    }
    finish(&mut words, 11);
    let prepared = prepare(&words, configuration, mode);
    assert_eq!(prepared.statement.device.outputs, expected.to_le_bytes());
    prepared
}

fn bit(row: &BitsRow, column: usize) -> bool {
    row[column / 64] >> (column % 64) & 1 != 0
}

fn root_bit(rows: &[BitsRow], cell: (usize, u64)) -> bool {
    bit(&rows[cell.1 as usize], cell.0)
}

fn dense_counts() -> [usize; MOpcode::ALL.len()] {
    let full_width_classes = MOpcode::ALL
        .iter()
        .filter(|opcode| opcode.width().bits() == 64)
        .count();
    let mut full_width_ordinal = 0;
    MOpcode::ALL.map(|opcode| {
        if opcode.width().bits() == 64 {
            full_width_ordinal += 1;
            if full_width_ordinal < full_width_classes {
                43
            } else {
                33
            }
        } else {
            1
        }
    })
}

fn sheet1_counts() -> [usize; MOpcode::ALL.len()] {
    MOpcode::ALL.map(|opcode| if opcode.width().bits() == 64 { 24 } else { 1 })
}

fn dense(
    configuration: Configuration,
    mode: ProgramMode,
    counts: [usize; MOpcode::ALL.len()],
    gf: usize,
    cl: usize,
    sd: usize,
    expected_log_t: u8,
) -> Prepared {
    let mut words = operands(-21, 3);
    for (opcode, count) in MOpcode::ALL.into_iter().zip(counts) {
        words.extend(std::iter::repeat_n(instruction(opcode, 10), count));
    }
    words.extend(std::iter::repeat_n(binary_word(0xb, 0x60, 0, 12, 2, 4), gf));
    words.extend(std::iter::repeat_n(binary_word(0x33, 5, 1, 12, 2, 4), cl));
    if sd > 0 {
        words.extend([asm::auipc(13, 2), asm::addi(13, 13, 1)]);
        words.extend(std::iter::repeat_n(asm::sd(13, 10, 0), sd));
    }
    finish(&mut words, 10);
    let prepared = prepare(&words, configuration, mode);
    assert_eq!(
        prepared.witness.trace_exponent().unwrap().get(),
        expected_log_t
    );
    assert_eq!(
        prepared.statement.device.outputs,
        isa(*MOpcode::ALL.last().unwrap(), (-21i64) as u64, 3).to_le_bytes()
    );
    prepared
}

#[derive(Debug, Default)]
pub(super) struct RootSheets {
    advice: BTreeSet<u64>,
    pointers: BTreeSet<u64>,
}

impl RootSheets {
    pub(super) fn readback(&mut self, prepared: &Prepared, native: &[u8]) {
        let records = prepared.witness.integer_records().unwrap();
        let checked = checked(prepared, native);
        let placement = checked.families().integer_placement().unwrap();
        let (_, family) = family_commitment(
            &prepared.preprocessing,
            &prepared.statement,
            &prepared.witness,
        )
        .unwrap();
        let (_, rows) = family.unwrap();
        let pointer = placement.pointer().unwrap();
        let (advice_rect, pointer_rect) = placement.record_rects().unwrap();
        let log_t = prepared.witness.trace_exponent().unwrap().get();
        let layout = placement.advice().unwrap();
        let shared = layout.shared_log_stride();
        let mut check_record = |rank: u64, advice: u64, mut cycle| {
            let mut cells: Vec<_> = (0..1u32 << shared)
                .map(|bit| {
                    advice_rect
                        .cell(rank, u64::from(layout.word_cell(bit)))
                        .unwrap()
                })
                .collect();
            if layout.upper_rank(rank).is_some() {
                let width = 1 << layout.upper_log_stride().unwrap();
                cells.extend((0..width).map(|bit| placement.upper_cell(rank, bit).unwrap()));
            }
            assert!(cells.len() == 64 || advice >> cells.len() == 0);
            for (bit, cell) in cells.into_iter().enumerate() {
                assert_eq!(root_bit(&rows, cell), advice >> bit & 1 != 0);
                let _ = self.advice.insert(cell.1 >> log_t);
            }
            let mut offset = 0;
            for &bits in pointer.widths() {
                let radix = 1 << bits;
                let digit = cycle & (radix - 1);
                cycle >>= bits;
                for value in 1..radix {
                    let cell = pointer_rect.cell(rank, offset).unwrap();
                    assert_eq!(root_bit(&rows, cell), value == digit);
                    let _ = self.pointers.insert(cell.1 >> log_t);
                    offset += 1;
                }
            }
        };
        for tile in placement.tiles() {
            for offset in 0..1 << tile.log_size {
                let local = (tile.local_start + offset) as usize;
                check_record(
                    tile.global_start + offset,
                    records.advice(tile.class_id)[local],
                    u64::from(records.cycles(tile.class_id)[local]),
                );
            }
        }
        let (advice_rect, pointer_rect) = placement.record_rects().unwrap();
        let ranks = placement.advice().unwrap().ranks();
        assert!(advice_rect.cell(ranks, 0).is_err() && pointer_rect.cell(ranks, 0).is_err());
    }
}

#[test]
fn every_non_keccak_mask_and_program_mode_proves_all_edges_and_sheet_zero_fields() {
    let mut root_sheets = RootSheets::default();
    let configurations: Vec<_> = Configuration::ALL
        .into_iter()
        .filter(|configuration| configuration.m() && !configuration.xkeccak())
        .collect();
    assert_eq!(configurations.len(), 8);
    for configuration in configurations {
        for mode in MODES {
            let prepared = edges(configuration, mode);
            let (native, _) = roundtrip(&prepared);
            let declared = counts(&prepared, &native);
            let records = prepared.witness.integer_records().unwrap();
            assert_eq!(declared, records.counts().map(|count| count as u64));
            assert_eq!(
                declared.iter().sum::<u64>(),
                2 + (MOpcode::ALL.len() * OPERANDS.len()) as u64
            );
            let layout = prepared.witness.layout();
            let position_reads: usize =
                layout.pos_ra().iter().map(|chunk| chunk.indicators()).sum();
            // Inc, the overflow flag, and KeysDiffer each contribute one read.
            assert_eq!(
                checked(&prepared, &native)
                    .prepared_integer()
                    .unwrap()
                    .read_plan()
                    .len(),
                position_reads + 3
            );
            for opcode in MOpcode::ALL {
                for &cycle in records.cycles(opcode) {
                    let words = prepared.witness.cycle_words(cycle as usize).unwrap();
                    let row = &prepared.witness.bits()[cycle as usize];
                    let encoded = opcode.encode(words.rs1_value, words.rs2_value);
                    assert_eq!(
                        words.rd_pre_value ^ layout.inc(row),
                        isa(opcode, words.rs1_value, words.rs2_value)
                    );
                    assert_eq!(layout.pos(row), encoded.position);
                    assert_eq!(bit(row, layout.should_branch()), encoded.zero_divisor);
                    assert_eq!(bit(row, layout.jalr_low_bit()), encoded.overflow);
                    assert_eq!(bit(row, layout.keys_differ()), encoded.keys_differ);
                }
            }
            root_sheets.readback(&prepared, &native);
        }
    }
    let dense_configuration = RV64IM
        .with(Addon::Zicclsm)
        .with(Addon::Xgf128)
        .with(Addon::Zbc);
    for mode in MODES {
        // Compact binary spans leave 339 M operations on sheet 0 at log_T = 9;
        // 768 straddle stores at log_T = 10 consume sheet 0 and move 197 M operations onto sheet 1.
        for (m_counts, gf, cl, sd, expected_log_t, advice_sheet) in [
            (dense_counts(), 65, 33, 0, 9, 0),
            (sheet1_counts(), 1, 1, 768, 10, 1),
        ] {
            let prepared = dense(
                dense_configuration,
                mode,
                m_counts,
                gf,
                cl,
                sd,
                expected_log_t,
            );
            let (native, _) = roundtrip(&prepared);
            let declared = counts(&prepared, &native);
            assert_eq!(declared, m_counts.map(|count| count as u64));
            let mut dense_sheets = RootSheets::default();
            dense_sheets.readback(&prepared, &native);
            assert_eq!(dense_sheets.advice, BTreeSet::from([advice_sheet]));
            assert!(dense_sheets.pointers.contains(&advice_sheet));
            root_sheets.advice.extend(dense_sheets.advice);
            root_sheets.pointers.extend(dense_sheets.pointers);
        }
    }
    for sheets in [&root_sheets.advice, &root_sheets.pointers] {
        assert!(sheets.contains(&0) && sheets.contains(&1));
    }
}
