use super::*;
use crate::Configuration;
use crate::{BaseWords, BytecodeRow, LaneWitness, Variant};
use serde_json::Value;

/// Every layout of the domain has the widths and placement that
/// `scripts/binary_jolt_ra_layout.py --write-fixture` computes.
// keep: (c) read-address geometry against the selection oracle
#[test]
fn layouts_match_the_independent_selection_script() {
    let fixture: Value =
        serde_json::from_str(include_str!("../../tests/fixtures/ra_layout_widths.json")).unwrap();
    let rows = fixture.as_array().unwrap();
    assert_eq!(rows.len(), Configuration::RV64I.max_log_bytecode() * 28);
    let widths = |value: &Value| {
        value
            .as_array()
            .unwrap()
            .iter()
            .map(|bits| bits.as_u64().unwrap() as u8)
            .collect::<Vec<_>>()
    };
    for row in rows {
        let (b, a) = (row["b"].as_u64().unwrap(), row["a"].as_u64().unwrap());
        for configuration in Configuration::ALL.into_iter().filter(|configuration| {
            !configuration.m() && b as usize <= configuration.max_log_bytecode()
        }) {
            let layout =
                Layout::new_with_configuration(b as usize, a as usize, 0, configuration).unwrap();
            let bits = |chunks: &[Chunk]| chunks.iter().map(|c| c.bits()).collect::<Vec<_>>();
            assert_eq!(
                bits(layout.bytecode_ra()),
                widths(&row["bytecode"]),
                "{b} {a}"
            );
            assert_eq!(bits(layout.ram_ra()), widths(&row["ram"]), "{b} {a}");
            assert_eq!(layout.used_columns() as u64, row["used"].as_u64().unwrap());
            assert_eq!(layout.columns(), 256);
            assert_eq!(layout.witness_columns(), 1024);
            let chunks = layout
                .ram_ra()
                .iter()
                .chain(layout.bytecode_ra())
                .collect::<Vec<_>>();
            assert_eq!(chunks.first().unwrap().start(), 81);
            assert!(chunks
                .iter()
                .zip(chunks.iter().skip(1))
                .all(|(low, high)| usize::from(low.start()) + low.indicators()
                    == usize::from(high.start())));
            assert!(layout.direct_columns().iter().eq(66..layout.used_columns()));
            let ram_end = 81 + width_columns(&widths(&row["ram"]));
            assert_eq!(layout.variant_columns(), 64..ram_end);
        }
    }
}

// keep: (e) balanced-width selection rejects impossible chunk counts
#[test]
fn reference_placement() {
    let layout = Layout::new(20, 20, 0).unwrap();
    let placed = |chunks: &[Chunk]| {
        chunks
            .iter()
            .map(|c| (c.start(), c.bits()))
            .collect::<Vec<_>>()
    };
    assert_eq!(
        placed(layout.bytecode_ra()),
        [(156, 4), (171, 4), (186, 4), (201, 4), (216, 4)]
    );
    assert_eq!(
        placed(layout.ram_ra()),
        [(81, 4), (96, 4), (111, 4), (126, 4), (141, 4)]
    );
    assert_eq!(
        layout.pos_ra().map(|c| (c.start(), c.bits())),
        [(66, 3), (73, 3)]
    );
    assert_eq!(
        (
            layout.should_branch(),
            layout.jalr_low_bit(),
            layout.keys_differ()
        ),
        (64, 65, 80)
    );
    assert_eq!(layout.chunks().count(), 12);
    assert_eq!(balanced_widths(32, 9).unwrap(), [4, 4, 4, 4, 4, 3, 3, 3, 3]);
    assert_eq!(balanced_widths(5, 2).unwrap(), [3, 2]);
    assert_eq!(balanced_widths(5, 6), None);
    assert_eq!(balanced_widths(5, 0), None);
}

// keep: (c) balanced partition agrees with quotient and remainder across the index domain
#[test]
fn balanced_partition_matches_division() {
    for bits in (0..=2 * usize::BITS as usize).chain([usize::MAX - 1, usize::MAX]) {
        for count in
            (0..=2 * usize::BITS as usize).chain([bits.saturating_sub(1), bits, usize::MAX])
        {
            let expected = if (1..=bits).contains(&count) {
                Some((bits / count, bits % count))
            } else {
                None
            };
            assert_eq!(
                balanced_partition(bits, count),
                expected,
                "{bits} / {count}"
            );
        }
    }
}

// keep: (e) layout rejects invalid dimensions and RAM ranges
#[test]
fn layout_checks_and_boundaries() {
    let log_K_bytecode_max = Configuration::RV64I.max_log_bytecode();
    for (bytecode, ram, name, value) in [
        (0, 5, "log_K_bytecode", 0),
        (25, 5, "log_K_bytecode", 25),
        (1, 0, "log_K_ram", 0),
    ] {
        assert_eq!(
            Layout::new(bytecode, ram, 0).unwrap_err(),
            LayoutError::LogSizeOutOfRange {
                name,
                log_size: value
            }
        );
    }
    assert!(Layout::new(log_K_bytecode_max, MAX_LOG_K_RAM, 0).is_ok());
    assert_eq!(
        Layout::new(1, 33, 0),
        Err(LayoutError::RamExponentTooLarge { log_K_ram: 33 })
    );
    assert_eq!(
        Layout::new(20, 20, 4).unwrap_err(),
        LayoutError::LowestAddressNotAligned { lowest_address: 4 }
    );
    let lowest_address = u64::MAX - (1 << 22) + 1;
    assert_eq!(
        Layout::new(20, 20, lowest_address).unwrap_err(),
        LayoutError::RamRangeOverflow {
            lowest_address,
            log_K_ram: 20
        }
    );
    assert!(Layout::new(20, 20, u64::MAX - (1 << 23) + 1).is_ok());
}

// keep: (e) read-address domains reject invalid chunks
#[test]
fn checked_chunk_domains() {
    assert_eq!(
        Chunk::new(0, 0),
        Err(ChunkError::WidthOutOfRange { bits: 0 })
    );
    assert_eq!(
        Chunk::new(0, 7),
        Err(ChunkError::WidthOutOfRange { bits: 7 })
    );
    for bits in 1..=6 {
        let start = 256 - ((1_u16 << bits) - 1);
        let last = Chunk::new(start, bits).unwrap();
        assert_eq!(last.start(), start);
        assert_eq!(last.bits(), bits);
        assert_eq!(usize::from(last.start()) + last.indicators(), 256);
        if bits > 1 {
            assert_eq!(
                Chunk::new(start + 1, bits),
                Err(ChunkError::ColumnRangeOutOfRange {
                    start: start + 1,
                    bits
                })
            );
        } else {
            assert_eq!(Chunk::new(256, bits).unwrap().start(), 256);
        }
        let chunk = Chunk::new(63, bits).unwrap();
        let mut row = [u64::MAX; 4];
        assert_eq!(
            chunk.checked_digit(&row),
            if bits == 1 {
                Ok(1)
            } else {
                Err(MultipleIndicators { start: 63 })
            }
        );
        if bits > 1 {
            let mut pair = [0; 4];
            set_bit(&mut pair, 63, true);
            set_bit(&mut pair, 64, true);
            assert_eq!(
                chunk.checked_digit(&pair),
                Err(MultipleIndicators { start: 63 })
            );
        }
        assert_eq!(
            chunk.digit_bit_mask(bits),
            Err(ChunkError::DigitBitOutOfRange { bit: bits, bits })
        );
        assert_eq!(
            chunk.digit_bit(&row, bits),
            Err(ChunkError::DigitBitOutOfRange { bit: bits, bits })
        );
        let before = row;
        assert_eq!(
            chunk.write_digit(&mut row, 1 << bits),
            Err(ChunkError::DigitOutOfRange {
                digit: 1 << bits,
                bits
            })
        );
        assert_eq!(row, before);
        for i in 0..bits {
            let expected = (1_u64..(1 << bits))
                .filter(|digit| digit & (1 << i) != 0)
                .fold(0_u64, |mask, digit| mask | (1 << (digit - 1)));
            assert_eq!(chunk.digit_bit_mask(i).unwrap(), expected);
        }
        for digit in 0..(1 << bits) {
            chunk.write_digit(&mut row, digit).unwrap();
            assert_eq!(chunk.full(&row), 1 << digit);
            assert_eq!(chunk.checked_digit(&row), Ok(digit));
            for i in 0..bits {
                assert_eq!(chunk.digit_bit(&row, i).unwrap(), digit & (1 << i) != 0);
            }
        }
    }
}

// keep: (d) six-bit address digits preserve adjacent wire lanes
#[test]
fn six_bit_chunks_keep_high_indicators_and_neighboring_bits() {
    for start in [0, 63, 129, 193] {
        let chunk = Chunk::new(start, 6).unwrap();
        for digit in 0..64 {
            let mut row = [u64::MAX; 4];
            chunk.write_digit(&mut row, digit).unwrap();
            for column in 0..256 {
                let expected = if (usize::from(start)..usize::from(start) + 63).contains(&column) {
                    digit != 0 && column == usize::from(start) + usize::from(digit) - 1
                } else {
                    true
                };
                assert_eq!(bit(&row, column), expected);
            }
            assert_eq!(chunk.full(&row), 1_u64 << digit);
            assert_eq!(chunk.checked_digit(&row), Ok(digit));
        }
    }
}

// keep: (d) RAM coordinates round-trip across native sheets
#[test]
fn planned_ram_chunks_round_trip_across_both_native_sheets() {
    use crate::decode::SourceParts;
    let layout = Layout::new(8, 29, 0)
        .unwrap()
        .with_read_address_counts(2, 5)
        .unwrap();
    assert_eq!(layout.log_sheets(), 1);
    assert_eq!(
        layout.ram_ra().iter().map(|c| c.bits()).collect::<Vec<_>>(),
        vec![6, 6, 6, 6, 5]
    );
    for ram in [0, 1, (1 << 12) - 1, 1 << 12, (1 << 24) + 63, (1 << 29) - 1] {
        for bytecode in [0, 1, 127, 255] {
            let mut sheets = [[0_u64; 4]; 2];
            sheets[0][0] = 0x8123_4567_89ab_cdef;
            for (sheet, row) in sheets.iter_mut().enumerate() {
                layout.write_ram_index_in_sheet(row, ram, sheet).unwrap();
                layout
                    .write_bytecode_index_in_sheet(row, bytecode, sheet)
                    .unwrap();
            }
            let (decoded, parts) =
                SourceParts::from_checked_bits(&layout, |sheet| sheets.get(sheet).unwrap())
                    .unwrap();
            assert_eq!(decoded, bytecode);
            assert_eq!(parts.ram_index, ram);
            assert_eq!(parts.inc, 0x8123_4567_89ab_cdef);
        }
    }
}

// keep: (c) indicator decoding is linear over the binary field
#[test]
fn indicator_parity_is_linear_on_every_pattern() {
    for bits in [3, 4] {
        let chunk = Chunk::new(60, bits).unwrap();
        for pattern in 0..(1_u32 << chunk.indicators()) {
            let mut row = [0; 4];
            for digit in 1_u8..(1 << bits) {
                set_bit(
                    &mut row,
                    60 + usize::from(digit) - 1,
                    pattern & (1 << (digit - 1)) != 0,
                );
            }
            assert_eq!(chunk.stored(&row), u64::from(pattern));
            for i in 0..bits {
                let expected = (1..(1 << bits))
                    .filter(|digit| pattern & (1 << (digit - 1)) != 0)
                    .fold(false, |parity, digit| parity ^ (digit & (1 << i) != 0));
                assert_eq!(chunk.digit_bit(&row, i).unwrap(), expected);
            }
        }
    }
}

// keep: (a) index writes preserve adjacent witness columns
#[test]
fn index_writers_clear_and_preserve_other_columns() {
    let layout = Layout::new(5, 7, 0).unwrap();
    for bytecode in 0..32 {
        for ram in 0..128 {
            let mut row = [u64::MAX; 4];
            layout.write_bytecode_index(&mut row, bytecode).unwrap();
            layout.write_ram_index(&mut row, ram).unwrap();
            for pos in 0..64 {
                layout.write_pos(&mut row, pos).unwrap();
                assert_eq!(
                    (
                        layout.bytecode_index(&row),
                        layout.ram_index(&row),
                        layout.pos(&row)
                    ),
                    (bytecode, ram, pos)
                );
            }
            assert_eq!(layout.inc(&row), u64::MAX);
            assert!(bit(&row, layout.jalr_low_bit()));
        }
    }
    let mut row = [0; 4];
    for result in [
        layout.write_bytecode_index(&mut row, 32),
        layout.write_ram_index(&mut row, 128),
        layout.write_pos(&mut row, 64),
    ] {
        assert!(matches!(result, Err(LayoutError::IndexOutOfRange { .. })));
    }
    assert_eq!(row, [0; 4]);
    let log_K_bytecode_max = Configuration::RV64I.max_log_bytecode();
    let layout = Layout::new(log_K_bytecode_max, 5, 0).unwrap();
    let limit = 1_u64 << log_K_bytecode_max;
    layout.write_bytecode_index(&mut row, limit - 1).unwrap();
    assert_eq!(layout.bytecode_index(&row), limit - 1);
    let before = row;
    assert_eq!(
        layout.write_bytecode_index(&mut row, limit),
        Err(LayoutError::IndexOutOfRange {
            name: "bytecode",
            index: limit,
            log_size: log_K_bytecode_max
        })
    );
    assert_eq!(row, before);
    for bytecode in 1..=log_K_bytecode_max {
        for ram in 1..=MAX_LOG_K_RAM {
            let layout = Layout::new(bytecode, ram, 0).unwrap();
            for chunk in layout.chunks() {
                assert_eq!(Chunk::new(chunk.start(), chunk.bits()), Ok(chunk));
            }
        }
    }
}

// keep: (e) bytecode index rejects invalid sheets atomically
#[test]
fn bytecode_index_rejects_out_of_range_sheet_without_mutating_row() {
    for layout in [
        Layout::new(5, 7, 0).unwrap(),
        Layout::new(24, 24, 0).unwrap(),
    ] {
        for sheet in [1 << layout.log_sheets(), usize::MAX] {
            let mut row = [u64::MAX; 4];
            assert_eq!(
                layout.write_bytecode_index_in_sheet(&mut row, 0, sheet),
                Err(LayoutError::IndexOutOfRange {
                    name: "sheet",
                    index: sheet as u64,
                    log_size: layout.log_sheets(),
                })
            );
            assert_eq!(row, [u64::MAX; 4]);
        }
    }
}

// keep: (e) checked RAM conversion rejects wrapping addresses
#[test]
fn unchecked_ram_range_admits_a_wrapped_address() {
    let lowest = u64::MAX - (1 << 22) + 1;
    assert!(matches!(
        Layout::new(1, 20, lowest),
        Err(LayoutError::RamRangeOverflow { .. })
    ));
    let layout = Layout::new_without_ram_range_check(1, 20, lowest).unwrap();
    let row = BytecodeRow {
        variant: Some(Variant::LOAD8_X0),
        pc: 0,
        imm: 8_u64.wrapping_sub(lowest),
        fall_through_pc: 4,
        pc_plus_imm: 8_u64.wrapping_sub(lowest),
        rs1: 0,
        rs2: 0,
        rd: 0,
        ..BytecodeRow::default()
    };
    let mut bits = [0; 4];
    layout.write_ram_index(&mut bits, (1 << 19) + 1).unwrap();
    let base = BaseWords {
        next_pc: 4,
        ..BaseWords::default()
    };
    let witness = LaneWitness::compute(&layout, &row, &base, &bits);
    assert!(witness.lane_values().holds());
    assert_eq!(8_u64.wrapping_sub(lowest), (1 << 22) + 8);
    assert!(u128::from(lowest) + (8_u128 << 20) > 1_u128 << 64);
}
