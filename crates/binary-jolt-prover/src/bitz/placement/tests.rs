#![expect(
    clippy::unwrap_used,
    clippy::indexing_slicing,
    reason = "tests inspect admitted placements and malformed writer inputs"
)]

use binary_jolt_arith::family::pointer::{packed::RecordSpan, Pointer};
use binary_jolt_arith::family::segments::Rect;
use binary_jolt_arith::integer::placement::{PrefixSegment, RecordPlacement};
use binary_jolt_arith::integer::{MOpcode, UpperCells};
use binary_jolt_arith::{Addon, BitsRow, Configuration, Layout};
use binary_jolt_verifier::statement::LOG_T_MAX;

use super::{
    collect_retained_cleared_jobs, edit_rectangle, write, write_advice, write_retained, TileInput,
    WriteError, WORD_UPDATES,
};
use crate::bitz::witness::{grouped, GroupedBlock};
use crate::integer::IntegerRecords;
use rayon::ThreadPoolBuilder;
use std::cell::Cell;

fn placement(records: &IntegerRecords, log_t: u32) -> RecordPlacement {
    let counts = MOpcode::ALL.map(|op| records.cycles(op).len() as u64);
    let layout =
        Layout::new_with_configuration(4, 5, 0, Configuration::RV64I.with(Addon::M)).unwrap();
    let prefix = [PrefixSegment {
        exponent: 7,
        packed_read: true,
    }];
    RecordPlacement::new(&layout, log_t, &counts, &prefix).unwrap()
}

fn bit(rows: &[BitsRow], cell: (usize, u64)) -> bool {
    let (column, row) = cell;
    rows[row as usize][column / 64] >> (column % 64) & 1 != 0
}

/// The logical advice word of a rank, absent for a rank without cells.
fn advice(rows: &[BitsRow], placement: &RecordPlacement, record: u64) -> Option<u64> {
    let (rects, _) = placement.record_rects().unwrap();
    let layout = placement.advice().unwrap();
    (0..1u32 << layout.word_log_stride()).try_fold(0, |word, b| {
        let cell = rects.cell(record, u64::from(layout.word_cell(b))).ok()?;
        Some(word | (u64::from(bit(rows, cell)) << b))
    })
}

// keep: (c) tile ranks place each record's advice and indicators; dead ranks keep zero cells or none and other cells keep their values
#[test]
fn unified_rectangles_hold_tile_ranked_advice_and_indicators() {
    let produced: Vec<_> = (0..11u64)
        .map(|cycle| {
            let opcode = if cycle % 2 == 0 && cycle < 10 {
                MOpcode::MUL
            } else {
                MOpcode::DIV
            };
            (
                cycle,
                opcode,
                0x91b3_d57f_2468_ace0u64.rotate_left(cycle as u32),
            )
        })
        .collect();
    let records = IntegerRecords::new(&produced).unwrap();
    for log_t in [4, 12] {
        let placement = placement(&records, log_t);
        let tiles: Vec<_> = placement
            .tiles()
            .iter()
            .map(|t| (t.class_id, t.local_start, t.global_start, t.log_size))
            .collect();
        assert_eq!(
            tiles,
            [
                (MOpcode::MUL, 0, 0, 2),
                (MOpcode::DIV, 0, 4, 2),
                (MOpcode::DIV, 4, 8, 1),
                (MOpcode::MUL, 4, 10, 0),
            ]
        );
        let pointer = placement.pointer().unwrap();
        let (advice_rect, packed) = placement.record_rects().unwrap();
        let grouped = grouped(&records, pointer).unwrap();
        let mut rows = vec![[u64::MAX; 4]; 1usize << placement.geometry().log_rows()];
        write(&mut rows, &placement, &grouped).unwrap();
        let ranks = placement.advice().unwrap().ranks();
        for record in 0..16u64 {
            let live = tiles
                .iter()
                .find(|t| (t.2..t.2 + (1 << t.3)).contains(&record))
                .map(|t| (t.0, (t.1 + record - t.2) as usize));
            let (word, cycle) = live.map_or((0, None), |(opcode, local)| {
                (
                    records.advice(opcode)[local],
                    Some(records.cycles(opcode)[local]),
                )
            });
            assert_eq!(
                advice(&rows, &placement, record),
                (record < ranks).then_some(word),
                "record {record}"
            );
            let digits = cycle.map(|c| pointer.digits(u64::from(c)).unwrap());
            for (chunk, (_, width)) in pointer.packed_chunks().enumerate() {
                for digit in 1..1u32 << width {
                    let cell = pointer.packed_cell(&packed, record, chunk, digit);
                    if record >= ranks {
                        assert!(cell.is_err());
                        continue;
                    }
                    let cell = cell.unwrap().unwrap();
                    let set = digits.as_ref().is_some_and(|d| d[chunk] == digit);
                    assert_eq!(
                        bit(&rows, cell),
                        set,
                        "record {record} chunk {chunk} digit {digit}"
                    );
                }
            }
        }
        for (row, words) in rows.iter().enumerate() {
            for column in 0..256 {
                if !(advice_rect.spans().iter().chain(packed.spans()))
                    .any(|span| span.rect.contains(column, row as u64))
                {
                    assert_ne!(words[column / 64] >> (column % 64) & 1, 0);
                }
            }
        }
    }
}

// keep: (d) retained placement agrees with the canonical cell map across parallel row tasks
#[test]
fn bitz_retained_placement_matches_canonical_cells() {
    let produced: Vec<_> = (0..32769u64)
        .map(|i| {
            (
                3 * i + 1,
                MOpcode::MUL,
                i.wrapping_mul(0xb19f_c6f5_297b_2d81),
            )
        })
        .collect();
    let records = IntegerRecords::new(&produced).unwrap();
    let placement = placement(&records, 17);
    let pointer = placement.pointer().unwrap();
    let (advice, packed) = placement.record_rects().unwrap();
    let layout = placement.advice().unwrap();
    assert!(advice.spans().iter().any(|span| span.rect.log_rows > 12));
    let mut actual = vec![[1, 0, 0, 0]; 1 << placement.geometry().log_rows()];
    let mut expected = actual.clone();
    let mut set = |(column, row): (usize, u64)| {
        expected[row as usize][column / 64] |= 1 << (column % 64);
    };
    for tile in placement.tiles() {
        for offset in 0..1u64 << tile.log_size {
            let local = (tile.local_start + offset) as usize;
            let rank = tile.global_start + offset;
            let cycle = records.cycles(tile.class_id)[local];
            let word = layout.shared_word(records.advice(tile.class_id)[local]);
            for i in 0..u64::BITS {
                if word & (1 << i) != 0 {
                    set(advice.cell(rank, u64::from(i)).unwrap());
                }
            }
            for (chunk, digit) in pointer.digit_iter(u64::from(cycle)).unwrap().enumerate() {
                if let Some(cell) = pointer.packed_cell(&packed, rank, chunk, digit).unwrap() {
                    set(cell);
                }
            }
        }
    }
    let pool = ThreadPoolBuilder::new().num_threads(2).build().unwrap();
    pool.install(|| write_retained(&mut actual, &placement, &records))
        .unwrap();
    assert!(actual == expected, "retained committed rows differ");
}

// keep: (b) a three-worker split must preserve the low byte of each two-row pointer
#[test]
fn parallel_tasks_preserve_multirow_records() {
    let calls: Vec<_> = (0..2048).map(|i| (i, MOpcode::MUL, 0)).collect();
    let records = IntegerRecords::new(&calls).unwrap();
    let placement = placement(&records, 16);
    let (_, packed) = placement.record_rects().unwrap();
    let mut rows = vec![[0; 4]; 1 << placement.geometry().log_rows()];
    let pool = ThreadPoolBuilder::new().num_threads(3).build().unwrap();
    pool.install(|| write_retained(&mut rows, &placement, &records))
        .unwrap();
    assert!((1..256).all(|rank| bit(&rows, packed.cell(rank, rank - 1).unwrap())));
    let mut jobs = Vec::new();
    collect_retained_cleared_jobs(rows.len(), &placement, &records, &mut jobs).unwrap();
    for threads in [3, 12, 20] {
        let mut fused = vec![[0; 4]; rows.len()];
        let pool = ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .unwrap();
        pool.install(|| crate::family::scatter::execute_band_jobs(&mut fused, &jobs))
            .unwrap();
        assert_eq!(fused, rows, "fused scatter mismatch at {threads} threads");
    }
}

// keep: (c) a packed advice word takes one 64-bit store per live rank
#[test]
fn in_word_advice_takes_one_store_per_rank() {
    let produced: Vec<_> = (0..8u64)
        .map(|cycle| {
            let opcode = if cycle < 5 {
                MOpcode::MUL
            } else {
                MOpcode::MULW
            };
            let advice = 0x91b3_d57f_2468_ace1u64.rotate_left(cycle as u32);
            (cycle, opcode, advice & opcode.width().mask())
        })
        .collect();
    let records = IntegerRecords::new(&produced).unwrap();
    let placement = placement(&records, 12);
    let layout = placement.advice().unwrap();
    assert_eq!(layout.upper_cells(), Some(UpperCells::InWord));
    let grouped = grouped(&records, placement.pointer().unwrap()).unwrap();
    let mut rows = vec![[0; 4]; 1usize << placement.geometry().log_rows()];
    let before = WORD_UPDATES.with(Cell::get);
    write(&mut rows, &placement, &grouped).unwrap();
    let updates = WORD_UPDATES.with(Cell::get) - before;
    assert_eq!(updates, 8);
    for tile in placement.tiles() {
        for j in 0..1 << tile.log_size {
            let word = records.advice(tile.class_id)[(tile.local_start + j) as usize];
            assert_eq!(advice(&rows, &placement, tile.global_start + j), Some(word));
        }
    }
}

// keep: (c) the last wide tile follows four narrow holes in the InWord upper half.
#[test]
fn in_word_upper_rank_follows_the_live_tiles_after_rebinding() {
    let calls: Vec<_> = (0..22)
        .map(|cycle| {
            if cycle < 4 {
                (cycle, MOpcode::MULW, 7)
            } else {
                (cycle, MOpcode::MUL, (cycle << 32) | 3)
            }
        })
        .collect();
    let reserved = placement(&IntegerRecords::new(&calls).unwrap(), 12);
    let mut rows = vec![[u64::MAX; 4]; 1 << reserved.geometry().log_rows()];
    for count in [21, 22, 21] {
        let live = IntegerRecords::new(&calls[..count]).unwrap();
        let bound = reserved
            .clone()
            .with_live_counts(&live.counts().map(|n| n as u64))
            .unwrap();
        let layout = bound.advice().unwrap();
        assert_eq!(layout.upper_cells(), Some(UpperCells::InWord));
        write_retained(&mut rows, &bound, &live).unwrap();
        for rank in 16..20 {
            assert_eq!(layout.upper_rank(rank), None);
            assert_eq!(advice(&rows, &bound, rank), Some(7));
        }
        for rank in 20..count as u64 {
            assert_eq!(layout.upper_rank(rank), Some(rank));
            assert_eq!(advice(&rows, &bound, rank), Some((rank << 32) | 3));
        }
        for rank in count as u64..layout.ranks() {
            assert_eq!(advice(&rows, &bound, rank), Some(0));
        }
    }
}

// keep: (c) compact upper rank two starts at local row zero in the second rectangle.
#[test]
fn upper_advice_uses_span_local_origins() {
    let spans = [(0, 1, 0), (2, 0, 96)].map(|(first, log_records, column)| RecordSpan {
        rect: Rect {
            column,
            row: 0,
            log_columns: 5 + log_records,
            log_rows: 0,
        },
        first,
        log_records,
        offset: 0,
        log_width: 5,
    });
    let tiles = [
        TileInput {
            rank: 0,
            advice: &[1 << 32, 2 << 32],
            cycles: &[0, 1],
        },
        TileInput {
            rank: 2,
            advice: &[3 << 32],
            cycles: &[4],
        },
    ];
    let mut rows = [[u64::MAX; 4]];
    write_advice(&mut rows, &spans, &tiles, |word| word >> 32).unwrap();
    assert_eq!(rows[0][0], (2 << 32) | 1);
    assert_eq!(rows[0][1], (3 << 32) | u64::from(u32::MAX));
    write_advice(&mut rows, &spans, &tiles[..1], |word| word >> 32).unwrap();
    assert_eq!(rows[0][1], u64::from(u32::MAX));
}

// keep: (c) disjoint row chunks clear each rectangle and preserve neighboring cells
#[test]
fn parallel_rectangle_clear_preserves_neighboring_cells() {
    let height = 1 << 14;
    let mut rows = vec![[u64::MAX; 4]; height + 2];
    let pool = ThreadPoolBuilder::new().num_threads(2).build().unwrap();
    pool.install(|| {
        for (column, log_columns) in [(16, 4), (128, 7)] {
            let rect = Rect {
                row: 1,
                column,
                log_rows: 14,
                log_columns,
            };
            edit_rectangle(&mut rows, rect, |_, _, _| Ok(())).unwrap();
        }
    });
    assert_eq!(rows.first(), Some(&[u64::MAX; 4]));
    assert_eq!(rows.last(), Some(&[u64::MAX; 4]));
    let expected = [!0xffff_0000, u64::MAX, 0, 0];
    assert!(rows[1..=height].iter().all(|row| *row == expected));
}

fn rejected_before_writes(placement: &RecordPlacement, grouped: &[GroupedBlock<'_>]) -> WriteError {
    let mut rows = vec![[0xa5a5_a5a5_a5a5_a5a5; 4]; 1usize << placement.geometry().log_rows()];
    let before = rows.clone();
    let error = write(&mut rows, placement, grouped).unwrap_err();
    assert_eq!(rows, before);
    error
}

#[test]
fn malformed_groups_and_digits_fail_before_mutation() {
    let records = IntegerRecords::new(&[(1, MOpcode::MUL, 7), (2, MOpcode::MULW, 9)]).unwrap();
    let placement = placement(&records, 4);
    let blocks = grouped(&records, placement.pointer().unwrap()).unwrap();
    let mut wrong = blocks.clone();
    wrong.swap(0, 1);
    assert!(matches!(
        rejected_before_writes(&placement, &wrong),
        WriteError::Opcode { .. }
    ));

    let mut wrong = blocks.clone();
    wrong[0].pointer_digits[0] ^= 1;
    assert!(matches!(
        rejected_before_writes(&placement, &wrong),
        WriteError::DigitValue { .. }
    ));

    let mut wrong = blocks.clone();
    wrong[0].pointer_digits[0] = 16;
    assert!(matches!(
        rejected_before_writes(&placement, &wrong),
        WriteError::DigitRange { .. }
    ));

    let mut wrong = blocks.clone();
    wrong[0].pointer = Pointer::balanced(4, 2).unwrap();
    assert!(matches!(
        rejected_before_writes(&placement, &wrong),
        WriteError::Pointer { .. }
    ));

    let mut wrong = blocks.clone();
    wrong[0].pointer_digits.clear();
    assert!(matches!(
        rejected_before_writes(&placement, &wrong),
        WriteError::Digits { .. }
    ));

    let mut wrong = blocks.clone();
    wrong[0].advice = &[];
    assert!(matches!(
        rejected_before_writes(&placement, &wrong),
        WriteError::Records { .. }
    ));

    let high_advice = [1u64 << 32];
    let mut wrong = blocks.clone();
    wrong[1].advice = &high_advice;
    assert!(matches!(
        rejected_before_writes(&placement, &wrong),
        WriteError::Advice { .. }
    ));

    assert!(matches!(
        rejected_before_writes(&placement, &blocks[..1]),
        WriteError::Classes { .. }
    ));
}

#[test]
fn row_count_is_checked_without_allocating_large_domains() {
    let records = IntegerRecords::new(&[(1, MOpcode::MUL, 7)]).unwrap();
    for log_t in [4, 12, 24, u32::from(LOG_T_MAX)] {
        let placement = placement(&records, log_t);
        let blocks = grouped(&records, placement.pointer().unwrap()).unwrap();
        assert_eq!(
            write(&mut [], &placement, &blocks),
            Err(WriteError::Rows {
                expected: 1u64 << placement.geometry().log_rows(),
                actual: 0,
            }),
        );
    }
}
