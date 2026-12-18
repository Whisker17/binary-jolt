#![expect(
    clippy::unwrap_used,
    clippy::indexing_slicing,
    reason = "acceptance tests index fixed tables and unwrap admitted shapes"
)]

use std::collections::BTreeSet;

use binary_jolt_arith::family::segments::{Placement, Rect, SegmentError};
use binary_jolt_arith::layout::SHEET_COLUMNS;
use binary_jolt_arith::{Addon, Configuration, Layout, MAX_LOG_K_RAM};

const T: u64 = 1 << 22;

fn rv64im(log_k_bytecode: usize, log_k_ram: usize) -> Layout {
    Layout::new_with_configuration(
        log_k_bytecode,
        log_k_ram,
        0,
        Configuration::RV64I.with(Addon::M),
    )
    .unwrap()
}

fn rect(column: usize, row: u64, log_columns: u32, log_rows: u32) -> Rect {
    Rect {
        column,
        row,
        log_columns,
        log_rows,
    }
}

/// `O = [0, 66) ∪ Direct`: the trace's read region of its sheets.
fn read_by_trace(layout: &Layout, column: usize) -> bool {
    column <= layout.jalr_low_bit() || layout.direct_columns().contains(&column)
}

// keep: (d) reference spare rectangles from the commitment layout
#[test]
fn spare_rectangles_at_the_reference_layout() {
    let layout = rv64im(20, 20);
    assert_eq!(layout.used_columns(), 231);
    assert_eq!(
        Placement::spare(&layout, 22),
        vec![
            rect(231, 0, 0, 22),
            rect(232, 0, 3, 22),
            rect(240, 0, 4, 22)
        ]
    );
}

// keep: (d) fixed segment lists pin rectangles, list order and sheet growth
#[test]
fn placements_at_the_reference_layout() {
    // At (20, 20), the balanced layout uses 231 columns, leaving a widest aligned spare run
    // of 16 columns. A 512-bit record table, `s = n + 9`, thus needs growth above n = 17.
    let layout = rv64im(20, 20);
    for (segments, rects, sheets) in [
        (&[][..], &[][..], 1),
        (&[17 + 9], &[rect(240, 0, 4, 22)], 1),
        (&[18 + 9], &[rect(0, T, 8, 19)], 2),
        (&[22 + 9], &[rect(0, 2 * T, 8, 23)], 4),
        (
            &[24, 24, 26],
            &[
                rect(232, 0, 3, 21),
                rect(232, 1 << 21, 3, 21),
                rect(240, 0, 4, 22),
            ],
            1,
        ),
    ] {
        let placement = Placement::new(&layout, 22, segments).unwrap();
        assert_eq!(placement.rects(), rects, "{segments:?}");
        assert_eq!(placement.committed_sheets(), sheets, "{segments:?}");
        assert_eq!(placement.log_rows(), 22 + sheets.ilog2() as usize);
    }
}

// keep: (e) placement rejects overflowing row exponents
#[test]
fn the_row_exponent_bound_is_exactly_log_t_plus_log_w_c_at_most_40() {
    let layout = rv64im(20, 20);
    for log_t in 24..=31usize {
        for s in log_t as u32 + 8..=41 {
            let placed = Placement::new(&layout, log_t, &[s]);
            if s <= 39 {
                let placed = placed.unwrap();
                // Each growth sheet's free rectangle has `8 + log T + log P_old` variables.
                assert_eq!(placed.log_rows(), s as usize - 7, "log T {log_t} s {s}");
            } else {
                assert_eq!(
                    placed,
                    Err(SegmentError::RowExponentTooLarge { log_rows: 33 }),
                    "log T {log_t} s {s}"
                );
            }
        }
    }
}

/// Layouts with distinct trace read regions, over every admitted address pair.
fn distinct_layouts() -> Vec<Layout> {
    let mut seen = BTreeSet::new();
    let mut out = Vec::new();
    for log_k_bytecode in 1..=Configuration::ALL_ON.max_log_bytecode() {
        for log_k_ram in 1..=MAX_LOG_K_RAM {
            let Ok(layout) =
                Layout::new_with_configuration(log_k_bytecode, log_k_ram, 0, Configuration::ALL_ON)
            else {
                continue;
            };
            let key: Vec<(usize, u32)> = Placement::spare(&layout, 0)
                .iter()
                .map(|r| (r.column + SHEET_COLUMNS * r.row as usize, r.log_columns))
                .collect();
            if seen.insert((layout.log_sheets(), key)) {
                out.push(layout);
            }
        }
    }
    out
}

/// `reads[c]` counts the columns of `O` below table column `c`.
fn trace_reads(layout: &Layout) -> Vec<usize> {
    let mut reads = vec![0];
    for c in 0..layout.columns() {
        reads.push(reads[c] + usize::from(read_by_trace(layout, c)));
    }
    reads
}

fn check_placement(
    layout: &Layout,
    reads: &[usize],
    log_t: usize,
    exponents: &[u32],
    placement: &Placement,
) {
    let trace_rows = (1u64 << log_t) << layout.log_sheets();
    let table_rows = placement.committed_sheets() << log_t;
    assert!(placement.committed_sheets() >= 1 << layout.log_sheets());
    assert_eq!(
        placement.log_rows(),
        log_t + placement.log_committed_sheets()
    );
    let rects = placement.rects();
    assert_eq!(rects.len(), exponents.len());
    for (j, (r, &s)) in rects.iter().zip(exponents).enumerate() {
        let context = || format!("log T {log_t} {exponents:?} segment {j} {r:?}");
        assert_eq!(r.log_columns + r.log_rows, s, "{}", context());
        assert!(r.log_columns <= 8, "{}", context());
        assert_eq!(r.column % (1 << r.log_columns), 0, "{}", context());
        assert_eq!(r.row % (1u64 << r.log_rows), 0, "{}", context());
        assert!(
            r.column + (1 << r.log_columns) <= SHEET_COLUMNS,
            "{}",
            context()
        );
        assert!(r.row + (1u64 << r.log_rows) <= table_rows, "{}", context());
        if r.row < trace_rows {
            // A rectangle in a trace sheet stays in that sheet and off `O`.
            let sheet = (r.row >> log_t) as usize;
            assert!(r.row + (1u64 << r.log_rows) <= (sheet as u64 + 1) << log_t);
            let first = sheet * SHEET_COLUMNS + r.column;
            assert_eq!(
                reads[first + (1 << r.log_columns)],
                reads[first],
                "{} covers a trace column",
                context()
            );
        }
        for (i, q) in rects.iter().enumerate().skip(j + 1) {
            let columns = r.column < q.column + (1 << q.log_columns)
                && q.column < r.column + (1 << r.log_columns);
            let rows = r.row < q.row + (1u64 << q.log_rows) && q.row < r.row + (1u64 << r.log_rows);
            assert!(!(columns && rows), "{} meets segment {i} {q:?}", context());
        }
    }
}

// keep: (c) placements are aligned and disjoint from each other and the trace
#[test]
fn every_placement_of_up_to_three_segments_is_disjoint_aligned_and_off_the_trace() {
    let layouts = distinct_layouts();
    assert!(layouts.len() > 1);
    assert!(layouts.iter().all(|layout| layout.log_sheets() == 0));
    for log_t in [1usize, 2, 3, 8] {
        let exponents: Vec<u32> = (0..=log_t as u32 + 9).collect();
        let mut lists: Vec<Vec<u32>> = vec![vec![]];
        for _ in 0..3 {
            let longer: Vec<Vec<u32>> = lists
                .iter()
                .filter(|list| list.len() == lists.last().unwrap().len())
                .flat_map(|list| {
                    exponents.iter().map(move |&s| {
                        let mut next = list.clone();
                        next.push(s);
                        next
                    })
                })
                .collect();
            lists.extend(longer);
        }
        for layout in &layouts {
            let reads = trace_reads(layout);
            for list in &lists {
                let placement = Placement::new(layout, log_t, list);
                // At these sizes growth never reaches 2^32 rows.
                let placement = placement.unwrap();
                assert!(placement.log_rows() <= 32);
                check_placement(layout, &reads, log_t, list, &placement);
            }
        }
    }
}
