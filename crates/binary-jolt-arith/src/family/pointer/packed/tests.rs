#![expect(
    clippy::unwrap_used,
    clippy::indexing_slicing,
    reason = "tests use admitted pointer and trace shapes"
)]

use super::{pareto_pointer_frontier, RecordCellError};
use crate::family::pointer::{Pointer, PointerError};
use crate::family::segments::Rect;
use crate::{TraceExponent, LOG_T_MAX, MAX_CHUNKS};

// keep: (c) every admissible pointer cell count and chunk count has a dominating frontier point
#[test]
fn frontier_matches_brute_force_dominance() {
    for log_t in 1..=LOG_T_MAX {
        let candidates: Vec<_> = (1..=(MAX_CHUNKS as u8).min(log_t))
            .filter_map(|d| {
                let pointer = Pointer::balanced(u32::from(log_t), u32::from(d)).ok()?;
                let cells = pointer.indicators(0).unwrap().len();
                (cells <= 512).then_some((d, cells as u16))
            })
            .collect();
        let mut expected: Vec<_> = candidates
            .iter()
            .copied()
            .filter(|&(d, cells)| {
                !candidates.iter().any(|&(other_d, other_cells)| {
                    other_d <= d && other_cells <= cells && (other_d, other_cells) != (d, cells)
                })
            })
            .collect();
        expected.sort_unstable_by_key(|&(_, cells)| cells);
        let frontier =
            pareto_pointer_frontier(TraceExponent::try_from(u64::from(log_t)).unwrap()).unwrap();
        assert_ne!(frontier, []);
        assert_eq!(frontier, expected, "trace exponent {log_t}");
    }
}

// keep: (e) a zero trace exponent cannot select a packed pointer
#[test]
fn packed_frontier_rejects_a_zero_trace() {
    assert_eq!(
        pareto_pointer_frontier(TraceExponent::literal::<0>()),
        Err(PointerError::Chunks {
            log_t: 0,
            chunks: 0,
        })
    );
}

// keep: (d) packed indicator coordinates fill exact spans in chunk, digit and record order
#[test]
fn packed_cells_fill_exact_spans_in_chunk_digit_and_record_order() {
    let pointer = Pointer::balanced(31, 5).unwrap();
    assert_eq!(
        pointer.packed_chunks().collect::<Vec<_>>(),
        [(0, 7), (127, 6), (190, 6), (253, 6), (316, 6)]
    );
    // 379 cells per record: spans of 256, 64, 32, 16, 8, 2 and 1 cells.
    let rects: Vec<_> = [8, 6, 5, 4, 3, 1, 0]
        .into_iter()
        .enumerate()
        .map(|(span, log_width)| {
            let exponent = 1 + log_width;
            Rect {
                column: 0,
                row: 1024 + 4 * span as u64,
                log_columns: exponent.min(8),
                log_rows: exponent - exponent.min(8),
            }
        })
        .collect();
    let spans = pointer.pointer_rects(&rects, 2).unwrap();
    let cell = |record, chunk, digit| pointer.packed_cell(&spans, record, chunk, digit);
    assert_eq!(cell(0, 0, 1), Ok(Some((0, 1024))));
    assert_eq!(cell(1, 0, 1), Ok(Some((0, 1025))));
    assert_eq!(cell(1, 1, 1), Ok(Some((127, 1025))));
    assert_eq!(cell(0, 3, 3), Ok(Some((255, 1024))));
    assert_eq!(cell(0, 3, 4), Ok(Some((0, 1028))));
    assert_eq!(cell(1, 3, 4), Ok(Some((64, 1028))));
    assert_eq!(cell(0, 4, 63), Ok(Some((0, 1048))));
    assert_eq!(cell(1, 4, 63), Ok(Some((1, 1048))));
    assert_eq!(cell(1, 4, 0), Ok(None));
    assert_eq!(
        cell(1, 4, 64),
        Err(RecordCellError::Digit {
            chunk: 4,
            digit: 64
        })
    );
    assert_eq!(cell(1, 5, 0), Err(RecordCellError::Chunk { chunk: 5 }));
    assert_eq!(cell(2, 0, 1), Err(RecordCellError::Record { record: 2 }));
    assert_eq!(
        pointer.pointer_rects(&rects[..6], 2),
        Err(RecordCellError::Rectangle)
    );
    assert_eq!(
        pointer.pointer_rects(&rects, 4),
        Err(RecordCellError::Rectangle)
    );
}

// keep: (d) three live records take a two-rank and a one-rank rectangle per cell span
#[test]
fn packed_cells_split_live_ranks_into_exact_spans() {
    let pointer = Pointer::balanced(2, 1).unwrap();
    assert_eq!(pointer.committed_bits(), 3);
    let rects: Vec<_> = [(1, 1), (1, 0), (0, 1), (0, 0)]
        .into_iter()
        .enumerate()
        .map(|(span, (log_width, log_records))| Rect {
            column: 0,
            row: 4 * span as u64,
            log_columns: log_width + log_records,
            log_rows: 0,
        })
        .collect();
    let spans = pointer.pointer_rects(&rects, 3).unwrap();
    let cell = |record, digit| pointer.packed_cell(&spans, record, 0, digit);
    assert_eq!(cell(1, 2), Ok(Some((3, 0))));
    assert_eq!(cell(2, 2), Ok(Some((1, 4))));
    assert_eq!(cell(2, 3), Ok(Some((0, 12))));
    assert_eq!(cell(3, 1), Err(RecordCellError::Record { record: 3 }));
}
