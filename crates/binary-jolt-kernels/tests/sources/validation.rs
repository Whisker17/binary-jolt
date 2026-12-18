use super::{check_rejections, request, Columns, Fault, Observed, NO_GROUPS};
use crate::support::trace::TableTrace;
use binary_jolt_kernels::par::CycleChunks;
use binary_jolt_kernels::source::{CycleSource, SourceError, ValidatedTrace};
use std::mem::size_of;
use std::sync::Arc;

/// Alternates two bytecode rows; column 0 is the row and column 1 is sparse.
pub(super) fn two_columns(cycles: usize) -> TableTrace {
    TableTrace::new(cycles)
        .with_rows(2, |j| j % 2)
        .with_row_column(2, Some)
        .with_column(2, |j| [Some(2), None, Some(3), Some(1)][j % 4])
}

/// Row-based columns 0 and 2 around the sparse column 1.
pub(super) fn three_columns(cycles: usize) -> TableTrace {
    TableTrace::new(cycles)
        .with_rows(2, |j| [0, 1, 1, 0][j % 4])
        .with_row_column(2, Some)
        .with_column(2, |j| [Some(1), None, Some(2), Some(3)][j % 4])
        .with_row_column(2, |row| Some(row + 2))
}

// keep: (e) each malformed dimension, index and digit returns its typed error
#[test]
fn malformed_sources_are_rejected() {
    let columns: (&[&[usize]], &[&[usize]]) = (&[&[0]], &[]);
    let capacity = |columns| SourceError::ColumnCapacity {
        columns,
        max_columns: 128,
    };
    let unallocatable = isize::MAX as usize / size_of::<usize>();
    check_rejections(
        &two_columns(4),
        columns,
        &[
            (&[Fault::Cycles(3)], SourceError::CycleCount { cycles: 3 }),
            (&[Fault::Rows(3)], SourceError::BytecodeRows { rows: 3 }),
            (
                &[Fault::Bits(1, 16)],
                SourceError::Width {
                    column: 1,
                    bits: 16,
                },
            ),
            (
                &[Fault::Index(2, 2)],
                SourceError::BytecodeIndex {
                    cycle: 2,
                    row: 2,
                    rows: 2,
                },
            ),
            (
                &[Fault::Digit(1, 3, Some(4))],
                SourceError::Digit {
                    column: 1,
                    cycle: 3,
                    digit: 4,
                    bound: 4,
                },
            ),
            (
                &[Fault::Row(0, 1, Some(4))],
                SourceError::RowDigitRange {
                    column: 0,
                    row: 1,
                    digit: 4,
                    bound: 4,
                },
            ),
            (
                &[Fault::Digit(0, 2, Some(1))],
                SourceError::RowDigit {
                    column: 0,
                    cycle: 2,
                    row: 0,
                },
            ),
            // Row disagreement precedes the missing requested digit.
            (
                &[Fault::Digit(0, 2, None)],
                SourceError::RowDigit {
                    column: 0,
                    cycle: 2,
                    row: 0,
                },
            ),
            (
                &[Fault::Bulk(0, 0, 5)],
                SourceError::DigitView {
                    column: 0,
                    cycle: 0,
                    encoded: 5,
                    digit: Some(0),
                },
            ),
            (
                &[Fault::Bulk(1, 0, 5), Fault::Index(0, 2)],
                SourceError::BytecodeIndex {
                    cycle: 0,
                    row: 2,
                    rows: 2,
                },
            ),
            // The saturated encoding of an over-wide digit is still out of range.
            (
                &[Fault::Bits(1, 15), Fault::Digit(1, 0, Some(usize::MAX))],
                SourceError::Digit {
                    column: 1,
                    cycle: 0,
                    digit: usize::MAX,
                    bound: 32768,
                },
            ),
            (&[Fault::Columns(129)], capacity(129)),
            (&[Fault::Columns(unallocatable)], capacity(unallocatable)),
            (&[Fault::Columns(usize::MAX)], capacity(usize::MAX)),
            (
                &[Fault::Rows(1 << (usize::BITS - 1))],
                SourceError::ValidationScratchSize {
                    name: "row digit cache",
                    len: 1 << (usize::BITS - 1),
                    element_size: size_of::<u16>(),
                },
            ),
        ],
    );
    // More rows than cycles: rows are checked without a cache, fetched or not.
    check_rejections(
        &two_columns(1),
        columns,
        &[
            (
                &[Fault::Row(0, 1, Some(4))],
                SourceError::RowDigitRange {
                    column: 0,
                    row: 1,
                    digit: 4,
                    bound: 4,
                },
            ),
            (
                &[Fault::Digit(0, 0, Some(1))],
                SourceError::RowDigit {
                    column: 0,
                    cycle: 0,
                    row: 0,
                },
            ),
        ],
    );
    let empty = Observed::new(two_columns(4)).with(&[Fault::Columns(0)]);
    assert!(ValidatedTrace::prepare(Arc::new(empty), request(NO_GROUPS)).is_ok());
}

// keep: (e) request columns and widths are rejected before any digit read
#[test]
fn malformed_requests_are_rejected() {
    let missing = SourceError::Column {
        column: 2,
        columns: 2,
    };
    let wide = |max_bits| SourceError::GroupWidth {
        column: 1,
        bits: 9,
        max_bits,
    };
    let cases: [(Columns<'_>, SourceError); 4] = [
        ((&[&[2]], &[]), missing.clone()),
        ((&[], &[&[2]]), missing),
        ((&[&[1]], &[]), wide(8)),
        ((&[], &[&[1]]), wide(7)),
    ];
    for (columns, expected) in cases {
        let faults: &[Fault] = &[Fault::Bits(1, 9)];
        check_rejections(&two_columns(4), columns, &[(faults, expected)]);
    }
    let one_cycle = TableTrace::new(1).with_column(2, |_| Some(0));
    for bits in [9, 15] {
        let expected = SourceError::GroupWidth {
            column: 0,
            bits,
            max_bits: 8,
        };
        let faults: &[Fault] = &[Fault::Bits(0, bits)];
        check_rejections(&one_cycle, (&[&[0]], &[]), &[(faults, expected)]);
    }
}

// keep: (a) the fault reported is the first in row, cycle and column order, across chunks
#[test]
fn the_earliest_fault_is_reported() {
    assert_eq!(CycleChunks::new(14, 0).unwrap().ranges().len(), 4);
    let rows = 1 << 13;
    let mut table = TableTrace::new(1 << 14)
        .with_rows(rows, |j| j % rows)
        .with_row_column(2, |_| Some(0))
        .with_column(2, |_| Some(0))
        .with_row_column(8, |_| Some(255));
    table.columns[0].digits[8192] = Some(1);
    table.columns[1].digits[8190] = Some(4);
    let range = |column| SourceError::Digit {
        column,
        cycle: 8190,
        digit: 4,
        bound: 4,
    };
    check_rejections(
        &table,
        NO_GROUPS,
        &[
            (&[], range(1)),
            (
                &[Fault::Row(0, 4095, Some(4)), Fault::Row(2, 4094, Some(256))],
                SourceError::RowDigitRange {
                    column: 2,
                    row: 4094,
                    digit: 256,
                    bound: 256,
                },
            ),
            (
                &[Fault::Digit(0, 8190, Some(1))],
                SourceError::RowDigit {
                    column: 0,
                    cycle: 8190,
                    row: 8190,
                },
            ),
            (&[Fault::Digit(0, 8190, Some(4))], range(0)),
            (
                &[Fault::Digit(0, 8190, Some(1)), Fault::Index(8190, rows)],
                SourceError::BytecodeIndex {
                    cycle: 8190,
                    row: rows,
                    rows,
                },
            ),
        ],
    );

    let mut table = TableTrace::new(1 << 14)
        .with_column(2, |_| Some(0))
        .with_column(2, |_| Some(0));
    table.columns[1].digits[8190] = None;
    let range = |cycle| SourceError::Digit {
        column: 0,
        cycle,
        digit: 4,
        bound: 4,
    };
    check_rejections(
        &table,
        (&[&[1]], &[]),
        &[
            (&[Fault::Digit(0, 8189, Some(4))], range(8189)),
            (&[Fault::Digit(0, 8190, Some(4))], range(8190)),
            (
                &[Fault::Digit(0, 8192, Some(4))],
                SourceError::MissingDigit {
                    column: 1,
                    cycle: 8190,
                },
            ),
        ],
    );

    // Three columns leave a partial last tile.
    check_rejections(
        &three_columns(8192),
        NO_GROUPS,
        &[(
            &[Fault::Digit(1, 8191, Some(4))],
            SourceError::Digit {
                column: 1,
                cycle: 8191,
                digit: 4,
                bound: 4,
            },
        )],
    );
}

// keep: (a) default bulk reads saturate, and zero malformed output without reading digits
#[test]
fn bulk_digits_default_saturates_and_zeroes_malformed_output() {
    let observed = Observed::new(two_columns(4)).with(&[Fault::Digit(1, 0, Some(usize::MAX))]);
    for source in [&observed as &dyn CycleSource, &observed.table] {
        let encoded = [1, u16::MAX, 2, 0, 1, 4, 2, 2];
        let mut out = [99; 8];
        source.digits(0..4, &mut out);
        assert_eq!(out, encoded);
        out.fill(99);
        source.digits_prefix(0..4, 2, &mut out);
        assert_eq!(out, encoded);
        for (cycles, expected) in [(0..4, [1, 2, 1, 2]), (2..6, [1, 2, 0, 0])] {
            let mut prefix = [99; 4];
            source.digits_prefix(cycles, 1, &mut prefix);
            assert_eq!(prefix, expected);
        }
        let [_, before, _] = observed.reads();
        let mut wide = [99; 12];
        source.digits_prefix(0..4, 3, &mut wide);
        assert_eq!(wide, [0; 12]);
        for (cycles, columns) in [(0..4, 3), (0..4, 0), (0..4, 1), (0..usize::MAX, 2)] {
            let mut invalid = [99; 7];
            source.digits_prefix(cycles, columns, &mut invalid);
            assert_eq!(invalid, [0; 7]);
        }
        source.digits_prefix(0..4, 0, &mut []);
        let mut short = [99; 7];
        source.digits(0..4, &mut short);
        assert_eq!(short, [0; 7]);
        source.digits(0..4, &mut []);
        assert_eq!(observed.reads()[1], before);
    }
}
