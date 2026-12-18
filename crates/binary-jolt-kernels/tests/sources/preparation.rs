use super::validation::{three_columns, two_columns};
use super::{check_groups, request, Columns, Observed};
use crate::support::trace::TableTrace;
use crate::support::{on_pool, POOLS};
use binary_jolt_arith::decode::SourceParts;
use binary_jolt_arith::{Bytecode, BytecodeRow, Configuration, Layout, Variant};
use binary_jolt_kernels::source::layout::TraceLayout;
use binary_jolt_kernels::source::trace::{BytecodeView, DigitWord, HostTraceColumns, TraceView};
use binary_jolt_kernels::source::{PrepareRequest, SourceError, ValidatedTrace};
use std::sync::atomic::Ordering;
use std::sync::Arc;

/// Prepares and validates `table` on every pool. The present then the optional
/// groups' bytes repeat the literal `expected` ones.
fn check_literal(table: &TableTrace, columns: Columns<'_>, expected: &[&[u8]]) {
    for threads in POOLS {
        let source = Arc::new(Observed::new(TableTrace::copy_of(table)));
        let (trace, groups) = on_pool(threads, || {
            ValidatedTrace::prepare(Arc::clone(&source), request(columns)).unwrap()
        });
        assert!(Arc::ptr_eq(trace.source(), &source));
        // Without a row cache, preparation rereads each tile through the scalar accessors.
        if table.bytecode_rows <= table.cycles {
            let row_columns = table.columns.iter().filter(|column| column.by_row).count();
            let digits = table.cycles * table.columns.len();
            let row_digits = table.bytecode_rows * row_columns;
            assert_eq!(source.reads(), [table.cycles, digits, row_digits]);
            let mut cells = source.cell_reads.iter().flatten();
            assert!(cells.all(|reads| reads.load(Ordering::Relaxed) == 1));
        }
        let present = groups.present.iter().map(|group| group.bytes());
        let bytes: Vec<_> = present
            .chain(groups.optional.iter().map(|group| group.bytes()))
            .collect();
        assert_eq!(bytes.len(), expected.len());
        for (bytes, literal) in bytes.into_iter().zip(expected) {
            let repeated = literal.iter().copied().cycle().take(bytes.len());
            assert!(bytes.iter().copied().eq(repeated), "{columns:?}");
        }
        check_groups(table, columns, &groups);

        let (validated, plan) = on_pool(threads, || {
            ValidatedTrace::validate(Arc::clone(&source), request(columns)).unwrap()
        });
        assert!(Arc::ptr_eq(validated.source(), &source));
        assert_eq!(plan, groups.plan());
    }
}

// keep: (c) literal bytes for repeated, row-based and full-width columns, reading each digit once
#[test]
fn small_groups_have_literal_bytes() {
    for cycles in [1, 4, 1 << 14] {
        check_literal(
            &two_columns(cycles),
            (&[&[0], &[0, 0]], &[&[1, 0, 1]]),
            &[
                &[0, 1, 0, 1],
                &[0, 0, 1, 1, 0, 0, 1, 1],
                &[3, 1, 3, 0, 2, 0, 4, 1, 4, 2, 2, 2],
            ],
        );
    }
    check_literal(
        &three_columns(4),
        (&[&[2, 0, 2]], &[&[1, 2, 0]]),
        &[
            &[2, 0, 2, 3, 1, 3, 3, 1, 3, 2, 0, 2],
            &[2, 3, 1, 0, 4, 2, 3, 4, 2, 4, 3, 1],
        ],
    );
    let full_width = TableTrace::new(4)
        .with_rows(2, |j| j % 2)
        .with_row_column(8, |row| Some([255, 0][row]))
        .with_column(7, |j| [Some(127), None, Some(0), Some(1)][j]);
    check_literal(
        &full_width,
        (&[&[0]], &[&[1]]),
        &[&[255, 0, 255, 0], &[128, 0, 1, 2]],
    );
}

// keep: (c) literal bytes for each group encoding (runs, eights, general) across tiles and chunks
#[test]
fn group_encodings_have_literal_bytes() {
    let table = TableTrace::new(8192).with_rows(2, |j| j % 2);
    let table = (0..21).fold(table, |table, column| {
        let (bits, digit) = if column == 0 { (8, 255) } else { (7, column) };
        if column < 5 || (12..18).contains(&column) {
            let present = move |row| column != 13 || row == 0;
            table.with_row_column(bits, |row| present(row).then_some(digit))
        } else {
            table.with_column(bits, |_| Some(digit))
        }
    });
    let present: [(&[usize], &[u8]); 6] = [
        (&[0, 1, 2, 3, 4], &[255, 1, 2, 3, 4, 255, 1, 2, 3, 4]),
        (&[4, 0, 3, 1, 2], &[4, 255, 3, 1, 2, 4, 255, 3, 1, 2]),
        (&[0, 0, 3, 1, 3], &[255, 255, 3, 1, 3, 255, 255, 3, 1, 3]),
        (
            &[0, 1, 2, 3, 4, 5, 6, 7],
            &[255, 1, 2, 3, 4, 5, 6, 7, 255, 1, 2, 3, 4, 5, 6, 7],
        ),
        (
            &[7, 0, 5, 2, 6, 1, 4, 3],
            &[7, 255, 5, 2, 6, 1, 4, 3, 7, 255, 5, 2, 6, 1, 4, 3],
        ),
        (
            &[0, 0, 3, 3, 2, 5, 2, 7],
            &[255, 255, 3, 3, 2, 5, 2, 7, 255, 255, 3, 3, 2, 5, 2, 7],
        ),
    ];
    for (columns, expected) in present {
        check_literal(&table, (&[columns], &[]), &[expected]);
    }
    let optional: [(&[usize], &[u8]); 6] = [
        (
            &[10, 11, 12, 13, 14],
            &[11, 12, 13, 14, 15, 11, 12, 13, 0, 15],
        ),
        (
            &[14, 10, 13, 11, 12],
            &[15, 11, 14, 12, 13, 15, 11, 0, 12, 13],
        ),
        (
            &[13, 13, 10, 14, 10],
            &[14, 14, 11, 15, 11, 0, 0, 11, 15, 11],
        ),
        (
            &[10, 11, 12, 13, 14, 15, 16, 17],
            &[
                11, 12, 13, 14, 15, 16, 17, 18, 11, 12, 13, 0, 15, 16, 17, 18,
            ],
        ),
        (
            &[17, 10, 15, 13, 16, 11, 14, 12],
            &[
                18, 11, 16, 14, 17, 12, 15, 13, 18, 11, 16, 0, 17, 12, 15, 13,
            ],
        ),
        (
            &[13, 13, 10, 14, 10, 15, 16, 17],
            &[14, 14, 11, 15, 11, 16, 17, 18, 0, 0, 11, 15, 11, 16, 17, 18],
        ),
    ];
    for (columns, expected) in optional {
        check_literal(&table, (&[], &[columns]), &[expected]);
    }
    check_literal(
        &table,
        (
            &[&[0, 1, 2, 3, 4], &[5, 6, 7, 8, 9]],
            &[&[12, 10, 11, 13, 14, 15, 16, 19]],
        ),
        &[
            &[255, 1, 2, 3, 4],
            &[5, 6, 7, 8, 9],
            &[
                13, 11, 12, 14, 15, 16, 17, 20, 13, 11, 12, 0, 15, 16, 17, 20,
            ],
        ],
    );
}

fn packed_fixture<D: DigitWord>(
    configuration: Configuration,
    bad_variant: bool,
) -> Arc<TraceView<D>> {
    let layout = Layout::new_with_configuration(3, 5, 0, configuration).unwrap();
    let layout = Arc::new(TraceLayout::new(&layout));
    let bytecode = Bytecode::with_rows_for_test(
        vec![
            BytecodeRow {
                variant: Some(Variant::ADD),
                rs1: 3,
                rs2: 5,
                rd: 7,
                ..BytecodeRow::default()
            };
            8
        ],
        layout.layout(),
    );
    let bytecode = Arc::new(BytecodeView::host(&bytecode).unwrap());
    let mut columns = HostTraceColumns::<D>::allocate(4).unwrap();
    let packer = layout.fields().packed::<D>().unwrap().packer();
    for (cycle, slot) in columns.digits.iter_mut().enumerate() {
        *slot = packer
            .pack(
                (cycle & 1) as u64,
                if bad_variant && cycle == 1 {
                    Variant::SUB
                } else {
                    Variant::ADD
                },
                &SourceParts {
                    inc: 0,
                    ram_index: 0,
                    pos: 0,
                    keys_differ: false,
                    should_branch: false,
                    jalr_low_bit: false,
                },
            )
            .unwrap();
    }
    Arc::new(TraceView::try_from_host(&(), layout, columns, bytecode).unwrap())
}

fn check_packed_trace<D: DigitWord>(configuration: Configuration) {
    let source = packed_fixture::<D>(configuration, false);
    let layout = source.layout();
    let registers = [layout.rs1(), layout.rs2(), layout.rd()];
    let columns: Columns<'_> = (
        &[layout.bytecode_chunks(), layout.ram_chunks(), &registers],
        &[&[layout.keys_differ()], &[layout.store()]],
    );
    let (_, groups) = ValidatedTrace::prepare(Arc::clone(&source), request(columns)).unwrap();
    assert_eq!(groups.present[0].bytes(), &[0, 1, 0, 1]);
    assert_eq!(groups.present[2].bytes(), [3, 5, 7].repeat(4));
    assert_eq!(groups.optional[1].bytes(), &[0; 4]);
    check_groups(&*source, columns, &groups);

    let keys_differ = layout.keys_differ();
    let absent = request((&[&[keys_differ]], &[]));
    assert_eq!(
        ValidatedTrace::prepare(Arc::clone(&source), absent).err(),
        Some(SourceError::MissingDigit {
            column: keys_differ,
            cycle: 0,
        })
    );
    let source = packed_fixture::<D>(configuration, true);
    let column = source.layout().variant();
    assert_eq!(
        ValidatedTrace::prepare(source, PrepareRequest::default()).err(),
        Some(SourceError::RowDigit {
            column,
            cycle: 1,
            row: 1,
        })
    );
}

// keep: (c) ordinary preparation pins literal packed-trace bytes and canonical faults across configurations
#[test]
fn packed_trace_preparation_pins_literal_bytes_and_canonical_faults() {
    for configuration in Configuration::ALL {
        check_packed_trace::<u64>(configuration);
        check_packed_trace::<u128>(configuration);
    }
}
