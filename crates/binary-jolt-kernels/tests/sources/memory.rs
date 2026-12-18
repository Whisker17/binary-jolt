//! The one-walk preparation of all memory, router and flag groups, in the
//! general loop and in the fixed loop of the witness column layout.

use super::{check_groups, check_rejections, request, Columns, Fault, Observed};
use crate::support::trace::TableTrace;
use crate::support::{on_pool, POOLS};
use binary_jolt_arith::Configuration;
use binary_jolt_kernels::memory::MemoryTrace;
use binary_jolt_kernels::router::cycle::RoutersCycleCore;
use binary_jolt_kernels::router::shape::synthetic_router_shapes;
use binary_jolt_kernels::source::{PreparationShape, PreparedGroups, SourceError, ValidatedTrace};
use binary_jolt_kernels::synth::{SynthProfile, SyntheticTrace};
use std::sync::Arc;

const BYTECODE: &[usize] = &[0, 1, 2, 3, 4];
const POSITIONS: &[usize] = &[10, 11];

/// The memory request over `SyntheticTrace`'s 29 columns.
const SYNTHETIC: Columns<'static> = (
    &[BYTECODE, &[24, 25, 26, 27, 28], POSITIONS, &[21, 22, 23]],
    &[&[12, 10, 11, 13, 14, 15, 16, 19], &[17], &[18]],
);

const RAM: &[usize] = &[5, 6, 7, 8, 9];
const REGISTERS: &[usize] = &[20, 21, 22];
const ROUTER: &[usize] = &[12, 10, 11, 13, 14, 15, 16, 18];
const STORE: &[usize] = &[23];
const KEYS_DIFFER: &[usize] = &[17];

/// The memory request over the witness trace's 24 columns.
const WITNESS: Columns<'static> = (
    &[BYTECODE, RAM, POSITIONS, REGISTERS],
    &[ROUTER, STORE, KEYS_DIFFER],
);

fn synthetic(log_t: usize) -> SyntheticTrace {
    SyntheticTrace::new(SynthProfile::AllRows, log_t, 1 << 11, 217).unwrap()
}

/// The witness column layout, with optional digits from column 23 on.
fn witness(columns: usize) -> TableTrace {
    let table = TableTrace::new(8192).with_rows(1024, |cycle| cycle % 1024);
    (0..columns).fold(table, |table, column| match column {
        12 | 20..=22 => table.with_row_column(5, |row| Some((row + column) % 32)),
        13..=19 | 23.. => table.with_column(5, |cycle| {
            (!(cycle + column).is_multiple_of(5)).then_some((cycle + column) % 32)
        }),
        _ => table.with_column(5, |cycle| Some((cycle + column) % 32)),
    })
}

/// One bulk walk and one read of each row digit write every group.
fn check_walk(table: &TableTrace, columns: Columns<'_>, shape: PreparationShape) -> PreparedGroups {
    let row_columns = table.columns.iter().filter(|column| column.by_row).count();
    let [_, groups] = POOLS.map(|threads| {
        let source = Arc::new(Observed::bulk(TableTrace::copy_of(table)));
        let (trace, groups) = on_pool(threads, || {
            ValidatedTrace::prepare(Arc::clone(&source), request(columns)).unwrap()
        });
        assert!(Arc::ptr_eq(trace.source(), &source));
        assert_eq!(trace.preparation_shape(), shape);
        let row_digits = row_columns * table.bytecode_rows;
        assert_eq!(source.reads(), [table.cycles, 0, row_digits]);
        check_groups(table, columns, &groups);
        groups
    });
    groups
}

fn address_bits(mut groups: PreparedGroups) -> usize {
    let memory = MemoryTrace::new(
        Configuration::RV64I,
        groups.present.remove(1),
        groups.present.remove(2),
        groups.optional.remove(1),
    )
    .unwrap();
    assert_eq!(memory.cycles(), 1 << 13);
    memory.address_bits()
}

// keep: (c) the general loop writes every requested digit in one walk
#[test]
fn synthetic_request_is_one_walk() {
    let router = RoutersCycleCore::columns(&synthetic_router_shapes().unwrap());
    assert_eq!(router, SYNTHETIC.1[0]);

    let trace = Arc::new(synthetic(13));
    let (_, groups) = ValidatedTrace::prepare(Arc::clone(&trace), request(SYNTHETIC)).unwrap();
    check_groups(&*trace, SYNTHETIC, &groups);

    let mut table = TableTrace::copy_of(&*trace);
    let groups = check_walk(&table, SYNTHETIC, PreparationShape::Other);
    let present: [&[usize]; 4] = [&[4; 5], &[4; 5], &[3; 2], &[5; 3]];
    for (group, widths) in groups.present.iter().zip(present) {
        assert_eq!(group.widths(), widths);
    }
    let optional: [&[usize]; 3] = [&[6, 3, 3, 3, 4, 3, 0, 0], &[0], &[0]];
    for (group, widths) in groups.optional.iter().zip(optional) {
        assert_eq!(group.widths(), widths);
    }
    assert_eq!(address_bits(groups), 20);

    let (present, optional) = SYNTHETIC;
    let reordered: Columns<'_> = (
        &[present[3], present[1], present[2], present[0]],
        &[optional[2], optional[1], optional[0]],
    );
    let _ = check_walk(&table, reordered, PreparationShape::Other);

    table.columns[23].by_row = false;
    let _ = check_walk(&table, SYNTHETIC, PreparationShape::Other);
    table.columns[23].by_row = true;
    table.columns[24].bits = 5;
    let groups = check_walk(&table, SYNTHETIC, PreparationShape::Other);
    assert_eq!(address_bits(groups), 21);
}

// keep: (c) only the exact witness layout selects the fixed loop, and both loops write the same digits
#[test]
fn witness_request_is_one_walk() {
    let _ = check_walk(&witness(24), WITNESS, PreparationShape::WitnessMemory);
    let (present, optional) = WITNESS;
    let mismatches: [Columns<'_>; 4] = [
        (&[RAM, BYTECODE, POSITIONS, REGISTERS], optional),
        (present, &[ROUTER, KEYS_DIFFER, STORE]),
        (
            present,
            &[&[12, 10, 11, 13, 14, 15, 16, 19], STORE, KEYS_DIFFER],
        ),
        (
            &[BYTECODE, &[5, 6, 7, 8, 8], POSITIONS, REGISTERS],
            optional,
        ),
    ];
    for columns in mismatches {
        let _ = check_walk(&witness(24), columns, PreparationShape::Other);
    }
    let mut cycle_register = witness(24);
    cycle_register.columns[22].by_row = false;
    for table in [cycle_register, witness(25)] {
        let _ = check_walk(&table, WITNESS, PreparationShape::Other);
    }
}

// keep: (a) the general loop reports the first fault in source order
#[test]
fn synthetic_request_reports_the_first_fault() {
    let table = TableTrace::copy_of(&synthetic(14));
    let cycle = 4094;
    let row = table.indices[cycle];
    let register = (table.columns[21].digits[cycle].unwrap() + 1) % 32;
    let bad_register = Fault::Digit(21, cycle, Some(32));
    let register_error = SourceError::Digit {
        column: 21,
        cycle,
        digit: 32,
        bound: 32,
    };
    let missing_ram = Fault::Digit(24, 4093, None);
    let missing_error = SourceError::MissingDigit {
        column: 24,
        cycle: 4093,
    };
    check_rejections(
        &table,
        SYNTHETIC,
        &[
            (
                &[Fault::Row(17, 3, Some(1))],
                SourceError::RowDigitRange {
                    column: 17,
                    row: 3,
                    digit: 1,
                    bound: 1,
                },
            ),
            (
                &[Fault::Row(23, 3, Some(usize::MAX))],
                SourceError::RowDigitRange {
                    column: 23,
                    row: 3,
                    digit: usize::MAX,
                    bound: 32,
                },
            ),
            (
                &[Fault::Digit(6, cycle, Some(16))],
                SourceError::Digit {
                    column: 6,
                    cycle,
                    digit: 16,
                    bound: 16,
                },
            ),
            (
                &[Fault::Digit(20, cycle, Some(1))],
                SourceError::Digit {
                    column: 20,
                    cycle,
                    digit: 1,
                    bound: 1,
                },
            ),
            (
                &[Fault::Bulk(24, cycle, 18)],
                SourceError::DigitView {
                    column: 24,
                    cycle,
                    encoded: 18,
                    digit: table.columns[24].digits[cycle],
                },
            ),
            (&[bad_register], register_error.clone()),
            (
                &[Fault::Digit(21, cycle, Some(register))],
                SourceError::RowDigit {
                    column: 21,
                    cycle,
                    row,
                },
            ),
            (
                &[Fault::Row(23, 3, Some(32)), missing_ram],
                SourceError::RowDigitRange {
                    column: 23,
                    row: 3,
                    digit: 32,
                    bound: 32,
                },
            ),
            (&[missing_ram, bad_register], missing_error.clone()),
            (
                &[Fault::Digit(24, cycle, None), bad_register],
                register_error,
            ),
            (
                &[Fault::Index(cycle, 1 << 11), bad_register],
                SourceError::BytecodeIndex {
                    cycle,
                    row: 1 << 11,
                    rows: 1 << 11,
                },
            ),
            (
                &[Fault::Digit(24, 4096, Some(16)), missing_ram],
                missing_error,
            ),
        ],
    );
}

// keep: (a) the fixed loop reports the first fault in source order
#[test]
fn witness_request_reports_the_first_fault() {
    let cycle = 4094;
    let wide = |column, cycle, digit| {
        (
            Fault::Digit(column, cycle, Some(digit)),
            SourceError::Digit {
                column,
                cycle,
                digit,
                bound: 32,
            },
        )
    };
    let (bad_register, register_error) = wide(20, cycle, 32);
    let (bad_position, position_error) = wide(10, 6000, 32);
    let (bad_flag, flag_error) = wide(17, 300, 40);
    let (bad_last, last_error) = wide(21, 8191, 32);
    let late_ram = Fault::Digit(5, 7000, None);
    let missing = |cycle| {
        (
            Fault::Digit(5, cycle, None),
            SourceError::MissingDigit { column: 5, cycle },
        )
    };
    let (early_ram, early_error) = missing(4093);
    let (same_ram, same_error) = missing(cycle);
    let disagreement = |column| SourceError::RowDigit {
        column,
        cycle,
        row: cycle % 1024,
    };
    check_rejections(
        &witness(24),
        WITNESS,
        &[
            (&[bad_register], register_error),
            (&[bad_position], position_error.clone()),
            (&[bad_position, late_ram], position_error),
            (&[late_ram, bad_flag], flag_error),
            (&[Fault::Digit(20, cycle, Some(19))], disagreement(20)),
            (
                &[Fault::Digit(12, cycle, Some(11)), bad_register],
                disagreement(12),
            ),
            (
                &[Fault::Bulk(5, cycle, 33)],
                SourceError::DigitView {
                    column: 5,
                    cycle,
                    encoded: 33,
                    digit: Some(3),
                },
            ),
            (
                &[Fault::Row(22, 3, Some(32)), early_ram],
                SourceError::RowDigitRange {
                    column: 22,
                    row: 3,
                    digit: 32,
                    bound: 32,
                },
            ),
            (&[early_ram, bad_register], early_error),
            (&[same_ram, bad_register], same_error),
            (
                &[Fault::Index(cycle, 1024), bad_register],
                SourceError::BytecodeIndex {
                    cycle,
                    row: 1024,
                    rows: 1024,
                },
            ),
            (&[bad_last], last_error),
        ],
    );
}
