//! Source validation and group preparation, checked against literal tables.

use crate::support::trace::TableTrace;
use crate::support::{on_pool, POOLS};
use binary_jolt_kernels::source::{
    CycleSource, GroupPlan, PrepareRequest, PreparedGroups, SourceError, ValidatedTrace,
};
use std::ops::Range;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;

mod memory;
mod preparation;
mod synthetic;
mod validation;

/// The present and the optional column lists of one [`PrepareRequest`].
type Columns<'a> = (&'a [&'a [usize]], &'a [&'a [usize]]);

const NO_GROUPS: Columns<'static> = (&[], &[]);

fn request((present, optional): Columns<'_>) -> PrepareRequest {
    let owned = |groups: &[&[usize]]| groups.iter().map(|group| group.to_vec()).collect();
    PrepareRequest {
        present: owned(present),
        optional: owned(optional),
    }
}

/// One edit of a source's tables.
#[derive(Clone, Copy)]
enum Fault {
    Cycles(usize),
    Rows(usize),
    /// Claims this many digit columns without storing them.
    Columns(usize),
    /// `(column, bits)`.
    Bits(usize, usize),
    /// `(cycle, row)`.
    Index(usize, usize),
    /// `(column, cycle, digit)`, in scalar and bulk reads.
    Digit(usize, usize, Option<usize>),
    /// `(column, row, digit)`.
    Row(usize, usize, Option<usize>),
    /// `(column, cycle, encoded)`, in bulk reads only.
    Bulk(usize, usize, u16),
}

/// A table source that counts its reads and can misreport bulk digits.
#[derive(Default)]
struct Observed {
    table: TableTrace,
    /// Serves `digits` without the counted scalar reads of the default method.
    bulk: bool,
    claimed_columns: Option<usize>,
    misread: Vec<(usize, usize, u16)>,
    walked_cycles: AtomicUsize,
    digit_reads: AtomicUsize,
    /// The scalar reads of each stored digit, `[column][cycle]`.
    cell_reads: Vec<Vec<AtomicUsize>>,
    row_reads: AtomicUsize,
}

impl Observed {
    fn new(table: TableTrace) -> Self {
        let columns = table.columns.iter();
        Self {
            cell_reads: columns
                .map(|column| column.digits.iter().map(|_| AtomicUsize::new(0)).collect())
                .collect(),
            table,
            ..Self::default()
        }
    }

    fn bulk(table: TableTrace) -> Self {
        Self {
            bulk: true,
            ..Self::new(table)
        }
    }

    fn with(mut self, faults: &[Fault]) -> Self {
        for &fault in faults {
            match fault {
                Fault::Cycles(cycles) => self.table.cycles = cycles,
                Fault::Rows(rows) => self.table.bytecode_rows = rows,
                Fault::Columns(columns) => self.claimed_columns = Some(columns),
                Fault::Bits(column, bits) => self.table.columns[column].bits = bits,
                Fault::Index(cycle, row) => self.table.indices[cycle] = row,
                Fault::Digit(column, cycle, digit) => {
                    self.table.columns[column].digits[cycle] = digit;
                }
                Fault::Row(column, row, digit) => self.table.columns[column].rows[row] = digit,
                Fault::Bulk(column, cycle, encoded) => self.misread.push((column, cycle, encoded)),
            }
        }
        self
    }

    /// `[cycles read in bulk, scalar digits, row digits]`.
    fn reads(&self) -> [usize; 3] {
        [&self.walked_cycles, &self.digit_reads, &self.row_reads]
            .map(|count| count.load(Ordering::Relaxed))
    }
}

impl CycleSource for Observed {
    fn cycles(&self) -> usize {
        self.table.cycles()
    }
    fn trace_words(&self) -> usize {
        self.table.trace_words()
    }
    fn trace_word(&self, word: usize, cycle: usize) -> u64 {
        self.table.trace_word(word, cycle)
    }
    fn bytecode_rows(&self) -> usize {
        self.table.bytecode_rows()
    }
    fn bytecode_words(&self) -> usize {
        self.table.bytecode_words()
    }
    fn bytecode_word(&self, word: usize, row: usize) -> u64 {
        self.table.bytecode_word(word, row)
    }
    fn bytecode_index(&self, cycle: usize) -> usize {
        self.table.bytecode_index(cycle)
    }
    fn digit_columns(&self) -> usize {
        self.claimed_columns.unwrap_or(self.table.digit_columns())
    }
    fn bits(&self, column: usize) -> usize {
        self.table.bits(column)
    }
    fn by_row(&self, column: usize) -> bool {
        self.table.by_row(column)
    }
    fn digit(&self, column: usize, cycle: usize) -> Option<usize> {
        let _ = self.digit_reads.fetch_add(1, Ordering::Relaxed);
        let cells = self.cell_reads.get(column);
        if let Some(cell) = cells.and_then(|cells| cells.get(cycle)) {
            let _ = cell.fetch_add(1, Ordering::Relaxed);
        }
        self.table.digit(column, cycle)
    }
    fn digits(&self, cycles: Range<usize>, out: &mut [u16]) {
        let _ = self
            .walked_cycles
            .fetch_add(cycles.len(), Ordering::Relaxed);
        let columns = self.digit_columns();
        if self.bulk {
            self.table.digits(cycles.clone(), out);
        } else {
            self.digits_prefix(cycles.clone(), columns, out);
        }
        for &(column, cycle, encoded) in &self.misread {
            if cycles.contains(&cycle) {
                out[(cycle - cycles.start) * columns + column] = encoded;
            }
        }
    }
    fn row_digit(&self, column: usize, row: usize) -> Option<usize> {
        let _ = self.row_reads.fetch_add(1, Ordering::Relaxed);
        self.table.row_digit(column, row)
    }
}

/// Every prepared group holds its requested columns' digits, in cycle-major order.
fn check_groups(source: &impl CycleSource, columns: Columns<'_>, groups: &PreparedGroups) {
    let plan = groups.plan();
    let requested = |plans: &[GroupPlan]| -> Vec<_> {
        plans.iter().map(|plan| plan.columns().to_vec()).collect()
    };
    assert_eq!(requested(&plan.present), columns.0);
    assert_eq!(requested(&plan.optional), columns.1);
    let present = groups.present.iter().map(|group| (group.bytes(), false));
    let optional = groups.optional.iter().map(|group| (group.bytes(), true));
    let plans = plan.present.iter().chain(&plan.optional);
    for (plan, (bytes, optional)) in plans.zip(present.chain(optional)) {
        let columns = plan.columns();
        let widths: Vec<_> = columns.iter().map(|&column| source.bits(column)).collect();
        assert_eq!(plan.widths(), widths);
        assert_eq!(plan.cycles(), source.cycles());
        assert_eq!(bytes.len(), columns.len() * source.cycles());
        for (cycle, row) in bytes.chunks_exact(columns.len()).enumerate() {
            for (&byte, &column) in row.iter().zip(columns) {
                let digit = source.digit(column, cycle);
                let expected = if optional {
                    digit.map_or(0, |digit| digit + 1)
                } else {
                    digit.unwrap()
                };
                assert_eq!(usize::from(byte), expected, "column {column} cycle {cycle}");
            }
        }
    }
}

/// On every pool, preparation and validation of `table` with each row's faults
/// return its error.
fn check_rejections(table: &TableTrace, columns: Columns<'_>, cases: &[(&[Fault], SourceError)]) {
    for (faults, expected) in cases {
        let source = Arc::new(Observed::bulk(TableTrace::copy_of(table)).with(faults));
        for threads in POOLS {
            on_pool(threads, || {
                let prepared = ValidatedTrace::prepare(Arc::clone(&source), request(columns));
                assert_eq!(prepared.err().as_ref(), Some(expected));
                let validated = ValidatedTrace::validate(Arc::clone(&source), request(columns));
                assert_eq!(validated.err().as_ref(), Some(expected));
            });
        }
        if matches!(
            expected,
            SourceError::ColumnCapacity { .. }
                | SourceError::Column { .. }
                | SourceError::GroupWidth { .. }
        ) {
            assert_eq!(source.reads(), [0; 3], "{expected}");
        }
    }
}
