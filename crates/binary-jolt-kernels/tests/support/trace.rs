//! A trace source held in literal tables.

use binary_jolt_kernels::source::{
    CycleSource, OptionalGroup, PrepareRequest, PresentGroup, ValidatedTrace,
};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;

#[derive(Clone, Default)]
pub struct Column {
    pub bits: usize,
    pub by_row: bool,
    /// One digit per cycle.
    pub digits: Vec<Option<usize>>,
    /// One digit per bytecode row; empty unless `by_row`.
    pub rows: Vec<Option<usize>>,
}

/// Trace words, bytecode and digit columns as tables; reads outside a table
/// return zero or no digit. Start from [`Self::new`] or [`Self::copy_of`], then
/// edit the tables to build a variant or a malformed source.
#[derive(Default)]
pub struct TableTrace {
    pub cycles: usize,
    /// `words[word][cycle]`.
    pub words: Vec<Vec<u64>>,
    pub bytecode_rows: usize,
    /// `bytecode[word][row]`.
    pub bytecode: Vec<Vec<u64>>,
    /// The bytecode row of each cycle.
    pub indices: Vec<usize>,
    pub columns: Vec<Column>,
    /// `(column, row, digit)` served instead of the table after [`Self::arm`],
    /// for a source that changes after validation.
    pub late_rows: Vec<(usize, usize, usize)>,
    armed: AtomicBool,
}

impl TableTrace {
    /// No words or columns, and one bytecode row that every cycle fetches.
    pub fn new(cycles: usize) -> Self {
        Self {
            cycles,
            bytecode_rows: 1,
            ..Self::default()
        }
    }

    pub fn copy_of(source: &impl CycleSource) -> Self {
        let (cycles, rows) = (source.cycles(), source.bytecode_rows());
        Self {
            cycles,
            words: (0..source.trace_words())
                .map(|word| (0..cycles).map(|j| source.trace_word(word, j)).collect())
                .collect(),
            bytecode_rows: rows,
            bytecode: (0..source.bytecode_words())
                .map(|word| {
                    (0..rows)
                        .map(|row| source.bytecode_word(word, row))
                        .collect()
                })
                .collect(),
            indices: (0..cycles).map(|j| source.bytecode_index(j)).collect(),
            columns: (0..source.digit_columns())
                .map(|column| Column {
                    bits: source.bits(column),
                    by_row: source.by_row(column),
                    digits: (0..cycles).map(|j| source.digit(column, j)).collect(),
                    rows: if source.by_row(column) {
                        (0..rows).map(|row| source.row_digit(column, row)).collect()
                    } else {
                        Vec::new()
                    },
                })
                .collect(),
            ..Self::default()
        }
    }

    pub fn with_word(mut self, word: impl FnMut(usize) -> u64) -> Self {
        self.words.push((0..self.cycles).map(word).collect());
        self
    }

    /// Sets the row count and each cycle's row; call before [`Self::with_row_column`].
    pub fn with_rows(mut self, rows: usize, index: impl FnMut(usize) -> usize) -> Self {
        self.bytecode_rows = rows;
        self.indices = (0..self.cycles).map(index).collect();
        self
    }

    pub fn with_bytecode_word(mut self, word: impl FnMut(usize) -> u64) -> Self {
        self.bytecode
            .push((0..self.bytecode_rows).map(word).collect());
        self
    }

    pub fn with_column(mut self, bits: usize, digit: impl FnMut(usize) -> Option<usize>) -> Self {
        self.columns.push(Column {
            bits,
            digits: (0..self.cycles).map(digit).collect(),
            ..Column::default()
        });
        self
    }

    /// A column fixed by the bytecode row.
    pub fn with_row_column(
        mut self,
        bits: usize,
        digit: impl FnMut(usize) -> Option<usize>,
    ) -> Self {
        let column = self.columns.len();
        self.columns.push(Column {
            bits,
            ..Column::default()
        });
        self.set_rows(column, digit);
        self
    }

    /// Makes `column` a function of the row, with consistent digits for each cycle.
    pub fn set_rows(&mut self, column: usize, digit: impl FnMut(usize) -> Option<usize>) {
        let rows: Vec<_> = (0..self.bytecode_rows).map(digit).collect();
        let cycles = 0..self.cycles;
        self.columns[column].digits = cycles
            .map(|j| rows[self.indices.get(j).copied().unwrap_or(0)])
            .collect();
        self.columns[column].rows = rows;
        self.columns[column].by_row = true;
    }

    /// Serves [`Self::late_rows`] from now on.
    pub fn arm(&self) {
        self.armed.store(true, Ordering::Relaxed);
    }

    pub fn validated(self) -> ValidatedTrace<Self> {
        ValidatedTrace::new(Arc::new(self)).unwrap()
    }
}

fn read<T: Copy>(tables: &[Vec<T>], table: usize, index: usize) -> Option<T> {
    tables.get(table)?.get(index).copied()
}

impl CycleSource for TableTrace {
    fn cycles(&self) -> usize {
        self.cycles
    }
    fn trace_words(&self) -> usize {
        self.words.len()
    }
    fn trace_word(&self, word: usize, cycle: usize) -> u64 {
        read(&self.words, word, cycle).unwrap_or(0)
    }
    fn bytecode_rows(&self) -> usize {
        self.bytecode_rows
    }
    fn bytecode_words(&self) -> usize {
        self.bytecode.len()
    }
    fn bytecode_word(&self, word: usize, row: usize) -> u64 {
        read(&self.bytecode, word, row).unwrap_or(0)
    }
    fn bytecode_index(&self, cycle: usize) -> usize {
        self.indices.get(cycle).copied().unwrap_or(0)
    }
    fn digit_columns(&self) -> usize {
        self.columns.len()
    }
    fn bits(&self, column: usize) -> usize {
        self.columns.get(column).map_or(0, |column| column.bits)
    }
    fn by_row(&self, column: usize) -> bool {
        self.columns.get(column).is_some_and(|column| column.by_row)
    }
    fn digit(&self, column: usize, cycle: usize) -> Option<usize> {
        self.columns.get(column)?.digits.get(cycle).copied()?
    }
    fn row_digit(&self, column: usize, row: usize) -> Option<usize> {
        if self.armed.load(Ordering::Relaxed) {
            let late = self
                .late_rows
                .iter()
                .find(|late| (late.0, late.1) == (column, row));
            if let Some(&(_, _, digit)) = late {
                return Some(digit);
            }
        }
        self.columns.get(column)?.rows.get(row).copied()?
    }
}

/// Validates `source` and encodes one present group over `columns`.
pub fn present_group<S: CycleSource>(source: &Arc<S>, columns: Vec<usize>) -> PresentGroup {
    let request = PrepareRequest {
        present: vec![columns],
        optional: vec![],
    };
    let (_, mut groups) = ValidatedTrace::prepare(Arc::clone(source), request).unwrap();
    groups.present.remove(0)
}

/// Validates `source` and encodes one optional group over `columns`.
pub fn optional_group<S: CycleSource>(source: &Arc<S>, columns: Vec<usize>) -> OptionalGroup {
    let request = PrepareRequest {
        present: vec![],
        optional: vec![columns],
    };
    let (_, mut groups) = ValidatedTrace::prepare(Arc::clone(source), request).unwrap();
    groups.optional.remove(0)
}
