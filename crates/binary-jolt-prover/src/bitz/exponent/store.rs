use binary_jolt_pcs::par_collect_arc;
use binary_jolt_verifier::bitz::{auxiliary::AuxSource, plan::Levels};
use std::{ops::Range, sync::Arc};
use thiserror::Error;

#[derive(Debug, Error)]
pub enum StoreError {
    #[error("the partial store and auxiliary source have different layouts")]
    Source,
    #[error("the auxiliary row count does not fit this platform")]
    Geometry,
    #[error("partial table {table} has an invalid auxiliary word range")]
    Table { table: usize },
    #[error("the auxiliary rows were shared before partial construction finished")]
    SharedRows,
    #[cfg(any(test, feature = "test-utils"))]
    #[error("expected {expected} supplied partial tables, got {got}")]
    Tables { expected: usize, got: usize },
    #[cfg(any(test, feature = "test-utils"))]
    #[error("expected {expected} partials at level {level}, got {got}")]
    Columns {
        level: usize,
        expected: usize,
        got: usize,
    },
}

/// Canonical word ranges in the auxiliary allocation, shared by CPU and CUDA.
pub(super) struct PartialLayout {
    pub(super) row_count: Option<usize>,
    pub(super) tables: Vec<Range<usize>>,
}

impl PartialLayout {
    pub(super) fn new(levels: &Levels, source: Option<&AuxSource>) -> Result<Self, StoreError> {
        let layout = levels.aux_layout();
        let row_count = match (layout.capacity_log(), source) {
            (None, None) => None,
            (Some(_), Some(source)) if source.layout() == &layout => {
                let count = 1usize
                    .checked_shl(
                        u32::try_from(source.geometry().log_rows)
                            .map_err(|_| StoreError::Geometry)?,
                    )
                    .ok_or(StoreError::Geometry)?;
                let _ = count.checked_mul(4).ok_or(StoreError::Geometry)?;
                Some(count)
            }
            _ => return Err(StoreError::Source),
        };
        if layout.tables().len() != levels.len().saturating_sub(1) {
            return Err(StoreError::Source);
        }
        let available = row_count.unwrap_or(0) * 4;
        let mut tables = Vec::with_capacity(layout.tables().len());
        let mut previous_end = 0;
        for (index, (table, level)) in layout.tables().iter().zip(levels.as_slice()).enumerate() {
            let invalid = || StoreError::Table { table: index };
            let bits = 1usize
                .checked_shl(u32::from(table.log_bits()))
                .ok_or_else(invalid)?;
            let start = usize::try_from(table.offset() / 64).map_err(|_| invalid())?;
            let words = bits / 64;
            let end = start.checked_add(words).ok_or_else(invalid)?;
            let expected = level.columns().checked_mul(2).ok_or_else(invalid)?;
            if !table.offset().is_multiple_of(64)
                || !bits.is_multiple_of(64)
                || words != expected
                || start != previous_end
                || end > available
            {
                return Err(invalid());
            }
            tables.push(start..end);
            previous_end = end;
        }
        Ok(Self { row_count, tables })
    }
}

pub(super) struct PartialStore {
    rows: Option<Arc<[[u64; 4]]>>,
    tables: Vec<Range<usize>>,
    terminal: Vec<u128>,
}

impl PartialStore {
    pub(super) fn new(levels: &Levels, source: Option<&AuxSource>) -> Result<Self, StoreError> {
        let terminal = levels
            .terminal()
            .map_or_else(Vec::new, |level| vec![0; level.columns()]);
        Self::with_terminal(levels, source, terminal)
    }

    fn with_terminal(
        levels: &Levels,
        source: Option<&AuxSource>,
        terminal: Vec<u128>,
    ) -> Result<Self, StoreError> {
        let layout = PartialLayout::new(levels, source)?;
        let rows = layout
            .row_count
            .map(|count| par_collect_arc(count, |_| [0; 4]));
        Ok(Self {
            rows,
            tables: layout.tables,
            terminal,
        })
    }

    /// Preserves supplied values, including false arithmetic, after checking their shapes.
    #[cfg(any(test, feature = "test-utils"))]
    #[expect(
        clippy::cast_possible_truncation,
        reason = "stores the low and high 64-bit words of each supplied u128"
    )]
    pub(super) fn supplied(
        levels: &Levels,
        source: Option<&AuxSource>,
        mut partials: Vec<Vec<u128>>,
    ) -> Result<Self, StoreError> {
        if partials.len() != levels.len() {
            return Err(StoreError::Tables {
                expected: levels.len(),
                got: partials.len(),
            });
        }
        for (index, (level, partials)) in levels.as_slice().iter().zip(&partials).enumerate() {
            if partials.len() != level.columns() {
                return Err(StoreError::Columns {
                    level: index,
                    expected: level.columns(),
                    got: partials.len(),
                });
            }
        }
        let terminal = partials.pop().unwrap_or_default();
        let mut store = Self::with_terminal(levels, source, terminal)?;
        for (index, partials) in partials.into_iter().enumerate() {
            let range = store
                .tables
                .get(index)
                .ok_or(StoreError::Table { table: index })?
                .clone();
            let rows = store
                .rows
                .as_mut()
                .and_then(Arc::get_mut)
                .ok_or(StoreError::SharedRows)?;
            let output = rows
                .as_flattened_mut()
                .get_mut(range)
                .ok_or(StoreError::Table { table: index })?;
            for ([low, high], partial) in output.as_chunks_mut::<2>().0.iter_mut().zip(partials) {
                *low = partial as u64;
                *high = (partial >> 64) as u64;
            }
        }
        Ok(store)
    }

    /// Borrows the preceding table and this level's destination without overlapping words.
    pub(super) fn nonterminal_io<'a>(
        &'a mut self,
        level: usize,
        input: &'a [u64],
    ) -> Result<(&'a [u64], &'a mut [u64]), StoreError> {
        let invalid = || StoreError::Table { table: level };
        let output = self.tables.get(level).ok_or_else(invalid)?.clone();
        let previous = level
            .checked_sub(1)
            .map(|index| self.tables.get(index).cloned().ok_or_else(invalid))
            .transpose()?;
        let rows = self
            .rows
            .as_mut()
            .and_then(Arc::get_mut)
            .ok_or(StoreError::SharedRows)?;
        let (prefix, rest) = rows
            .as_flattened_mut()
            .split_at_mut_checked(output.start)
            .ok_or_else(invalid)?;
        let source = match previous {
            None => input,
            Some(range) => prefix.get(range).ok_or_else(invalid)?,
        };
        let destination = rest.get_mut(..output.len()).ok_or_else(invalid)?;
        Ok((source, destination))
    }

    pub(super) fn terminal_io<'a>(
        &'a mut self,
        input: &'a [u64],
    ) -> Result<(&'a [u64], &'a mut [u128]), StoreError> {
        let source = match self.tables.last() {
            None => input,
            Some(range) => self
                .rows
                .as_ref()
                .and_then(|rows| rows.as_flattened().get(range.clone()))
                .ok_or(StoreError::Table {
                    table: self.tables.len() - 1,
                })?,
        };
        Ok((source, &mut self.terminal))
    }

    /// Nonterminal output table, indexed from zero rather than including the input bits.
    pub(super) fn table(&self, index: usize) -> Option<&[u64]> {
        let range = self.tables.get(index)?;
        self.rows.as_ref()?.as_flattened().get(range.clone())
    }

    pub(super) fn terminal(&self) -> &[u128] {
        &self.terminal
    }

    pub(super) fn rows(&self) -> Option<&Arc<[[u64; 4]]>> {
        self.rows.as_ref()
    }

    pub(super) fn into_terminal(self) -> Vec<u128> {
        self.terminal
    }
}

#[cfg(test)]
#[path = "storage_tests.rs"]
mod tests;
