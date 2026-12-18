use super::accumulate::{accumulate_terms, accumulate_weighted};
use super::{ProductTerm, RecordKernelError, SharedBind, SharedLevel, SharedRecordTable, ZERO};
use jolt_field::F128;
use rayon::prelude::*;
use std::sync::Arc;

pub(super) struct SharedColumns {
    pub(super) columns: Vec<ActiveSharedColumn>,
    pub(super) weight: Option<usize>,
}
pub(super) struct ActiveSharedColumn {
    pub(super) table: SharedRecordTable,
    pub(super) variables: Vec<bool>,
    pub(super) values: Arc<SharedLevel>,
}
impl ActiveSharedColumn {
    /// The table coordinate that kernel coordinate `coordinate` binds, or
    /// `None` when the column does not vary there.
    fn table_coordinate(&self, coordinate: usize) -> Option<usize> {
        self.variables[coordinate].then(|| {
            self.variables[..coordinate]
                .iter()
                .filter(|&&varies| varies)
                .count()
        })
    }
}
pub(super) struct SharedView {
    pub(super) values: Arc<SharedLevel>,
    pub(super) positions: Vec<usize>,
    pub(super) remaining: usize,
}
impl SharedView {
    #[inline]
    fn index(&self, row: usize) -> usize {
        if self.positions.len() == self.remaining {
            return row;
        }
        if let (Some(&first), Some(&last)) = (self.positions.first(), self.positions.last()) {
            if last + 1 - first == self.positions.len() {
                return (row >> first) & ((1usize << self.positions.len()) - 1);
            }
        }
        self.positions
            .iter()
            .enumerate()
            .fold(0, |index, (bit, &position)| {
                index | (((row >> position) & 1) << bit)
            })
    }
    #[inline]
    pub(super) fn at(&self, row: usize) -> F128 {
        self.values.at(self.index(row))
    }
    fn expand(&self, index: usize) -> usize {
        self.positions
            .iter()
            .enumerate()
            .fold(0, |row, (bit, &position)| {
                row | (((index >> bit) & 1) << position)
            })
    }
    fn tail(&self) -> (usize, usize) {
        if self.values.tensor.is_some() {
            return (1usize << self.remaining, 1);
        }
        let mask = self
            .positions
            .iter()
            .fold(0, |mask, &position| mask | (1usize << position));
        let prefix = self.values.prefix.len().checked_sub(1).map_or(0, |last| {
            self.expand(last) + (((1usize << self.remaining) - 1) ^ mask) + 1
        });
        let period = (self.expand(self.values.period.len() - 1) + 1).next_power_of_two();
        (prefix, period)
    }
}
impl SharedColumns {
    pub(super) fn endpoint(&self, bound: usize) -> Result<Vec<F128>, RecordKernelError> {
        Ok(self.views(bound)?.iter().map(|view| view.at(0)).collect())
    }
    fn views(&self, bound: usize) -> Result<Vec<SharedView>, RecordKernelError> {
        self.columns
            .iter()
            .map(|column| {
                Ok(SharedView {
                    values: Arc::clone(&column.values),
                    positions: column
                        .variables
                        .iter()
                        .skip(bound)
                        .enumerate()
                        .filter_map(|(position, &varies)| varies.then_some(position))
                        .collect(),
                    remaining: column.variables.len() - bound,
                })
            })
            .collect()
    }
    /// The table binds that binding kernel coordinate `coordinate` performs.
    pub(super) fn pending(&self, coordinate: usize) -> Vec<SharedBind> {
        (self.columns.iter())
            .filter_map(|column| {
                Some(SharedBind::new(
                    column.table.clone(),
                    column.table_coordinate(coordinate)?,
                    Arc::clone(&column.values),
                ))
            })
            .collect()
    }
    pub(super) fn bind(
        &mut self,
        coordinate: usize,
        challenge: F128,
    ) -> Result<(), RecordKernelError> {
        for column in &mut self.columns {
            if let Some(table_coordinate) = column.table_coordinate(coordinate) {
                column.values = column
                    .table
                    .bind(table_coordinate, challenge, &column.values)?;
            }
        }
        Ok(())
    }
    fn tail(&self, views: &[SharedView], terms: &[ProductTerm], size: usize) -> (usize, usize) {
        let mut prefix = 0;
        let mut period = 1;
        for term in terms {
            for &column in &term.factors {
                if Some(column) == self.weight {
                    continue;
                }
                let tail = views[column].tail();
                prefix = prefix.max(tail.0);
                period = period.max(tail.1);
            }
        }
        (
            prefix.div_ceil(period).saturating_mul(period).min(size),
            period.min(size),
        )
    }
    pub(super) fn initial_sum(
        &self,
        terms: &[ProductTerm],
        size: usize,
    ) -> Result<F128, RecordKernelError> {
        let views = self.views(0)?;
        let value = |row: usize, skip: Option<usize>| {
            terms
                .iter()
                .map(|term| {
                    term.factors
                        .iter()
                        .filter(|&&column| Some(column) != skip)
                        .fold(term.coefficient, |value, &column| {
                            value * views[column].at(row)
                        })
                })
                .sum::<F128>()
        };
        let (prefix, period) = self.tail(&views, terms, size);
        let mut sum = (0..prefix)
            .into_par_iter()
            .with_min_len(256)
            .map(|row| value(row, None))
            .sum::<F128>();
        if prefix < size {
            if let Some(weight) = self.weight {
                let weights = views[weight].values.sums(prefix, period)?;
                for (lane, &weight) in weights.iter().enumerate() {
                    sum += weight * value(prefix + lane, self.weight);
                }
            } else if ((size - prefix) / period) & 1 != 0 {
                sum += (0..period)
                    .map(|lane| value(prefix + lane, None))
                    .sum::<F128>();
            }
        }
        Ok(sum)
    }
    pub(super) fn coefficients(
        &self,
        bound: usize,
        terms: &[ProductTerm],
        width: usize,
        rows: usize,
    ) -> Result<Vec<F128>, RecordKernelError> {
        if terms.is_empty() {
            return Ok(vec![ZERO; width]);
        }
        let views = self.views(bound)?;
        let (prefix, period) = self.tail(&views, terms, 2 * rows);
        let prefix = prefix.div_ceil(2);
        let period = period.div_ceil(2);
        let mut total = (0..prefix.div_ceil(256))
            .into_par_iter()
            .map(|chunk| {
                let mut total = vec![ZERO; width];
                let mut product = vec![ZERO; width];
                let mut other = vec![ZERO; width];
                for row in chunk * 256..((chunk + 1) * 256).min(prefix) {
                    let pair =
                        |column: usize| [views[column].at(2 * row), views[column].at(2 * row + 1)];
                    if let Some(weight) = self.weight {
                        accumulate_weighted(
                            terms,
                            weight,
                            pair,
                            &mut product,
                            &mut other,
                            &mut total,
                        );
                    } else {
                        accumulate_terms(terms, None, pair, &mut product, &mut total);
                    }
                }
                total
            })
            .reduce(
                || vec![ZERO; width],
                |mut left, right| {
                    for (left, right) in left.iter_mut().zip(right) {
                        *left += right;
                    }
                    left
                },
            );
        if prefix < rows {
            if let Some(weight) = self.weight {
                let weights = views[weight].values.sums(2 * prefix, 2 * period)?;
                let mut other = vec![ZERO; width];
                let mut product = vec![ZERO; width];
                for lane in 0..period {
                    let row = prefix + lane;
                    accumulate_weighted(
                        terms,
                        weight,
                        |column| {
                            if column == weight {
                                [weights[2 * lane], weights[2 * lane + 1]]
                            } else {
                                [views[column].at(2 * row), views[column].at(2 * row + 1)]
                            }
                        },
                        &mut product,
                        &mut other,
                        &mut total,
                    );
                }
            } else if ((rows - prefix) / period) & 1 != 0 {
                let mut product = vec![ZERO; width];
                for lane in 0..period {
                    let row = prefix + lane;
                    accumulate_terms(
                        terms,
                        None,
                        |column| [views[column].at(2 * row), views[column].at(2 * row + 1)],
                        &mut product,
                        &mut total,
                    );
                }
            }
        }
        Ok(total)
    }
}
