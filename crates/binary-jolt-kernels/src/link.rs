//! Product-of-linear-read kernels for the table-side precompile link.

mod accumulate;

mod shared;
use shared::{ActiveSharedColumn, SharedColumns};

mod family;
pub use family::{FamilyFactor, FamilyKernel, FamilyKernelSpec, FamilyMember, FamilyShape};

mod fused;
pub use fused::{FusedRecordKernel, FusedRecordSpec, RecordProductNode};

use crate::round::RoundError;
use jolt_field::F128;
use jolt_poly::UnivariatePoly;
use jolt_sumcheck::{ProveRounds, SumcheckError};
use rayon::prelude::*;
use thiserror::Error;

const ZERO: F128 = F128::from_raw(0);
/// Below this many row pairs a round or fold runs on the calling thread: waking
/// the pool costs more than the arithmetic.
const SERIAL_ROWS: usize = 1 << 10;

/// A primitive multilinear read and its variable-dependence contract.
pub struct ColumnTable<V = Vec<F128>> {
    pub values: V,
    pub variables: Vec<bool>,
}

mod column;
pub use column::{RecordColumn, RecordColumnView};

mod prefix;

mod table;
use table::{SharedBind, SharedLevel};
pub use table::{
    SharedBindView, SharedFolds, SharedLevelStorage, SharedLevelView, SharedRecordTable,
};

/// The folds that record kernels' next binds perform. Kernels may share
/// primitive columns and shared-table levels; [`Self::fold`] computes each
/// distinct fold once, so the kernels can then bind concurrently.
#[derive(Default)]
pub struct PendingFolds<'a> {
    columns: Vec<&'a RecordColumn>,
    shared: Vec<SharedBind>,
}
impl PendingFolds<'_> {
    /// Primitive columns this bind folds. Repeated identities share one fold.
    pub fn columns(&self) -> impl ExactSizeIterator<Item = RecordColumnView<'_>> {
        self.columns.iter().map(|column| column.device_view())
    }

    /// Shared table binds, including scoped coordinates and tensor factors.
    pub fn shared(&self) -> impl ExactSizeIterator<Item = SharedBindView<'_>> {
        self.shared.iter().map(SharedBind::device_view)
    }

    pub fn append(&mut self, other: Self) {
        self.columns.extend(other.columns);
        self.shared.extend(other.shared);
    }
    /// Keep the returned levels until every kernel has bound.
    pub fn fold(self, challenge: F128) -> Result<SharedFolds, RecordKernelError> {
        RecordColumn::fold_distinct(self.columns, challenge);
        SharedBind::fold_distinct(self.shared, challenge)
    }
}

/// A column in a record relation's device input.
pub enum RecordColumnSpec<'a> {
    /// A full-domain column folded at every coordinate.
    Full(RecordColumnView<'a>),
    /// A compact column folded only at coordinates selected by `variables`.
    Scoped {
        level: SharedLevelView<'a>,
        variables: &'a [bool],
    },
}

pub struct ProductTerm {
    pub coefficient: F128,
    pub factors: Vec<usize>,
}

#[derive(Debug, Error)]
pub enum RecordKernelError {
    #[error("record exponent {rounds} cannot size a table")]
    Rounds { rounds: usize },
    #[error("column {column} has {actual} entries, expected {expected}")]
    Table {
        column: usize,
        expected: usize,
        actual: usize,
    },
    #[error("column {column} declares {actual} variable scopes, expected {expected}")]
    Variables {
        column: usize,
        expected: usize,
        actual: usize,
    },
    #[error("column {column} varies in excluded variable {variable}")]
    Scope { column: usize, variable: usize },
    #[error("product refers to column {column}, but only {columns} exist")]
    Column { column: usize, columns: usize },
    #[error("invalid round transition: emitted {emitted}, bound {bound}, requested {requested}")]
    Sequence {
        emitted: usize,
        bound: usize,
        requested: usize,
    },
    #[error("endpoint requested with {remaining} unbound variables")]
    Unfinished { remaining: usize },
    #[error("record equality round failed: {0}")]
    Round(#[from] RoundError),
    #[error("column prefix has {actual} entries, exceeding logical length {logical_len}")]
    Prefix { actual: usize, logical_len: usize },
    #[error("a shared column has {actual} variable coordinates, expected {expected}")]
    SharedVariables { expected: usize, actual: usize },
    #[error("shared column coordinate {coordinate} was bound to a different challenge")]
    SharedChallenge { coordinate: usize },
    #[error("a shared column's fold state is unavailable")]
    SharedState,
    #[error("indexed prefix lookup has {actual} entries, expected 1..=256")]
    PrefixLookup { actual: usize },
    #[error("indexed prefix row {row} refers to {index}, but lookup has {values} entries")]
    PrefixIndex {
        row: usize,
        index: u8,
        values: usize,
    },
    #[error("the common record weight occurs {count} times in a term, expected at most once")]
    WeightPower { count: usize },
    #[error("no family member starts at variable 0, so no view binds it")]
    Schedule,
}

mod dense;
pub use dense::SharedColumnTable;

/// Every factor binds separately; materializing
/// the multilinear extension of a product would change its off-cube value.
pub struct RecordKernel {
    rounds: usize,
    columns: Vec<RecordColumn>,
    terms: Vec<ProductTerm>,
    emitted: usize,
    bound: usize,
    degrees: Vec<usize>,
    shared: Option<SharedColumns>,
    initial_claim: Option<F128>,
    first: Option<Vec<F128>>,
}

impl RecordKernel {
    pub fn new(
        rounds: usize,
        columns: Vec<ColumnTable>,
        terms: Vec<ProductTerm>,
    ) -> Result<Self, RecordKernelError> {
        Self::new_shared(
            rounds,
            columns
                .into_iter()
                .map(|table| ColumnTable {
                    values: table.values.into(),
                    variables: table.variables,
                })
                .collect(),
            terms,
        )
    }

    /// Checks the same table and scope contracts as [`Self::new`], retaining
    /// shared primitive columns and their immutable fold caches.
    pub fn new_shared(
        rounds: usize,
        columns: Vec<ColumnTable<RecordColumn>>,
        terms: Vec<ProductTerm>,
    ) -> Result<Self, RecordKernelError> {
        let size = 1usize
            .checked_shl(rounds as u32)
            .filter(|_| rounds < usize::BITS as usize)
            .ok_or(RecordKernelError::Rounds { rounds })?;
        for (column, table) in columns.iter().enumerate() {
            if table.values.0.logical_len != size {
                return Err(RecordKernelError::Table {
                    column,
                    expected: size,
                    actual: table.values.0.logical_len,
                });
            }
            if table.variables.len() != rounds {
                return Err(RecordKernelError::Variables {
                    column,
                    expected: rounds,
                    actual: table.variables.len(),
                });
            }
            // Past the stored prefix every value is the tail, so a pair that
            // differs has its low index inside the prefix. One pass checks
            // every free variable from the pair's low index.
            let prefix = table.values.prefix_len();
            let free: Vec<_> = (table.variables.iter().enumerate())
                .filter(|(_, &depends)| !depends)
                .map(|(variable, _)| variable)
                .collect();
            let unscoped = (!free.is_empty())
                .then(|| {
                    (0..prefix)
                        .into_par_iter()
                        .filter_map(|index| {
                            let value = table.values.value(index);
                            free.iter().copied().find(|&variable| {
                                let mask = 1usize << variable;
                                index & mask == 0 && value != table.values.value(index | mask)
                            })
                        })
                        .min()
                })
                .flatten();
            if let Some(variable) = unscoped {
                return Err(RecordKernelError::Scope { column, variable });
            }
        }
        for term in &terms {
            for &column in &term.factors {
                if column >= columns.len() {
                    return Err(RecordKernelError::Column {
                        column,
                        columns: columns.len(),
                    });
                }
            }
        }
        let degrees: Vec<usize> = (0..rounds)
            .map(|round| {
                terms
                    .iter()
                    .map(|term| {
                        term.factors
                            .iter()
                            .filter(|&&column| columns[column].variables[round])
                            .count()
                    })
                    .max()
                    .unwrap_or(0)
                    .max(1)
            })
            .collect();
        Ok(Self {
            rounds,
            columns: columns.into_iter().map(|table| table.values).collect(),
            terms,
            emitted: 0,
            bound: 0,
            degrees,
            shared: None,
            initial_claim: None,
            first: None,
        })
    }

    /// Compact shared columns use their actual variable domains. The table
    /// representation, rather than a repeated full-domain scan, enforces each
    /// column's excluded-coordinate contract.
    pub fn from_shared(
        rounds: usize,
        columns: Vec<SharedColumnTable>,
        terms: Vec<ProductTerm>,
    ) -> Result<Self, RecordKernelError> {
        let size = 1usize
            .checked_shl(rounds as u32)
            .filter(|_| rounds < usize::BITS as usize)
            .ok_or(RecordKernelError::Rounds { rounds })?;
        for (index, column) in columns.iter().enumerate() {
            if column.variables.len() != rounds {
                return Err(RecordKernelError::Variables {
                    column: index,
                    expected: rounds,
                    actual: column.variables.len(),
                });
            }
            let variables = column.variables.iter().filter(|&&varies| varies).count();
            let actual = column.table.variables()?;
            if actual != variables {
                return Err(RecordKernelError::SharedVariables {
                    expected: variables,
                    actual,
                });
            }
        }
        for term in &terms {
            for &column in &term.factors {
                if column >= columns.len() {
                    return Err(RecordKernelError::Column {
                        column,
                        columns: columns.len(),
                    });
                }
            }
        }
        let weight = columns.iter().enumerate().find_map(|(index, column)| {
            (column.common_weight
                && column.variables.iter().all(|&varies| varies)
                && terms.iter().all(|term| {
                    term.factors
                        .iter()
                        .filter(|&&factor| factor == index)
                        .count()
                        == 1
                }))
            .then_some(index)
        });
        let degrees: Vec<usize> = (0..rounds)
            .map(|round| {
                terms
                    .iter()
                    .map(|term| {
                        term.factors
                            .iter()
                            .filter(|&&column| columns[column].variables[round])
                            .count()
                    })
                    .max()
                    .unwrap_or(0)
                    .max(1)
            })
            .collect();
        let columns = columns
            .into_iter()
            .map(|column| {
                Ok(ActiveSharedColumn {
                    values: column.table.level(0)?,
                    table: column.table,
                    variables: column.variables,
                })
            })
            .collect::<Result<_, RecordKernelError>>()?;
        let shared = SharedColumns { columns, weight };
        #[cfg(debug_assertions)]
        let checked_input = shared.initial_sum(&terms, size)?;
        let terms = terms
            .into_iter()
            .filter(|term| {
                !term
                    .factors
                    .iter()
                    .any(|&column| shared.columns[column].values.is_zero())
            })
            .collect::<Vec<_>>();
        let first = if rounds == 0 {
            None
        } else {
            Some(shared.coefficients(0, &terms, degrees[0] + 1, size / 2)?)
        };
        let initial_claim = if let Some(coefficients) = &first {
            coefficients.iter().skip(1).copied().sum()
        } else {
            shared.initial_sum(&terms, size)?
        };
        #[cfg(debug_assertions)]
        debug_assert_eq!(initial_claim, checked_input);
        Ok(Self {
            rounds,
            columns: Vec::new(),
            terms,
            emitted: 0,
            bound: 0,
            degrees,
            shared: Some(shared),
            initial_claim: Some(initial_claim),
            first,
        })
    }

    fn term_support_bound(&self, term: &ProductTerm, size: usize) -> usize {
        term.factors
            .iter()
            .map(|&column| self.columns[column].0.support_bound)
            .min()
            .unwrap_or(size)
    }

    fn active_prefix(&self, size: usize) -> usize {
        let driver = self
            .columns
            .iter()
            .enumerate()
            .max_by_key(|(_, column)| column.prefix_len())
            .map(|(index, _)| index);
        let prefix = self
            .columns
            .iter()
            .enumerate()
            .filter(|&(index, _)| Some(index) != driver)
            .map(|(_, column)| column.prefix_len())
            .max()
            .unwrap_or(0);
        // Only the driver can vary past this prefix. Substitute the other exact
        // tails and omit the region only if every driver-power coefficient vanishes.
        let mut coefficients = vec![ZERO];
        for term in &self.terms {
            let mut power = 0;
            let mut coefficient = term.coefficient;
            for &column in &term.factors {
                if Some(column) == driver {
                    power += 1;
                } else {
                    coefficient *= self.columns[column].0.tail;
                }
            }
            coefficients.resize(coefficients.len().max(power + 1), ZERO);
            coefficients[power] += coefficient;
        }
        if coefficients.iter().all(|&coefficient| coefficient == ZERO) {
            prefix
        } else {
            size
        }
    }

    /// The columns in product-factor order. A scoped view lists only its
    /// remaining coordinates after an already-applied bind.
    pub fn device_columns(&self) -> impl Iterator<Item = RecordColumnSpec<'_>> {
        let full = self
            .columns
            .iter()
            .map(|column| RecordColumnSpec::Full(column.device_view()));
        let scoped = self
            .shared
            .iter()
            .flat_map(|shared| &shared.columns)
            .map(|column| RecordColumnSpec::Scoped {
                level: SharedLevelView::new(&column.values),
                variables: &column.variables[self.bound..],
            });
        full.chain(scoped)
    }

    pub fn device_terms(&self) -> &[ProductTerm] {
        &self.terms
    }

    /// The common equality column, when the compact engine uses one.
    pub fn device_weight(&self) -> Option<usize> {
        self.shared.as_ref().and_then(|shared| shared.weight)
    }

    /// The folds the next bind performs.
    pub fn pending_folds(&self) -> PendingFolds<'_> {
        if self.bound == self.rounds {
            return PendingFolds::default();
        }
        match &self.shared {
            Some(shared) => PendingFolds {
                columns: Vec::new(),
                shared: shared.pending(self.bound),
            },
            None => PendingFolds {
                columns: self.columns.iter().collect(),
                shared: Vec::new(),
            },
        }
    }

    pub fn initial_sum(&self) -> F128 {
        if let Some(claim) = self.initial_claim {
            return claim;
        }
        let size = 1usize << (self.rounds - self.bound);
        let active = self.active_prefix(size);
        self.terms
            .par_iter()
            .flat_map(|term| {
                let rows = self.term_support_bound(term, size).min(active);
                (0..rows.div_ceil(256)).into_par_iter().map(move |chunk| {
                    (chunk * 256..((chunk + 1) * 256).min(rows))
                        .map(|row| {
                            term.factors
                                .iter()
                                .fold(term.coefficient, |value, &column| {
                                    value * self.columns[column].value(row)
                                })
                        })
                        .sum::<F128>()
                })
            })
            .sum()
    }

    pub fn endpoint(&self) -> Result<Vec<F128>, RecordKernelError> {
        if self.bound != self.rounds {
            return Err(RecordKernelError::Unfinished {
                remaining: self.rounds - self.bound,
            });
        }
        if let Some(shared) = &self.shared {
            return shared.endpoint(self.bound);
        }
        Ok(self.columns.iter().map(|table| table.value(0)).collect())
    }

    fn bind(&mut self, challenge: F128) -> Result<(), SumcheckError<F128>> {
        if let Some(shared) = &mut self.shared {
            shared
                .bind(self.bound, challenge)
                .map_err(SumcheckError::backend)?;
            self.bound += 1;
            return Ok(());
        }
        if 1usize << (self.rounds - self.bound) <= 2 * SERIAL_ROWS {
            for table in &mut self.columns {
                *table = table.successor(challenge);
            }
        } else {
            self.columns
                .par_iter_mut()
                .for_each(|table| *table = table.successor(challenge));
        }
        self.bound += 1;
        Ok(())
    }

    fn sequence_error(&self, requested: usize) -> SumcheckError<F128> {
        SumcheckError::backend(RecordKernelError::Sequence {
            emitted: self.emitted,
            bound: self.bound,
            requested,
        })
    }
}

impl ProveRounds<F128> for RecordKernel {
    fn num_rounds(&self) -> usize {
        self.rounds
    }

    fn prove_round(
        &mut self,
        bind: Option<F128>,
        round: usize,
        previous_claim: F128,
    ) -> Result<UnivariatePoly<F128>, SumcheckError<F128>> {
        if round != self.emitted
            || round >= self.rounds
            || bind.is_some() != (round > 0)
            || self.bound != round.saturating_sub(1)
        {
            return Err(self.sequence_error(round));
        }
        if let Some(challenge) = bind {
            self.bind(challenge)?;
        }
        let width = self.degrees[round] + 1;
        let size = 1usize << (self.rounds - self.bound);
        // Scratch is local to a term's row chunk; no allocation occurs per factor.
        let mut coefficients = if let Some(first) = self.first.take() {
            first
        } else if let Some(shared) = &self.shared {
            shared
                .coefficients(self.bound, &self.terms, width, size / 2)
                .map_err(SumcheckError::backend)?
        } else {
            let kernel = &*self;
            let active = kernel.active_prefix(size);
            let rows: Vec<usize> = (kernel.terms.iter())
                .map(|term| {
                    kernel
                        .term_support_bound(term, size)
                        .min(active)
                        .div_ceil(2)
                })
                .collect();
            let chunk_sum = |term: &ProductTerm, rows: usize, chunk: usize| {
                let mut total = vec![ZERO; width];
                let mut product = vec![ZERO; width];
                for row in chunk * 256..((chunk + 1) * 256).min(rows) {
                    product.fill(ZERO);
                    product[0] = term.coefficient;
                    for (factor, &column) in term.factors.iter().enumerate() {
                        let table = &kernel.columns[column];
                        let a = table.value(2 * row);
                        let b = a + table.value(2 * row + 1);
                        for degree in (0..=(factor + 1).min(width - 1)).rev() {
                            product[degree] = a * product[degree]
                                + if degree == 0 {
                                    ZERO
                                } else {
                                    b * product[degree - 1]
                                };
                        }
                    }
                    for (sum, &value) in total.iter_mut().zip(&product) {
                        *sum += value;
                    }
                }
                total
            };
            let chunk_sum = &chunk_sum;
            let add = |mut left: Vec<F128>, right: Vec<F128>| {
                for (left, right) in left.iter_mut().zip(right) {
                    *left += right;
                }
                left
            };
            if rows.iter().sum::<usize>() <= SERIAL_ROWS {
                (kernel.terms.iter().zip(&rows))
                    .flat_map(|(term, &rows)| {
                        (0..rows.div_ceil(256)).map(move |chunk| chunk_sum(term, rows, chunk))
                    })
                    .fold(vec![ZERO; width], add)
            } else {
                (kernel.terms.par_iter().zip(&rows))
                    .flat_map(|(term, &rows)| {
                        (0..rows.div_ceil(256))
                            .into_par_iter()
                            .map(move |chunk| chunk_sum(term, rows, chunk))
                    })
                    .reduce(|| vec![ZERO; width], add)
            }
        };
        let actual: F128 = coefficients.iter().skip(1).copied().sum();
        if actual != previous_claim {
            return Err(SumcheckError::RoundCheckFailed {
                round,
                expected: previous_claim,
                actual,
            });
        }
        self.emitted += 1;
        while coefficients.len() > 2 && coefficients.last() == Some(&ZERO) {
            let _ = coefficients.pop();
        }
        Ok(UnivariatePoly::new(coefficients))
    }

    fn finish_rounds(&mut self, bind: F128) -> Result<(), SumcheckError<F128>> {
        if self.rounds == 0 || self.emitted != self.rounds || self.bound + 1 != self.rounds {
            return Err(self.sequence_error(self.rounds));
        }
        self.bind(bind)?;
        Ok(())
    }
}

#[cfg(test)]
mod tests;
