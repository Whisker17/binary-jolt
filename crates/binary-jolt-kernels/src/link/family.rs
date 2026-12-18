//! One family of record relations over shared tables. Each table lives in
//! the family's own variables, lanes then records, so a table several
//! members read is stored and folded once, and one pass per round serves
//! every member.
//!
//! Members end on the family's last variable and start at their own offset;
//! one starts at variable 0.
//! A table is a product of factors over disjoint variables; an equality
//! splits into two halves, so its lookups cost one multiply and its storage
//! is two square roots of the cube. Tables may share a factor, such as the
//! high half of the equalities at one record point; it is stored and folded
//! once.
//!
//! Past the family's live records a record table repeats one tail row, so
//! it stores only the live rows and the tail. Folding keeps the tail
//! constant, and a round visits only the rows below the live boundary: a
//! product with a factor whose tail is zero vanishes past it, and a product
//! with exactly one record-varying table adds that table's sum past the
//! boundary, its total less its sum below. The total is the product of its
//! factors' sums, which each fold keeps. A family with any other product
//! stores its tables whole.

use super::fused::{multiply, Plan, RecordProductNode, Values};
use super::prefix::fold_pair;
use super::{ProductTerm, RecordKernelError, SERIAL_ROWS, ZERO};
use jolt_field::{Accumulator, F128Accumulator, F128};
use jolt_poly::UnivariatePoly;
use jolt_sumcheck::{ProveRounds, RoundGroupKey, SumcheckError};
use jolt_utils::unsafe_allocate_zero_vec;
use rayon::prelude::*;
use std::collections::BTreeMap;
use std::ops::Range;
use std::sync::{Arc, Mutex, MutexGuard};

const ROWS_PER_TASK: usize = 256;

/// Values over the family variables `low` then `high`, low variables in the
/// low index bits. `low` ends before `high` starts; either may be empty.
pub struct FamilyFactor {
    pub low: Range<usize>,
    pub high: Range<usize>,
    pub values: Vec<F128>,
    /// Empty for a factor stored whole. Otherwise `high` is the family's
    /// records, `values` holds the rows of the live records and every later
    /// record repeats `tail`, one value per point of `low`.
    pub tail: Vec<F128>,
}

/// A family's variables, lanes `0..lanes` then records, and its live
/// boundary: the records at and past `live` repeat each table's tail.
#[derive(Clone, Copy)]
pub struct FamilyShape {
    pub lanes: usize,
    pub records: usize,
    pub live: usize,
}

/// Where a factor's index bits sit in a row over the variables from `round`.
#[derive(Clone, Copy)]
struct Window {
    low_shift: usize,
    low_mask: usize,
    low_width: usize,
    high_shift: usize,
    high_mask: usize,
}

impl Window {
    fn index(self, row: usize) -> usize {
        ((row >> self.low_shift) & self.low_mask)
            | (((row >> self.high_shift) & self.high_mask) << self.low_width)
    }
}

impl FamilyFactor {
    /// The value at `index` of the factor's unbound variables.
    pub fn at(&self, index: usize) -> F128 {
        match self.values.get(index) {
            Some(&value) => value,
            None => (self.tail.get(index % self.tail.len().max(1)).copied()).unwrap_or(ZERO),
        }
    }

    fn depends(&self, variable: usize) -> bool {
        self.low.contains(&variable) || self.high.contains(&variable)
    }

    fn width(&self) -> usize {
        self.low.len() + self.high.len()
    }

    /// The number of the factor's variables at or after `round`.
    fn remaining(&self, round: usize) -> usize {
        [&self.low, &self.high]
            .into_iter()
            .map(|range| range.end.saturating_sub(range.start.max(round)))
            .sum()
    }

    /// Whether a variable in `bound..round` is still free in this factor.
    fn pending(&self, bound: usize, round: usize) -> bool {
        [&self.low, &self.high]
            .into_iter()
            .any(|range| range.start.max(bound) < range.end.min(round))
    }

    fn window(&self, round: usize) -> Window {
        let part = |range: &Range<usize>| {
            let start = range.start.max(round);
            let width = range.end.saturating_sub(start);
            (start - round, (1usize << width) - 1, width)
        };
        let (low_shift, low_mask, low_width) = part(&self.low);
        let (high_shift, high_mask, _) = part(&self.high);
        Window {
            low_shift,
            low_mask,
            low_width,
            high_shift,
            high_mask,
        }
    }

    /// Binds the factor's lowest free variable and, when given `masses`,
    /// sets it to the sums of the folded values at even and at odd indices.
    /// A tail over lanes folds with the rows; once the lanes are bound the
    /// tail is constant, and only the last live row pairs with it.
    fn fold(&mut self, challenge: F128, masses: Option<&mut [F128; 2]>) {
        let values = &self.values;
        let tail = self.tail.first().copied().unwrap_or(ZERO);
        let at = |pair: usize| {
            let high = values.get(2 * pair + 1).copied().unwrap_or(tail);
            fold_pair([values[2 * pair], high], challenge)
        };
        let summed = masses.is_some();
        let fold = |start: usize, out: &mut [F128]| {
            let mut sums = [ZERO; 2];
            if summed {
                for (pair, cell) in (start..).zip(out) {
                    *cell = at(pair);
                    sums[pair & 1] += *cell;
                }
            } else {
                for (pair, cell) in (start..).zip(out) {
                    *cell = at(pair);
                }
            }
            sums
        };
        let pairs = values.len().div_ceil(2);
        let mut folded = unsafe_allocate_zero_vec(pairs);
        let sums = if pairs <= SERIAL_ROWS {
            fold(0, &mut folded)
        } else {
            (folded.par_chunks_mut(SERIAL_ROWS).enumerate())
                .map(|(chunk, out)| fold(chunk * SERIAL_ROWS, out))
                .reduce(|| [ZERO; 2], add_pairs)
        };
        self.values = folded;
        if self.tail.len() > 1 {
            self.tail = (self.tail.as_chunks::<2>().0.iter())
                .map(|&pair| fold_pair(pair, challenge))
                .collect();
        }
        if let Some(masses) = masses {
            *masses = sums;
        }
    }

    /// The sums of the values at even and at odd indices.
    fn masses(&self) -> [F128; 2] {
        let sum = |start: usize, values: &[F128]| {
            let mut masses = [ZERO; 2];
            for (index, &value) in (start..).zip(values) {
                masses[index & 1] += value;
            }
            masses
        };
        if self.values.len() <= SERIAL_ROWS {
            sum(0, &self.values)
        } else {
            (self.values.par_chunks(SERIAL_ROWS).enumerate())
                .map(|(chunk, values)| sum(chunk * SERIAL_ROWS, values))
                .reduce(|| [ZERO; 2], add_pairs)
        }
    }
}

fn add_pairs([a, b]: [F128; 2], [c, d]: [F128; 2]) -> [F128; 2] {
    [a + c, b + d]
}

/// A member: the family variable of its first round (the family's variable
/// count for a member without rounds), the table each of its columns reads,
/// and its products over those columns.
pub struct FamilyMember {
    pub offset: usize,
    pub columns: Vec<usize>,
    pub terms: Vec<ProductTerm>,
}

struct Member {
    offset: usize,
    columns: Vec<usize>,
    /// `(coefficient, plan node)` per distinct coefficient.
    sums: Vec<(F128, usize)>,
    width: usize,
    /// The record-varying table of each product that does not vanish past
    /// the live boundary.
    varying: Vec<usize>,
}

struct Group {
    variables: usize,
    lanes: usize,
    /// The live boundary in the records not yet bound.
    live: usize,
    factors: Vec<FamilyFactor>,
    /// Each table's factors, over disjoint variables.
    tables: Vec<Vec<usize>>,
    /// For each factor of a record-varying table, the sums of its values at
    /// even and at odd indices.
    masses: Vec<Option<[F128; 2]>>,
    plan: Plan,
    members: Vec<Member>,
    bound: usize,
    challenges: Vec<F128>,
    /// The round of `cached` and each member's polynomial there.
    round: usize,
    cached: Vec<Option<Vec<F128>>>,
}

impl Group {
    fn factors(&self, table: usize) -> impl Iterator<Item = &FamilyFactor> {
        self.tables[table]
            .iter()
            .map(|&factor| &self.factors[factor])
    }

    fn ready(&self, member: &Member, round: usize) -> bool {
        member.offset <= round
            && round < self.variables
            && (member.columns.iter())
                .flat_map(|&table| self.factors(table))
                .all(|factor| !factor.pending(self.bound, round))
    }

    fn bind(&mut self, variable: usize, challenge: F128) -> Result<(), RecordKernelError> {
        if variable < self.bound {
            return match self.challenges.get(variable) {
                Some(&bound) if bound == challenge => Ok(()),
                _ => Err(RecordKernelError::SharedChallenge {
                    coordinate: variable,
                }),
            };
        }
        if variable != self.bound || variable >= self.variables {
            return Err(RecordKernelError::SharedChallenge {
                coordinate: variable,
            });
        }
        let _span = tracing::info_span!("mext.link.family.bind").entered();
        let factors = (self.factors.iter_mut().zip(&mut self.masses))
            .filter(|(factor, _)| factor.depends(variable));
        (factors.collect::<Vec<_>>().into_par_iter())
            .for_each(|(factor, masses)| factor.fold(challenge, masses.as_mut()));
        if variable >= self.lanes {
            self.live = self.live.div_ceil(2);
        }
        self.bound += 1;
        self.challenges.push(challenge);
        Ok(())
    }

    /// The polynomial of `member` in variable `round`. One pass computes it
    /// for every member that round admits and has not cached.
    fn polynomial(&mut self, member: usize, round: usize) -> Result<&[F128], RecordKernelError> {
        if self.round != round {
            self.round = round;
            self.cached.iter_mut().for_each(|cached| *cached = None);
        }
        if self.cached[member].is_none() {
            if !self.ready(&self.members[member], round) {
                return Err(RecordKernelError::Unfinished {
                    remaining: self.variables - self.bound,
                });
            }
            let pending: Vec<_> = (0..self.members.len())
                .filter(|&index| {
                    self.cached[index].is_none() && self.ready(&self.members[index], round)
                })
                .collect();
            let polynomials = self.pass(round, &pending)?;
            for (index, polynomial) in pending.into_iter().zip(polynomials) {
                self.cached[index] = Some(polynomial);
            }
        }
        self.cached[member]
            .as_deref()
            .ok_or(RecordKernelError::SharedState)
    }

    fn pass(&self, round: usize, members: &[usize]) -> Result<Vec<Vec<F128>>, RecordKernelError> {
        let _span = tracing::info_span!("mext.link.family.round").entered();
        let members: Vec<_> = members.iter().map(|&index| &self.members[index]).collect();
        let sorted = |items: &mut Vec<usize>| {
            items.sort_unstable();
            items.dedup();
        };
        let mut targets: Vec<_> = (members.iter())
            .flat_map(|member| member.sums.iter().map(|&(_, node)| node))
            .collect();
        sorted(&mut targets);
        let mut varying: Vec<_> = (members.iter())
            .flat_map(|member| member.varying.iter().copied())
            .collect();
        sorted(&mut varying);
        if !varying.is_empty() && round < self.lanes {
            return Err(RecordKernelError::SharedState);
        }
        let needed = self.plan.needed(targets.iter().copied());
        let width = members.iter().map(|member| member.width).max().unwrap_or(2);
        let windows: Vec<Vec<(&FamilyFactor, Window, bool)>> = (0..self.tables.len())
            .map(|table| {
                if !needed[table] {
                    return Vec::new();
                }
                (self.factors(table))
                    .map(|factor| (factor, factor.window(round), factor.depends(round)))
                    .collect()
            })
            .collect();
        let column = |table: usize, row: usize| {
            let mut pair = [F128::from_raw(1); 2];
            for &(factor, window, depends) in &windows[table] {
                let low = factor.at(window.index(2 * row));
                let high = if depends {
                    factor.at(window.index(2 * row + 1))
                } else {
                    low
                };
                pair = [multiply(pair[0], low), multiply(pair[1], high)];
            }
            pair
        };
        let total = 1usize << (self.variables - round - 1);
        let live_rows = self.live << self.lanes.saturating_sub(round);
        let pairs = live_rows.div_ceil(2).min(total);
        let outputs = targets.len() + varying.len();
        let task = |rows: Range<usize>, values: &mut Values| {
            let mut sums = vec![vec![F128Accumulator::default(); width]; outputs];
            for row in rows {
                self.plan
                    .evaluate(values, Some(&needed), |table| column(table, row));
                for (sum, &target) in sums.iter_mut().zip(&targets) {
                    for (sum, &value) in sum.iter_mut().zip(values.get(target)) {
                        sum.add(value);
                    }
                }
                for (sum, &table) in sums[targets.len()..].iter_mut().zip(&varying) {
                    for (sum, value) in sum.iter_mut().zip(column(table, row)) {
                        sum.add(value);
                    }
                }
            }
            (sums.into_iter())
                .map(|sum| sum.into_iter().map(Accumulator::reduce).collect())
                .collect::<Vec<Vec<F128>>>()
        };
        let scratch = || self.plan.values();
        let add = |mut left: Vec<Vec<F128>>, right: Vec<Vec<F128>>| {
            for (left, right) in left.iter_mut().zip(right) {
                for (left, right) in left.iter_mut().zip(right) {
                    *left += right;
                }
            }
            left
        };
        let mut sums = if pairs <= SERIAL_ROWS {
            task(0..pairs, &mut scratch())
        } else {
            (0..pairs.div_ceil(ROWS_PER_TASK))
                .into_par_iter()
                .map_init(scratch, |values, chunk| {
                    let start = chunk * ROWS_PER_TASK;
                    task(start..(start + ROWS_PER_TASK).min(pairs), values)
                })
                .reduce(|| vec![vec![ZERO; width]; outputs], add)
        };
        let below = sums.split_off(targets.len());
        if !varying.is_empty() && pairs < total {
            // Past the boundary a varying table sums to its total less its
            // rows below; every other table is its constant tail.
            let past = (varying.iter().zip(&below))
                .map(|(&table, below)| {
                    let mut totals = [F128::from_raw(1); 2];
                    let mut free = self.variables - round - 1;
                    for &factor in &self.tables[table] {
                        let [even, odd] =
                            self.masses[factor].ok_or(RecordKernelError::SharedState)?;
                        let factor = &self.factors[factor];
                        let [zero, one] = if factor.depends(round) {
                            [even, odd]
                        } else {
                            [even + odd; 2]
                        };
                        totals = [multiply(totals[0], zero), multiply(totals[1], one)];
                        free -= factor.remaining(round) - usize::from(factor.depends(round));
                    }
                    if free > 0 {
                        totals = [ZERO; 2];
                    }
                    let at = |bit: usize| below.get(bit).copied().unwrap_or(ZERO);
                    Ok([totals[0] + at(0), totals[1] + at(1)])
                })
                .collect::<Result<Vec<_>, RecordKernelError>>()?;
            let mut values = scratch();
            self.plan.evaluate(&mut values, Some(&needed), |table| {
                if let Ok(index) = varying.binary_search(&table) {
                    past[index]
                } else {
                    let value = (self.factors(table)).fold(F128::from_raw(1), |value, factor| {
                        let tail = factor.tail.first().copied();
                        multiply(value, tail.unwrap_or_else(|| factor.at(0)))
                    });
                    [value, value]
                }
            });
            for (sum, &target) in sums.iter_mut().zip(&targets) {
                for (sum, &value) in sum.iter_mut().zip(values.get(target)) {
                    *sum += value;
                }
            }
        }
        let sum_of: BTreeMap<usize, &Vec<F128>> = targets.iter().copied().zip(&sums).collect();
        Ok((members.iter())
            .map(|member| {
                let mut total = vec![ZERO; member.width];
                for &(coefficient, node) in &member.sums {
                    for (total, &value) in total.iter_mut().zip(sum_of[&node].iter()) {
                        *total += multiply(coefficient, value);
                    }
                }
                while total.len() > 2 && total.last() == Some(&ZERO) {
                    let _ = total.pop();
                }
                total
            })
            .collect())
    }

    /// The value of `table` once all of its variables are bound.
    fn folded(&self, table: usize) -> F128 {
        (self.factors(table)).fold(F128::from_raw(1), |value, factor| {
            multiply(value, factor.at(0))
        })
    }

    fn table_value(&self, table: usize) -> Result<F128, RecordKernelError> {
        if self.bound != self.variables {
            return Err(RecordKernelError::Unfinished {
                remaining: self.variables - self.bound,
            });
        }
        if table >= self.tables.len() {
            return Err(RecordKernelError::SharedState);
        }
        Ok(self.folded(table))
    }

    /// A member without rounds: its products at the bound point, once every
    /// variable its tables read is bound.
    fn value(&self, member: usize) -> Result<F128, RecordKernelError> {
        let member = &self.members[member];
        if (member.columns.iter())
            .flat_map(|&table| self.factors(table))
            .any(|factor| factor.pending(self.bound, self.variables))
        {
            return Err(RecordKernelError::Unfinished {
                remaining: self.variables - self.bound,
            });
        }
        let needed = self.plan.needed(member.sums.iter().map(|&(_, node)| node));
        let mut values = self.plan.values();
        self.plan.evaluate(&mut values, Some(&needed), |table| {
            let value = self.folded(table);
            [value, value]
        });
        Ok((member.sums.iter())
            .map(|&(coefficient, node)| {
                multiply(
                    coefficient,
                    values.get(node).first().copied().unwrap_or(ZERO),
                )
            })
            .sum())
    }
}

fn lock(group: &Mutex<Group>) -> Result<MutexGuard<'_, Group>, RecordKernelError> {
    group.lock().map_err(|_| RecordKernelError::SharedState)
}

/// One member's view of its family's shared tables. Views of one family must
/// be driven serially, in global round order; each round's pass parallelizes
/// rows internally. A view binds the family variable before each of its
/// rounds and the last one in `finish_rounds`: the first view to reach a
/// variable folds the tables, and later views only check their challenge.
/// Some member starts at variable 0, so every variable has a view that
/// binds it.
pub struct FamilyKernel {
    group: Arc<Mutex<Group>>,
    key: RoundGroupKey,
    member: usize,
    offset: usize,
    emitted: usize,
    bound: usize,
    rounds: usize,
}

/// The shared factor bank and one member's projection into it.
pub struct FamilyKernelSpec<'a> {
    pub identity: &'a RoundGroupKey,
    pub shape: FamilyShape,
    pub factors: &'a [FamilyFactor],
    pub tables: &'a [Vec<usize>],
    pub nodes: &'a [RecordProductNode],
    pub offset: usize,
    pub columns: &'a [usize],
    /// Constant coefficient and plan node.
    pub terms: &'a [(F128, usize)],
}

impl FamilyKernel {
    /// Inspects this member before any view binds the family's factor bank.
    pub fn inspect_device<R>(
        &self,
        inspect: impl FnOnce(FamilyKernelSpec<'_>) -> R,
    ) -> Result<R, RecordKernelError> {
        let group = lock(&self.group)?;
        if group.bound != 0 {
            return Err(RecordKernelError::SharedState);
        }
        let member = &group.members[self.member];
        Ok(inspect(FamilyKernelSpec {
            identity: &self.key,
            shape: FamilyShape {
                lanes: group.lanes,
                records: group.variables - group.lanes,
                live: group.live,
            },
            factors: &group.factors,
            tables: &group.tables,
            nodes: group.plan.nodes(),
            offset: member.offset,
            columns: &member.columns,
            terms: &member.sums,
        }))
    }

    /// One view per member over the family's variables. Each table is the
    /// product of its `tables` entries in `factors`, over disjoint
    /// variables. A whole factor holds one value per point of its
    /// variables; a factor with a tail holds the live records' rows over the
    /// family's records.
    pub fn build(
        shape: FamilyShape,
        mut factors: Vec<FamilyFactor>,
        mut tables: Vec<Vec<usize>>,
        members: Vec<FamilyMember>,
    ) -> Result<Vec<Self>, RecordKernelError> {
        let FamilyShape {
            lanes,
            records,
            live,
        } = shape;
        let variables = (lanes.checked_add(records))
            .filter(|&variables| variables < 64)
            .ok_or(RecordKernelError::Rounds {
                rounds: lanes.saturating_add(records),
            })?;
        if live > 1 << records {
            return Err(RecordKernelError::Rounds { rounds: variables });
        }
        let record_range = lanes..variables;
        let mut used = Vec::with_capacity(factors.len());
        for (index, factor) in factors.iter().enumerate() {
            let inside = |range: &Range<usize>| range.start <= range.end && range.end <= variables;
            if !inside(&factor.low)
                || !inside(&factor.high)
                || (!factor.high.is_empty() && factor.low.end > factor.high.start)
            {
                return Err(RecordKernelError::Scope {
                    column: index,
                    variable: factor.low.end.max(factor.high.end),
                });
            }
            let tail = factor.tail.is_empty()
                || (factor.high == record_range
                    && factor.low.end <= lanes
                    && factor.tail.len() == 1 << factor.low.len());
            let size = if factor.tail.is_empty() {
                1usize << factor.width()
            } else {
                live << factor.low.len()
            };
            if !tail || factor.values.len() != size {
                return Err(RecordKernelError::Table {
                    column: index,
                    expected: size,
                    actual: factor.values.len(),
                });
            }
            let variables = factor.low.clone().chain(factor.high.clone());
            used.push(variables.fold(0u64, |used, variable| used | 1 << variable));
        }
        for (column, table) in tables.iter().enumerate() {
            let mut seen = 0u64;
            for &factor in table {
                let used = *used.get(factor).ok_or(RecordKernelError::Column {
                    column: factor,
                    columns: factors.len(),
                })?;
                if seen & used != 0 {
                    return Err(RecordKernelError::Scope {
                        column,
                        variable: (seen & used).trailing_zeros() as usize,
                    });
                }
                seen |= used;
            }
        }
        for member in &members {
            if member.offset > variables {
                return Err(RecordKernelError::Rounds { rounds: 0 });
            }
            let columns = member.columns.len();
            let mut reads = (member.columns.iter().map(|&table| (table, tables.len()))).chain(
                (member.terms.iter().flat_map(|term| &term.factors))
                    .map(|&column| (column, columns)),
            );
            if let Some((column, columns)) = reads.find(|&(column, columns)| column >= columns) {
                return Err(RecordKernelError::Column { column, columns });
            }
        }
        if variables > 0 && !members.is_empty() && members.iter().all(|member| member.offset > 0) {
            return Err(RecordKernelError::Schedule);
        }
        let mut lists: Vec<Vec<usize>> = (members.iter())
            .flat_map(|member| {
                member.terms.iter().map(|term| {
                    let mut factors: Vec<_> = (term.factors.iter())
                        .map(|&column| member.columns[column])
                        .collect();
                    factors.sort_unstable();
                    factors
                })
            })
            .collect();
        let vanishes: Vec<bool> = (tables.iter())
            .map(|table| {
                (table.iter().map(|&factor| &factors[factor])).any(|factor| {
                    !factor.tail.is_empty() && factor.tail.iter().all(|&value| value == ZERO)
                })
            })
            .collect();
        let varies: Vec<bool> = (tables.iter())
            .map(|table| {
                (table.iter().map(|&factor| &factors[factor])).any(|factor| {
                    factor.tail.is_empty() && record_range.clone().any(|v| factor.depends(v))
                })
            })
            .collect();
        // Each product past the boundary: zero, or its one varying table
        // when its member starts after the lanes. A product with no varying
        // table counts the boundary's rows through a table without factors,
        // one everywhere. Anything else is summed over whole tables.
        let count = tables.len();
        let mut counted = false;
        let mut whole = false;
        let mut varying = Vec::with_capacity(members.len());
        let mut lists_of = lists.iter_mut();
        for member in &members {
            let mut member_varying = Vec::new();
            for list in lists_of.by_ref().take(member.terms.len()) {
                if list.iter().any(|&table| vanishes[table]) {
                    continue;
                }
                let mut found = list.iter().copied().filter(|&table| varies[table]);
                match (found.next(), found.next()) {
                    (Some(table), None) if member.offset >= lanes => member_varying.push(table),
                    (None, _) if member.offset >= lanes => {
                        list.push(count);
                        member_varying.push(count);
                        counted = true;
                    }
                    _ => whole = true,
                }
            }
            member_varying.sort_unstable();
            member_varying.dedup();
            varying.push(member_varying);
        }
        if counted {
            tables.push(Vec::new());
        }
        let live = if whole {
            let _span = tracing::info_span!("mext.link.family.whole").entered();
            for factor in &mut factors {
                let tail = std::mem::take(&mut factor.tail);
                for _ in live..1 << records {
                    factor.values.extend_from_slice(&tail);
                }
            }
            varying.iter_mut().for_each(Vec::clear);
            1 << records
        } else {
            live
        };
        let mut plan = Plan::new(tables.len(), &lists);
        let mut lists = lists.into_iter();
        let mut grouped = Vec::with_capacity(members.len());
        for (member, varying) in members.iter().zip(varying) {
            let mut sums = BTreeMap::<u128, Vec<Vec<usize>>>::new();
            let mut width = 2;
            for term in &member.terms {
                let factors = lists.next().unwrap_or_default();
                width = width.max(factors.len() + 1);
                sums.entry(term.coefficient.to_raw())
                    .or_default()
                    .push(factors);
            }
            grouped.push(Member {
                offset: member.offset,
                columns: member.columns.clone(),
                sums: (sums.into_iter())
                    .map(|(coefficient, terms)| (F128::from_raw(coefficient), plan.sum(terms)))
                    .collect(),
                width,
                varying,
            });
        }
        let mut masses = vec![None; factors.len()];
        for member in &grouped {
            for &factor in member.varying.iter().flat_map(|&table| &tables[table]) {
                if masses[factor].is_none() {
                    masses[factor] = Some(factors[factor].masses());
                }
            }
        }
        let count = grouped.len();
        let group = Arc::new(Mutex::new(Group {
            variables,
            lanes,
            live,
            factors,
            tables,
            masses,
            plan,
            members: grouped,
            bound: 0,
            challenges: Vec::new(),
            round: usize::MAX,
            cached: vec![None; count],
        }));
        let key = RoundGroupKey::default();
        Ok((members.iter().enumerate())
            .map(|(member, FamilyMember { offset, .. })| Self {
                group: Arc::clone(&group),
                key: key.clone(),
                member,
                offset: *offset,
                emitted: 0,
                bound: 0,
                rounds: variables - offset,
            })
            .collect())
    }

    pub fn serial_group(/* hotpath-ok: one parallel pass */ &self) -> &RoundGroupKey {
        &self.key
    }

    /// The member's sum over its cube, before any of its rounds.
    pub fn initial_sum(&self) -> Result<F128, RecordKernelError> {
        let mut group = lock(&self.group)?;
        if self.rounds == 0 {
            return group.value(self.member);
        }
        let polynomial = group.polynomial(self.member, self.offset)?;
        Ok(polynomial.iter().skip(1).copied().sum())
    }

    /// The value of each member column at the family's endpoint.
    pub fn endpoint(&self) -> Result<Vec<F128>, RecordKernelError> {
        let group = lock(&self.group)?;
        let columns = &group.members[self.member].columns;
        columns
            .iter()
            .map(|&table| group.table_value(table))
            .collect()
    }

    /// The value of family table `table` at the endpoint.
    pub fn table_endpoint(&self, table: usize) -> Result<F128, RecordKernelError> {
        lock(&self.group)?.table_value(table)
    }

    /// The family challenges bound so far, lowest variable first.
    pub fn challenges(&self) -> Result<Vec<F128>, RecordKernelError> {
        Ok(lock(&self.group)?.challenges.clone())
    }

    fn sequence(&self, requested: usize) -> SumcheckError<F128> {
        SumcheckError::backend(RecordKernelError::Sequence {
            emitted: self.emitted,
            bound: self.bound,
            requested,
        })
    }
}

impl ProveRounds<F128> for FamilyKernel {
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
            return Err(self.sequence(round));
        }
        let mut group = lock(&self.group).map_err(SumcheckError::backend)?;
        if let Some(challenge) = bind {
            group
                .bind(self.offset + round - 1, challenge)
                .map_err(SumcheckError::backend)?;
            self.bound = round;
        }
        let coefficients = group
            .polynomial(self.member, self.offset + round)
            .map_err(SumcheckError::backend)?
            .to_vec();
        drop(group);
        let actual: F128 = coefficients.iter().skip(1).copied().sum();
        if actual != previous_claim {
            return Err(SumcheckError::RoundCheckFailed {
                round,
                expected: previous_claim,
                actual,
            });
        }
        self.emitted += 1;
        Ok(UnivariatePoly::new(coefficients))
    }

    fn finish_rounds(&mut self, bind: F128) -> Result<(), SumcheckError<F128>> {
        if self.emitted != self.rounds || self.bound + 1 != self.rounds {
            return Err(self.sequence(self.rounds));
        }
        let mut group = lock(&self.group).map_err(SumcheckError::backend)?;
        group
            .bind(self.offset + self.bound, bind)
            .map_err(SumcheckError::backend)?;
        self.bound += 1;
        Ok(())
    }
}

#[cfg(test)]
mod tests;
