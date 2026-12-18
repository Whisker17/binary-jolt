//! Shared coefficient-form rounds for all record relations of one family.
use super::{ProductTerm, RecordColumn, RecordKernelError, ZERO};
use crate::round::eq::{bind_eq, eq_round, split_eq};
use crate::round::RoundError;
use jolt_field::{Accumulator, F128Accumulator, F128};
use jolt_poly::{gruen_mul_linear, GruenSplitEqPolynomial, UnivariatePoly};
use jolt_sumcheck::{ProveRounds, RoundGroupKey, SumcheckError};
use rayon::prelude::*;
use std::cmp::Reverse;
use std::collections::{BTreeMap, BTreeSet};
use std::sync::{Arc, Mutex};

mod polynomial;
pub(super) use polynomial::multiply;
use polynomial::{product_into, product_many_into, trimmed};

/// A node of a shared coefficient evaluation plan. Inputs precede users.
pub enum RecordProductNode {
    Column(usize),
    Product(Vec<usize>),
    Product2(usize, usize),
    Sum(Vec<usize>),
}
/// A shared evaluation order for sums of column products: common factors
/// and repeated sub-products are computed once per row pair.
pub(super) struct Plan {
    nodes: Vec<RecordProductNode>,
    products: BTreeMap<Vec<usize>, usize>,
    common: Vec<Vec<usize>>,
    sums: BTreeMap<Vec<Vec<usize>>, usize>,
    /// The longest coefficient list a node can hold.
    stride: usize,
}

/// Every plan node's coefficients at one row pair, each in its own
/// `stride`-wide slot of one buffer.
pub(super) struct Values {
    stride: usize,
    data: Vec<F128>,
    lens: Vec<usize>,
}

impl Values {
    pub(super) fn get(&self, node: usize) -> &[F128] {
        let start = node * self.stride;
        &self.data[start..start + self.lens[node]]
    }
}

impl Plan {
    /// A plan over `columns` primitive columns whose products are `lists`
    /// (sorted factor lists); a part two products share becomes one node.
    pub(super) fn new(columns: usize, lists: &[Vec<usize>]) -> Self {
        let mut common = BTreeSet::new();
        let mut part = Vec::new();
        for (i, a) in lists.iter().enumerate() {
            for b in lists.iter().skip(i + 1) {
                intersect(a, b, &mut part);
                if part.len() > 1 && !common.contains(part.as_slice()) {
                    let _ = common.insert(part.clone());
                }
            }
        }
        let common = common.into_iter().collect();
        Self {
            nodes: (0..columns).map(RecordProductNode::Column).collect(),
            products: (0..columns).map(|i| (vec![i], i)).collect(),
            common,
            sums: BTreeMap::new(),
            stride: lists
                .iter()
                .map(|list| list.len() + 1)
                .max()
                .unwrap_or(2)
                .max(2),
        }
    }

    pub(super) fn nodes(&self) -> &[RecordProductNode] {
        &self.nodes
    }

    /// A buffer for `evaluate`.
    pub(super) fn values(&self) -> Values {
        Values {
            stride: self.stride,
            data: vec![ZERO; self.nodes.len() * self.stride],
            lens: vec![0; self.nodes.len()],
        }
    }

    /// Whether each node is one of `targets` or an input of a needed node.
    pub(super) fn needed(&self, targets: impl IntoIterator<Item = usize>) -> Vec<bool> {
        let mut needed = vec![false; self.nodes.len()];
        for target in targets {
            needed[target] = true;
        }
        for index in (0..self.nodes.len()).rev() {
            if !needed[index] {
                continue;
            }
            match &self.nodes[index] {
                RecordProductNode::Column(_) => {}
                RecordProductNode::Product2(a, b) => {
                    needed[*a] = true;
                    needed[*b] = true;
                }
                RecordProductNode::Product(inputs) | RecordProductNode::Sum(inputs) => {
                    for &input in inputs {
                        needed[input] = true;
                    }
                }
            }
        }
        needed
    }

    /// Each node's coefficients at one row pair, skipping nodes `needed`
    /// leaves out; `column` gives a column's values `[low, high]` there.
    pub(super) fn evaluate(
        &self,
        values: &mut Values,
        needed: Option<&[bool]>,
        mut column: impl FnMut(usize) -> [F128; 2],
    ) {
        let stride = values.stride;
        for (index, node) in self.nodes.iter().enumerate() {
            if needed.is_some_and(|needed| !needed[index]) {
                continue;
            }
            let (computed, remaining) = values.data.split_at_mut(index * stride);
            let out = &mut remaining[..stride];
            let lens = &values.lens;
            let input = |node: usize| &computed[node * stride..node * stride + lens[node]];
            let len = match node {
                RecordProductNode::Column(column_index) => {
                    let [low, high] = column(*column_index);
                    out[0] = low;
                    out[1] = low + high;
                    trimmed(out, 2)
                }
                RecordProductNode::Sum(inputs) => {
                    let len = inputs.iter().map(|&i| lens[i]).max().unwrap_or(1);
                    out[..len].fill(ZERO);
                    for &i in inputs {
                        for (a, &b) in out.iter_mut().zip(input(i)) {
                            *a += b;
                        }
                    }
                    trimmed(out, len)
                }
                RecordProductNode::Product2(a, b) => product_into(input(*a), input(*b), out),
                RecordProductNode::Product(inputs) => {
                    product_many_into(inputs.iter().map(|&i| input(i)), out)
                }
            };
            values.lens[index] = len;
        }
    }

    pub(super) fn sum(&mut self, mut terms: Vec<Vec<usize>>) -> usize {
        terms.sort();
        if terms.len() == 1 {
            return self.insert(&terms[0]);
        }
        if let Some(&node) = self.sums.get(&terms) {
            return node;
        }
        let mut common = terms.first().cloned().unwrap_or_default();
        let mut part = Vec::new();
        for term in terms.iter().skip(1) {
            intersect(&common, term, &mut part);
            std::mem::swap(&mut common, &mut part);
        }
        if !common.is_empty() {
            let rest = (terms.iter())
                .map(|term| difference(term, &common))
                .collect();
            let left = self.insert(&common);
            let right = self.sum(rest);
            let node = self.nodes.len();
            self.nodes.push(RecordProductNode::Product2(left, right));
            let _ = self.sums.insert(terms, node);
            return node;
        }
        let mut counts = BTreeMap::<usize, usize>::new();
        for term in &terms {
            for &factor in term {
                *counts.entry(factor).or_default() += 1;
            }
        }
        let best = counts
            .into_iter()
            .filter(|&(_, n)| n > 1)
            .max_by_key(|&(i, n)| (n, Reverse(i)));
        let inputs = if let Some((factor, _)) = best {
            let (mut yes, no): (Vec<_>, Vec<_>) = terms
                .iter()
                .cloned()
                .partition(|term| term.contains(&factor));
            for term in &mut yes {
                let at = term.iter().position(|&i| i == factor).unwrap_or(0);
                let _ = term.remove(at);
            }
            let sub = self.sum(yes);
            let node = self.nodes.len();
            self.nodes.push(RecordProductNode::Product2(factor, sub));
            if no.is_empty() {
                vec![node]
            } else {
                vec![node, self.sum(no)]
            }
        } else {
            terms.iter().map(|term| self.insert(term)).collect()
        };
        let node = self.nodes.len();
        self.nodes.push(RecordProductNode::Sum(inputs));
        let _ = self.sums.insert(terms, node);
        node
    }
    fn insert(&mut self, factors: &[usize]) -> usize {
        if let Some(&node) = self.products.get(factors) {
            return node;
        }
        let shared = (self.common.iter())
            .filter(|part| part.len() < factors.len() && contains(factors, part))
            .max_by_key(|part| part.len())
            .cloned();
        let inputs = if let Some(part) = shared {
            let rest = difference(factors, &part);
            vec![self.insert(&part), self.insert(&rest)]
        } else {
            factors.to_vec()
        };
        let index = self.nodes.len();
        self.nodes.push(match inputs.as_slice() {
            &[a, b] => RecordProductNode::Product2(a, b),
            _ => RecordProductNode::Product(inputs),
        });
        let _ = self.products.insert(factors.to_vec(), index);
        index
    }
}

/// The common part of sorted factor lists `a` and `b`, with multiplicity,
/// into `out`.
fn intersect(a: &[usize], b: &[usize], out: &mut Vec<usize>) {
    out.clear();
    let mut b = b.iter().peekable();
    for &factor in a {
        while b.next_if(|&&other| other < factor).is_some() {}
        if b.next_if_eq(&&factor).is_some() {
            out.push(factor);
        }
    }
}

/// Whether sorted `part` is a sub-multiset of sorted `factors`.
fn contains(factors: &[usize], part: &[usize]) -> bool {
    let mut factors = factors.iter().peekable();
    part.iter().all(|&factor| {
        while factors.next_if(|&&other| other < factor).is_some() {}
        factors.next_if_eq(&&factor).is_some()
    })
}

/// Sorted `factors` less sorted `part`, with multiplicity.
fn difference(factors: &[usize], part: &[usize]) -> Vec<usize> {
    let mut part = part.iter().peekable();
    (factors.iter().copied())
        .filter(|&factor| {
            while part.next_if(|&&other| other < factor).is_some() {}
            part.next_if_eq(&&factor).is_none()
        })
        .collect()
}

struct Group {
    columns: Vec<RecordColumn>,
    terms: Vec<Vec<(F128, usize, bool)>>,
    plan: Plan,
    widths: Vec<usize>,
    rounds: usize,
    bound: usize,
    challenges: Vec<F128>,
    coefficients: Option<Vec<Vec<F128>>>,
    initial_claims: Option<Vec<F128>>,
    equality: Option<GruenSplitEqPolynomial<F128>>,
    constant_eq: Option<F128>,
    device_weight: Option<(Vec<F128>, F128)>,
    baselines: Vec<F128>,
    #[cfg(debug_assertions)]
    checked_inputs: Vec<F128>,
}
impl Group {
    fn coefficients(&mut self) -> Result<&Vec<Vec<F128>>, RecordKernelError> {
        if self.coefficients.is_none() {
            let _span = tracing::info_span!("mext.link.record.coefficients").entered();
            let rows = 1usize << (self.rounds - self.bound);
            let weighted = self.equality.is_some() || self.constant_eq.is_some();
            let linear = self
                .equality
                .as_ref()
                .map(eq_round)
                .transpose()?
                .map(|round| round.linear_evals());
            let pairs = rows.div_ceil(2);
            let active = self
                .columns
                .iter()
                .enumerate()
                .filter(|(i, _)| !weighted || *i != 0)
                .map(|(_, column)| column.prefix_len())
                .max()
                .unwrap_or(0)
                .min(rows)
                .div_ceil(2);
            let width = self.widths.iter().copied().max().unwrap_or(1);
            let nodes = self.plan.nodes.len();
            let mut used = vec![[false; 2]; nodes];
            for &(.., node, weighted) in self.terms.iter().flatten() {
                used[node][usize::from(weighted)] = true;
            }
            let targets: Vec<_> = used
                .iter()
                .enumerate()
                .filter_map(|(i, flags)| (flags[0] || flags[1]).then_some(i))
                .collect();
            let mut sums = (0..active.div_ceil(256))
                .into_par_iter()
                .map_init(
                    || self.plan.values(),
                    |values, chunk| {
                        let mut sums = vec![vec![F128Accumulator::default(); width * 2]; nodes];
                        for row in chunk * 256..((chunk + 1) * 256).min(active) {
                            self.plan.evaluate(values, None, |column| {
                                if column == 0 && weighted {
                                    [ZERO; 2]
                                } else {
                                    let a = self.columns[column].value(2 * row);
                                    let b = if rows == 1 {
                                        a
                                    } else {
                                        self.columns[column].value(2 * row + 1)
                                    };
                                    [a, b]
                                }
                            });
                            let weight = self.equality.as_ref().map_or(F128::from_raw(1), |eq| {
                                let inner = eq.e_in_current();
                                multiply(
                                    inner[row % inner.len()],
                                    eq.e_out_current()[row / inner.len()],
                                )
                            });
                            for &index in &targets {
                                let sum = &mut sums[index];
                                let value = values.get(index);
                                if used[index][0] {
                                    for (sum, &value) in sum.iter_mut().take(width).zip(value) {
                                        sum.add(value);
                                    }
                                }
                                if used[index][1] {
                                    for (degree, (sum, &value)) in
                                        sum.iter_mut().skip(width).zip(value).enumerate()
                                    {
                                        let value = value
                                            + if degree == 0 {
                                                self.baselines[index]
                                            } else {
                                                ZERO
                                            };
                                        if weight == F128::from_raw(1) {
                                            sum.add(value);
                                        } else if value == F128::from_raw(1) {
                                            sum.add(weight);
                                        } else if weight != ZERO && value != ZERO {
                                            sum.fmadd(weight, value);
                                        }
                                    }
                                }
                            }
                        }
                        sums.into_iter()
                            .map(|row| row.into_iter().map(Accumulator::reduce).collect::<Vec<_>>())
                            .collect::<Vec<_>>()
                    },
                )
                .reduce(
                    || vec![vec![ZERO; width * 2]; nodes],
                    |mut a, b| {
                        for (a, b) in a.iter_mut().zip(b) {
                            for (a, b) in a.iter_mut().zip(b) {
                                *a += b;
                            }
                        }
                        a
                    },
                );
            if !(pairs - active).is_multiple_of(2) {
                for (sum, &baseline) in sums.iter_mut().zip(&self.baselines) {
                    sum[0] += baseline;
                }
            }
            self.coefficients = Some(
                self.terms
                    .iter()
                    .zip(&self.widths)
                    .map(|(terms, &own_width)| {
                        let mut total = vec![ZERO; own_width];
                        let mut weighted_sum = vec![ZERO; own_width.saturating_sub(1)];
                        let mut weighted = false;
                        for &(coefficient, node, is_weighted) in terms {
                            let (target, sums) = if is_weighted {
                                weighted = true;
                                (&mut weighted_sum, &sums[node][width..])
                            } else {
                                (&mut total, &sums[node][..width])
                            };
                            for (degree, (sum, &value)) in target.iter_mut().zip(sums).enumerate() {
                                let value = value
                                    + if is_weighted && degree == 0 {
                                        self.baselines[node]
                                    } else {
                                        ZERO
                                    };
                                *sum += multiply(coefficient, value);
                            }
                        }
                        if weighted {
                            let polynomial = if let Some(linear) = linear {
                                gruen_mul_linear(linear, &weighted_sum)
                                    .coefficients()
                                    .to_vec()
                            } else {
                                weighted_sum
                                    .into_iter()
                                    .map(|value| {
                                        multiply(
                                            self.constant_eq.unwrap_or(F128::from_raw(1)),
                                            value,
                                        )
                                    })
                                    .collect()
                            };
                            for (sum, value) in total.iter_mut().zip(polynomial) {
                                *sum += value;
                            }
                        }
                        total
                    })
                    .collect(),
            );
        }
        if self.bound == 0 && self.initial_claims.is_none() {
            self.initial_claims = self.coefficients.as_ref().map(|polynomials| {
                polynomials
                    .iter()
                    .map(|coefficients| {
                        if self.rounds == 0 {
                            coefficients[0]
                        } else {
                            coefficients.iter().skip(1).copied().sum()
                        }
                    })
                    .collect()
            });
        }
        self.coefficients
            .as_ref()
            .ok_or(RecordKernelError::SharedState)
    }
    fn bind(&mut self, r: F128) -> Result<(), RoundError> {
        let weighted = self.equality.is_some() || self.constant_eq.is_some();
        self.columns
            .par_iter_mut()
            .enumerate()
            .filter(|(i, _)| !weighted || *i != 0)
            .for_each(|(_, col)| *col = col.successor(r));
        if let Some(eq) = &mut self.equality {
            bind_eq(eq, r)?;
        }
        self.bound += 1;
        self.challenges.push(r);
        self.coefficients = None;
        Ok(())
    }
}

/// One member view; all views share products and primitive folds at each round.
pub struct FusedRecordKernel {
    group: Arc<Mutex<Group>>,
    key: RoundGroupKey,
    member: usize,
    emitted: usize,
    bound: usize,
    rounds: usize,
}
/// Columns and compiled products of a binary-record member.
pub struct FusedRecordSpec<'a> {
    pub identity: &'a RoundGroupKey,
    pub columns: &'a [RecordColumn],
    pub nodes: &'a [RecordProductNode],
    /// Constant coefficient, plan node and whether to multiply by equality.
    pub terms: &'a [(F128, usize, bool)],
    /// Low-variable-first equality point and its scale.
    pub weight: Option<(&'a [F128], F128)>,
}

impl FusedRecordKernel {
    /// Position in the shared record group, whose first member emits the endpoint.
    pub fn member_index(&self) -> usize {
        self.member
    }

    /// Inspects this member before the group binds, borrowing the shared bank.
    pub fn inspect_device<R>(
        &self,
        inspect: impl FnOnce(FusedRecordSpec<'_>) -> R,
    ) -> Result<R, RecordKernelError> {
        let group = self
            .group
            .lock()
            .map_err(|_| RecordKernelError::SharedState)?;
        if group.bound != 0 {
            return Err(RecordKernelError::SharedState);
        }
        Ok(inspect(FusedRecordSpec {
            identity: &self.key,
            columns: &group.columns,
            nodes: group.plan.nodes(),
            terms: &group.terms[self.member],
            weight: group
                .device_weight
                .as_ref()
                .map(|(point, scale)| (point.as_slice(), *scale)),
        }))
    }

    #[cfg(test)]
    fn new(
        rounds: usize,
        columns: Vec<RecordColumn>,
        terms: Vec<Vec<ProductTerm>>,
    ) -> Result<Vec<Self>, RecordKernelError> {
        Self::build(rounds, columns, terms, None)
    }
    pub fn with_eq(
        rounds: usize,
        columns: Vec<RecordColumn>,
        terms: Vec<Vec<ProductTerm>>,
        point: &[F128],
        scale: F128,
    ) -> Result<Vec<Self>, RecordKernelError> {
        if point.len() != rounds {
            return Err(RecordKernelError::Variables {
                column: 0,
                expected: rounds,
                actual: point.len(),
            });
        }
        Self::build(rounds, columns, terms, Some((point, scale)))
    }
    fn build(
        rounds: usize,
        columns: Vec<RecordColumn>,
        terms: Vec<Vec<ProductTerm>>,
        weight: Option<(&[F128], F128)>,
    ) -> Result<Vec<Self>, RecordKernelError> {
        let widths: Vec<_> = terms
            .iter()
            .map(|terms| {
                terms
                    .iter()
                    .map(|t| t.factors.len() + 1)
                    .max()
                    .unwrap_or(2)
                    .max(2)
            })
            .collect();
        let terms: Vec<Vec<_>> = terms
            .into_iter()
            .map(|terms| {
                terms
                    .into_iter()
                    .map(|mut term| {
                        let weighted = weight.is_some() && term.factors.contains(&0);
                        if weighted {
                            let count = term.factors.iter().filter(|&&i| i == 0).count();
                            if count != 1 {
                                return Err(RecordKernelError::WeightPower { count });
                            }
                            term.factors.retain(|&i| i != 0);
                        }
                        Ok((term, weighted))
                    })
                    .collect::<Result<_, _>>()
            })
            .collect::<Result<_, _>>()?;
        let len = 1usize
            .checked_shl(rounds as u32)
            .filter(|_| rounds < usize::BITS as usize)
            .ok_or(RecordKernelError::Rounds { rounds })?;
        for (column, values) in columns.iter().enumerate() {
            if values.0.logical_len != len {
                return Err(RecordKernelError::Table {
                    column,
                    expected: len,
                    actual: values.0.logical_len,
                });
            }
        }
        let mut lists = Vec::new();
        for (term, _) in terms.iter().flatten() {
            let mut factors = term.factors.clone();
            factors.sort_unstable();
            for &column in &factors {
                if column >= columns.len() {
                    return Err(RecordKernelError::Column {
                        column,
                        columns: columns.len(),
                    });
                }
            }
            lists.push(factors);
        }
        #[cfg(debug_assertions)]
        let checked_inputs = terms
            .iter()
            .map(|terms| {
                (0..len)
                    .map(|row| {
                        terms
                            .iter()
                            .map(|(term, weighted)| {
                                let eq = if *weighted {
                                    weight.map_or(F128::from_raw(1), |(point, scale)| {
                                        point.iter().enumerate().fold(scale, |v, (bit, &p)| {
                                            v * if row >> bit & 1 == 1 {
                                                p
                                            } else {
                                                F128::from_raw(1) + p
                                            }
                                        })
                                    })
                                } else {
                                    F128::from_raw(1)
                                };
                                term.factors
                                    .iter()
                                    .fold(term.coefficient * eq, |v, &column| {
                                        v * columns[column].value(row)
                                    })
                            })
                            .sum::<F128>()
                    })
                    .sum()
            })
            .collect();
        let mut plan = Plan::new(columns.len(), &lists);
        let terms: Vec<Vec<_>> = terms
            .into_iter()
            .map(|terms| {
                let mut grouped = BTreeMap::<(u128, bool), Vec<Vec<usize>>>::new();
                for (term, weighted) in terms {
                    let mut factors = term.factors;
                    factors.sort_unstable();
                    grouped
                        .entry((term.coefficient.to_raw(), weighted))
                        .or_default()
                        .push(factors);
                }
                grouped
                    .into_iter()
                    .map(|((coefficient, weighted), terms)| {
                        (F128::from_raw(coefficient), plan.sum(terms), weighted)
                    })
                    .collect()
            })
            .collect();
        let mut baselines = Vec::new();
        for node in &plan.nodes {
            let value = match node {
                RecordProductNode::Column(column) => columns[*column].0.tail,
                RecordProductNode::Sum(inputs) => inputs.iter().map(|&i| baselines[i]).sum(),
                RecordProductNode::Product2(a, b) => multiply(baselines[*a], baselines[*b]),
                RecordProductNode::Product(inputs) => inputs
                    .iter()
                    .fold(F128::from_raw(1), |p, &i| multiply(p, baselines[i])),
            };
            baselines.push(value);
        }
        let equality = match weight {
            Some((point, scale)) if !point.is_empty() => Some(
                split_eq(point, Some(scale)).map_err(|_| RecordKernelError::Rounds { rounds })?,
            ),
            _ => None,
        };
        let constant_eq = weight
            .filter(|(point, _)| point.is_empty())
            .map(|(_, scale)| scale);
        let count = terms.len();
        let group = Arc::new(Mutex::new(Group {
            columns,
            terms,
            plan,
            widths,
            rounds,
            bound: 0,
            challenges: Vec::new(),
            coefficients: None,
            initial_claims: None,
            equality,
            constant_eq,
            device_weight: weight.map(|(point, scale)| (point.to_vec(), scale)),
            baselines,
            #[cfg(debug_assertions)]
            checked_inputs,
        }));
        let key = RoundGroupKey::default();
        Ok((0..count)
            .map(|member| Self {
                group: Arc::clone(&group),
                key: key.clone(),
                member,
                emitted: 0,
                bound: 0,
                rounds,
            })
            .collect())
    }
    /// Views with this identity must be driven serially; their shared round
    /// computation parallelizes rows internally.
    pub fn serial_group(&self) -> &RoundGroupKey {
        &self.key
    }

    pub fn initial_sum(&self) -> Result<F128, RecordKernelError> {
        let mut group = self
            .group
            .lock()
            .map_err(|_| RecordKernelError::SharedState)?;
        if group.initial_claims.is_none() {
            let _ = group.coefficients()?;
        }
        let actual = group
            .initial_claims
            .as_ref()
            .and_then(|claims| claims.get(self.member))
            .copied()
            .ok_or(RecordKernelError::SharedState)?;
        #[cfg(debug_assertions)]
        debug_assert_eq!(actual, group.checked_inputs[self.member]);
        Ok(actual)
    }
    pub fn endpoint(&self) -> Result<Vec<F128>, RecordKernelError> {
        let group = self
            .group
            .lock()
            .map_err(|_| RecordKernelError::SharedState)?;
        if group.bound != group.rounds {
            return Err(RecordKernelError::Unfinished {
                remaining: group.rounds - group.bound,
            });
        }
        Ok(group
            .columns
            .iter()
            .enumerate()
            .map(|(i, col)| {
                if i == 0 {
                    group
                        .equality
                        .as_ref()
                        .map(|eq| eq.current_scalar())
                        .or(group.constant_eq)
                        .unwrap_or_else(|| col.value(0))
                } else {
                    col.value(0)
                }
            })
            .collect())
    }
}
impl ProveRounds<F128> for FusedRecordKernel {
    fn num_rounds(&self) -> usize {
        self.rounds
    }
    fn prove_round(
        &mut self,
        bind: Option<F128>,
        round: usize,
        previous_claim: F128,
    ) -> Result<UnivariatePoly<F128>, SumcheckError<F128>> {
        let mut group = self
            .group
            .lock()
            .map_err(|_| SumcheckError::backend(RecordKernelError::SharedState))?;
        if round != self.emitted
            || round >= group.rounds
            || bind.is_some() != (round > 0)
            || self.bound != round.saturating_sub(1)
        {
            return Err(SumcheckError::backend(RecordKernelError::Sequence {
                emitted: self.emitted,
                bound: self.bound,
                requested: round,
            }));
        }
        if let Some(r) = bind {
            if group.bound + 1 == round {
                group.bind(r)?;
            }
            if group.bound != round || group.challenges.get(round - 1) != Some(&r) {
                return Err(SumcheckError::backend(RecordKernelError::SharedChallenge {
                    coordinate: round - 1,
                }));
            }
            self.bound = round;
        }
        let coefficients =
            group.coefficients().map_err(SumcheckError::backend)?[self.member].clone();
        let actual = coefficients.iter().skip(1).copied().sum();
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
        let mut group = self
            .group
            .lock()
            .map_err(|_| SumcheckError::backend(RecordKernelError::SharedState))?;
        if self.emitted != group.rounds || self.bound + 1 != group.rounds {
            return Err(SumcheckError::backend(RecordKernelError::Sequence {
                emitted: self.emitted,
                bound: self.bound,
                requested: group.rounds,
            }));
        }
        if group.bound < group.rounds {
            group.bind(bind)?;
        }
        if group.challenges.last() != Some(&bind) {
            return Err(SumcheckError::backend(RecordKernelError::SharedChallenge {
                coordinate: self.bound,
            }));
        }
        self.bound += 1;
        Ok(())
    }
}

#[cfg(test)]
mod tests;
