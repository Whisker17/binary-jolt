//! Fast CPU sumcheck engine for port families (`reduce.ports`).
//!
//! Splits lane rounds (`engine/lane.rs`) from record rounds (`engine/record.rs`),
//! stores single-chunk pointer tables in dictionary form (`engine/factor.rs`),
//! folds active factors in place to avoid allocator/page-fault storms, builds
//! device `FamilyKernel` specs lazily on demand, and releases factor buffers
//! immediately after binding the final variable.

mod factor;
mod lane;
mod record;

pub(super) use factor::FactorInput;
use factor::{
    mul, poly_mul_linear, Factor, FactorStorage, Window, ONE, PARALLEL_FOLD_THRESHOLD, SERIAL_FOLD,
    ZERO,
};
use lane::LaneCache;

use binary_jolt_kernels::link::{
    FamilyFactor, FamilyKernel, FamilyMember, FamilyShape, ProductTerm, RecordKernelError,
};
use jolt_field::F128;
use jolt_poly::UnivariatePoly;
use jolt_sumcheck::{ProveRounds, RoundGroupKey, SumcheckError};
use rayon::prelude::*;
use std::ops::Range;
use std::sync::{Arc, Mutex, MutexGuard, OnceLock};

pub(super) const RECORDS_PER_CHUNK: usize = 256;

#[derive(Clone)]
pub(super) struct Term {
    pub(super) coefficient: F128,
    pub(super) tables: Vec<usize>,
    pub(super) factors: Vec<usize>,
    pub(super) vanishes: bool,
    pub(super) varying_table: Option<usize>,
}

pub(super) struct Member {
    pub(super) offset: usize,
    pub(super) columns: Vec<usize>,
    pub(super) terms: Vec<Term>,
    pub(super) width: usize,
    pub(super) varying: Vec<usize>,
    original_terms: Vec<(F128, Vec<usize>)>,
}

struct Group {
    shape: FamilyShape,
    variables: usize,
    lanes: usize,
    live: usize,
    factors: Vec<Factor>,
    tables: Vec<Vec<usize>>,
    masses: Vec<Option<[F128; 2]>>,
    members: Vec<Member>,
    bound: usize,
    challenges: Vec<F128>,
    round: usize,
    cached: Vec<Option<Vec<F128>>>,
    initial_sums: Vec<Option<F128>>,
    lane_cache: Option<LaneCache>,
    endpoints: Option<Vec<F128>>,
}

impl Group {
    fn factors(&self, table: usize) -> impl Iterator<Item = &Factor> {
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
        if variable < self.lanes {
            if variable + 1 == self.lanes {
                self.lane_cache = None;
            } else if let Some(cache) = &mut self.lane_cache {
                cache.fold(&self.factors, variable, challenge);
            }
        }
        let lanes = self.lanes;
        let active: Vec<_> = (self.factors.iter_mut().zip(&mut self.masses))
            .filter(|(factor, _)| factor.depends(variable))
            .collect();
        if active.len() <= 2 {
            for (factor, masses) in active {
                let parallel = factor.logical_len() > 2 * SERIAL_FOLD;
                factor.fold(variable, lanes, challenge, masses.as_mut(), parallel);
            }
        } else {
            active.into_par_iter().for_each(|(factor, masses)| {
                let parallel = factor.logical_len() >= PARALLEL_FOLD_THRESHOLD;
                factor.fold(variable, lanes, challenge, masses.as_mut(), parallel);
            });
        }
        if variable >= self.lanes {
            self.live = self.live.div_ceil(2);
        }
        self.bound += 1;
        self.challenges.push(challenge);
        if self.bound == self.variables {
            let endpoints = (0..self.tables.len())
                .map(|table| self.folded_live(table))
                .collect();
            self.endpoints = Some(endpoints);
            self.factors.clear();
            self.factors.shrink_to_fit();
            self.masses.clear();
            self.masses.shrink_to_fit();
            self.cached.clear();
            self.lane_cache = None;
        }
        Ok(())
    }

    fn polynomial(&mut self, member: usize, round: usize) -> Result<&[F128], RecordKernelError> {
        if self.bound == self.variables {
            return Err(RecordKernelError::Unfinished { remaining: 0 });
        }
        if self.round != round {
            self.round = round;
            self.cached.iter_mut().for_each(|cached| *cached = None);
        }
        if self
            .cached
            .get(member)
            .ok_or(RecordKernelError::SharedState)?
            .is_none()
        {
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
            let polynomials = if round < self.lanes {
                self.pass_lane(round, &pending)?
            } else {
                self.pass_record(round, &pending)?
            };
            for (index, polynomial) in pending.into_iter().zip(polynomials) {
                if round == self.members[index].offset && self.initial_sums[index].is_none() {
                    self.initial_sums[index] = Some(polynomial.iter().skip(1).copied().sum());
                }
                self.cached[index] = Some(polynomial);
            }
        }
        self.cached
            .get(member)
            .and_then(Option::as_deref)
            .ok_or(RecordKernelError::SharedState)
    }

    fn folded_live(&self, table: usize) -> F128 {
        self.factors(table)
            .fold(ONE, |value, factor| mul(value, factor.at(0)))
    }

    fn table_value(&self, table: usize) -> Result<F128, RecordKernelError> {
        if self.bound != self.variables {
            return Err(RecordKernelError::Unfinished {
                remaining: self.variables - self.bound,
            });
        }
        if let Some(endpoints) = &self.endpoints {
            return endpoints
                .get(table)
                .copied()
                .ok_or(RecordKernelError::SharedState);
        }
        if table >= self.tables.len() {
            return Err(RecordKernelError::SharedState);
        }
        Ok(self.folded_live(table))
    }

    fn value(&self, member: usize) -> Result<F128, RecordKernelError> {
        let member = &self.members[member];
        if self.endpoints.is_none()
            && (member.columns.iter())
                .flat_map(|&table| self.factors(table))
                .any(|factor| factor.pending(self.bound, self.variables))
        {
            return Err(RecordKernelError::Unfinished {
                remaining: self.variables - self.bound,
            });
        }
        let table_at = |table: usize| -> F128 {
            if let Some(endpoints) = &self.endpoints {
                endpoints[table]
            } else {
                self.folded_live(table)
            }
        };
        Ok(member
            .terms
            .iter()
            .map(|term| {
                term.tables
                    .iter()
                    .fold(term.coefficient, |acc, &t| mul(acc, table_at(t)))
            })
            .sum())
    }

    fn build_initial_device_kernels(&self) -> Result<Vec<FamilyKernel>, RecordKernelError> {
        let factors: Vec<FamilyFactor> = self.factors.iter().map(Factor::to_family).collect();
        let tables: Vec<Vec<usize>> = self.tables[..self
            .tables
            .len()
            .saturating_sub(usize::from(self.has_count_table()))]
            .to_vec();
        let members: Vec<FamilyMember> = self
            .members
            .iter()
            .map(|m| FamilyMember {
                offset: m.offset,
                columns: m.columns.clone(),
                terms: m
                    .original_terms
                    .iter()
                    .map(|(coefficient, factors)| ProductTerm {
                        coefficient: *coefficient,
                        factors: factors.clone(),
                    })
                    .collect(),
            })
            .collect();
        FamilyKernel::build(self.shape, factors, tables, members)
    }

    fn build_finished_device_kernels(&self) -> Result<Vec<FamilyKernel>, RecordKernelError> {
        let endpoints: Vec<F128> = match &self.endpoints {
            Some(ep) => ep.clone(),
            None => (0..self.tables.len())
                .map(|t| self.folded_live(t))
                .collect(),
        };
        let n = endpoints.len();
        let factors: Vec<FamilyFactor> = endpoints
            .into_iter()
            .map(|v| FamilyFactor {
                low: 0..0,
                high: 0..0,
                values: vec![v],
                tail: Vec::new(),
            })
            .collect();
        let tables: Vec<Vec<usize>> = (0..n).map(|i| vec![i]).collect();
        let members: Vec<FamilyMember> = self
            .members
            .iter()
            .map(|m| FamilyMember {
                offset: 0,
                columns: m.columns.clone(),
                terms: Vec::new(),
            })
            .collect();
        FamilyKernel::build(
            FamilyShape {
                lanes: 0,
                records: 0,
                live: 1,
            },
            factors,
            tables,
            members,
        )
    }

    fn has_count_table(&self) -> bool {
        self.members
            .iter()
            .any(|m| m.varying.contains(&(self.tables.len().saturating_sub(1))))
            && self.tables.last().is_some_and(Vec::is_empty)
    }
}

pub(super) fn add_nested(mut left: Vec<Vec<F128>>, right: Vec<Vec<F128>>) -> Vec<Vec<F128>> {
    for (left, right) in left.iter_mut().zip(right) {
        for (left, right) in left.iter_mut().zip(right) {
            *left += right;
        }
    }
    left
}

fn lock(group: &Mutex<Group>) -> Result<MutexGuard<'_, Group>, RecordKernelError> {
    group.lock().map_err(|_| RecordKernelError::SharedState)
}

/// Fast CPU family kernel for port members, with lazy `FamilyKernel`
/// materialization when CUDA inspects `device_spec`.
pub(super) struct PortFamilyEngine {
    group: Arc<Mutex<Group>>,
    key: RoundGroupKey,
    member: usize,
    offset: usize,
    emitted: usize,
    bound: usize,
    rounds: usize,
    device_initial: Arc<OnceLock<Vec<FamilyKernel>>>,
    device_finished: Arc<OnceLock<Vec<FamilyKernel>>>,
}

impl PortFamilyEngine {
    #[cfg(test)]
    pub(super) fn build(
        shape: FamilyShape,
        factors: Vec<FamilyFactor>,
        tables: Vec<Vec<usize>>,
        members: Vec<FamilyMember>,
    ) -> Result<Vec<Self>, RecordKernelError> {
        let inputs = factors.into_iter().map(FactorInput::Dense).collect();
        Self::build_inputs(shape, inputs, tables, members)
    }

    pub(super) fn build_inputs(
        shape: FamilyShape,
        factors: Vec<FactorInput>,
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
        let mut factors: Vec<Factor> = factors.into_iter().map(Factor::from_input).collect();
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
            if !tail || !factor.dict_valid() || factor.logical_len() != size {
                return Err(RecordKernelError::Table {
                    column: index,
                    expected: size,
                    actual: factor.logical_len(),
                });
            }
            let vars = factor.low.clone().chain(factor.high.clone());
            used.push(vars.fold(0u64, |acc, variable| acc | (1 << variable)));
        }
        for (column, table) in tables.iter().enumerate() {
            let mut seen = 0u64;
            for &factor in table {
                let f_used = *used.get(factor).ok_or(RecordKernelError::Column {
                    column: factor,
                    columns: factors.len(),
                })?;
                if seen & f_used != 0 {
                    return Err(RecordKernelError::Scope {
                        column,
                        variable: (seen & f_used).trailing_zeros() as usize,
                    });
                }
                seen |= f_used;
            }
        }
        for member in &members {
            if member.offset > variables {
                return Err(RecordKernelError::Rounds { rounds: 0 });
            }
            let cols = member.columns.len();
            let mut reads = (member.columns.iter().map(|&table| (table, tables.len()))).chain(
                (member.terms.iter().flat_map(|term| &term.factors)).map(|&column| (column, cols)),
            );
            if let Some((column, columns)) = reads.find(|&(column, columns)| column >= columns) {
                return Err(RecordKernelError::Column { column, columns });
            }
        }
        if variables > 0 && !members.is_empty() && members.iter().all(|member| member.offset > 0) {
            return Err(RecordKernelError::Schedule);
        }

        let vanishes: Vec<bool> = tables
            .iter()
            .map(|table| table.iter().any(|&f| factors[f].vanishes_tail))
            .collect();
        let varies: Vec<bool> = tables
            .iter()
            .map(|table| {
                table.iter().any(|&f| {
                    factors[f].tail.is_empty() && factors[f].depends_in(record_range.clone())
                })
            })
            .collect();

        let count_table = tables.len();
        let mut counted = false;
        let mut whole = false;
        let mut built_members = Vec::with_capacity(members.len());

        for member in &members {
            let mut member_varying = Vec::new();
            let mut member_terms = Vec::with_capacity(member.terms.len());
            let mut width = 2usize;
            for term in &member.terms {
                let mut t_list: Vec<usize> = term
                    .factors
                    .iter()
                    .map(|&col| member.columns[col])
                    .collect();
                t_list.sort_unstable();
                let term_vanishes = t_list.iter().any(|&t| vanishes[t]);
                let mut varying_table = None;
                if !term_vanishes {
                    let mut found = t_list.iter().copied().filter(|&t| varies[t]);
                    match (found.next(), found.next()) {
                        (Some(table), None) if member.offset >= lanes => {
                            member_varying.push(table);
                            varying_table = Some(table);
                        }
                        (None, _) if member.offset >= lanes => {
                            t_list.push(count_table);
                            member_varying.push(count_table);
                            varying_table = Some(count_table);
                            counted = true;
                        }
                        _ => whole = true,
                    }
                }
                width = width.max(t_list.len() + 1);
                let mut f_list = Vec::new();
                for &t in &t_list {
                    if let Some(table_factors) = tables.get(t) {
                        f_list.extend_from_slice(table_factors);
                    }
                }
                f_list.sort_unstable();
                member_terms.push(Term {
                    coefficient: term.coefficient,
                    tables: t_list,
                    factors: f_list,
                    vanishes: term_vanishes,
                    varying_table,
                });
            }
            member_varying.sort_unstable();
            member_varying.dedup();
            built_members.push(Member {
                offset: member.offset,
                columns: member.columns.clone(),
                terms: member_terms,
                width,
                varying: member_varying,
                original_terms: member
                    .terms
                    .iter()
                    .map(|term| (term.coefficient, term.factors.clone()))
                    .collect(),
            });
        }

        if counted {
            tables.push(Vec::new());
        }
        let live = if whole {
            let _span = tracing::info_span!("mext.link.family.whole").entered();
            for factor in &mut factors {
                factor.materialize_dense();
                let tail = std::mem::take(&mut factor.tail);
                if let FactorStorage::Dense(values) = &mut factor.storage {
                    for _ in live..1 << records {
                        values.extend_from_slice(&tail);
                    }
                }
                factor.vanishes_tail = false;
                factor.is_indicator = false;
            }
            for member in &mut built_members {
                member.varying.clear();
                for term in &mut member.terms {
                    term.vanishes = false;
                    term.varying_table = None;
                }
            }
            1 << records
        } else {
            live
        };

        let mut masses = vec![None; factors.len()];
        for member in &built_members {
            for &factor in member.varying.iter().flat_map(|&table| &tables[table]) {
                if masses[factor].is_none() {
                    masses[factor] = Some(factors[factor].masses());
                }
            }
        }

        let count = built_members.len();
        let group = Arc::new(Mutex::new(Group {
            shape: FamilyShape {
                lanes,
                records,
                live,
            },
            variables,
            lanes,
            live,
            factors,
            tables,
            masses,
            members: built_members,
            bound: 0,
            challenges: Vec::new(),
            round: usize::MAX,
            cached: vec![None; count],
            initial_sums: vec![None; count],
            lane_cache: None,
            endpoints: None,
        }));
        let key = RoundGroupKey::default();
        let device_initial = Arc::new(OnceLock::new());
        let device_finished = Arc::new(OnceLock::new());
        Ok(members
            .iter()
            .enumerate()
            .map(|(member, FamilyMember { offset, .. })| Self {
                group: Arc::clone(&group),
                key: key.clone(),
                member,
                offset: *offset,
                emitted: 0,
                bound: 0,
                rounds: variables - offset,
                device_initial: Arc::clone(&device_initial),
                device_finished: Arc::clone(&device_finished),
            })
            .collect())
    }

    pub(super) fn device_kernel(&self) -> Option<&FamilyKernel> {
        let group = lock(&self.group).ok()?;
        // Zero-round families still need their original product terms for device projection.
        if group.bound == 0 {
            let kernels = self
                .device_initial
                .get_or_init(|| group.build_initial_device_kernels().unwrap_or_default());
            return kernels.get(self.member);
        }
        if group.bound == group.variables {
            let kernels = self
                .device_finished
                .get_or_init(|| group.build_finished_device_kernels().unwrap_or_default());
            return kernels.get(self.member);
        }
        None
    }

    pub(super) fn serial_group(&self) -> &RoundGroupKey {
        &self.key
    }

    pub(super) fn initial_sum(&self) -> Result<F128, RecordKernelError> {
        let mut group = lock(&self.group)?;
        if let Some(sum) = group.initial_sums[self.member] {
            return Ok(sum);
        }
        if self.rounds == 0 {
            let sum = group.value(self.member)?;
            group.initial_sums[self.member] = Some(sum);
            return Ok(sum);
        }
        let polynomial = group.polynomial(self.member, self.offset)?;
        let sum: F128 = polynomial.iter().skip(1).copied().sum();
        group.initial_sums[self.member] = Some(sum);
        Ok(sum)
    }

    pub(super) fn endpoint(&self) -> Result<Vec<F128>, RecordKernelError> {
        let group = lock(&self.group)?;
        let columns = &group.members[self.member].columns;
        columns
            .iter()
            .map(|&table| group.table_value(table))
            .collect()
    }

    pub(super) fn table_endpoint(&self, table: usize) -> Result<F128, RecordKernelError> {
        lock(&self.group)?.table_value(table)
    }

    pub(super) fn challenges(&self) -> Result<Vec<F128>, RecordKernelError> {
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

impl ProveRounds<F128> for PortFamilyEngine {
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
