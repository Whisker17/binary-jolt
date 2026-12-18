//! The auxiliary member of `spartan.outer`: the verifier's `bitz::auxiliary::reduce` in the same order.
//!
//! Rounds 0-6 bind the bit position inside a packed symbol. Every term's weight there is
//! `gamma rows'(i') eq(c', j')` with at least 128 rows, so the term contributes through two
//! vectors of its row count: its rows and the projection `E(i') = sum_j' eq(c', j') A(i', j')`
//! of its table, made by one pass of byte buckets ([`project_rows`]). Round 7 expands the
//! folded rows over each table's symbols into one dense weight `W(z)` and lifts each symbol to
//! `D(z) = sum_b eq(zeta, b) A(b, z)` by byte tables ([`lift_symbols`]); the remaining rounds
//! fold `W` and `D`. The endpoint partials are one more projection over the symbols.
//!
//! Work for `B = 2^variables` payload bits and terms over tables of `2^L_T` bits:
//! one word traversal per table span and one bucket addition per requested byte projection, `B / 8` lookups for the lift and
//! `B / 8` for the partials, and `3 B / 128` products for the dense rounds; memory is two dense
//! vectors of `B / 128` values.

use super::AuxProveError;
use crate::bitz::bridge::sources::projection::{Projection, Request};
use crate::stages::hosted::HostedProver;
use binary_jolt_arith::lift::BitLinearMap;
use binary_jolt_kernels::packed::buckets::{project_words, ByteBuckets};
use binary_jolt_kernels::packed::BytePlan;
use binary_jolt_kernels::round::{fold_adjacent, pair_sums};
use binary_jolt_verifier::{
    bitz::{
        auxiliary::{
            reduce::{term_table, DEGREE},
            AuxError, AuxSource,
        },
        bridge::{
            claims::SourceShape,
            weights::{Omega, OmegaTensor, TableBits, COMPACT_TENSOR_LOG_LIMIT},
        },
        exponent::claims::TensorTerm,
        leaves::AuxiliaryEndpoint,
        plan::{AuxTable, PARTIAL_ROW_LOG},
    },
    points::equality_table,
};
use jolt_field::{One, Zero, F128};
use jolt_poly::{CompressedPoly, UnivariatePoly};
use jolt_sumcheck::{ProveRounds, SumcheckError};
use jolt_transcript::FieldTranscript;
use rayon::prelude::*;
use std::sync::Arc;

/// Coordinates of the bit position inside a packed symbol.
pub(super) const SYMBOL_LOG: usize = PARTIAL_ROW_LOG as usize;
const SYMBOL_WORDS: usize = 2;
/// Rows per rayon task of a projection; each task keeps one bucket set.
const ROWS_PER_TASK: usize = 1 << 10;
/// Pairs per rayon task of a dense round.
const PAIRS_PER_TASK: usize = 1 << 12;
const PROJECTION_WORKSPACE_BYTES: usize = 8 << 20;
const PROJECTION_TILE_WORDS: usize = 1 << 10;

/// One term during rounds 0-6: its scaled rows, its table projection, its column weights
/// and the symbol where its table starts.
struct Term {
    symbol: usize,
    rows: Vec<F128>,
    projected: Vec<F128>,
    columns: Vec<F128>,
}

impl Term {
    /// Widens rows to one symbol and validates the immutable table window before batching.
    fn new(
        words: &[u64],
        offset: u64,
        term: &TensorTerm,
        gamma: F128,
        shared_columns: Option<&[F128]>,
    ) -> Result<Self, AuxProveError> {
        let (rows, outer) = widen_rows(term, gamma)?;
        let columns = match shared_columns {
            Some(columns) => columns.to_vec(),
            None => equality_table(outer)?,
        };
        let row_words = rows.len() / 64;
        let start = usize::try_from(offset / 64).unwrap_or(usize::MAX);
        let _ = words
            .get(start..)
            .and_then(|rest| rest.get(..row_words * columns.len()))
            .ok_or(AuxError::Term)?;
        Ok(Self {
            symbol: start / SYMBOL_WORDS,
            projected: Vec::new(),
            rows,
            columns,
        })
    }
}

pub(super) fn widen_rows(
    term: &TensorTerm,
    gamma: F128,
) -> Result<(Vec<F128>, &[F128]), AuxProveError> {
    if !term.rows.len().is_power_of_two() {
        return Err(AuxError::Term.into());
    }
    let row_log = term.rows.len().trailing_zeros() as usize;
    let widen = SYMBOL_LOG.saturating_sub(row_log);
    let (inner, outer) = term.columns.split_at_checked(widen).ok_or(AuxError::Term)?;
    let rows = equality_table(inner)?
        .into_iter()
        .flat_map(|weight| term.rows.iter().map(move |&row| gamma * weight * row))
        .collect();
    Ok((rows, outer))
}

/// Evaluates ordered compact tensors on one immutable table. Exact repeated functionals
/// share their projection within this call; unequal points and row weights remain distinct.
pub fn evaluate_terms(words: &[u64], terms: &[&TensorTerm]) -> Result<Vec<F128>, AuxProveError> {
    let mut origins = Vec::with_capacity(terms.len());
    let mut owners = Vec::new();
    let mut omegas = Vec::new();
    for (index, &term) in terms.iter().enumerate() {
        let origin = terms[..index].iter().position(|&previous| previous == term);
        origins.push(origin.unwrap_or(index));
        if origin.is_some() {
            continue;
        }
        let (rows, outer) = widen_rows(term, F128::one())?;
        let span = rows
            .len()
            .checked_div(64)
            .and_then(|words| words.checked_shl(outer.len() as u32))
            .ok_or(AuxError::Term)?;
        let _ = words.get(..span).ok_or(AuxError::Term)?;
        let chunk_len = rows.len().min(1 << COMPACT_TENSOR_LOG_LIMIT);
        let chunks = rows.len() / chunk_len;
        let high_row_log = chunks.trailing_zeros() as usize;
        for (chunk, rows) in rows.chunks(chunk_len).enumerate() {
            let point = (0..high_row_log)
                .map(|bit| F128::from_raw(((chunk >> bit) & 1) as u128))
                .chain(outer.iter().copied())
                .collect();
            let tensor = OmegaTensor::new(0, point, TableBits::Word, rows.to_vec())
                .map_err(|_| AuxError::Term)?;
            omegas.push(Omega::tensors(vec![tensor]).map_err(|_| AuxError::Term)?);
            owners.push(index);
        }
    }
    let requests = omegas
        .iter()
        .map(|omega| Request {
            source: 0,
            shape: SourceShape::Word,
            omega,
        })
        .collect::<Vec<_>>();
    let projection = Projection::new(words.len(), &requests).map_err(|_| AuxError::Term)?;
    let projected = projection.split(|range, columns| {
        let target = columns.first_mut().ok_or(AuxError::Term)?;
        let source = words.get(range).ok_or(AuxError::Term)?;
        target.clear();
        target.extend_from_slice(source);
        Ok::<_, AuxProveError>(())
    })?;
    let mut values = vec![F128::zero(); terms.len()];
    for (owner, value) in owners.into_iter().zip(projected) {
        values[owner] += value;
    }
    for (index, origin) in origins.into_iter().enumerate() {
        values[index] = values[origin];
    }
    Ok(values)
}

struct AuxRequest<'a> {
    term: &'a TensorTerm,
    offset: u64,
    gamma: F128,
}

fn prepare_terms(words: &[u64], requests: &[AuxRequest<'_>]) -> Result<Vec<Term>, AuxProveError> {
    let mut terms: Vec<Term> = Vec::with_capacity(requests.len());
    let mut origins = Vec::with_capacity(requests.len());
    let mut groups: Vec<Vec<usize>> = Vec::new();
    for (index, request) in requests.iter().enumerate() {
        let repeated = requests[..index].iter().position(|previous| {
            previous.offset == request.offset && previous.term == request.term
        });
        let shared_columns = repeated.map(|origin| terms[origin].columns.as_slice());
        let prepared = Term::new(
            words,
            request.offset,
            request.term,
            request.gamma,
            shared_columns,
        )?;
        terms.push(prepared);
        origins.push(repeated.unwrap_or(index));
        if repeated.is_some() {
            continue;
        }
        let span = terms[index].rows.len() / 64 * terms[index].columns.len();
        if let Some(group) = groups.iter_mut().find(|group| {
            let first = group[0];
            requests[first].offset == request.offset
                && terms[first].rows.len() / 64 * terms[first].columns.len() == span
        }) {
            group.push(index);
        } else {
            groups.push(vec![index]);
        }
    }
    for group in groups {
        let first = group[0];
        let start = usize::try_from(requests[first].offset / 64).map_err(|_| AuxError::Term)?;
        let span = terms[first].rows.len() / 64 * terms[first].columns.len();
        let table = words
            .get(start..)
            .and_then(|words| words.get(..span))
            .ok_or(AuxError::Term)?;
        let jobs = group
            .iter()
            .map(|&index| RowProjection {
                row_words: terms[index].rows.len() / 64,
                weights: &terms[index].columns,
            })
            .collect::<Vec<_>>();
        let projected = project_batch(table, &jobs);
        for (index, projected) in group.into_iter().zip(projected) {
            terms[index].projected = projected;
        }
    }
    for (index, origin) in origins.into_iter().enumerate() {
        if origin != index {
            let (previous, current) = terms.split_at_mut(index);
            current[0].projected.clone_from(&previous[origin].projected);
        }
    }
    Ok(terms)
}

#[derive(Clone, Copy)]
struct RowProjection<'a> {
    row_words: usize,
    weights: &'a [F128],
}

struct RowCursor {
    row: usize,
    word: usize,
    complete_rows: usize,
}

// Keep a whole bucket set per worker. Tile only if even one set won't fit.
fn projection_workers(plans: &[BytePlan], requested: usize) -> Option<usize> {
    let overhead =
        size_of::<Vec<[F128; 256]>>() + size_of::<ByteBuckets<'_>>() + size_of::<RowCursor>();
    let scratch = plans.iter().try_fold(0usize, |bytes, plan| {
        let buckets = plan.scratch_entries().checked_mul(size_of::<F128>())?;
        bytes.checked_add(buckets)?.checked_add(overhead)
    })?;
    let capacity = PROJECTION_WORKSPACE_BYTES.checked_div(scratch)?;
    match capacity {
        0 => None,
        n if n < requested => Some(n.min(4)),
        _ => Some(requested),
    }
}

/// `E(i) = sum_j weights[j] bit(i + 64 row_words j)` for one packed table.
pub fn project_rows(words: &[u64], row_words: usize, weights: &[F128]) -> Vec<F128> {
    project_batch(words, &[RowProjection { row_words, weights }])
        .pop()
        .unwrap_or_default()
}

#[expect(
    clippy::expect_used,
    reason = "packed geometry and checked bucket views use the same row widths"
)]
fn project_batch(words: &[u64], jobs: &[RowProjection<'_>]) -> Vec<Vec<F128>> {
    if jobs.is_empty() {
        return Vec::new();
    }
    let plans = jobs
        .iter()
        .map(|job| BytePlan::new(64 * job.row_words).expect("nonempty packed row"))
        .collect::<Vec<_>>();
    let rows = jobs
        .iter()
        .map(|job| words.len() / job.row_words)
        .max()
        .unwrap_or(0);
    let workers = rows
        .div_ceil(ROWS_PER_TASK)
        .max(1)
        .min(rayon::current_num_threads());
    let Some(workers) = projection_workers(&plans, workers) else {
        return project_tiled(words, jobs);
    };
    let parts = (0..workers)
        .into_par_iter()
        .map(|worker| {
            let mut storage = plans
                .iter()
                .map(|plan| vec![[F128::zero(); 256]; plan.row_bytes()])
                .collect::<Vec<_>>();
            {
                let mut buckets = storage
                    .iter_mut()
                    .map(|storage| {
                        ByteBuckets::new(storage.as_flattened_mut())
                            .expect("scratch for one packed row")
                    })
                    .collect::<Vec<_>>();
                let start = worker * words.len() / workers;
                let end = (worker + 1) * words.len() / workers;
                let mut cursors = jobs
                    .iter()
                    .map(|job| RowCursor {
                        row: start / job.row_words,
                        word: start % job.row_words,
                        complete_rows: words.len() / job.row_words,
                    })
                    .collect::<Vec<_>>();
                for &word in &words[start..end] {
                    let bytes = word.to_le_bytes();
                    for ((job, buckets), cursor) in jobs.iter().zip(&mut buckets).zip(&mut cursors)
                    {
                        if cursor.row < cursor.complete_rows {
                            if let Some(&weight) = job.weights.get(cursor.row) {
                                let first = cursor.word * 8;
                                for (bucket, byte) in buckets.positions_mut()[first..first + 8]
                                    .iter_mut()
                                    .zip(bytes)
                                {
                                    if byte != 0 {
                                        bucket[usize::from(byte)] += weight;
                                    }
                                }
                            }
                        }
                        cursor.word += 1;
                        if cursor.word == job.row_words {
                            cursor.word = 0;
                            cursor.row += 1;
                        }
                    }
                }
            }
            storage
        })
        .collect::<Vec<_>>();
    let mut parts = parts.into_iter();
    let mut buckets = parts.next().expect("at least one projection worker");
    for part in parts {
        for (sum, part) in buckets.iter_mut().zip(part) {
            for (sum, part) in sum.iter_mut().zip(part) {
                for (sum, part) in sum.iter_mut().zip(part) {
                    *sum += part;
                }
            }
        }
    }
    buckets
        .into_iter()
        .map(|buckets| {
            buckets
                .iter()
                .flat_map(ByteBuckets::position_bits)
                .collect()
        })
        .collect()
}

fn project_tiled(words: &[u64], jobs: &[RowProjection<'_>]) -> Vec<Vec<F128>> {
    let mut output = jobs
        .iter()
        .map(|job| vec![F128::zero(); job.row_words * 64])
        .collect::<Vec<_>>();
    let total_words = words.len();
    for (tile, words) in words.chunks(PROJECTION_TILE_WORDS).enumerate() {
        let first_word = tile * PROJECTION_TILE_WORDS;
        let decoded = words.to_vec();
        for (job, output) in jobs.iter().zip(&mut output) {
            for (word_slot, output) in output.as_chunks_mut::<64>().0.iter_mut().enumerate() {
                let first =
                    (word_slot + job.row_words - first_word % job.row_words) % job.row_words;
                if first >= decoded.len() {
                    continue;
                }
                let sums = project_words(
                    (first..decoded.len())
                        .into_par_iter()
                        .step_by(job.row_words)
                        .map(|local| {
                            let index = first_word + local;
                            let complete = index < total_words / job.row_words * job.row_words;
                            let weight = if complete {
                                job.weights
                                    .get(index / job.row_words)
                                    .copied()
                                    .unwrap_or_else(F128::zero)
                            } else {
                                F128::zero()
                            };
                            (decoded[local], weight)
                        }),
                    ROWS_PER_TASK,
                );
                for (output, value) in output.iter_mut().zip(sums) {
                    *output += value;
                }
            }
        }
    }
    output
}

/// `D(z) = sum_b eq(zeta, b) A(b, z)` for every 128-bit symbol, by byte tables.
pub fn lift_symbols(words: &[u64], zeta: &[F128]) -> Result<Vec<F128>, AuxProveError> {
    let weights = equality_table(zeta)?;
    let (low, high) = weights
        .split_first_chunk::<64>()
        .and_then(|(low, rest)| Some((low, rest.first_chunk::<64>()?)))
        .ok_or(AuxError::Term)?;
    let (low, high) = (BitLinearMap::new(low), BitLinearMap::new(high));
    Ok(words
        .par_chunks_exact(SYMBOL_WORDS)
        .with_min_len(PAIRS_PER_TASK)
        .map(|symbol| low.evaluate(symbol[0]) + high.evaluate(symbol[1]))
        .collect())
}

enum Phase {
    Rows { terms: Vec<Term>, zeta: Vec<F128> },
    Symbols { weights: Vec<F128>, bits: Vec<F128> },
}

pub(in crate::bitz) struct AuxRounds {
    rows: Arc<[[u64; 4]]>,
    degrees: Vec<usize>,
    input_claim: F128,
    symbol_point: Vec<F128>,
    symbols: usize,
    phase: Phase,
}

impl AuxRounds {
    fn bind(&mut self, challenge: F128) -> Result<(), SumcheckError<F128>> {
        match &mut self.phase {
            Phase::Rows { terms, zeta } => {
                for term in terms {
                    fold_adjacent(&mut term.rows, challenge).map_err(SumcheckError::backend)?;
                    fold_adjacent(&mut term.projected, challenge)
                        .map_err(SumcheckError::backend)?;
                }
                zeta.push(challenge);
            }
            Phase::Symbols { weights, bits } => {
                self.symbol_point.push(challenge);
                fold_adjacent(weights, challenge).map_err(SumcheckError::backend)?;
                fold_adjacent(bits, challenge).map_err(SumcheckError::backend)?;
            }
        }
        Ok(())
    }

    fn expand(&mut self) -> Result<(), AuxProveError> {
        let Phase::Rows { terms, zeta } = &self.phase else {
            return Err(AuxError::Term.into());
        };
        let mut weights = vec![F128::zero(); self.symbols];
        for term in terms {
            let span = term.rows.len() * term.columns.len();
            let window = weights
                .get_mut(term.symbol..)
                .and_then(|rest| rest.get_mut(..span))
                .ok_or(AuxError::Term)?;
            window
                .par_chunks_exact_mut(term.rows.len())
                .zip(&term.columns)
                .for_each(|(window, &column)| {
                    for (weight, &row) in window.iter_mut().zip(&term.rows) {
                        *weight += row * column;
                    }
                });
        }
        let bits = lift_symbols(self.rows.as_flattened(), zeta)?;
        self.phase = Phase::Symbols { weights, bits };
        Ok(())
    }
}

impl ProveRounds<F128> for AuxRounds {
    fn num_rounds(&self) -> usize {
        self.degrees.len()
    }

    fn prove_round(
        &mut self,
        bind: Option<F128>,
        round: usize,
        previous_claim: F128,
    ) -> Result<UnivariatePoly<F128>, SumcheckError<F128>> {
        let bind = if round == SYMBOL_LOG {
            if let Some(challenge) = bind {
                self.bind(challenge)?;
            }
            self.expand().map_err(SumcheckError::backend)?;
            None
        } else {
            bind
        };
        let stored = match &mut self.phase {
            Phase::Rows { terms, zeta } => {
                if let Some(challenge) = bind {
                    zeta.push(challenge);
                }
                let mut stored = [F128::zero(); DEGREE];
                for term in terms {
                    let [constant, leading] = pair_sums(&mut term.rows, &mut term.projected, bind)
                        .map_err(SumcheckError::backend)?;
                    stored[0] += constant;
                    stored[1] += leading;
                }
                stored
            }
            Phase::Symbols { weights, bits } => {
                self.symbol_point.extend(bind);
                pair_sums(weights, bits, bind).map_err(SumcheckError::backend)?
            }
        };
        Ok(CompressedPoly::new(stored.to_vec()).decompress(previous_claim))
    }

    fn finish_rounds(&mut self, bind: F128) -> Result<(), SumcheckError<F128>> {
        self.bind(bind)
    }
}

impl HostedProver for AuxRounds {
    fn absorbs_input(&self) -> bool {
        false
    }

    fn degrees(&self) -> &[usize] {
        &self.degrees
    }

    fn input_claim(&self) -> F128 {
        self.input_claim
    }

    fn output_claims(&self) -> Result<Vec<F128>, SumcheckError<F128>> {
        let weights = equality_table(&self.symbol_point).map_err(SumcheckError::backend)?;
        Ok(project_rows(
            self.rows.as_flattened(),
            SYMBOL_WORDS,
            &weights,
        ))
    }
}

/// The checked T2 windows in claim order, before drawing the batching coefficients.
pub(in crate::bitz) struct ReductionPlan<'a> {
    variables: usize,
    claims: &'a [AuxiliaryEndpoint],
    tables: Vec<Vec<AuxTable>>,
}

impl<'a> ReductionPlan<'a> {
    pub(super) fn new(
        source: &AuxSource,
        claims: &'a [AuxiliaryEndpoint],
    ) -> Result<Self, AuxProveError> {
        let variables = source.variables();
        let tables = claims
            .iter()
            .map(|claim| {
                claim
                    .terms
                    .iter()
                    .map(|term| term_table(source.layout(), term, variables))
                    .collect::<Result<Vec<_>, _>>()
            })
            .collect::<Result<Vec<_>, _>>()?;
        Ok(Self {
            variables,
            claims,
            tables,
        })
    }

    pub(in crate::bitz) fn draw<T: FieldTranscript<F128>>(
        source: &AuxSource,
        claims: &'a [AuxiliaryEndpoint],
        transcript: &mut T,
    ) -> Result<(Self, Vec<F128>, F128), AuxProveError> {
        let plan = Self::new(source, claims)?;
        let gammas: Vec<F128> = transcript.challenge_vector(claims.len())?;
        let input = gammas
            .iter()
            .zip(claims)
            .map(|(&gamma, claim)| gamma * claim.value)
            .sum();
        Ok((plan, gammas, input))
    }

    pub(super) fn terms(&self) -> impl Iterator<Item = (usize, &TensorTerm, AuxTable)> {
        self.claims
            .iter()
            .zip(&self.tables)
            .enumerate()
            .flat_map(|(index, (claim, tables))| {
                claim
                    .terms
                    .iter()
                    .zip(tables.iter().copied())
                    .map(move |(term, table)| (index, term, table))
            })
    }
}

/// Builds the CPU member after drawing the auxiliary coefficients in the sparse prologue.
pub(in crate::bitz) fn member<T: FieldTranscript<F128>>(
    source: &AuxSource,
    rows: Arc<[[u64; 4]]>,
    claims: &[AuxiliaryEndpoint],
    transcript: &mut T,
) -> Result<AuxRounds, AuxProveError> {
    let (plan, gammas, input_claim) = ReductionPlan::draw(source, claims, transcript)?;
    let requests = plan
        .terms()
        .map(|(index, term, table)| AuxRequest {
            term,
            offset: table.offset(),
            gamma: gammas[index],
        })
        .collect::<Vec<_>>();
    let terms = prepare_terms(rows.as_flattened(), &requests)?;
    Ok(AuxRounds {
        rows,
        degrees: vec![DEGREE; plan.variables],
        input_claim,
        symbols: 1usize << (plan.variables - SYMBOL_LOG),
        symbol_point: Vec::with_capacity(plan.variables - SYMBOL_LOG),
        phase: Phase::Rows {
            terms,
            zeta: Vec::with_capacity(SYMBOL_LOG),
        },
    })
}

#[cfg(test)]
mod tests {
    #![expect(
        clippy::unwrap_used,
        clippy::indexing_slicing,
        reason = "tests index fixed fixtures"
    )]

    use super::{
        evaluate_terms, lift_symbols, prepare_terms, project_batch, project_rows, project_tiled,
        projection_workers, AuxRequest, BytePlan, RowProjection,
    };
    use binary_jolt_verifier::bitz::exponent::claims::TensorTerm;
    use jolt_field::{One, Zero, F128};

    fn words(count: usize, seed: u64) -> Vec<u64> {
        (0..count as u64)
            .map(|i| {
                (i + seed)
                    .wrapping_mul(0x9e37_79b9_7f4a_7c15)
                    .rotate_left(17)
            })
            .collect()
    }

    fn bit(words: &[u64], s: usize) -> bool {
        (words[s / 64] >> (s % 64)) & 1 == 1
    }

    /// `prod_k (point_k if bit k of index else 1 + point_k)`, coordinate by coordinate.
    fn eq_at(point: &[F128], index: usize) -> F128 {
        point
            .iter()
            .enumerate()
            .map(|(k, &x)| {
                if (index >> k) & 1 == 1 {
                    x
                } else {
                    x + F128::one()
                }
            })
            .fold(F128::one(), |product, factor| product * factor)
    }

    // keep: (c) packed row projections match direct bitwise evaluation
    #[test]
    fn projection_sums_each_bit_position_over_weighted_rows() {
        for row_words in [1, 2, 4] {
            let rows = 37;
            let words = words(rows * row_words, row_words as u64);
            let weights = (0..rows as u128)
                .map(|j| F128::from_raw(j.wrapping_mul(0x1234_5678_9abc_def1) ^ 7))
                .collect::<Vec<_>>();
            let projected = project_rows(&words, row_words, &weights);
            let width = 64 * row_words;
            assert_eq!(projected.len(), width);
            for (i, &value) in projected.iter().enumerate() {
                let expected = (0..rows)
                    .filter(|&j| bit(&words, i + width * j))
                    .map(|j| weights[j])
                    .fold(F128::zero(), |sum, weight| sum + weight);
                assert_eq!(value, expected, "{row_words} {i}");
            }
        }
    }

    fn tensor_value(words: &[u64], offset: usize, term: &TensorTerm) -> F128 {
        (0..term.rows.len() * (1 << term.columns.len()))
            .filter(|&index| bit(words, offset + index))
            .map(|index| {
                term.rows[index % term.rows.len()] * eq_at(&term.columns, index / term.rows.len())
            })
            .sum()
    }

    // keep: (c) batched projections preserve repeated and distinct tensor functionals
    #[test]
    fn compact_projection_batch_preserves_exact_and_distinct_functionals() {
        let words = words(16, 7);
        let terms = [1usize, 64, 128, 256].map(|rows| TensorTerm {
            table: 1,
            rows: (0..rows)
                .map(|row| F128::from_raw(7 + row as u128 * 0x1234_5678_9abc_def1))
                .collect(),
            columns: (rows.trailing_zeros() as usize..10)
                .map(|index| F128::from_raw(19 + index as u128 * 0xdead_beef_0bad_f00d))
                .collect(),
        });
        let mut unequal = terms[2].clone();
        unequal.columns[0] += F128::from_raw(23);
        let mut other_rows = terms[2].clone();
        other_rows.rows[0] += F128::from_raw(37);
        let requests = [
            &terms[0],
            &terms[1],
            &terms[2],
            &terms[3],
            &terms[2],
            &unequal,
            &other_rows,
        ];
        let actual = evaluate_terms(&words, &requests).unwrap();
        for (value, term) in actual.into_iter().zip(requests) {
            assert_eq!(value, tensor_value(&words, 0, term));
        }
    }

    // keep: (c) the projection handles a term with 8,192 row weights
    #[test]
    fn compact_projection_keeps_rows_wider_than_one_bounded_tensor() {
        let words = words(256, 23);
        let term = TensorTerm {
            table: 1,
            rows: (0..8192).map(|row| F128::from_raw(41 + row)).collect(),
            columns: vec![F128::from_raw(83)],
        };
        let expected = tensor_value(&words, 0, &term);
        assert_eq!(
            evaluate_terms(&words, &[&term, &term]).unwrap(),
            vec![expected; 2]
        );
    }

    // keep: (c) reused projections preserve each coefficient and table offset
    #[test]
    fn exact_projection_reuse_keeps_each_gamma_and_table_window() {
        let words = words(32, 11);
        let term = TensorTerm {
            table: 1,
            rows: (0..64).map(|row| F128::from_raw(13 + row)).collect(),
            columns: (0..4).map(|index| F128::from_raw(29 + index)).collect(),
        };
        let requests = [
            AuxRequest {
                term: &term,
                offset: 0,
                gamma: F128::from_raw(43),
            },
            AuxRequest {
                term: &term,
                offset: 0,
                gamma: F128::from_raw(59),
            },
            AuxRequest {
                term: &term,
                offset: 1024,
                gamma: F128::from_raw(71),
            },
            AuxRequest {
                term: &term,
                offset: 0,
                gamma: F128::zero(),
            },
        ];
        let prepared = prepare_terms(&words, &requests).unwrap();
        for (prepared, request) in prepared.into_iter().zip(&requests) {
            let actual = prepared
                .rows
                .iter()
                .zip(prepared.projected)
                .map(|(&row, projected)| row * projected)
                .sum::<F128>();
            assert_eq!(
                actual,
                request.gamma * tensor_value(&words, request.offset as usize, request.term)
            );
        }
    }

    // keep: (b) oversized parallel projections should cap workers before tiling
    #[test]
    fn projection_budget_includes_bucket_metadata() {
        let plan = BytePlan::new(2048).unwrap();
        assert_eq!(projection_workers(&[plan], 12), Some(4));
        assert_eq!(projection_workers(&[plan; 4], 12), Some(1));
        assert_eq!(projection_workers(&[plan; 8], 12), None);
        assert_eq!(projection_workers(&[plan], 2), Some(2));
    }

    // keep: (c) partial tiles preserve projections with different row widths
    #[test]
    fn bounded_projection_tiles_keep_partial_rows_and_batch_outputs() {
        let words = words(2051, 17);
        let weights = (0..words.len())
            .map(|row| F128::from_raw(31 + row as u128))
            .collect::<Vec<_>>();
        let jobs = [3, 5].map(|row_words| RowProjection {
            row_words,
            weights: &weights[..words.len() / row_words],
        });
        for (projected, job) in project_tiled(&words, &jobs).into_iter().zip(jobs) {
            for (position, value) in projected.into_iter().enumerate() {
                let expected = (0..words.len() / job.row_words)
                    .filter(|&row| bit(&words, row * job.row_words * 64 + position))
                    .map(|row| weights[row])
                    .sum::<F128>();
                assert_eq!(value, expected);
            }
        }
        let small = &words[..37];
        let jobs = vec![
            RowProjection {
                row_words: 1,
                weights: &weights[..37],
            };
            257
        ];
        for projected in project_batch(small, &jobs) {
            for (position, value) in projected.into_iter().enumerate() {
                let expected = (0..37)
                    .filter(|&row| bit(small, row * 64 + position))
                    .map(|row| weights[row])
                    .sum::<F128>();
                assert_eq!(value, expected);
            }
        }
    }

    // keep: (c) lifted symbols match direct evaluation at the bit point
    #[test]
    fn lift_is_the_symbol_at_the_bit_point() {
        let words = words(2 * 9, 3);
        let zeta = (1..=7u128)
            .map(|k| F128::from_raw(k.wrapping_mul(0xdead_beef_0bad_f00d) << 40 | k))
            .collect::<Vec<_>>();
        let lifted = lift_symbols(&words, &zeta).unwrap();
        assert_eq!(lifted.len(), 9);
        for (z, &value) in lifted.iter().enumerate() {
            let expected = (0..128)
                .filter(|&b| bit(&words, 128 * z + b))
                .map(|b| eq_at(&zeta, b))
                .fold(F128::zero(), |sum, weight| sum + weight);
            assert_eq!(value, expected, "{z}");
        }
    }
}
