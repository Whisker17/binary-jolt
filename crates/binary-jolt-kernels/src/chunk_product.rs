//! Cycle sum-check for `sum_j W[j] product_c eq(a_c, digit(c,j))`.
//! Points and challenges list the low index variable first.

use crate::error::BinaryJoltKernelError;
use crate::link::RecordKernelError;
use crate::par::CycleChunks;
use crate::round::eq::{bind_eq, eq_round, eq_table, split_eq};
use crate::round::{linear_at_nodes, quadratic, quadratic_at_nodes, RoundError};
use crate::source::PresentGroup;
use binary_jolt_arith::MAX_CHUNKS;
use jolt_field::{Accumulator, F128Accumulator, Zero, F128};
use jolt_kernel_algorithms::lazy_ra::{
    ChunkIndexSource, LazyFoldedRa, LazyRaError, RetainedMemoryPolicy,
};
use jolt_poly::{GruenSplitEqPolynomial, UnivariatePoly};
use jolt_sumcheck::{ProveRounds, SumcheckError};
use jolt_utils::unsafe_allocate_zero_vec;
use rayon::prelude::*;
use std::ops::Add;
use std::sync::OnceLock;
use thiserror::Error;

mod address;
mod interpolation;
#[cfg(feature = "test-utils")]
pub use interpolation::coefficients_from_address_nodes;
use interpolation::coefficients_from_address_nodes as address_coefficients;
mod validation;
pub use address::AddressProductCore;
use validation::{check_points, checked_len};
mod dense_engine;
mod host_dense;
mod host_terms;
mod plan;
mod rounds;
mod walk;
pub use dense_engine::{ChunkDenseEngine, DenseProductSums, PendingDenseFinish, PendingDenseRound};
#[cfg(feature = "test-utils")]
pub use plan::ChunkSchedule;
pub use plan::{
    term_reply_lanes, ChunkFinish, ChunkPhase, ChunkPlanId, ChunkRound, ChunkRoundPlan, TermSums,
    TermWeights, WeightTable, GATHERED_BINDS, TERM_LANES,
};
use plan::{ChunkSchedule as InternalChunkSchedule, ProductWeightPlan};
pub use walk::{BytecodeLane, ChunkCycleWalk, MirrorLane, RamLane, WalkMessages, WalkValues};

/// The specialized chunk-product engine's arity limit. Wider admitted address
/// groups use [`AddressProductCore`].
pub const MAX_RAM_CHUNKS: usize = 8;
const ZERO: F128 = F128::from_raw(0);
const ONE: F128 = F128::from_raw(1);

/// An equality term or a non-wrapping successor term for [`combined_weight`].
/// Points list the low cycle variable first and have exactly `log_t` entries.
#[derive(Clone, Debug)]
pub enum ChunkWeightTerm {
    /// `coefficient * eq(point, j)`.
    Eq { coefficient: F128, point: Vec<F128> },
    /// `coefficient * eq(point, j - 1)` for `j > 0`, zero at cycle zero.
    Next { coefficient: F128, point: Vec<F128> },
}

/// A table-free equality term with its coefficient-inclusive input claim.
/// `claim` is `sum_j coefficient * eq(point,j) * product_c Ra_c[j]`.
/// Honest claims are required of the caller, not checked, and detected by
/// the verifier at its final evaluation check. `point` is low-variable-first.
#[derive(Clone, Debug)]
pub struct EqTerm {
    /// The coefficient multiplying the cycle equality.
    pub coefficient: F128,
    /// The cycle point, with exactly `log_t` low-first coordinates.
    pub point: Vec<F128>,
    /// The sum under this term's weight, including `coefficient`.
    pub claim: F128,
}

/// Cycle weights as a dense table, table-free equalities or a checked bytecode request.
#[derive(Clone, Debug)]
pub enum ChunkWeight {
    /// Exactly one field element per cycle.
    Dense(Vec<F128>),
    /// An empty list denotes zero. Honest term claims are required of the
    /// caller, not checked, and detected by the verifier at its final check.
    EqTerms(Vec<EqTerm>),
    /// A checked five-term request, materialized after matching the group's cycles.
    Bytecode(BytecodeWeightPlan),
}

/// Malformed chunk geometry, weight terms or incomplete final evaluation.
#[derive(Debug, Error)]
pub enum ChunkProductError {
    #[error("{columns} columns supplied; expected 1..={MAX_RAM_CHUNKS}")]
    Columns { columns: usize },
    #[error("{buffer} allocation has an unrepresentable element count or byte size")]
    AllocationSize { buffer: &'static str },
    #[error("expected {expected} chunk points, got {actual}")]
    PointCount { expected: usize, actual: usize },
    #[error("column {column} point has {actual} coordinates, expected {expected}")]
    PointLength {
        column: usize,
        expected: usize,
        actual: usize,
    },
    #[error("weight has {actual} entries, expected {expected}")]
    WeightLength { expected: usize, actual: usize },
    #[error("term {term} point has {actual} coordinates, expected {expected}")]
    TermPoint {
        term: usize,
        expected: usize,
        actual: usize,
    },
    #[error("cycle exponent {log_t} cannot size a field table")]
    LogSize { log_t: usize },
    #[error(transparent)]
    Round(#[from] RoundError),
    #[error(transparent)]
    LazyRa(#[from] LazyRaError),
    #[error("final values require all rounds and the last bind")]
    Unfinished,
    #[error("an evaluated chunk product needs a power-of-two count of at least two cycles, not {cycles}")]
    Cycles { cycles: usize },
    #[error("the evaluator replied {actual} values, expected {expected}")]
    Reply { expected: usize, actual: usize },
    #[error("every chunk plan identity was issued")]
    PlansExhausted,
    #[error("bytecode weight term {term} must be Eq at indices 0..=3 and Next at index 4")]
    BytecodeTermKind { term: usize },
    #[error("bytecode weight entry term must have the all-zero point")]
    BytecodeEntryPoint,
    #[error("bytecode weight Next point must equal term 0's point")]
    BytecodeNextPoint,
    #[error("bytecode weight request covers {actual} cycles, expected {expected}")]
    BytecodeCycles { expected: usize, actual: usize },
    #[error("{columns} address columns supplied; expected 1..={MAX_CHUNKS}")]
    AddressColumns { columns: usize },
    #[error(transparent)]
    Record(#[from] RecordKernelError),
    #[error("cycle walk: {reason}")]
    Walk { reason: &'static str },
}

enum TermIndex {
    Cycle(usize),
    Point(usize),
}

/// The source index of a term read `ahead` cycles later, or at the
/// predecessor with `next`, for a destination cycle; the destination of a
/// Boolean point's index. `None` outside the trace.
fn weight_index(index: TermIndex, cycles: usize, next: bool, ahead: usize) -> Option<usize> {
    let index = match index {
        TermIndex::Cycle(cycle) => cycle.checked_sub(usize::from(next))?.checked_add(ahead),
        TermIndex::Point(point) => point.checked_add(usize::from(next))?.checked_sub(ahead),
    }?;
    (index < cycles).then_some(index)
}

#[derive(Clone, Debug)]
struct HalfTerm {
    point: Vec<F128>,
    coefficient: F128,
    tables: OnceLock<[Vec<F128>; 2]>,
    next: bool,
    ahead: usize,
}

impl HalfTerm {
    fn tables(&self, low_bits: usize) -> &[Vec<F128>; 2] {
        self.tables.get_or_init(|| {
            let (low, high) = self.point.split_at(low_bits);
            [eq_table(low, None), eq_table(high, Some(self.coefficient))]
        })
    }
}

#[derive(Clone, Debug)]
struct PreparedWeights {
    geometry: CycleChunks,
    halves: Vec<HalfTerm>,
    singletons: Vec<(usize, F128)>,
    /// Whether the weights carry the capture term, whose contribution a
    /// short trace or a Boolean point may leave out of the halves.
    capture: bool,
}

/// A checked five-term BytecodeReadCycle weight request, without a dense W
/// table, with zicclsm's capture term as a sixth ([`Self::with_capture`]).
/// Construction validates the complete recipe and resolves Boolean singleton
/// contributions. Equality halves are built only by a host consumer. The cycle
/// domain is checked again when [`ChunkProductCore::new`] adopts [`ChunkWeight::Bytecode`].
/// Coefficients and verifier-owned point meanings remain the caller's responsibility.
#[derive(Clone, Debug)]
pub struct BytecodeWeightPlan(PreparedWeights);

/// Immutable compiled bytecode weights borrowed from the checked plan;
/// obtaining it neither evaluates nor allocates the cycle-sized weight table.
pub struct BytecodeWeightParts<'a> {
    weights: &'a PreparedWeights,
}

/// One compiled weight contribution to a low-first Boolean cycle index `j`.
/// Its value is `low[j & ((1 << low_bits) - 1)] * high[j >> low_bits]`;
/// `high` includes the coefficient. With `next`, use `j - 1`, and contribute
/// zero at `j == 0`; the final source index has no wrapped destination.
/// With a nonzero `ahead`, use `j + ahead`, and contribute zero once that
/// leaves the cycles; only the capture term has it, and never with `next`.
pub struct BytecodeWeightHalf<'a> {
    pub low: &'a [F128],
    pub high: &'a [F128],
    pub next: bool,
    pub ahead: usize,
}

/// A checked non-Boolean contribution, before equality-table construction.
pub struct BytecodeWeightPoint<'a> {
    pub point: &'a [F128],
    pub coefficient: F128,
    pub next: bool,
    pub ahead: usize,
}

impl BytecodeWeightParts<'_> {
    /// The checked Boolean cycle domain, including its one-element scalar case.
    pub fn cycles(&self) -> usize {
        self.weights.geometry.len()
    }

    /// The low-half index width shared by all compiled terms.
    pub fn low_bits(&self) -> usize {
        self.weights.geometry.low_bits()
    }

    /// Whether the plan carries the capture term ([`BytecodeWeightPlan::with_capture`]):
    /// six contributions, not five.
    pub fn capture(&self) -> bool {
        self.weights.capture
    }

    /// Borrow non-Boolean terms in recipe order, without copying their tables.
    pub fn terms(&self) -> impl ExactSizeIterator<Item = BytecodeWeightHalf<'_>> {
        self.weights.halves.iter().map(|term| {
            let [low, high] = term.tables(self.low_bits());
            BytecodeWeightHalf {
                low,
                high,
                next: term.next,
                ahead: term.ahead,
            }
        })
    }

    /// Borrow compact points without constructing their equality halves.
    pub fn points(&self) -> impl ExactSizeIterator<Item = BytecodeWeightPoint<'_>> {
        self.weights.halves.iter().map(|term| BytecodeWeightPoint {
            point: &term.point,
            coefficient: term.coefficient,
            next: term.next,
            ahead: term.ahead,
        })
    }

    /// Boolean-point contributions as `(destination cycle, coefficient)`.
    /// Nonwrapping Next destinations are already resolved by the compiler.
    pub fn singletons(&self) -> &[(usize, F128)] {
        &self.weights.singletons
    }
}

struct WeightPlan<'a> {
    geometry: CycleChunks,
    terms: &'a [ChunkWeightTerm],
}

impl<'a> WeightPlan<'a> {
    fn new(log_t: usize, terms: &'a [ChunkWeightTerm]) -> Result<Self, ChunkProductError> {
        if log_t >= usize::BITS as usize - 5 {
            return Err(ChunkProductError::LogSize { log_t });
        }
        let geometry =
            CycleChunks::new(log_t, 0).map_err(|_| ChunkProductError::LogSize { log_t })?;
        let _len = checked_len::<F128>(Some(geometry.len()), "combined weight")?;
        for (term, weight) in terms.iter().enumerate() {
            let (ChunkWeightTerm::Eq { point, .. } | ChunkWeightTerm::Next { point, .. }) = weight;
            if point.len() != log_t {
                return Err(ChunkProductError::TermPoint {
                    term,
                    expected: log_t,
                    actual: point.len(),
                });
            }
        }
        Ok(Self { geometry, terms })
    }

    fn prepare(self) -> PreparedWeights {
        let Self { geometry, terms } = self;
        let mut prepared = PreparedWeights {
            geometry,
            halves: Vec::new(),
            singletons: Vec::new(),
            capture: false,
        };
        for weight in terms {
            let (coefficient, point, next) = match weight {
                ChunkWeightTerm::Eq { coefficient, point } => (*coefficient, point, false),
                ChunkWeightTerm::Next { coefficient, point } => (*coefficient, point, true),
            };
            prepared.push(coefficient, point, next, 0);
        }
        prepared
    }
}

impl PreparedWeights {
    /// Adds `coefficient * eq(point, j - next + ahead)`: one singleton at a
    /// Boolean point's destination, none outside the trace or when every
    /// read is past the last cycle, else a half term.
    fn push(&mut self, coefficient: F128, point: &[F128], next: bool, ahead: usize) {
        if ahead >= self.geometry.len() {
            return;
        }
        if point.iter().all(|&value| value == ZERO || value == ONE) {
            let index = point.iter().enumerate().fold(0, |index, (bit, &value)| {
                index | (usize::from(value == ONE) << bit)
            });
            if let Some(cycle) =
                weight_index(TermIndex::Point(index), self.geometry.len(), next, ahead)
            {
                self.singletons.push((cycle, coefficient));
            }
        } else {
            self.halves.push(HalfTerm {
                point: point.to_vec(),
                coefficient,
                tables: OnceLock::new(),
                next,
                ahead,
            });
        }
    }

    fn evaluate(self) -> Vec<F128> {
        let Self {
            geometry,
            halves,
            singletons,
            capture: _,
        } = self;
        let low_bits = geometry.low_bits();
        let mask = (1 << low_bits) - 1;
        let halves: Vec<_> = halves
            .iter()
            .map(|term| (term.tables(low_bits), term.next, term.ahead))
            .collect();
        let mut output = unsafe_allocate_zero_vec(geometry.len());
        output
            .par_chunks_mut(geometry.chunk_len())
            .enumerate()
            .for_each(|(chunk, output)| {
                let start = chunk * geometry.chunk_len();
                for (offset, value) in output.iter_mut().enumerate() {
                    let cycle = start + offset;
                    let mut sum = F128Accumulator::default();
                    for ([low, high], next, ahead) in &halves {
                        let Some(index) =
                            weight_index(TermIndex::Cycle(cycle), geometry.len(), *next, *ahead)
                        else {
                            continue;
                        };
                        sum.fmadd(low[index & mask], high[index >> low_bits]);
                    }
                    *value = sum.reduce();
                }
            });
        for (index, coefficient) in singletons {
            output[index] += coefficient;
        }
        output
    }
}

/// Builds `W[j] = sum_i coefficient_i * E_i(j)` with `Eq` and `Next` terms.
/// Rejects every point of a length different from `log_t` before table allocation.
/// Boolean points contribute at one index; other terms use two half tables,
/// unreduced products, and one reduction per cycle. Source-independent and
/// valid for an empty term list or a zero-dimensional cycle domain.
pub fn combined_weight(
    log_t: usize,
    terms: &[ChunkWeightTerm],
) -> Result<Vec<F128>, ChunkProductError> {
    Ok(WeightPlan::new(log_t, terms)?.prepare().evaluate())
}

/// Builds the five-term BytecodeReadCycle weight in one cycle pass.
/// The first four terms must be `Eq`; term 3 has the all-zero entry point.
/// The last term must be nonwrapping `Next` at term 0's source point.
/// Every point has exactly `log_t` low-first coordinates. Coefficients and
/// verifier-owned term meanings remain the caller's responsibility.
pub fn bytecode_weight(
    log_t: usize,
    terms: [ChunkWeightTerm; 5],
) -> Result<Vec<F128>, ChunkProductError> {
    Ok(BytecodeWeightPlan::new(log_t, terms)?.0.evaluate())
}

impl BytecodeWeightPlan {
    /// Borrow the checked compilation without materializing the cycle table.
    pub fn parts(&self) -> BytecodeWeightParts<'_> {
        BytecodeWeightParts { weights: &self.0 }
    }

    /// Requires four Eq terms followed by Next. Entry (term 3) is at zero;
    /// Next uses term 0's point without wrapping. All points are low-first
    /// and have exactly log_t coordinates, including when coefficients vanish.
    pub fn new(log_t: usize, terms: [ChunkWeightTerm; 5]) -> Result<Self, ChunkProductError> {
        let plan = WeightPlan::new(log_t, &terms)?;
        for (term, weight) in terms.iter().enumerate() {
            if matches!(weight, ChunkWeightTerm::Next { .. }) != (term == 4) {
                return Err(ChunkProductError::BytecodeTermKind { term });
            }
        }
        let (
            ChunkWeightTerm::Eq { point: source, .. },
            ChunkWeightTerm::Eq { point: entry, .. },
            ChunkWeightTerm::Next { point: next, .. },
        ) = (&terms[0], &terms[3], &terms[4])
        else {
            return Err(ChunkProductError::BytecodeTermKind { term: 4 });
        };
        if entry.iter().any(|&coordinate| coordinate != ZERO) {
            return Err(ChunkProductError::BytecodeEntryPoint);
        }
        if next != source {
            return Err(ChunkProductError::BytecodeNextPoint);
        }
        Ok(Self(plan.prepare()))
    }

    /// [`Self::new`] with zicclsm's capture term after the five:
    /// `coefficient * E_prev,2(j)`, where `E_prev,2(j) = [j + 2 < T] eq(r, j + 2)`
    /// at term 0's point `r`.
    pub fn with_capture(
        log_t: usize,
        terms: [ChunkWeightTerm; 5],
        coefficient: F128,
    ) -> Result<Self, ChunkProductError> {
        let ChunkWeightTerm::Eq { point, .. } = &terms[0] else {
            return Err(ChunkProductError::BytecodeTermKind { term: 0 });
        };
        let point = point.clone();
        let mut plan = Self::new(log_t, terms)?;
        plan.0.push(coefficient, &point, false, CAPTURE_DISTANCE);
        plan.0.capture = true;
        Ok(plan)
    }
}

/// The distance `d` of the capture term's `E_prev,d`.
const CAPTURE_DISTANCE: usize = 2;

// F128Accumulator consists of zero-valid field limbs; all-zero bytes are its
// additive identity, as required by the zero-page allocator's contract.
#[derive(Clone, Copy, Default)]
#[repr(transparent)]
struct ZeroAccumulator(F128Accumulator);

impl Add for ZeroAccumulator {
    type Output = Self;

    fn add(mut self, rhs: Self) -> Self {
        self.0.merge(rhs.0);
        self
    }
}

impl Zero for ZeroAccumulator {
    fn zero() -> Self {
        Self::default()
    }

    fn is_zero(&self) -> bool {
        self.0.reduce() == ZERO
    }
}

struct PackedPairRows<'a> {
    bytes: &'a [u8],
    columns: usize,
    pair_bytes: usize,
}

impl<'a> PackedPairRows<'a> {
    fn new<const D: usize>(
        columns: &'a LazyFoldedRa<F128, PresentGroup>,
        pairs: usize,
    ) -> Option<Self> {
        columns.source().map(|source| {
            debug_assert_eq!(source.num_columns(), D);
            Self {
                bytes: source.bytes(),
                columns: source.num_columns(),
                pair_bytes: source.cycles() / pairs * source.num_columns(),
            }
        })
    }

    // The source is cycle-major with one byte per column; low-first folds
    // keep each pair's original rows consecutive.
    fn pair(&self, row: usize) -> &[u8] {
        let start = row * self.pair_bytes;
        &self.bytes[start..start + self.pair_bytes]
    }

    #[inline]
    fn constant_high<const D: usize>(&self, row: usize) -> Option<&[u8]> {
        let pair = self.pair(row);
        let high = &pair[2..D];
        pair[self.columns..]
            .chunks_exact(self.columns)
            .all(|row| &row[2..D] == high)
            .then_some(high)
    }
}

struct ConstantProductSuffix {
    prefix_cycles: usize,
    product: F128,
}

impl ConstantProductSuffix {
    fn new(columns: &PresentGroup, tables: &[Vec<F128>]) -> Self {
        let bytes = columns.bytes();
        let width = columns.num_columns();
        let tail = &bytes[bytes.len() - width..];
        let prefix_cycles = bytes
            .par_chunks_exact(width)
            .enumerate()
            .find_last(|(_, row)| *row != tail)
            .map_or(0, |(row, _)| row + 1);
        let product = tables
            .iter()
            .zip(tail)
            .map(|(table, &digit)| table[usize::from(digit)])
            .product();
        Self {
            prefix_cycles,
            product,
        }
    }

    fn prefix_pairs(&self, round: usize) -> usize {
        // Keep the pair if its source rows cross the suffix boundary.
        self.prefix_cycles.div_ceil(1 << (round + 1))
    }
}

struct EqTermState {
    eq: GruenSplitEqPolynomial<F128>,
    claim: F128,
    message: Option<UnivariatePoly<F128>>,
}

impl EqTermState {
    fn new(term: usize, input: EqTerm, log_t: usize) -> Result<Self, ChunkProductError> {
        let EqTerm {
            coefficient,
            point,
            claim,
        } = input;
        if point.len() != log_t {
            return Err(ChunkProductError::TermPoint {
                term,
                expected: log_t,
                actual: point.len(),
            });
        }
        Ok(Self {
            eq: split_eq(&point, Some(coefficient))?,
            claim,
            message: None,
        })
    }

    /// Advances the running claim to the previous message at `r` and binds `r`.
    fn bind(&mut self, r: F128) -> Result<(), RoundError> {
        if let Some(message) = &self.message {
            self.claim = message.evaluate(r);
        }
        bind_eq(&mut self.eq, r)
    }

    /// Whether [`Self::recover`] reads `q(1)` this round for a product of more
    /// than one column: the linear factor vanishes at one.
    fn reads_q_one(&self) -> Result<bool, RoundError> {
        Ok(eq_round(&self.eq)?.prepare_linear_q_recovery().is_none())
    }

    /// Forms and keeps this term's message for a product of `d` columns from
    /// `sums = [q(0), leading coefficient, q(2), ..]` and `q_one`, which reads
    /// the term's equality and is consulted only where its endpoint is singular.
    fn recover(
        &mut self,
        d: usize,
        sums: &[F128],
        round: usize,
        q_one: impl FnOnce(&GruenSplitEqPolynomial<F128>) -> F128,
    ) -> Result<&UnivariatePoly<F128>, SumcheckError<F128>> {
        let q_coeffs = if d == 1 {
            vec![sums[0], sums[1]]
        } else {
            let at_one = eq_round(&self.eq)?
                .recover_q_one(sums[0], self.claim, || q_one(&self.eq))
                .map_err(|actual| SumcheckError::RoundCheckFailed {
                    round,
                    expected: self.claim,
                    actual,
                })?;
            address_coefficients(d, sums[0], sums[1], at_one, &sums[2..d])?
        };
        let message = eq_round(&self.eq)?.gruen_mul(&q_coeffs);
        Ok(self.message.insert(message))
    }
}

/// The sum of the terms' messages, `d + 2` coefficients.
fn sum_messages<'a>(
    d: usize,
    messages: impl IntoIterator<Item = &'a UnivariatePoly<F128>>,
) -> UnivariatePoly<F128> {
    let mut coefficients = vec![ZERO; d + 2];
    for message in messages {
        for (output, &value) in coefficients.iter_mut().zip(message.coefficients()) {
            *output += value;
        }
    }
    UnivariatePoly::new(coefficients)
}

enum WeightState {
    Dense {
        engine: ChunkDenseEngine,
        weight: DenseWeight,
    },
    Terms {
        terms: Vec<EqTermState>,
        scratch: Vec<ZeroAccumulator>,
        state: State,
        zero_row_product: F128,
    },
    Zero(F128),
}

struct DenseWeight {
    table: Vec<F128>,
}

enum State {
    Round(usize),
    LastBind,
    Finished((F128, Vec<F128>)),
    Failed,
}

impl State {
    fn begin_round(
        &mut self,
        log_t: usize,
        bind: Option<F128>,
        round: usize,
    ) -> Result<(), SumcheckError<F128>> {
        let Self::Round(expected) = *self else {
            return Err(SumcheckError::WrongNumberOfRounds {
                expected: log_t,
                got: round,
            });
        };
        if expected != round {
            return Err(SumcheckError::WrongNumberOfRounds {
                expected,
                got: round,
            });
        }
        if (round == 0) != bind.is_none() {
            return Err(missing("chunk previous challenge"));
        }
        *self = Self::Failed;
        Ok(())
    }

    fn complete_round(&mut self, log_t: usize, round: usize) {
        *self = if round + 1 == log_t {
            Self::LastBind
        } else {
            Self::Round(round + 1)
        };
    }

    fn begin_finish(&mut self) -> Result<(), SumcheckError<F128>> {
        if !matches!(self, Self::LastBind) {
            return Err(missing("chunk final challenge"));
        }
        *self = Self::Failed;
        Ok(())
    }

    fn final_values(&self) -> Result<(F128, Vec<F128>), ChunkProductError> {
        match self {
            Self::Finished(values) => Ok(values.clone()),
            _ => Err(ChunkProductError::Unfinished),
        }
    }
}

/// Degree `d+1` cycle sum-check for one through eight digit columns.
/// Preparation validates presence and range before the core takes its group.
/// With `EqTerms`, honest individual weighted claims are
/// required of the caller, not checked, and detected by the verifier.
pub struct ChunkProductCore {
    columns: LazyFoldedRa<F128, PresentGroup>,
    memory_policy: RetainedMemoryPolicy,
    suffix: ConstantProductSuffix,
    weight: WeightState,
    log_t: usize,
    d: usize,
}

impl ChunkProductCore {
    /// Validates column/point counts, point dimensions, weight lengths and term
    /// dimensions before constructing the lazy family. Use `combined_weight`
    /// to build a dense weight from equality and successor terms.
    /// Bytecode requests match the cycle domain before materializing W.
    ///
    /// Finds the constant suffix in the group's validated buffer. The first
    /// four rounds read adjacent bytes in the prefix. The fourth bind releases
    /// the buffer when the family becomes dense, or core destruction releases
    /// it when `log_t < 4`. Preparation guarantees widths of at most eight bits.
    pub fn new(
        columns: PresentGroup,
        points: Vec<Vec<F128>>,
        weight: ChunkWeight,
    ) -> Result<Self, ChunkProductError> {
        let d = check_points(columns.widths(), &points)?;
        let cycles = columns.cycles();
        let log_t = cycles.ilog2() as usize;
        let (weight, tables) = match weight {
            ChunkWeight::Dense(table) => Self::dense_weight(&columns, points, table)?,
            ChunkWeight::EqTerms(input) => {
                let terms = input
                    .into_iter()
                    .enumerate()
                    .map(|(term, input)| EqTermState::new(term, input, log_t))
                    .collect::<Result<Vec<_>, _>>()?;
                let geometry =
                    CycleChunks::new(log_t, 0).map_err(|_| ChunkProductError::LogSize { log_t })?;
                let scratch = if matches!(terms.len(), 0 | 1 | 2 | 5) {
                    Vec::new()
                } else {
                    unsafe_allocate_zero_vec(checked_len::<ZeroAccumulator>(
                        geometry
                            .len()
                            .div_ceil(geometry.chunk_len())
                            .checked_mul(terms.len())
                            .and_then(|len| len.checked_mul(8)),
                        "equality term scratch",
                    )?)
                };
                let tables = points
                    .iter()
                    .map(|point| eq_table(point, None))
                    .collect::<Vec<_>>();
                let weight = if log_t == 0 {
                    WeightState::Zero(ZERO)
                } else {
                    WeightState::Terms {
                        terms,
                        scratch,
                        state: State::Round(0),
                        zero_row_product: tables.iter().map(|table| table[0]).product(),
                    }
                };
                (weight, tables)
            }
            ChunkWeight::Bytecode(plan) => {
                let actual = plan.0.geometry.len();
                if actual != cycles {
                    return Err(ChunkProductError::BytecodeCycles {
                        expected: cycles,
                        actual,
                    });
                }
                Self::dense_weight(&columns, points, plan.0.evaluate())?
            }
        };
        let suffix = ConstantProductSuffix::new(&columns, &tables);
        let columns = LazyFoldedRa::try_new(tables, columns)?;
        Ok(Self {
            columns,
            memory_policy: RetainedMemoryPolicy::Purge,
            suffix,
            weight,
            log_t,
            d,
        })
    }

    fn dense_weight(
        columns: &PresentGroup,
        points: Vec<Vec<F128>>,
        table: Vec<F128>,
    ) -> Result<(WeightState, Vec<Vec<F128>>), ChunkProductError> {
        let cycles = columns.cycles();
        let log_t = cycles.ilog2() as usize;
        if table.len() != cycles {
            return Err(ChunkProductError::WeightLength {
                expected: cycles,
                actual: table.len(),
            });
        }
        if log_t == 0 {
            Ok((
                WeightState::Zero(table[0]),
                points.iter().map(|point| eq_table(point, None)).collect(),
            ))
        } else {
            let (engine, plan) = ChunkDenseEngine::new(&columns.plan(), points)?;
            Ok((
                WeightState::Dense {
                    engine,
                    weight: DenseWeight { table },
                },
                plan.tables,
            ))
        }
    }

    /// Choose the allocator policy at this family's lazy-to-dense transition.
    pub fn with_memory_policy(mut self, policy: RetainedMemoryPolicy) -> Self {
        self.memory_policy = policy;
        self
    }

    /// Returns `(W(r'), [Ra_0(r'), ...])` after the last challenge is bound.
    /// Earlier calls return `Unfinished`; the challenge point is low-first.
    pub fn final_values(&self) -> Result<(F128, Vec<F128>), ChunkProductError> {
        match &self.weight {
            WeightState::Dense { engine, .. } => engine.final_values(),
            WeightState::Terms { state, .. } => state.final_values(),
            WeightState::Zero(weight) => Ok((
                *weight,
                self.columns.final_values().map_err(LazyRaError::from)?,
            )),
        }
    }
}

fn missing(kind: &'static str) -> SumcheckError<F128> {
    SumcheckError::MissingEvaluationSource { kind }
}

#[cfg(test)]
mod allocation_tests {
    use super::{checked_len, ChunkProductError};
    use jolt_field::F128Accumulator;

    #[test]
    fn overflowing_scratch_count_and_byte_size_are_typed_errors() {
        for elements in [None, Some(usize::MAX)] {
            assert!(matches!(
                checked_len::<F128Accumulator>(elements, "equality term scratch"),
                Err(ChunkProductError::AllocationSize {
                    buffer: "equality term scratch"
                })
            ));
        }
    }
}

#[cfg(all(test, feature = "test-utils"))]
#[expect(
    clippy::panic,
    clippy::unwrap_used,
    reason = "independent dense-engine contract assertions"
)]
mod dense_tests;
