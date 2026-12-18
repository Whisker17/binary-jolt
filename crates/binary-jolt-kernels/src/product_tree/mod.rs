//! Product forests over packed bit leaves: the prover side of a binary
//! exponent GKR.
//!
//! A forest has `C = 2^c` trees whose `R = 2^r` leaves are
//! `1 + (beta_i + 1) x_ij`, with bit `x_ij` at index `i + R j` of a packed
//! table. Node `(z, j)` of every level sits at index `j + C z`, so the column
//! variables bind first, and child `h` of node `(z, j)` is node `(A z + h, j)`
//! one level down. A layer stores its child tables interleaved, entry
//! `(p, h)` at `A p + h`. It proves `sum_p eq(r, p) prod_h V_h(p)`; round j's
//! summand is `eq(r_j, X) h_j(X)`, and each round returns `h_j`'s
//! coefficients for the eq-factored round format.
//!
//! [`ProductForest`] stores the node levels from four up, building level
//! four from `256`-entry subset-product tables shared by all columns. The
//! layers whose children sit lower read the packed bits: their first column
//! rounds run on per-block pattern tables, and only the bound children are
//! materialized afterwards.

mod batch;
mod dense;
mod layout;
mod leaves;
mod pattern;
mod sparse;
#[cfg(test)]
mod tests;

pub use batch::{
    linear_quotient, needs_root_columns, BatchedChildren, BatchedForest, BatchedForestLayers,
    BatchedLayer, BatchedTreeLayer, CpuForestLayers, LayerStep,
};
pub use leaves::{live_columns, window, BitLeaves, ProductForest, STORED_LEVEL, TABLE_LOG};

use self::{
    dense::DenseLayer,
    leaves::WordBank,
    pattern::{PairSums, PatternRounds},
    sparse::SparseColumns,
};
#[cfg(not(all(target_arch = "aarch64", target_feature = "aes")))]
use crate::round::bind_pair;
use crate::round::recipe::{self, Endpoint, EqEndpoint};
use crate::round::{coefficients_from_nodes, BinaryField, RoundError};
use jolt_field::{Accumulator, F128Accumulator, Field, F128};
use std::sync::OnceLock;
use thiserror::Error;

const ZERO: F128 = F128::from_raw(0);
const ONE: F128 = F128::from_raw(1);

#[derive(Clone, Copy, Debug, PartialEq, Eq, Error)]
pub enum ProductTreeError {
    #[error("arity 2^{arity_log} is not 2 or 4")]
    Arity { arity_log: u32 },
    #[error("a child table does not match its {vars}-variable point")]
    TableShape { vars: usize },
    #[error("expected at most {expected} bit words, got {got}")]
    Words { expected: usize, got: usize },
    #[error("expected {expected} row bases, got {got}")]
    Bases { expected: usize, got: usize },
    #[error("the layer arities do not cover the {row_log} row variables")]
    Layers { row_log: u32 },
    #[error("level {level} children are stored, not packed")]
    Level { level: u32 },
    #[error("the layer has no round left, or is not fully bound")]
    Bound,
    #[error(transparent)]
    Round(#[from] RoundError),
}

fn check_arity(arity_log: u32) -> Result<usize, ProductTreeError> {
    match arity_log {
        1 | 2 => Ok(1 << arity_log),
        _ => Err(ProductTreeError::Arity { arity_log }),
    }
}

/// Independent field lanes. The field backend uses NEON PMULL on AArch64,
/// including a precomputed multiplier for the transposed butterfly.
type F128x4 = [F128; 4];

#[inline(always)]
fn mul_four(a: F128x4, b: F128x4) -> F128x4 {
    std::array::from_fn(|i| a[i] * b[i])
}

#[cfg(all(target_arch = "aarch64", target_feature = "aes"))]
#[inline(always)]
fn fold_row<const A: usize>(mut low: [F128; A], mut high: [F128; A], challenge: F128) -> [F128; A] {
    // (high, low) -> (high + low, low + challenge * (high + low)).
    F128::transpose_butterfly_assign(&mut high, &mut low, challenge);
    low
}

#[cfg(not(all(target_arch = "aarch64", target_feature = "aes")))]
#[inline(always)]
fn fold_row<const A: usize>(low: [F128; A], high: [F128; A], challenge: F128) -> [F128; A] {
    std::array::from_fn(|i| bind_pair(low[i], high[i], challenge))
}

/// The CPU layer sums the selected endpoint and leading coefficient, then
/// the values at 2 and 3 for arity four. The leading term is the product of
/// the slopes, so neither quadratic needs to be evaluated at 4.
#[inline(always)]
fn product_evals(values: &[F128], slopes: &[F128], endpoint: Endpoint) -> [F128; 4] {
    match (values, slopes) {
        (&[a, b], &[da, db]) => {
            let at = match endpoint {
                Endpoint::Zero => a * b,
                Endpoint::One => (a + da) * (b + db),
            };
            [at, da * db, ZERO, ZERO]
        }
        (&[a, b, c, d], &[da, db, dc, dd]) => {
            let left = pair_evals([a, b], [da, db], endpoint);
            let right = pair_evals([c, d], [dc, dd], endpoint);
            mul_four(left, right)
        }
        _ => [ZERO; 4],
    }
}

#[inline(always)]
fn pair_evals(values: [F128; 2], slopes: [F128; 2], endpoint: Endpoint) -> [F128; 4] {
    quadratic_nodes(
        recipe::quadratic(&BinaryField, [values[0], slopes[0]], [values[1], slopes[1]]),
        endpoint,
    )
}

#[inline(always)]
fn quadratic_nodes([a, b, c]: [F128; 3], endpoint: Endpoint) -> [F128; 4] {
    let delta = b + c;
    let at = match endpoint {
        Endpoint::Zero => a,
        Endpoint::One => a + delta,
    };
    // PMULL keeps the four nodes in vector registers through the products.
    #[cfg(all(target_arch = "aarch64", target_feature = "aes"))]
    let two = {
        let mut shifted = F128Accumulator::default();
        shifted.fmadd_word(b, 2);
        shifted.fmadd_word(c, 4);
        a + shifted.reduce()
    };
    #[cfg(not(all(target_arch = "aarch64", target_feature = "aes")))]
    let two = a + (b + c.mul_x()).mul_x();
    [at, c, two, two + delta]
}

/// Weighted sums of [`product_evals`] over the pairs of one round.
#[derive(Clone, Copy, Default)]
struct RoundSums {
    lanes: [F128Accumulator; 4],
    constant: F128,
}

impl RoundSums {
    #[inline(always)]
    fn add_pair_of<const A: usize>(
        &mut self,
        weight: F128,
        low: [F128; A],
        high: [F128; A],
        endpoint: Endpoint,
    ) {
        if low[1..].iter().chain(&high[1..]).all(|&v| v == ONE) {
            self.add_linear::<A>(weight, low[0], high[0], endpoint);
            return;
        }
        let slopes: [F128; A] = std::array::from_fn(|h| low[h] + high[h]);
        self.add_of::<A>(weight, product_evals(&low, &slopes, endpoint));
    }

    /// Only the first child varies. Its degree-one polynomial contributes
    /// nothing to the leading coefficient of either supported arity.
    #[inline(always)]
    fn add_linear<const A: usize>(
        &mut self,
        weight: F128,
        low: F128,
        high: F128,
        endpoint: Endpoint,
    ) {
        if low == high {
            self.constant += if low == ONE { weight } else { low * weight };
            return;
        }
        self.lanes[0].fmadd(weight, endpoint.select(low, high));
        if A == 4 {
            let slope = low + high;
            let two = low + slope.mul_x();
            self.lanes[2].fmadd(weight, two);
            self.lanes[3].fmadd(weight, two + slope);
        }
    }

    #[inline(always)]
    fn add_of<const A: usize>(&mut self, weight: F128, evals: F128x4) {
        // The four unreduced products share the swapped limbs of the weight.
        // Each lane reduces once when the equality block closes.
        self.lanes[0].fmadd(evals[0], weight);
        self.lanes[1].fmadd(evals[1], weight);
        if A == 4 {
            self.lanes[2].fmadd(evals[2], weight);
            self.lanes[3].fmadd(evals[3], weight);
        }
    }

    #[inline(always)]
    fn add_one(&mut self, weight: F128) {
        self.constant += weight;
    }

    fn scaled_of<const A: usize>(self, scale: F128) -> [F128; 4] {
        let padding = sparse::constant_evals(A, self.constant);
        std::array::from_fn(|i| {
            if i < A {
                (self.lanes[i].reduce() + padding[i]) * scale
            } else {
                ZERO
            }
        })
    }
}

fn add_evals(left: [F128; 4], right: [F128; 4]) -> [F128; 4] {
    let [l0, l1, l2, l3] = left;
    let [r0, r1, r2, r3] = right;
    [l0 + r0, l1 + r1, l2 + r2, l3 + r3]
}

/// A layer's children as [`ProductForest::into_layers`] hands them out.
#[derive(Clone)]
pub enum LayerChildren<'a> {
    /// Stored nodes, interleaved: entry `(p, h)` at `A p + h`.
    Stored(Vec<F128>),
    /// The level-`level` nodes over packed bits, `level <= TABLE_LOG`.
    Packed { leaves: BitLeaves<'a>, level: u32 },
}

/// Number of early column rounds that retain at most 256 pattern values per
/// row block and no more values than the children they represent.
pub fn pattern_rounds(level: u32, column_log: u32) -> usize {
    if level > TABLE_LOG {
        return 0;
    }
    (0..(TABLE_LOG + 1 - level) as usize)
        .take_while(|&bound| ((1usize << level) << bound) + bound <= column_log as usize)
        .count()
}

/// Cached interpolation for a product layer's normalized quotient rounds.
/// Batched and device rounds return one endpoint and the raw nodes `2..=A`.
/// This owner reconstructs the other endpoint from the running claim.
#[derive(Clone, Copy)]
pub struct ProductRoundInterpolation {
    arity: usize,
    /// `1 / prod_{m != k} (k + m)` over the raw nodes `k, m` in `0..=A`: the
    /// leading coefficient of `h_j` is their dot product with its values.
    leading_weights: [F128; 5],
}

impl ProductRoundInterpolation {
    pub fn new(arity_log: u32) -> Result<Self, ProductTreeError> {
        static BINARY: OnceLock<Result<ProductRoundInterpolation, ProductTreeError>> =
            OnceLock::new();
        static QUATERNARY: OnceLock<Result<ProductRoundInterpolation, ProductTreeError>> =
            OnceLock::new();
        let arity = check_arity(arity_log)?;
        let cache = if arity == 2 { &BINARY } else { &QUATERNARY };
        *cache.get_or_init(|| Self::for_arity(arity, arity_log))
    }

    fn for_arity(arity: usize, arity_log: u32) -> Result<Self, ProductTreeError> {
        let mut leading_weights = [ZERO; 5];
        for (k, weight) in (0..=arity as u128).zip(&mut leading_weights) {
            *weight = (0..=arity as u128)
                .filter(|&m| m != k)
                .map(|m| F128::from_raw(k ^ m))
                .product::<F128>()
                .inverse()
                .ok_or(ProductTreeError::Arity { arity_log })?;
        }
        Ok(Self {
            arity,
            leading_weights,
        })
    }

    pub fn coefficients(
        &self,
        coordinate: F128,
        claim: F128,
        evals: &[F128],
    ) -> Result<Vec<F128>, ProductTreeError> {
        if evals.len() != self.arity {
            return Err(ProductTreeError::TableShape { vars: self.arity });
        }
        let [at_zero, at_one] = endpoints(coordinate, claim, evals[0]);
        let upper = &evals[1..];
        let leading = [at_zero, at_one]
            .iter()
            .chain(upper)
            .zip(&self.leading_weights)
            .map(|(&value, &weight)| value * weight)
            .sum();
        Ok(coefficients_from_nodes(
            self.arity,
            at_zero,
            leading,
            at_one,
            &upper[..self.arity - 2],
        )?)
    }
}

fn endpoints(coordinate: F128, claim: F128, evaluated: F128) -> [F128; 2] {
    let endpoint = match coordinate.inverse() {
        Some(inverse_coordinate) => EqEndpoint::Zero {
            value: evaluated,
            inverse_coordinate,
        },
        None => EqEndpoint::One { value: evaluated },
    };
    recipe::eq_endpoints(&BinaryField, coordinate, claim, endpoint)
}

/// The transcript's next action for a product layer, independent of storage.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LayerAdvance {
    Empty,
    First { endpoint: Endpoint },
    BindAndRound { challenge: F128, endpoint: Endpoint },
    Finish { challenge: F128 },
}

impl LayerAdvance {
    /// `bound` counts restrictions already applied. A challenge, when
    /// present, binds coordinate `bound` before the next message.
    pub fn checked(
        point: &[F128],
        bound: usize,
        challenge: Option<F128>,
    ) -> Result<Self, ProductTreeError> {
        match (point.get(bound), challenge) {
            (None, None) if point.is_empty() && bound == 0 => Ok(Self::Empty),
            (Some(&coordinate), None) if bound == 0 => Ok(Self::First {
                endpoint: round_endpoint(coordinate),
            }),
            (Some(_), Some(challenge)) => match point.get(bound + 1) {
                Some(&coordinate) => Ok(Self::BindAndRound {
                    challenge,
                    endpoint: round_endpoint(coordinate),
                }),
                None => Ok(Self::Finish { challenge }),
            },
            _ => Err(ProductTreeError::Bound),
        }
    }
}

fn round_endpoint(coordinate: F128) -> Endpoint {
    if coordinate == ZERO {
        Endpoint::One
    } else {
        Endpoint::Zero
    }
}

/// One product layer, from its first round to its child values.
pub struct LayerProver<'a> {
    stage: Stage<'a>,
    point: Vec<F128>,
    bound: usize,
    interpolation: ProductRoundInterpolation,
}

enum Stage<'a> {
    Pattern(PatternRounds<'a>),
    Words(WordBank),
    Materialized(MaterializedLayer),
}

enum MaterializedLayer {
    Dense(DenseLayer),
    Sparse(SparseColumns),
}

impl MaterializedLayer {
    fn round(&self, endpoint: Endpoint) -> Result<[F128; 4], ProductTreeError> {
        match self {
            Self::Dense(dense) => dense.round(endpoint),
            Self::Sparse(sparse) => Ok(sparse.round(endpoint)),
        }
    }

    fn bind(
        &mut self,
        challenge: F128,
        point: &[F128],
        endpoint: Option<Endpoint>,
    ) -> Result<[F128; 4], ProductTreeError> {
        match self {
            Self::Dense(dense) => dense.bind(challenge, endpoint),
            Self::Sparse(sparse) => {
                let (dense, evals) = sparse.bind(challenge, point, endpoint)?;
                if let Some(dense) = dense {
                    *self = Self::Dense(dense);
                }
                Ok(evals)
            }
        }
    }
}

impl<'a> LayerProver<'a> {
    pub fn new(
        children: LayerChildren<'a>,
        arity_log: u32,
        point: &[F128],
    ) -> Result<Self, ProductTreeError> {
        Self::with_pair_sums(children, arity_log, point, PairSums::Threshold)
    }

    fn from_words(
        bank: WordBank,
        arity_log: usize,
        point: &[F128],
    ) -> Result<Self, ProductTreeError> {
        if arity_log != 2 || point.len() != bank.words.len().ilog2() as usize {
            return Err(ProductTreeError::TableShape { vars: point.len() });
        }
        Ok(Self {
            stage: Stage::Words(bank),
            point: point.to_vec(),
            bound: 0,
            interpolation: ProductRoundInterpolation::new(2)?,
        })
    }

    fn with_pair_sums(
        children: LayerChildren<'a>,
        arity_log: u32,
        point: &[F128],
        pair_sums: PairSums,
    ) -> Result<Self, ProductTreeError> {
        let interpolation = ProductRoundInterpolation::new(arity_log)?;
        let arity = interpolation.arity;
        let stage = match children {
            LayerChildren::Stored(values) => Stage::Materialized(MaterializedLayer::Dense(
                DenseLayer::new(values, arity, point)?,
            )),
            LayerChildren::Packed { leaves, level } => {
                let mut pattern = PatternRounds::new(leaves, level, arity, point, pair_sums)?;
                if pattern.is_done() {
                    Stage::Materialized(pattern.materialize(point, false, None)?.0)
                } else {
                    Stage::Pattern(pattern)
                }
            }
        };
        Ok(Self {
            stage,
            point: point.to_vec(),
            bound: 0,
            interpolation,
        })
    }

    /// The next round's `h_j`: its `A + 1` coefficients, constant first.
    /// `claim` is the running claim `(1 + r_j) h_j(0) + r_j h_j(1)`. The
    /// stages supply one endpoint, the leading coefficient, and (at arity
    /// four) values at 2 and 3. The claim fixes the other endpoint.
    pub fn round(&self, claim: F128) -> Result<Vec<F128>, ProductTreeError> {
        let coordinate = *self.point.get(self.bound).ok_or(ProductTreeError::Bound)?;
        self.coefficients(claim, self.evaluate(round_endpoint(coordinate))?)
    }

    /// Binds the previous challenge and returns the next normalized round.
    /// The final bind and an empty domain yield no message.
    pub fn advance(
        &mut self,
        challenge: Option<F128>,
        claim: F128,
    ) -> Result<Option<Vec<F128>>, ProductTreeError> {
        let evals = match LayerAdvance::checked(&self.point, self.bound, challenge)? {
            LayerAdvance::Empty => return Ok(None),
            LayerAdvance::First { endpoint } => self.evaluate(endpoint)?,
            LayerAdvance::BindAndRound {
                challenge,
                endpoint,
            } => self.bind_and_evaluate(challenge, Some(endpoint))?,
            LayerAdvance::Finish { challenge } => {
                self.bind(challenge)?;
                return Ok(None);
            }
        };
        self.coefficients(claim, evals).map(Some)
    }

    fn evaluate(&self, endpoint: Endpoint) -> Result<[F128; 4], ProductTreeError> {
        match &self.stage {
            Stage::Words(bank) => bank.round(&self.point, endpoint),
            Stage::Pattern(pattern) => pattern.round(endpoint),
            Stage::Materialized(layer) => layer.round(endpoint),
        }
    }

    fn coefficients(&self, claim: F128, evals: [F128; 4]) -> Result<Vec<F128>, ProductTreeError> {
        let coordinate = *self.point.get(self.bound).ok_or(ProductTreeError::Bound)?;
        let [at_zero, at_one] = endpoints(coordinate, claim, evals[0]);
        let arity = self.interpolation.arity;
        Ok(coefficients_from_nodes(
            arity,
            at_zero,
            evals[1],
            at_one,
            &evals[2..arity],
        )?)
    }

    pub fn bind(&mut self, challenge: F128) -> Result<(), ProductTreeError> {
        self.bind_and_evaluate(challenge, None).map(drop)
    }

    /// Applies the final challenge to a nonempty layer.
    pub fn finish(&mut self, challenge: F128) -> Result<(), ProductTreeError> {
        match LayerAdvance::checked(&self.point, self.bound, Some(challenge))? {
            LayerAdvance::Finish { .. } => self.bind(challenge),
            _ => Err(ProductTreeError::Bound),
        }
    }

    fn bind_and_evaluate(
        &mut self,
        challenge: F128,
        endpoint: Option<Endpoint>,
    ) -> Result<[F128; 4], ProductTreeError> {
        let next = self.bound.checked_add(1).ok_or(ProductTreeError::Bound)?;
        let point = self.point.get(next..).ok_or(ProductTreeError::Bound)?;
        let evals = match &mut self.stage {
            Stage::Pattern(pattern) => {
                if let Some((dense, evals)) = pattern.bind(challenge, point, endpoint)? {
                    self.stage = Stage::Materialized(dense);
                    evals
                } else if let Some(endpoint) = endpoint {
                    pattern.round(endpoint)?
                } else {
                    [ZERO; 4]
                }
            }
            Stage::Words(bank) => {
                let (dense, evals) = bank.bind(challenge, point, endpoint)?;
                self.stage = Stage::Materialized(MaterializedLayer::Dense(dense));
                evals
            }
            Stage::Materialized(layer) => layer.bind(challenge, point, endpoint)?,
        };
        self.bound = next;
        Ok(evals)
    }

    /// The child values at the bound point, once every variable is bound.
    pub fn children(&self) -> Result<Vec<F128>, ProductTreeError> {
        match &self.stage {
            Stage::Materialized(MaterializedLayer::Dense(dense)) => dense.children(),
            Stage::Words(_)
            | Stage::Pattern(_)
            | Stage::Materialized(MaterializedLayer::Sparse(_)) => Err(ProductTreeError::Bound),
        }
    }
}
