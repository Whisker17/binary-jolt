//! Low-variable-first points for the RV64I binary protocol.
//!
//! `eq(x,y)` is the equality extension, `lt(x,y)` extends `[x < y]`, and
//! `next(x,y)` extends `[y = x + 1]` without wrap. `lift` extends the 64 bits
//! of a word. `chunk` extends a full digit selector, reconstructing digit zero
//! as the complement of the stored indicators. Lengths are checked before
//! calling the polynomial layer's infallible evaluators.
//!
//! `eq` and `lt` use the factor `1 + x + y`, which is the equality extension of
//! one coordinate only in characteristic 2. The `JoltField` bound does not
//! enforce that; the protocol instantiates every helper at `F128`.

use crate::field::add_product;
use crate::ids::Router;
use crate::public::routes::Factor;
use binary_jolt_arith::bytecode::ApertureError;
use binary_jolt_arith::{BitLinearMap, BitsRow, Chunk, Configuration, NibbleLinearMap};
use jolt_field::{JoltField, F128};
/// Opens a register selector at its reflected low address bit.
pub fn reflect_register<F: JoltField>(address: &[F], cycle: &[F]) -> Vec<F> {
    let mut point = Vec::with_capacity(address.len() + cycle.len());
    if let Some((&low, high)) = address.split_first() {
        point.push(low + F::one());
        point.extend_from_slice(high);
    }
    point.extend_from_slice(cycle);
    point
}

#[cfg(test)]
use std::cell::Cell;
use std::ops::Range;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, OnceLock};
use thiserror::Error;

#[derive(Debug, Clone, PartialEq, Eq, Error)]
/// Invalid point dimensions, integer vertices, required columns or public I/O support.
pub enum PointsError {
    #[error(transparent)]
    BytecodeAperture(#[from] ApertureError),
    #[error("bytecode consumer folds are not implemented for {configuration}")]
    BytecodeConfiguration { configuration: Configuration },
    #[error("point has {actual} coordinates, expected {expected}")]
    /// The provided coordinate count differs from the required count.
    Dimension { expected: usize, actual: usize },
    #[error("index {index} does not fit a point of {variables} coordinates")]
    /// The integer vertex is outside the representable point domain.
    Index { index: usize, variables: usize },
    #[error("column {column} is absent from the column values")]
    /// A chunk indicator references a column absent from the supplied values.
    MissingColumn { column: usize },
    #[error("cannot allocate an equality table for {variables} coordinates")]
    /// The table's capacity or byte size is unrepresentable, or reservation failed.
    Allocation { variables: usize },
    #[error("nonzero public word at {index} lies outside mask {mask_start}..{mask_end}")]
    /// Public output-check values must be zero outside the mask.
    PublicWordOutsideMask {
        index: usize,
        mask_start: usize,
        mask_end: usize,
    },
    #[error("index {index} is outside a table of {entries} entries")]
    /// A lookup index is outside the actual table, including non-cube tables.
    TableIndex { index: usize, entries: usize },
    #[error("router {router:?} reads no factor {factor:?}")]
    /// A slot lookup names a factor outside the router's source list; only a static
    /// mismatch between a caller and `routes::source_list` reaches it.
    MissingFactor { router: Router, factor: Factor },
    #[error("the lane route RAM order of configuration mask {mask} lists bit {bit} twice")]
    /// A lane route template defect, which the build rejects for the embedded asset.
    RamOrderDuplicate { mask: usize, bit: usize },
    #[error("the lane route RAM order of configuration mask {mask} omits bit {bit}, which its wires read")]
    /// A lane route template defect, which the build rejects for the embedded asset.
    RamOrderMissing { mask: usize, bit: usize },
}

/// Converts a low-variable-first point to the most-significant-variable-first order of `jolt-poly`.
pub fn to_high_to_low<F: Copy>(point: &[F]) -> Vec<F> {
    point.iter().rev().copied().collect()
}

/// Evaluates the equality extension on low-variable-first points of equal length,
/// with one multiplication per coordinate. Returns `Dimension` if their lengths differ.
pub fn eq<F: JoltField>(x: &[F], y: &[F]) -> Result<F, PointsError> {
    if x.len() != y.len() {
        return Err(PointsError::Dimension {
            expected: x.len(),
            actual: y.len(),
        });
    }
    Ok(x.iter().zip(y).map(|(x, y)| F::one() + *x + *y).product())
}

/// Evaluates equality with the integer vertex whose bit `i` is coordinate `i`.
/// Returns `Index` if the index does not fit or the point exceeds the machine-word bit width.
pub fn eq_index<F: JoltField>(point: &[F], index: usize) -> Result<F, PointsError> {
    if point.len() > usize::BITS as usize
        || (point.len() < usize::BITS as usize && index >= 1_usize << point.len())
    {
        return Err(PointsError::Index {
            index,
            variables: point.len(),
        });
    }
    Ok(point
        .iter()
        .enumerate()
        .map(|(bit, coordinate)| {
            if (index >> bit) & 1 != 0 {
                *coordinate
            } else {
                F::one() - *coordinate
            }
        })
        .product())
}

/// Allocates one equality table in low-variable-first index order, expanding it
/// serially with `2^n - 2` multiplications for a nonempty point. Rejects dimensions that cannot be
/// shifted on this host before allocating.
pub fn equality_table<F: JoltField>(point: &[F]) -> Result<Vec<F>, PointsError> {
    let maximum = usize::BITS as usize - 1;
    if point.len() > maximum {
        return Err(PointsError::Dimension {
            expected: maximum,
            actual: point.len(),
        });
    }
    let allocation_error = || PointsError::Allocation {
        variables: point.len(),
    };
    let shift = u32::try_from(point.len()).map_err(|_| allocation_error())?;
    let elements = 1_usize.checked_shl(shift).ok_or_else(allocation_error)?;
    let maximum_bytes = usize::try_from(isize::MAX).map_err(|_| allocation_error())?;
    let bytes = elements
        .checked_mul(std::mem::size_of::<F>())
        .ok_or_else(allocation_error)?;
    if elements > maximum_bytes || bytes > maximum_bytes {
        return Err(allocation_error());
    }
    let mut weights = Vec::new();
    weights
        .try_reserve_exact(elements)
        .map_err(|_| allocation_error())?;
    let Some((first, rest)) = point.split_first() else {
        weights.push(F::one());
        return Ok(weights);
    };
    weights.extend([F::one() - *first, *first]);
    expand_equality_table(rest, &mut weights);
    Ok(weights)
}

/// Equality tables for windows of one point, indexed by the window endpoints.
#[derive(Default)]
pub(crate) struct EqualityWindows {
    tables: Vec<Option<Arc<Vec<F128>>>>,
}

impl EqualityWindows {
    pub(crate) fn table(
        &mut self,
        point: &[F128],
        window: Range<usize>,
    ) -> Result<&Arc<Vec<F128>>, PointsError> {
        let coordinates = point.get(window.clone()).ok_or(PointsError::Dimension {
            expected: window.end,
            actual: point.len(),
        })?;
        let index = window.end * (window.end + 1) / 2 + window.start;
        if index >= self.tables.len() {
            self.tables.resize_with(index + 1, || None);
        }
        let table = self.tables.get_mut(index).ok_or(PointsError::Index {
            index,
            variables: point.len(),
        })?;
        if table.is_none() {
            *table = Some(Arc::new(equality_table(coordinates)?));
        }
        table.as_ref().ok_or(PointsError::Index {
            index,
            variables: point.len(),
        })
    }
}

/// Fills the checked column domain of a family tensor factor.
pub(crate) fn fill_family_equality_table<F: JoltField>(
    point: &[F],
    scale: Option<F>,
    weights: &mut Vec<F>,
) -> Result<(), PointsError> {
    let allocation_error = || PointsError::Allocation {
        variables: point.len(),
    };
    let shift = u32::try_from(point.len()).map_err(|_| allocation_error())?;
    let elements = 1_usize.checked_shl(shift).ok_or_else(allocation_error)?;
    weights
        .try_reserve_exact(elements.saturating_sub(weights.len()))
        .map_err(|_| allocation_error())?;
    weights.clear();
    let Some((first, rest)) = point.split_first() else {
        weights.push(scale.unwrap_or_else(F::one));
        return Ok(());
    };
    let (low, high) = match scale {
        Some(scale) => {
            let high = scale * *first;
            (scale - high, high)
        }
        None => (F::one() - *first, *first),
    };
    weights.extend([low, high]);
    expand_equality_table(rest, weights);
    Ok(())
}

/// Writes the equality table into a zeroed slice of length `1 << point.len()`.
#[inline]
pub(crate) fn fill_eq_table_slice<F: JoltField>(point: &[F], out: &mut [F]) {
    if let Some(first) = out.first_mut() {
        *first = F::one();
    }
    expand_equality_slice(point, out, 1);
}

#[inline(always)]
fn expand_equality_slice<F: JoltField>(rest: &[F], out: &mut [F], mut prefix: usize) {
    for &coordinate in rest {
        if !coordinate.is_zero() {
            let (low, high) = out.split_at_mut(prefix);
            for (l, h) in low.iter_mut().zip(high) {
                *h = *l * coordinate;
                *l -= *h;
            }
        }
        prefix *= 2;
    }
}

#[inline(always)]
fn expand_equality_table<F: JoltField>(rest: &[F], weights: &mut Vec<F>) {
    let prefix = weights.len();
    weights.resize(prefix << rest.len(), F::zero());
    expand_equality_slice(rest, weights, prefix);
}

/// Restricts the high variables first, leaving the low variables in index order.
pub(crate) fn fold_high<'a, 'b>(
    entries: &'a [F128],
    point: impl DoubleEndedIterator<Item = &'b F128>,
    scratch: &'a mut Vec<F128>,
) -> &'a [F128] {
    let mut point = point.rev();
    let Some(&first) = point.next() else {
        return entries;
    };
    let (low, high) = entries.split_at(entries.len() / 2);
    scratch.clear();
    scratch.extend(
        low.iter()
            .zip(high)
            .map(|(&a, &b)| add_product(a, first, a + b)),
    );
    #[cfg(test)]
    PAIR_FOLDS.with(|count| count.set(count.get() + scratch.len()));
    for &coordinate in point {
        let half = scratch.len() / 2;
        let (low, high) = scratch.split_at_mut(half);
        for (a, &b) in low.iter_mut().zip(high.iter()) {
            *a = add_product(*a, coordinate, *a + b);
        }
        #[cfg(test)]
        PAIR_FOLDS.with(|count| count.set(count.get() + half));
        scratch.truncate(half);
    }
    scratch
}

#[cfg(test)]
thread_local! {
    pub(crate) static PAIR_FOLDS: Cell<usize> = const { Cell::new(0) };
}

/// Materializes at most 2,048 equality weights in low-variable-first index order.
pub(crate) fn eq_table<F: JoltField>(point: &[F]) -> Result<Vec<F>, PointsError> {
    if point.len() > 11 {
        return Err(PointsError::Dimension {
            expected: 11,
            actual: point.len(),
        });
    }
    equality_table(point)
}

/// Holds the two address halves for a pass, with no intermediate prefix copies.
pub(crate) fn split_eq_tables<F: JoltField>(point: &[F]) -> Result<(Vec<F>, Vec<F>), PointsError> {
    let (low, high) = point.split_at(point.len() / 2);
    Ok((equality_table(low)?, equality_table(high)?))
}

/// Evaluates the extension of unsigned `x < y`, with low-variable-first integer bits.
/// Returns `Dimension` if the point lengths differ.
pub fn lt<F: JoltField>(x: &[F], y: &[F]) -> Result<F, PointsError> {
    if x.len() != y.len() {
        return Err(PointsError::Dimension {
            expected: x.len(),
            actual: y.len(),
        });
    }
    Ok(x.iter().zip(y).fold(F::zero(), |less, (x, y)| {
        if y.is_zero() {
            (F::one() - *x) * less
        } else if *y == F::one() {
            F::one() - *x + *x * less
        } else {
            (F::one() - *x) * *y + (F::one() + *x + *y) * less
        }
    }))
}

/// Evaluates the extension of `y = x + 1` without wrap, with low-variable-first integer bits,
/// in `4n` multiplications. The carry stops at the lowest bit `k` with `x_k = 0`, `y_k = 1`;
/// below it `x` is all ones and `y` all zeros, and above it they agree.
/// Returns `Dimension` if the point lengths differ.
pub fn next<F: JoltField>(x: &[F], y: &[F]) -> Result<F, PointsError> {
    if x.len() != y.len() {
        return Err(PointsError::Dimension {
            expected: x.len(),
            actual: y.len(),
        });
    }
    let (successor, _) =
        x.iter()
            .zip(y)
            .fold((F::zero(), F::one()), |(successor, carry), (x, y)| {
                let xy = *x * *y;
                let equal = F::one() - *x - *y + xy + xy;
                (successor * equal + carry * (*y - xy), carry * (*x - xy))
            });
    Ok(successor)
}

/// The lifted RAM address `Σ_i lift_i·bit_i` from stored indicator values at
/// one cycle point. The low bits are the first `Pos` digit's and the higher
/// bits the RAM chunks' in order, as for the `RamAddress` router source.
pub fn ram_address<F: JoltField>(
    pos: Chunk,
    ram: &[Chunk],
    lift: &WordLift<F>,
    columns: &[F],
) -> Result<F, PointsError> {
    let mut address = F::zero();
    visit_ram_address(pos, ram, lift, |column, weight| {
        address += weight
            * *columns
                .get(column)
                .ok_or(PointsError::MissingColumn { column })?;
        Ok(())
    })?;
    Ok(address)
}

pub(crate) fn visit_ram_address<F: JoltField>(
    pos: Chunk,
    ram: &[Chunk],
    lift: &WordLift<F>,
    mut visit: impl FnMut(usize, F) -> Result<(), PointsError>,
) -> Result<(), PointsError> {
    let mut weights = lift.weights().iter();
    for chunk in std::iter::once(&pos).chain(ram) {
        for bit in 0..chunk.bits() {
            let weight = weights.next().ok_or(PointsError::Index {
                index: 64,
                variables: 6,
            })?;
            let mask = chunk.digit_bit_mask(bit).map_err(|_| PointsError::Index {
                index: usize::from(bit),
                variables: usize::from(chunk.bits()),
            })?;
            for digit in (1..=chunk.indicators()).filter(|digit| (mask >> (digit - 1)) & 1 != 0) {
                let column = usize::from(chunk.start()) + digit - 1;
                visit(column, *weight)?;
            }
        }
    }
    Ok(())
}

/// Reads the nonwrapping successor weight from an existing equality table.
/// Returns `None` for an index outside that table.
pub fn shifted_next_weight<F: JoltField>(weights: &[F], index: usize) -> Option<F> {
    if index >= weights.len() {
        None
    } else if let Some(previous) = index.checked_sub(1) {
        weights.get(previous).copied()
    } else {
        Some(F::zero())
    }
}

/// The lift `word ↦ Σ_i word_i·eq(point, i)` at a six-coordinate low-variable-first
/// bit point. Words are summed from the bit weights until those sums have spent as
/// many additions as lookup tables cost; the tables are then built once and serve
/// the remaining words. Short passes use compact nibble tables.
pub struct WordLift<F: JoltField> {
    weights: [F; 64],
    kind: TableKind,
    /// `Relaxed` suffices: every path returns the same sum, so a stale count only
    /// moves the word at which the tables are built, and `OnceLock` builds them once.
    additions: AtomicUsize,
    tables: OnceLock<WordLiftMap<F>>,
}

#[derive(Clone, Copy)]
enum TableKind {
    Byte,
    Nibble,
}

enum WordLiftMap<F: JoltField> {
    Byte(Box<BitLinearMap<F>>),
    Nibble(Box<NibbleLinearMap<F>>),
}

impl<F: JoltField> WordLiftMap<F> {
    fn new(weights: &[F; 64], kind: TableKind) -> Self {
        match kind {
            TableKind::Byte => Self::Byte(Box::new(BitLinearMap::new(weights))),
            TableKind::Nibble => Self::Nibble(Box::new(NibbleLinearMap::new(weights))),
        }
    }

    #[inline]
    fn evaluate(&self, word: u64) -> F {
        match self {
            Self::Byte(map) => map.evaluate(word),
            Self::Nibble(map) => map.evaluate(word),
        }
    }
}

#[inline]
fn fold_word_products<F: JoltField>(
    pairs: impl Iterator<Item = (u64, F)>,
    sum: F,
    lift: impl Fn(u64) -> F,
) -> F {
    pairs.fold(sum, |sum, (word, weight)| {
        if word == 0 {
            sum
        } else {
            sum + weight * lift(word)
        }
    })
}

impl<F: JoltField> WordLift<F> {
    /// Returns `Dimension` unless the point has six coordinates.
    pub fn new(point: &[F]) -> Result<Self, PointsError> {
        Ok(Self::with_weights(
            Self::point_weights(point)?,
            TableKind::Byte,
        ))
    }

    /// Chooses the tables a later build makes: nibble tables for fewer than 512
    /// words, byte tables otherwise. Returns `Dimension` unless the point has six
    /// coordinates.
    pub fn new_for_words(point: &[F], words: usize) -> Result<Self, PointsError> {
        let kind = if words < 512 {
            TableKind::Nibble
        } else {
            TableKind::Byte
        };
        Ok(Self::with_weights(Self::point_weights(point)?, kind))
    }

    pub(crate) fn from_bit_weights(weights: [F; 64]) -> Self {
        Self::with_weights(weights, TableKind::Byte)
    }

    fn with_weights(weights: [F; 64], kind: TableKind) -> Self {
        Self {
            weights,
            kind,
            additions: AtomicUsize::new(0),
            tables: OnceLock::new(),
        }
    }

    fn point_weights(point: &[F]) -> Result<[F; 64], PointsError> {
        if point.len() != 6 {
            return Err(PointsError::Dimension {
                expected: 6,
                actual: point.len(),
            });
        }
        eq_table(point)?
            .try_into()
            .map_err(|values: Vec<F>| PointsError::Dimension {
                expected: 64,
                actual: values.len(),
            })
    }

    /// The lifts `word ↦ coefficient * self.evaluate(word)`, with byte tables.
    pub fn scaled<const N: usize>(&self, coefficients: [F; N]) -> [Self; N] {
        coefficients.map(|coefficient| {
            Self::with_weights(
                self.weights.map(|weight| coefficient * weight),
                TableKind::Byte,
            )
        })
    }

    /// The bit weights, low bit first: weight `i` is the lift of the word `1 << i`.
    pub(crate) fn weights(&self) -> &[F; 64] {
        &self.weights
    }

    #[inline]
    pub fn evaluate(&self, word: u64) -> F {
        let table_additions = match self.kind {
            TableKind::Byte => BitLinearMap::<F>::ADDITIONS,
            TableKind::Nibble => NibbleLinearMap::<F>::ADDITIONS,
        };
        match self.tables.get() {
            Some(tables) => tables.evaluate(word),
            None if self.additions.load(Ordering::Relaxed) < table_additions => self.sum(word),
            None => self
                .tables
                .get_or_init(|| WordLiftMap::new(&self.weights, self.kind))
                .evaluate(word),
        }
    }

    /// Sums paired nonzero words and weights, selecting initialized tables once
    /// for the remaining pass after the sparse sums reach their build cost.
    pub(crate) fn weighted_sum(&self, words: &[u64], weights: &[F]) -> F {
        let mut pairs = words.iter().copied().zip(weights.iter().copied());
        let mut sum = F::zero();
        loop {
            if let Some(tables) = self.tables.get() {
                return match tables {
                    WordLiftMap::Byte(map) => {
                        fold_word_products(pairs, sum, |word| map.evaluate(word))
                    }
                    WordLiftMap::Nibble(map) => {
                        fold_word_products(pairs, sum, |word| map.evaluate(word))
                    }
                };
            }
            let Some((word, weight)) = pairs.next() else {
                return sum;
            };
            if word != 0 {
                sum += weight * self.evaluate(word);
            }
        }
    }

    #[inline(never)]
    fn sum(&self, word: u64) -> F {
        let mut sum = F::zero();
        let mut additions = 0;
        for (byte, weights) in word
            .to_le_bytes()
            .into_iter()
            .zip(self.weights.as_chunks::<8>().0)
        {
            let mut rest = byte;
            for weight in weights {
                if rest == 0 {
                    break;
                }
                if rest & 1 != 0 {
                    sum += *weight;
                    additions += 1;
                }
                rest >>= 1;
            }
        }
        let _spent = self.additions.fetch_add(additions, Ordering::Relaxed);
        sum
    }
}

/// Evaluates the 64-bit table of a word at a six-coordinate low-variable-first bit point.
/// Returns `Dimension` for any other point length.
pub fn lift<F: JoltField>(word: u64, point: &[F]) -> Result<F, PointsError> {
    Ok(WordLift::new(point)?.evaluate(word))
}

/// Evaluates the full digit selector in low-variable-first digit order, reconstructing digit zero from stored columns.
/// Returns `Dimension` for the wrong digit width or `MissingColumn` when a required indicator is absent.
pub fn chunk<F: JoltField>(
    descriptor: Chunk,
    point: &[F],
    columns: &[F],
) -> Result<F, PointsError> {
    ChunkWeights::new(descriptor, point)?.evaluate(columns)
}

/// Prepared digit weights shared by a pass over stored chunk indicators.
pub struct ChunkWeights<F: JoltField> {
    descriptor: Chunk,
    weights: Vec<F>,
}

impl<F: JoltField> ChunkWeights<F> {
    /// Checks the digit width before building its equality table.
    pub fn new(descriptor: Chunk, point: &[F]) -> Result<Self, PointsError> {
        let expected = usize::from(descriptor.bits());
        if point.len() != expected {
            return Err(PointsError::Dimension {
                expected,
                actual: point.len(),
            });
        }
        let mut weights = eq_table(point)?;
        if let Some((zero, differences)) = weights.split_first_mut() {
            for difference in differences {
                *difference -= *zero;
            }
        }
        Ok(Self {
            descriptor,
            weights,
        })
    }

    /// Evaluates the affine selector from packed indicators, including rows with
    /// multiple indicators set, without field multiplications.
    pub fn evaluate_packed(&self, row: &BitsRow) -> F {
        let stored = self.descriptor.stored(row);
        let Some((zero, differences)) = self.weights.split_first() else {
            return F::zero();
        };
        differences
            .iter()
            .enumerate()
            .filter(|(indicator, _)| stored & (1_u64 << indicator) != 0)
            .fold(*zero, |value, (_, difference)| value + *difference)
    }

    /// Reconstructs digit zero from the stored indicators; missing columns return an error.
    pub fn evaluate(&self, columns: &[F]) -> Result<F, PointsError> {
        let variables = usize::from(self.descriptor.bits());
        let zero = self.weights.first().copied().ok_or(PointsError::Index {
            index: 0,
            variables,
        })?;
        (1..=self.descriptor.indicators()).try_fold(zero, |sum, digit| {
            let column = usize::from(self.descriptor.start()) + digit - 1;
            let value = columns
                .get(column)
                .ok_or(PointsError::MissingColumn { column })?;
            let weight = self.weights.get(digit).copied().ok_or(PointsError::Index {
                index: digit,
                variables,
            })?;
            Ok(sum + weight * *value)
        })
    }

    /// Evaluates the selector at the complemented point `1 + a` from this table:
    /// over characteristic two `eq(1 + a, d) = eq(a, d XOR (2^w - 1))`, so the
    /// complemented table is this one read at complemented digits.
    pub fn evaluate_complement(&self, columns: &[F]) -> Result<F, PointsError> {
        let variables = usize::from(self.descriptor.bits());
        let mask = self.descriptor.indicators();
        // `weights[d] - weights[0]` for `d > 0`, and zero for `d = 0`.
        let difference = |digit: usize| -> Result<F, PointsError> {
            match digit {
                0 => Ok(F::zero()),
                _ => self.weights.get(digit).copied().ok_or(PointsError::Index {
                    index: digit,
                    variables,
                }),
            }
        };
        let zero = self.weights.first().copied().ok_or(PointsError::Index {
            index: 0,
            variables,
        })?;
        let flipped_zero = difference(mask)?;
        (1..=mask).try_fold(zero + flipped_zero, |sum, digit| {
            let column = usize::from(self.descriptor.start()) + digit - 1;
            let value = columns
                .get(column)
                .ok_or(PointsError::MissingColumn { column })?;
            Ok(sum + (difference(digit ^ mask)? - flipped_zero) * *value)
        })
    }
}

#[cfg(test)]
#[expect(
    clippy::unwrap_used,
    clippy::indexing_slicing,
    reason = "algebraic tests use bounded cubes and fail by assertions"
)]
mod tests {
    use super::*;
    use jolt_field::{One, Ring, Zero, F128};
    use jolt_poly::Polynomial;

    // keep: (c) packed chunk extension against literal indicators
    #[test]
    fn packed_chunk_preserves_affine_multiple_indicators() {
        let chunk = Chunk::new(63, 2).unwrap();
        let weights = ChunkWeights::new(chunk, &[F128::from_raw(2), F128::from_raw(4)]).unwrap();
        for (row, literal) in [
            ([0, 0, 0, 0], 15),
            ([1_u64 << 63, 0, 0, 0], 10),
            ([0, 1, 0, 0], 12),
            ([0, 2, 0, 0], 8),
            ([1_u64 << 63, 1, 0, 0], 9),
        ] {
            assert_eq!(weights.evaluate_packed(&row), F128::from_raw(literal));
        }
    }

    fn vertex(index: usize, variables: usize) -> Vec<F128> {
        (0..variables)
            .map(|i| F128::from_u64(((index >> i) & 1) as u64))
            .collect()
    }
    fn seeded(seed: &mut u128, variables: usize) -> Vec<F128> {
        (0..variables)
            .map(|_| {
                *seed = seed
                    .wrapping_mul(0xda94_2042_e4dd_58b5)
                    .wrapping_add(0x9e37_79b9_7f4a_7c15);
                F128::from_raw(*seed)
            })
            .collect()
    }
    fn basis(point: &[F128], index: usize) -> F128 {
        point
            .iter()
            .enumerate()
            .map(|(bit, value)| {
                if (index >> bit) & 1 == 1 {
                    *value
                } else {
                    F128::one() + *value
                }
            })
            .product()
    }

    // keep: (c) equality, order and successor against Boolean cube sums
    #[test]
    fn point_extensions_equal_direct_boolean_cube_sums() {
        let mut seed = 0x737b_9587_4657_c5fd_5f97_008d_0da4_2e83;
        for variables in 1..=6 {
            let x = seeded(&mut seed, variables);
            let y = seeded(&mut seed, variables);
            let mut equality = F128::zero();
            let mut less = F128::zero();
            let mut successor = F128::zero();
            for a in 0..1 << variables {
                for b in 0..1 << variables {
                    let weight = basis(&x, a) * basis(&y, b);
                    if a == b {
                        equality += weight;
                    }
                    if a < b {
                        less += weight;
                    }
                    if b == a + 1 {
                        successor += weight;
                    }
                }
            }
            assert_eq!(eq(&x, &y).unwrap(), equality);
            assert_eq!(lt(&x, &y).unwrap(), less);
            assert_eq!(next(&x, &y).unwrap(), successor);
            let mass: F128 = (0..1 << variables)
                .map(|b| next(&x, &vertex(b, variables)).unwrap())
                .sum();
            assert_eq!(mass, F128::one() + basis(&x, (1 << variables) - 1));
            assert_eq!(
                next(&x, &vec![F128::zero(); variables]).unwrap(),
                F128::zero()
            );
        }
    }

    // keep: (c) the Boolean right-coordinate branches match unsigned order
    #[test]
    fn point_extensions_are_boolean_indicators() {
        for a in 0..4 {
            for b in 0..4 {
                let x = vertex(a, 2);
                let y = vertex(b, 2);
                assert_eq!(lt(&x, &y).unwrap(), F128::from_u64(u64::from(a < b)));
            }
        }
    }

    // keep: (c) the protocol split-table bound is 4,096 entries at 22 address bits
    #[test]
    fn split_address_tables_fit_the_twenty_two_bit_budget() {
        let (low, high) = split_eq_tables(&[F128::zero(); 22]).unwrap();
        assert_eq!((low.len(), high.len()), (2048, 2048));
        assert_eq!(low.len() + high.len(), 4096);
    }

    // keep: (c) packed digit tables against explicit multilinear extensions
    #[test]
    fn chunk_reconstructs_full_digit_table_extension() {
        let mut seed = 0x9b43_c7de_d2a6_04ba_fe70_8b55_e455_dcfa;
        for bits in 1..=4 {
            let ch = Chunk::new(23, bits).unwrap();
            let point = seeded(&mut seed, usize::from(bits));
            let mut columns = vec![F128::zero(); 256];
            let values = seeded(&mut seed, ch.indicators());
            columns[23..23 + values.len()].copy_from_slice(&values);
            let mut full = vec![F128::one() + values.iter().copied().sum::<F128>()];
            full.extend(values);
            assert_eq!(
                chunk(ch, &point, &columns).unwrap(),
                Polynomial::new(full).evaluate(&to_high_to_low(&point))
            );
            for digit in 0..1 << bits {
                let mut one_hot = vec![F128::zero(); 256];
                if digit != 0 {
                    one_hot[23 + digit - 1] = F128::one();
                }
                let table: Vec<F128> = (0..1 << bits)
                    .map(|i| F128::from_u64(u64::from(i == digit)))
                    .collect();
                assert_eq!(
                    chunk(ch, &point, &one_hot).unwrap(),
                    Polynomial::new(table).evaluate(&to_high_to_low(&point))
                );
            }
        }
    }

    // keep: (c) word lift against the bit-table extension
    #[test]
    fn word_lift_equals_bit_table_evaluation() {
        let mut seed = 0xb51a_3f42_a967_7e01;
        let point = seeded(&mut seed, 6);
        let word = 0xf023_51a5_4802_7feb;
        let table = (0..64).map(|i| F128::from_u64((word >> i) & 1)).collect();
        let expected = Polynomial::new(table).evaluate(&to_high_to_low(&point));
        assert_eq!(lift(word, &point).unwrap(), expected);
        assert_eq!(WordLift::new(&point).unwrap().evaluate(word), expected);
    }

    // keep: (c) weighted lift against direct bit-weight sums
    #[test]
    fn weighted_word_pass_equals_the_bit_extension() {
        let mut seed = 0xb51a_3f42_a967_7e01;
        let point = seeded(&mut seed, 6);
        let weights = seeded(&mut seed, 128);
        let words: [u64; 128] = std::array::from_fn(|i| match i % 3 {
            0 => 0,
            1 => u64::MAX,
            _ => 0x8000_0001_0000_0080,
        });
        let expected: F128 = words
            .iter()
            .zip(&weights)
            .map(|(&word, &weight)| {
                let value: F128 = (0..64)
                    .filter(|bit| word >> bit & 1 != 0)
                    .map(|bit| basis(&point, bit))
                    .sum();
                weight * value
            })
            .sum();
        for count in [511, 512] {
            let lift = WordLift::new_for_words(&point, count).unwrap();
            assert_eq!(lift.weighted_sum(&[], &weights), F128::zero());
            assert_eq!(lift.weighted_sum(&words, &weights), expected);
            assert_eq!(lift.weighted_sum(&words, &weights), expected);
        }
    }

    // keep: (c) scaled word lifts against direct bit-weight sums
    #[test]
    fn word_lifts_sum_bit_weights_before_and_after_building_tables() {
        let mut seed = 0x6d1c_2b9e_04f3_a875_c3e1_92d0_5b7a_4f18;
        let point = seeded(&mut seed, 6);
        let coefficient = seeded(&mut seed, 1)[0];
        let expected = |word: u64| -> F128 {
            (0..64)
                .filter(|bit| (word >> bit) & 1 == 1)
                .map(|bit| basis(&point, bit))
                .sum()
        };
        let singles: Vec<u64> = (0..64).map(|bit| 1 << bit).collect();
        let mut words = vec![0, u64::MAX, 0x8000_0000_0000_0001, 0x0000_0001_0000_0000];
        words.extend(
            seeded(&mut seed, 64)
                .iter()
                .map(|value| value.to_raw() as u64),
        );
        words.extend([u64::MAX; 32]);
        let byte = WordLift::new(&point).unwrap();
        let [scaled] = byte.scaled([coefficient]);
        let lifts = [
            (byte, false),
            (WordLift::new_for_words(&point, 511).unwrap(), true),
            (WordLift::new_for_words(&point, 512).unwrap(), false),
        ];
        for (lift, nibbles) in &lifts {
            for word in &singles {
                assert_eq!(lift.evaluate(*word), expected(*word));
            }
            assert!(lift.tables.get().is_none());
            for word in singles.iter().chain(&words) {
                assert_eq!(lift.evaluate(*word), expected(*word));
            }
            match lift.tables.get() {
                Some(WordLiftMap::Nibble(_)) => assert!(*nibbles),
                Some(WordLiftMap::Byte(_)) => assert!(!*nibbles),
                None => unreachable!("tables are built once the sums reach their cost"),
            }
        }
        for word in singles.iter().chain(&words) {
            assert_eq!(scaled.evaluate(*word), coefficient * expected(*word));
        }
        assert!(scaled.tables.get().is_some());
    }

    // keep: (e) equality table rejects unrepresentable dimensions
    #[test]
    fn equality_table_uses_low_variable_first_indices() {
        assert_eq!(
            equality_table(&[F128::zero(), F128::one()]).unwrap(),
            vec![F128::zero(), F128::zero(), F128::one(), F128::zero()]
        );
        assert_eq!(equality_table::<F128>(&[]).unwrap(), vec![F128::one()]);
        assert!(matches!(
            equality_table(&vec![F128::one(); usize::BITS as usize]),
            Err(PointsError::Dimension { .. })
        ));
    }

    // keep: (c) equality table against coordinate products
    #[test]
    fn equality_table_entries_are_coordinate_products() {
        let mut seed = 0x51af_d7ed_558c_cd04_a24f_6c14_e2b4_9d31;
        for variables in 0..=7 {
            let mut point = seeded(&mut seed, variables);
            if let Some(coordinate) = point.get_mut(2) {
                *coordinate = F128::zero();
            }
            let table = equality_table(&point).unwrap();
            assert_eq!(table.len(), 1 << variables);
            for (index, weight) in table.iter().enumerate() {
                assert_eq!(*weight, basis(&point, index));
            }
        }
    }

    // keep: (e) equality table rejects unrepresentable allocations
    #[test]
    fn equality_tables_reject_unrepresentable_byte_capacity() {
        let point = [F128::zero(); usize::BITS as usize - 5];
        assert!(matches!(
            equality_table(&point),
            Err(PointsError::Allocation { .. })
        ));
    }

    // keep: (e) point helpers reject wrong dimensions and columns
    #[test]
    fn point_helpers_reject_wrong_shapes() {
        let p = vec![F128::one(); 3];
        let q = vec![F128::zero(); 2];
        for result in [
            eq(&p, &q),
            lt(&p, &q),
            next(&p, &q),
            lift(3, &p),
            chunk(Chunk::new(20, 2).unwrap(), &p, &[]),
        ] {
            assert!(matches!(result, Err(PointsError::Dimension { .. })));
        }
        assert!(matches!(eq_index(&p, 8), Err(PointsError::Index { .. })));
        assert!(matches!(
            eq_index(&vec![F128::one(); usize::BITS as usize + 1], 0),
            Err(PointsError::Index { .. })
        ));
        assert!(matches!(
            chunk(Chunk::new(20, 2).unwrap(), &q, &[]),
            Err(PointsError::MissingColumn { .. })
        ));
    }
}
