//! Full and affine pointer endpoint reads with the mirror certificate.
pub(crate) mod port;
pub(crate) mod scalar;
pub(crate) mod shifted;

pub use shifted::PointerFactor;

use binary_jolt_arith::{mirror_target, DigitZero};
use jolt_field::{Field, One, Zero, F128};
use std::sync::{Arc, OnceLock};
use thiserror::Error;

use super::record::ProductTerm;
use crate::field::dot;
use crate::points::{EqualityWindows, PointsError};

#[derive(Clone, Debug, PartialEq, Eq, Error)]
pub enum PointerError {
    #[error("pointer width {bits} is outside 1..{maximum}")]
    Width { bits: usize, maximum: usize },
    #[error("pointer input has {actual} entries, expected {expected}")]
    Dimension { expected: usize, actual: usize },
    #[error(transparent)]
    Point(#[from] PointsError),
}

pub use super::binary::descriptor::{PointerChunk, PointerLayout};

/// One aux tensor functional. The constant is public, outside the committed read.
#[derive(Clone, Debug)]
pub struct AuxRead {
    weights: Arc<Vec<F128>>,
    digit: Option<DigitStorage>,
    constant: F128,
}

#[derive(Clone, Debug)]
struct DigitStorage {
    chunk: usize,
    start: usize,
    len: usize,
    dense: OnceLock<Arc<Vec<F128>>>,
}

impl AuxRead {
    fn zero(layout: &PointerLayout) -> Self {
        Self {
            weights: Arc::new(F128::zeroed_vec(layout.aux_columns())),
            digit: None,
            constant: F128::zero(),
        }
    }

    fn digit(
        layout: &PointerLayout,
        (index, chunk): (usize, &PointerChunk),
        mut coefficient: impl FnMut(usize) -> Result<F128, PointerError>,
    ) -> Result<Self, PointerError> {
        let len = layout.aux_columns();
        if chunk.columns.start > chunk.columns.end || chunk.columns.end > len {
            return Err(PointerError::Dimension {
                expected: chunk.columns.end,
                actual: len,
            });
        }
        let constant = if layout.is_affine() {
            coefficient(0)?
        } else {
            F128::zero()
        };
        let mut weights = Vec::with_capacity(chunk.columns.len());
        for digit in 0..chunk.columns.len() {
            weights.push(coefficient(digit + layout.first_digit())? + constant);
        }
        Self::from_digit_weights(layout, (index, chunk), Arc::new(weights), constant)
    }

    pub(super) fn from_digit_weights(
        layout: &PointerLayout,
        (index, chunk): (usize, &PointerChunk),
        weights: Arc<Vec<F128>>,
        constant: F128,
    ) -> Result<Self, PointerError> {
        let len = layout.aux_columns();
        if chunk.columns.start > chunk.columns.end
            || chunk.columns.end > len
            || weights.len() != chunk.columns.len()
        {
            return Err(PointerError::Dimension {
                expected: chunk.columns.len(),
                actual: weights.len(),
            });
        }
        Ok(Self {
            weights,
            digit: Some(DigitStorage {
                chunk: index,
                start: chunk.columns.start,
                len,
                dense: OnceLock::new(),
            }),
            constant,
        })
    }

    fn make_dense(&mut self) {
        if self.digit.is_some() {
            self.weights = Arc::clone(self.weight_storage());
            self.digit = None;
        }
    }

    pub(crate) fn add(&mut self, other: &Self) {
        self.constant += other.constant;
        self.make_dense();
        for (weight, &value) in Arc::make_mut(&mut self.weights)
            .iter_mut()
            .zip(other.weights())
        {
            *weight += value;
        }
    }

    /// Adds the selected columns of the unused-pointer read β″(1 + e(0)).
    fn add_padding(
        &mut self,
        layout: &PointerLayout,
        chunk: &PointerChunk,
        beta: F128,
        holds: impl Fn(usize) -> bool,
    ) -> Result<(), PointerError> {
        let columns = chunk.columns.clone();
        self.make_dense();
        let weights = Arc::make_mut(&mut self.weights);
        let actual = weights.len();
        let weights = weights
            .get_mut(columns.clone())
            .ok_or(PointerError::Dimension {
                expected: columns.end,
                actual,
            })?;
        if layout.is_affine() {
            // Eliminating the zero digit moves its coefficient to every
            // stored digit and cancels the public constant.
            for (column, weight) in columns.zip(weights) {
                if holds(column) {
                    *weight += beta;
                }
            }
        } else if holds(columns.start) {
            self.constant += beta;
            let zero = weights.first_mut().ok_or(PointerError::Dimension {
                expected: columns.start + 1,
                actual,
            })?;
            *zero += beta;
        }
        Ok(())
    }

    pub fn weights(&self) -> &[F128] {
        self.weight_storage()
    }

    /// The first stored column and coefficients, including any zero coefficients.
    pub(crate) fn stored_weights(&self) -> (usize, &[F128]) {
        let start = self.digit.as_ref().map_or(0, |digit| digit.start);
        (start, &self.weights)
    }

    pub(crate) fn digit_weights(&self, layout: &PointerLayout) -> Option<(usize, &Arc<Vec<F128>>)> {
        let digit = self.digit.as_ref()?;
        let chunk = layout.chunks().get(digit.chunk)?;
        (chunk.columns.start == digit.start && chunk.columns.len() == self.weights.len())
            .then_some((digit.chunk, &self.weights))
    }

    pub(crate) fn weight_storage(&self) -> &Arc<Vec<F128>> {
        self.digit.as_ref().map_or(&self.weights, |digit| {
            digit.dense.get_or_init(|| {
                let mut weights = Vec::with_capacity(digit.len);
                weights.resize(digit.start, F128::zero());
                weights.extend_from_slice(&self.weights);
                weights.resize(digit.len, F128::zero());
                Arc::new(weights)
            })
        })
    }

    pub fn constant(&self) -> F128 {
        self.constant
    }

    pub fn evaluate(&self, aux: &[F128]) -> Result<F128, PointerError> {
        let (start, expected) = self
            .digit
            .as_ref()
            .map_or((0, self.weights.len()), |digit| (digit.start, digit.len));
        if aux.len() != expected {
            return Err(PointerError::Dimension {
                expected,
                actual: aux.len(),
            });
        }
        let columns = aux
            .get(start..start + self.weights.len())
            .unwrap_or_default();
        Ok(self.constant + dot(&self.weights, columns))
    }
}

/// Per-chunk `β_(P,u)` and `β″_(P,u)`, in the protected record draw's order.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct MirrorCoefficients {
    /// `β_(P,u)`, the coefficient of the chunk's mirror residual.
    pub mirror: Option<F128>,
    /// `β″_(P,u)`, the coefficient of the chunk's dead-record padding.
    pub padding: F128,
}

impl MirrorCoefficients {
    pub(super) fn validate(
        coefficients: &[Self],
        required: impl ExactSizeIterator<Item = bool>,
    ) -> Result<(), PointerError> {
        if coefficients.len() != required.len() {
            return Err(PointerError::Dimension {
                expected: required.len(),
                actual: coefficients.len(),
            });
        }
        for (beta, expected) in coefficients.iter().zip(required) {
            if beta.mirror.is_some() != expected {
                return Err(PointerError::Dimension {
                    expected: usize::from(expected),
                    actual: usize::from(beta.mirror.is_some()),
                });
            }
        }
        Ok(())
    }

    pub fn draws(layout: &PointerLayout) -> usize {
        Self::count(
            layout
                .chunks()
                .iter()
                .map(|chunk| layout.needs_mirror(chunk)),
        )
    }

    fn count(certified: impl Iterator<Item = bool>) -> usize {
        certified.map(|mirror| 1 + usize::from(mirror)).sum()
    }

    /// Size an affine pointer's mirror-draw phase directly from the admitted widths, before
    /// compiling its reads.
    pub fn affine_draws(widths: &[u32]) -> usize {
        Self::count(
            widths
                .iter()
                .map(|&width| DigitZero::Affine.needs_mirror(width as u8)),
        )
    }

    pub fn split(layout: &PointerLayout, values: &[F128]) -> Result<Vec<Self>, PointerError> {
        let expected = Self::draws(layout);
        if values.len() != expected {
            return Err(PointerError::Dimension {
                expected,
                actual: values.len(),
            });
        }
        let mut fields = values.iter().copied();
        let mut next = || {
            fields.next().ok_or(PointerError::Dimension {
                expected,
                actual: values.len(),
            })
        };
        layout
            .chunks()
            .iter()
            .map(|chunk| {
                Ok(Self {
                    mirror: layout.needs_mirror(chunk).then(&mut next).transpose()?,
                    padding: next()?,
                })
            })
            .collect()
    }

    pub(crate) fn zero(layout: &PointerLayout) -> Vec<Self> {
        layout
            .chunks()
            .iter()
            .map(|chunk| Self {
                mirror: layout.needs_mirror(chunk).then_some(F128::zero()),
                padding: F128::zero(),
            })
            .collect()
    }
}

/// `Σ_u β_u·c_u` with `c_u = Π_h r_(3,u,h)·(1 + r_(3,u,h))` over chunk `u`'s
/// coordinates of the link point `r_3`: the public part of `OneHot_P`.
pub fn mirror_constant<'a>(
    chunks: impl IntoIterator<Item = &'a [F128], IntoIter: ExactSizeIterator>,
    coefficients: &[MirrorCoefficients],
) -> Result<F128, PointerError> {
    let chunks = chunks.into_iter();
    if chunks.len() != coefficients.len() {
        return Err(PointerError::Dimension {
            expected: chunks.len(),
            actual: coefficients.len(),
        });
    }
    Ok(chunks
        .zip(coefficients)
        .filter_map(|(point, beta)| beta.mirror.map(|beta| beta * mirror_target(point)))
        .sum())
}

/// `eq(1 + r, v)`'s point: every coordinate plus one, so a read at it reads
/// the chunk in mirrored order.
pub fn mirrored_point(point: &[F128]) -> Vec<F128> {
    point
        .iter()
        .map(|&coordinate| F128::one() + coordinate)
        .collect()
}

#[derive(Clone, Copy)]
pub(crate) enum MirrorSource {
    Chunk(usize),
    Constant,
    One,
}

pub(crate) trait MirrorSink<U> {
    fn product<const N: usize>(&mut self, source: MirrorSource, factors: [usize; N]);
    fn used(&mut self, source: MirrorSource, factors: [usize; 2], monomial: U);
}

/// Emits `β_u·A_u·Ā_u` per chunk, the public `Σ_u β_u·c_u`, then
/// `(1 + used)·G` for each padding piece.
#[inline(always)]
pub(crate) fn mirror_summand<S, D, G, U, I: IntoIterator<Item = U>>(
    sink: &mut S,
    equality: usize,
    digits: impl IntoIterator<Item = (usize, D)>,
    mut digit: impl FnMut(&mut S, usize, D) -> [usize; 2],
    padding: impl IntoIterator<Item = G>,
    mut padded: impl FnMut(&mut S, G) -> (usize, I),
) where
    S: MirrorSink<U>,
{
    for (chunk, digit_shape) in digits {
        let [a, mirror] = digit(sink, chunk, digit_shape);
        sink.product(MirrorSource::Chunk(chunk), [equality, a, mirror]);
    }
    sink.product(MirrorSource::Constant, [equality]);
    for padding_shape in padding {
        let (g, used) = padded(sink, padding_shape);
        sink.product(MirrorSource::One, [equality, g]);
        for monomial in used {
            sink.used(MirrorSource::One, [equality, g], monomial);
        }
    }
}

struct MirrorProducts<'a> {
    coefficients: &'a [MirrorCoefficients],
    constant: F128,
    terms: Vec<ProductTerm>,
}

impl MirrorProducts<'_> {
    fn push(&mut self, source: MirrorSource, factors: Vec<usize>) {
        let coefficient = match source {
            MirrorSource::Chunk(chunk) => self
                .coefficients
                .get(chunk)
                .and_then(|beta| beta.mirror)
                .unwrap_or_default(),
            MirrorSource::Constant => self.constant,
            MirrorSource::One => F128::one(),
        };
        self.terms.push(ProductTerm {
            coefficient,
            factors,
        });
    }
}

impl MirrorSink<&[usize]> for MirrorProducts<'_> {
    fn product<const N: usize>(&mut self, source: MirrorSource, factors: [usize; N]) {
        self.push(source, factors.to_vec());
    }

    fn used(&mut self, source: MirrorSource, factors: [usize; 2], monomial: &[usize]) {
        self.push(source, [factors.as_slice(), monomial].concat());
    }
}

/// The `OneHot_P` summand as product terms in certificate order.
pub fn mirror_terms(
    coefficients: &[MirrorCoefficients],
    constant: F128,
    pairs: impl IntoIterator<Item = (usize, (usize, usize))>,
    padding: &[usize],
    used: &[Vec<usize>],
) -> Vec<ProductTerm> {
    let mut sink = MirrorProducts {
        coefficients,
        constant,
        terms: Vec::new(),
    };
    mirror_summand(
        &mut sink,
        0,
        pairs,
        |_, _, (direct, mirror)| [direct, mirror],
        padding.iter().copied(),
        |_, padding| (padding, used.iter().map(Vec::as_slice)),
    );
    sink.terms
}

#[derive(Clone, Copy, Debug)]
struct MirrorPair {
    direct: usize,
    mirrored: usize,
}

/// The mirror certificate at the link point `r_3`. Its new
/// reads follow the factor's: direct reads for lane-bearing chunks, mirrored
/// reads for certified chunks, then the unused-pointer read `G`.
#[derive(Clone, Debug)]
pub struct MirrorCertificate {
    coefficients: Vec<MirrorCoefficients>,
    constant: F128,
    factor: Arc<Vec<AuxRead>>,
    pairs: Vec<Option<MirrorPair>>,
    reads: Vec<AuxRead>,
}

impl MirrorCertificate {
    /// The caller must pass the same `point` and digit `layout` used to compile `factor`.
    /// The dimension check accepts different partitions of the same width with the same
    /// chunk count, such as `[3, 4, 5]` and `[4, 3, 5]`.
    pub fn new(
        layout: &PointerLayout,
        factor: &PointerFactor,
        point: &[F128],
        coefficients: Vec<MirrorCoefficients>,
    ) -> Result<Self, PointerError> {
        Self::new_with_tables(
            layout,
            factor,
            point,
            coefficients,
            &mut EqualityWindows::default(),
        )
    }

    pub(crate) fn new_with_tables(
        layout: &PointerLayout,
        factor: &PointerFactor,
        point: &[F128],
        coefficients: Vec<MirrorCoefficients>,
        tables: &mut EqualityWindows,
    ) -> Result<Self, PointerError> {
        factor.check_dimensions(layout, point)?;
        let chunks = layout.chunks();
        MirrorCoefficients::validate(
            &coefficients,
            chunks.iter().map(|chunk| layout.needs_mirror(chunk)),
        )?;
        let (mut certified, mut unaliased) = (0, 0);
        for (beta, alias) in coefficients.iter().zip(factor.direct_reads()) {
            if beta.mirror.is_some() {
                certified += 1;
                unaliased += usize::from(alias.is_none());
            }
        }
        let mut reads = Vec::with_capacity(certified + unaliased + 1);
        let mut pairs = Vec::with_capacity(chunks.len());
        let mut mirrored = unaliased;
        for (index, (chunk, alias)) in chunks.iter().zip(factor.direct_reads()).enumerate() {
            if !layout.needs_mirror(chunk) {
                pairs.push(None);
                continue;
            }
            let direct = if let Some(index) = alias {
                index
            } else {
                let read = factor.reads().len() + reads.len();
                let weights = tables.table(point, chunk.bits.clone())?;
                reads.push(AuxRead::digit(layout, (index, chunk), |digit| {
                    weights.get(digit).copied().ok_or(PointerError::Dimension {
                        expected: weights.len(),
                        actual: digit,
                    })
                })?);
                read
            };
            pairs.push(Some(MirrorPair { direct, mirrored }));
            mirrored += 1;
        }
        let mut g = AuxRead::zero(layout);
        let mut constant = F128::zero();
        for (index, (chunk, beta)) in chunks.iter().zip(&coefficients).enumerate() {
            g.add_padding(layout, chunk, beta.padding, |_| true)?;
            let Some(beta) = beta.mirror else { continue };
            constant += beta * mirror_target(chunk.point(point)?);
            let equality = tables.table(point, chunk.bits.clone())?;
            let mask = equality.len() - 1;
            reads.push(AuxRead::digit(layout, (index, chunk), |digit| {
                equality
                    .get(digit ^ mask)
                    .copied()
                    .ok_or(PointerError::Dimension {
                        expected: equality.len(),
                        actual: digit,
                    })
            })?);
        }
        reads.push(g);
        Ok(Self {
            constant,
            pairs,
            coefficients,
            factor: factor.share_reads(),
            reads,
        })
    }

    /// The pointer factor's read count: the certificate's columns follow them.
    pub fn factor_reads(&self) -> usize {
        self.factor.len()
    }

    /// Replaces the factor for a new lane on the same layout and RAM point.
    /// The certificate's own reads depend on the RAM point and coefficients.
    #[cfg(test)]
    pub(crate) fn rebind_factor(&mut self, factor: &PointerFactor) -> Result<(), PointerError> {
        let reads = factor.reads().len();
        if reads != self.factor_reads() {
            return Err(PointerError::Dimension {
                expected: self.factor_reads(),
                actual: reads,
            });
        }
        let mut unaliased = reads..;
        if !factor.direct_reads().zip(&self.pairs).all(|(alias, pair)| {
            pair.is_none_or(|p| alias.or_else(|| unaliased.next()) == Some(p.direct))
        }) {
            return Err(PointerError::Dimension {
                expected: self.pairs.len(),
                actual: factor.direct_reads().count(),
            });
        }
        self.factor = factor.share_reads();
        Ok(())
    }

    /// The certificate's own reads, after the pointer factor's on the wire.
    pub fn reads(&self) -> &[AuxRead] {
        &self.reads
    }

    pub(crate) fn padding_read(&self) -> Option<&AuxRead> {
        self.reads.last()
    }

    pub(crate) fn owned_direct_read(&self, chunk: usize) -> Option<&AuxRead> {
        let index = self
            .pairs
            .get(chunk)?
            .as_ref()?
            .direct
            .checked_sub(self.factor_reads())?;
        self.reads.get(index)
    }

    pub(crate) fn mirrored_read(&self, chunk: usize) -> Option<&AuxRead> {
        self.reads.get(self.pairs.get(chunk)?.as_ref()?.mirrored)
    }

    pub fn coefficients(&self) -> &[MirrorCoefficients] {
        &self.coefficients
    }

    /// `Σ_u β_u·c_u`.
    pub fn constant(&self) -> F128 {
        self.constant
    }

    /// `OneHot_P`'s terms with the equality factor at column 0, the pointer
    /// factor's reads from column `base`, then this certificate's reads, and
    /// `used` the monomials whose sum is `used`.
    pub fn terms(&self, base: usize, used: &[Vec<usize>]) -> Vec<ProductTerm> {
        let first = base + self.factor.len();
        mirror_terms(
            &self.coefficients,
            self.constant,
            self.pairs.iter().enumerate().filter_map(|(index, pair)| {
                pair.map(|p| (index, (base + p.direct, first + p.mirrored)))
            }),
            &[first + self.reads.len() - 1],
            used,
        )
    }

    /// The summand without its equality factor, from the pointer factor's
    /// read values followed by this certificate's.
    pub fn residual(&self, values: &[F128], used: F128) -> Result<F128, PointerError> {
        let expected = self.factor.len() + self.reads.len();
        if values.len() != expected {
            return Err(PointerError::Dimension {
                expected,
                actual: values.len(),
            });
        }
        let value = |i| {
            values.get(i).copied().ok_or(PointerError::Dimension {
                expected,
                actual: i,
            })
        };
        let mut residual = self.constant + (F128::one() + used) * value(expected - 1)?;
        for (beta, pair) in self.coefficients.iter().zip(&self.pairs) {
            if let (Some(beta), Some(pair)) = (beta.mirror, pair) {
                residual += beta * value(pair.direct)? * value(self.factor.len() + pair.mirrored)?;
            }
        }
        Ok(residual)
    }

    /// [`Self::residual`] of this certificate's reads at the honest `aux` cells.
    #[cfg(test)]
    pub(crate) fn evaluate_aux(&self, aux: &[F128], used: F128) -> Result<F128, PointerError> {
        let values = self
            .factor
            .iter()
            .chain(&self.reads)
            .map(|read| read.evaluate(aux))
            .collect::<Result<Vec<_>, _>>()?;
        self.residual(&values, used)
    }
}

#[cfg(test)]
#[path = "pointer_tests.rs"]
mod tests;
