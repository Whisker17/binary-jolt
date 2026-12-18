//! The RV64M pointer reads under the affine digit zero.
//!
//! Chunk `u` of width `k_u` commits `e_u(v)` for `0 < v < 2^(k_u)`, chunk 0
//! first, and `e_u(0) = 1 + Σ_(v>0) e_u(v)` is virtual. Every read is an
//! affine functional of the committed indicators: the substitution of
//! `e_u(0)` is folded into its weights and public constant.

use super::pointer::{mirror_constant, mirrored_point, MirrorCoefficients};
use crate::points;
use binary_jolt_arith::family::pointer::Pointer;
use binary_jolt_arith::DigitZero;
use jolt_field::{Zero, F128};
use jolt_verifier::VerifierError;
use std::sync::OnceLock;

/// The widest chunk a tensor `Table` window can read.
const MAX_CHUNK_BITS: usize = 12;

fn error(reason: impl Into<String>) -> VerifierError {
    VerifierError::StageClaimSumcheckFailed {
        stage: "memory.bytecode:RecordCheck".to_owned(),
        reason: reason.into(),
    }
}

/// An affine functional of a record's committed indicators, in their committed order.
#[derive(Clone, Debug)]
pub struct PointerRead {
    form: ReadForm,
    constant: F128,
}

#[derive(Clone, Debug)]
enum ReadForm {
    Dense(Vec<F128>),
    Equality {
        chunk: usize,
        point: Vec<F128>,
        widths: Vec<usize>,
        weights: OnceLock<Vec<F128>>,
    },
}

// Equality compares the functional, independently of whether its cache was read.
impl PartialEq for PointerRead {
    fn eq(&self, other: &Self) -> bool {
        self.constant == other.constant && self.weights() == other.weights()
    }
}
impl Eq for PointerRead {}

impl PointerRead {
    #[expect(
        clippy::expect_used,
        reason = "equality points have at most 12 coordinates, validated by AffinePointer"
    )]
    pub fn weights(&self) -> &[F128] {
        match &self.form {
            ReadForm::Dense(weights) => weights,
            ReadForm::Equality {
                chunk,
                point,
                widths,
                weights,
            } => weights.get_or_init(|| {
                let table = points::equality_table(point).expect("validated chunk point");
                let mut result = Vec::new();
                for (u, &width) in widths.iter().enumerate() {
                    result.extend((1..1usize << width).map(|v| {
                        if u == *chunk {
                            table.get(v).copied().unwrap_or_default() + self.constant
                        } else {
                            F128::zero()
                        }
                    }));
                }
                result
            }),
        }
    }

    pub fn constant(&self) -> F128 {
        self.constant
    }

    /// The read of `committed`, one value per committed indicator.
    pub fn evaluate(&self, committed: &[F128]) -> Result<F128, VerifierError> {
        if committed.len() != self.weights().len() {
            return Err(error(format!(
                "a pointer read takes {} indicators, got {}",
                self.weights().len(),
                committed.len()
            )));
        }
        Ok(self.constant
            + self
                .weights()
                .iter()
                .zip(committed)
                .map(|(&weight, &value)| weight * value)
                .sum::<F128>())
    }
}

/// Chunk widths of an RV64M pointer, chunk 0 (the lowest cycle bits) first.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AffinePointer {
    widths: Vec<usize>,
}

impl AffinePointer {
    pub fn new(widths: Vec<usize>) -> Result<Self, VerifierError> {
        if widths.is_empty() || widths.iter().any(|&w| w == 0 || w > MAX_CHUNK_BITS) {
            return Err(error(format!("invalid pointer widths {widths:?}")));
        }
        Ok(Self { widths })
    }

    /// The owner's pointer.
    pub fn of(pointer: &Pointer) -> Result<Self, VerifierError> {
        Self::new(pointer.widths().iter().map(|&w| w as usize).collect())
    }

    pub fn widths(&self) -> &[usize] {
        &self.widths
    }

    /// The chunk count `d`.
    pub fn chunks(&self) -> usize {
        self.widths.len()
    }

    /// The cycle bits the pointer names.
    pub fn bits(&self) -> usize {
        self.widths.iter().sum()
    }

    /// Committed indicators per record: `Σ_u (2^(k_u) − 1)`.
    pub fn committed(&self) -> usize {
        self.widths.iter().map(|&w| (1usize << w) - 1).sum()
    }

    /// The read `Σ_u Σ_v c_u(v)·e_u(v)` with `c_u` given on the full digit range.
    fn read(&self, chunk_weights: &[Vec<F128>]) -> PointerRead {
        let mut weights = Vec::with_capacity(self.committed());
        let mut constant = F128::zero();
        for (&width, full) in self.widths.iter().zip(chunk_weights) {
            let zero = full.first().copied().unwrap_or_default();
            constant += zero;
            weights.extend(
                (1..1usize << width).map(|v| full.get(v).copied().unwrap_or_default() + zero),
            );
        }
        PointerRead {
            form: ReadForm::Dense(weights),
            constant,
        }
    }

    fn only(&self, chunk: usize, point: &[F128]) -> Result<PointerRead, VerifierError> {
        let constant = points::eq_index(point, 0).map_err(|source| error(source.to_string()))?;
        Ok(PointerRead {
            constant,
            form: ReadForm::Equality {
                chunk,
                point: point.to_vec(),
                widths: self.widths.clone(),
                weights: OnceLock::new(),
            },
        })
    }

    /// Chunk `u`'s coordinates of the low-first cycle point `r_3`, chunk 0 first.
    fn chunk_points<'a>(&self, r_3: &'a [F128]) -> Result<Vec<&'a [F128]>, VerifierError> {
        if r_3.len() != self.bits() {
            return Err(error(format!(
                "the cycle point has {} coordinates, the pointer {}",
                r_3.len(),
                self.bits()
            )));
        }
        let mut offset = 0;
        let mut points = Vec::with_capacity(self.chunks());
        for &width in &self.widths {
            points.push(
                r_3.get(offset..offset + width)
                    .ok_or_else(|| error("the cycle point is too short"))?,
            );
            offset += width;
        }
        Ok(points)
    }

    /// The digit reads `D_u = Σ_v eq(r_(3,u), v)·e_u(v)`, chunk 0 first, with
    /// `r_(3,u)` chunk `u`'s coordinates of the low-first cycle point `r_3`.
    pub fn digits(&self, r_3: &[F128]) -> Result<Vec<PointerRead>, VerifierError> {
        self.chunk_points(r_3)?
            .into_iter()
            .enumerate()
            .map(|(u, point)| self.only(u, point))
            .collect()
    }

    fn mirror_points<'a>(
        &self,
        r_3: &'a [F128],
        coefficients: &[MirrorCoefficients],
    ) -> Result<Vec<&'a [F128]>, VerifierError> {
        MirrorCoefficients::validate(
            coefficients,
            self.widths
                .iter()
                .map(|&width| DigitZero::Affine.needs_mirror(width as u8)),
        )
        .map_err(|source| error(source.to_string()))?;
        self.chunk_points(r_3)
    }

    /// The mirror reads: `Ā_u = Σ_v eq(1 + r_(3,u), v)·e_u(v)`
    /// per certified chunk, then `G = Σ_u β″_u·(1 + e_u(0))`, whose public constant is
    /// zero under the affine digit.
    pub fn mirror(
        &self,
        r_3: &[F128],
        coefficients: &[MirrorCoefficients],
    ) -> Result<Vec<PointerRead>, VerifierError> {
        let points = self.mirror_points(r_3, coefficients)?;
        let mut reads = Vec::with_capacity(self.chunks() + 1);
        let mut g = Vec::with_capacity(self.chunks());
        for (u, (point, beta)) in points.into_iter().zip(coefficients).enumerate() {
            if beta.mirror.is_some() {
                reads.push(self.only(u, &mirrored_point(point))?);
            }
            let mut padding = vec![F128::zero(); 1 << point.len()];
            if let Some(zero) = padding.first_mut() {
                *zero = beta.padding;
            }
            g.push(padding);
        }
        let mut g = self.read(&g);
        g.constant += coefficients.iter().map(|beta| beta.padding).sum::<F128>();
        reads.push(g);
        Ok(reads)
    }

    /// `Σ_u β_u·Π_h r_(3,u,h)·(1 + r_(3,u,h))`, the mirror test's public part.
    pub fn mirror_constant(
        &self,
        r_3: &[F128],
        coefficients: &[MirrorCoefficients],
    ) -> Result<F128, VerifierError> {
        mirror_constant(self.mirror_points(r_3, coefficients)?, coefficients)
            .map_err(|source| error(source.to_string()))
    }
}
