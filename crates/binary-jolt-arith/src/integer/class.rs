//! Integer record classes and the quantities derived from them.

use num_bigint::BigInt;
use thiserror::Error;

use super::form::{Equation, LinearForm, Operand};
use super::view::{RecordWord, View, ViewKind};
use super::{Record, Width};

/// A class definition that does not describe a record.
#[derive(Clone, Debug, PartialEq, Eq, Error)]
pub enum ClassError {
    #[error("a term reads bits {lo}..{lo}+{len} of view {view}, which has {width} bits")]
    Slice {
        view: usize,
        lo: u32,
        len: u32,
        width: u32,
    },
    #[error("a class has no main equation")]
    NoEquation,
    #[error("the logical record overflows its bit index")]
    Layout,
}

/// A comparison key: a source word or its complement, zero-extended to 64
/// bits.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Key {
    Word(RecordWord),
    Complement { word: RecordWord, sign: RecordWord },
}

impl Key {
    fn view(self) -> ViewKind {
        match self {
            Self::Word(word) => ViewKind::Word(word),
            Self::Complement { word, sign } => ViewKind::Complement { word, sign },
        }
    }
}

/// The `LessThan` target of a sparse comparison, written in H.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum LessThan {
    /// `1 + z`: the remainder is below the divisor unless it is zero.
    Divisor,
    /// `(1 + z)(1 + s_B (1 + K))` with `s_B` the rs2 sign: against
    /// `C_(s_B)(B)`, which is `|b| - 1` for a negative divisor, equality is
    /// also accepted.
    SignedDivisor,
}

impl LessThan {
    /// The target on a Boolean record.
    pub fn value(self, width: Width, record: &Record) -> bool {
        let live = !record.zero_divisor;
        match self {
            Self::Divisor => live,
            Self::SignedDivisor => live && (!width.sign(record.rs2) || record.keys_differ),
        }
    }
}

/// The comparison certificate over keys `L`, `R`: with
/// `d = L + R`, `K ([b<k] d_b + [b=k]) = d_b` at every bit `b < 64` and
/// `K R_k = LessThan`, where `k` is the record's native position. `K = 0`
/// proves `L = R`; `K = 1` proves that `k` is the highest differing bit.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Comparison {
    pub left: Key,
    pub right: Key,
    pub target: LessThan,
}

impl Comparison {
    /// Whether the certificate holds on a Boolean record.
    pub fn holds(&self, width: Width, record: &Record) -> bool {
        let left = self.left.view().value(width, record);
        let right = self.right.view().value(width, record);
        let difference = left ^ right;
        let target = self.target.value(width, record);
        if !record.keys_differ {
            return difference == 0 && !target;
        }
        let position = u32::from(record.position);
        difference.checked_shr(position) == Some(1) && (right >> position) & 1 == u64::from(target)
    }
}

/// The early linear check `O64 = sext(O[..=sign_bit])` of a word-output
/// class: `O64[b] + O64[min(b, sign_bit)] = 0` for every
/// `b < 64`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct SignExtension {
    pub sign_bit: u32,
}

impl SignExtension {
    pub fn holds(self, rd: u64) -> bool {
        let shift = u64::BITS - 1 - self.sign_bit;
        (((rd << shift) as i64) >> shift) as u64 == rd
    }
}

/// One integer record class: its logical bit views in layout order, its
/// equations (main row first, then guards), and the sparse binary checks
/// that run beside them.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct IntegerClass {
    width: Width,
    views: Vec<View>,
    equations: Vec<Equation>,
    comparison: Option<Comparison>,
    sign_extension: Option<SignExtension>,
}

impl IntegerClass {
    pub(super) fn new(
        width: Width,
        kinds: &[ViewKind],
        equations: Vec<Equation>,
        comparison: Option<Comparison>,
        sign_extension: Option<SignExtension>,
    ) -> Result<Self, ClassError> {
        let mut offset = 0u32;
        let mut views = Vec::with_capacity(kinds.len());
        for &kind in kinds {
            views.push(View { kind, offset });
            offset = offset
                .checked_add(kind.width(width))
                .ok_or(ClassError::Layout)?;
        }
        if equations.is_empty() {
            return Err(ClassError::NoEquation);
        }
        for form in equations.iter().flat_map(Equation::forms) {
            for term in form.terms() {
                if let Operand::Slice { view, lo, len } = term.operand {
                    let view_width = views.get(view).map_or(0, |v| v.kind.width(width));
                    if len == 0 || len > u64::BITS || lo.saturating_add(len) > view_width {
                        return Err(ClassError::Slice {
                            view,
                            lo,
                            len,
                            width: view_width,
                        });
                    }
                }
            }
        }
        Ok(Self {
            width,
            views,
            equations,
            comparison,
            sign_extension,
        })
    }

    pub fn width(&self) -> Width {
        self.width
    }

    pub fn views(&self) -> &[View] {
        &self.views
    }

    /// The main row, then the guard rows.
    pub fn equations(&self) -> &[Equation] {
        &self.equations
    }

    pub fn comparison(&self) -> Option<&Comparison> {
        self.comparison.as_ref()
    }

    pub fn sign_extension(&self) -> Option<SignExtension> {
        self.sign_extension
    }

    /// Logical bits per record: the class's share of the integer PIOP's
    /// logical vector before power-of-two padding.
    pub fn logical_bits(&self) -> u32 {
        self.views
            .iter()
            .map(|view| view.kind.width(self.width))
            .sum()
    }

    /// Committed arithmetic hint bits per record: every advice bit a view or
    /// comparison key reads.
    pub fn hint_bits(&self) -> u32 {
        let keys = self
            .comparison
            .iter()
            .flat_map(|comparison| [comparison.left, comparison.right])
            .map(Key::view);
        self.views
            .iter()
            .map(|view| view.kind)
            .chain(keys)
            .map(|kind| kind.advice_extent(self.width))
            .max()
            .unwrap_or(0)
    }

    /// Rank-one rows beyond the main row.
    pub fn guard_rows(&self) -> usize {
        self.equations.len().saturating_sub(1)
    }

    /// The largest equation degree in the logical bits.
    pub fn row_degree(&self) -> u32 {
        self.equations
            .iter()
            .map(Equation::degree)
            .max()
            .unwrap_or(0)
    }

    /// The residual bound `D`: `|Delta| < 2^D` for every equation and every
    /// assignment of Boolean logical bits, malformed ones included. Each form's
    /// interval is taken over independent bits after merging repeated bits, and
    /// each product's interval from its corners.
    #[expect(
        clippy::expect_used,
        reason = "Self::new checks all view offsets and slices"
    )]
    pub fn residual_bits(&self) -> u64 {
        let offsets: Vec<u32> = self.views.iter().map(|view| view.offset).collect();
        self.equations
            .iter()
            .map(|equation| {
                residual_bound(equation, &offsets)
                    .expect("valid logical bits")
                    .bits()
            })
            .max()
            .unwrap_or(0)
    }

    /// The packed values of every view on a Boolean record, in view order.
    pub fn view_values(&self, record: &Record) -> Vec<u64> {
        self.views
            .iter()
            .map(|view| view.kind.value(self.width, record))
            .collect()
    }
}

/// Bounds `|Delta|` over Boolean logical bits, or returns `None` when a
/// term's logical bits overflow `u32`.
pub(super) fn residual_bound(equation: &Equation, offsets: &[u32]) -> Option<BigInt> {
    let (low, high) = equation.residual_interval(offsets)?;
    Some(low.magnitude().max(high.magnitude()).clone().into())
}

impl Equation {
    /// An exact-integer interval enclosing the signed residual for independent
    /// Boolean logical bits. Shared bits are merged within each linear form.
    pub fn residual_interval(&self, offsets: &[u32]) -> Option<(BigInt, BigInt)> {
        let interval = |form: &LinearForm| -> Option<(BigInt, BigInt)> {
            let table = form.bit_coefficients::<BigInt>(offsets)?;
            let zero = BigInt::from(0);
            let (mut low, mut high) = (table.constant.clone(), table.constant);
            for (_, coefficient) in table.coefficients {
                if coefficient < zero {
                    low += coefficient;
                } else {
                    high += coefficient;
                }
            }
            Some((low, high))
        };
        let (rhs_low, rhs_high) = interval(&self.rhs)?;
        let (mut low, mut high) = (-rhs_high, -rhs_low);
        for product in &self.products {
            let (a, b) = interval(&product.left)?;
            let (c, d) = interval(&product.right)?;
            let corners = [&a * &c, &a * &d, &b * &c, &b * &d];
            low += corners.iter().min()?;
            high += corners.iter().max()?;
        }
        Some((low, high))
    }
}
