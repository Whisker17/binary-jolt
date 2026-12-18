//! The record sum-check that authenticates the pushed weights:
//!
//! `Σ_j β_j W_j(r_3, r_bit) + β_cov E_c(r_3)
//!     = Σ_i live(i) [Σ_j β_j ω_j(i, r_bit) + β_cov] Π_u D_u(i, r_{3,u})`.
//!
//! The `β_cov` term is aggregate coverage, `Σ_i live(i) P_i(r_3) = E_c(r_3)`:
//! the parity argument over the pointed cycles. With `d` pointer digits the
//! unmasked product has degree `d + 2`. M folds the live mask into the weight
//! table before extension. Its record rounds use degree `max(3, d + 1)`
//! including the mirror and padding checks.

use super::failure;
use binary_jolt_arith::{TraceExponent, MAX_CHUNKS};
use jolt_field::F128;
use jolt_verifier::VerifierError;
use std::ops::Range;

/// The record relation, the one owner of its factor order and degree:
/// the prover builds its record kernel from it and the verifier evaluates its
/// terminal with it. The factors are `live`, the batched weight
/// `ω_β(·, r_bit) + β_cov`, then one digit `D_u` per pointer digit, lowest
/// first; the digits are the member's output claims.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RecordRelation {
    digits: usize,
}

impl RecordRelation {
    /// The most pointer digits: the native `memory.bytecode` degree cap of 14
    /// leaves `d ≤ MAX_CHUNKS = 12`.
    pub const MAX_DIGITS: usize = MAX_CHUNKS;
    /// The widest record round, `MAX_DIGITS + 2`.
    pub const MAX_DEGREE: usize = Self::MAX_DIGITS + 2;
    /// The factor index of `live`.
    pub const LIVE: usize = 0;
    /// The factor index of the batched weight.
    pub const WEIGHT: usize = 1;

    /// Rejects a pointer without digits or with more than [`Self::MAX_DIGITS`].
    pub fn new(digits: usize) -> Result<Self, VerifierError> {
        if !(1..=Self::MAX_DIGITS).contains(&digits) {
            return Err(failure("a pointer has one to twelve digits"));
        }
        Ok(Self { digits })
    }

    /// The number of factors, `d + 2`, which is also the round degree.
    pub const fn factors(self) -> usize {
        self.digits + 2
    }

    /// The record sum-check's degree in each record round, `d + 2`.
    pub const fn degree(self) -> usize {
        self.factors()
    }

    /// The degree after folding the live mask into the record weight table,
    /// including the degree-three mirror and padding checks.
    pub fn masked_degree(self) -> usize {
        (self.digits + 1).max(3)
    }

    /// The factor indices of the digits, which are the output claims.
    pub const fn digits(self) -> Range<usize> {
        2..self.digits + 2
    }

    /// Maps the canonical factor order onto a consumer's table indices.
    pub fn factor_indices(self, live: usize, weight: usize, first_digit: usize) -> Vec<usize> {
        std::iter::once(live)
            .chain(std::iter::once(weight))
            .chain(first_digit..first_digit + self.digits)
            .collect()
    }

    /// The terminal `live · weight · Π_u D_u`.
    pub fn terminal(
        self,
        live: F128,
        weight: F128,
        digits: &[F128],
    ) -> Result<F128, VerifierError> {
        self.masked_terminal(live * weight, digits)
    }

    /// The multilinear extension of the masked weight times the pointer factors.
    pub fn masked_terminal(self, weight: F128, digits: &[F128]) -> Result<F128, VerifierError> {
        if digits.len() != self.digits {
            return Err(failure("one digit claim per pointer digit"));
        }
        Ok(digits
            .iter()
            .fold(weight, |product, &digit| product * digit))
    }
}

/// The public record space: `2^log_records` records, of which the first
/// `live` are live, each pointing at one cycle through `digits.len()` one-hot
/// digits over consecutive cycle coordinates, lowest first.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RecordShape {
    log_records: usize,
    live: usize,
    digits: Vec<usize>,
    /// `Σ_u digits[u]`, summed with overflow checks at construction.
    log_T: usize,
    relation: RecordRelation,
}

impl RecordShape {
    /// Admits a record space of at most `2^log_T` records (an M trace has at
    /// most one record per cycle), at most that many live records, and
    /// one to [`RecordRelation::MAX_DIGITS`] digits, each of one to `log_T`
    /// coordinates, that together cover the `log_T` cycle coordinates, for a
    /// `log_T` within the protocol's trace limit. Checked addition prevents
    /// the widths from wrapping onto `log_T`. These bounds keep every record
    /// table the prover builds, every digit mask `2^width - 1`, and every
    /// record round within the native trace size.
    pub fn new(
        log_records: usize,
        live: usize,
        digits: Vec<usize>,
        log_T: usize,
    ) -> Result<Self, VerifierError> {
        let _admitted =
            TraceExponent::try_from(log_T as u64).map_err(|error| failure(error.to_string()))?;
        if log_records > log_T {
            return Err(failure("the record space is wider than the trace"));
        }
        let records = u32::try_from(log_records)
            .ok()
            .and_then(|bits| 1_usize.checked_shl(bits))
            .ok_or_else(|| failure("record space too wide"))?;
        if live > records {
            return Err(failure("more live records than records"));
        }
        let relation = RecordRelation::new(digits.len())?;
        let covered = digits.iter().try_fold(0_usize, |total, &width| {
            if (1..=log_T).contains(&width) {
                total.checked_add(width)
            } else {
                None
            }
        });
        if covered != Some(log_T) {
            return Err(failure("pointer digits do not cover the cycle coordinates"));
        }
        Ok(Self {
            log_records,
            live,
            digits,
            log_T,
            relation,
        })
    }

    pub fn log_records(&self) -> usize {
        self.log_records
    }

    pub fn live(&self) -> usize {
        self.live
    }

    /// Each digit's width in cycle coordinates, lowest digit first.
    pub fn digits(&self) -> &[usize] {
        &self.digits
    }

    /// The cycle coordinates the pointers span, `Σ_u digits[u]`.
    pub fn log_T(&self) -> usize {
        self.log_T
    }

    /// The record relation of this shape's digit count.
    pub fn relation(&self) -> RecordRelation {
        self.relation
    }

    /// `r_3` split into the digits' coordinate windows.
    pub fn split<'a>(&self, r_3: &'a [F128]) -> Result<Vec<&'a [F128]>, VerifierError> {
        let mut rest = r_3;
        let mut windows = Vec::with_capacity(self.digits.len());
        for &width in &self.digits {
            let (window, tail) = rest
                .split_at_checked(width)
                .ok_or_else(|| failure("cycle point narrower than the pointer digits"))?;
            windows.push(window);
            rest = tail;
        }
        if !rest.is_empty() {
            return Err(failure("cycle point wider than the pointer digits"));
        }
        Ok(windows)
    }
}

#[cfg(test)]
mod tests {
    #![expect(clippy::unwrap_used, reason = "tests assert successful setup")]

    use super::*;
    use binary_jolt_arith::TraceExponentError;

    // keep: (e) Record shapes reject inconsistent geometry
    #[test]
    fn the_shape_admits_only_bounded_geometry() {
        // More digits than the native degree cap admits.
        assert!(RecordShape::new(1, 1, vec![1; 14], 14).is_err());
        assert!(RecordShape::new(1, 1, vec![1; 13], 13).is_err());
        assert_eq!(
            RecordShape::new(1, 1, vec![1; 12], 12)
                .unwrap()
                .relation()
                .degree(),
            RecordRelation::MAX_DEGREE
        );
        // A record space wider than the trace.
        assert!(RecordShape::new(32, 0, vec![6], 6).is_err());
        assert!(RecordShape::new(7, 0, vec![6], 6).is_err());
        assert!(RecordShape::new(6, 64, vec![6], 6).is_ok());
        // Digits that do not cover the cycle coordinates.
        assert!(RecordShape::new(2, 1, vec![], 0).is_err());
        assert!(RecordShape::new(2, 1, vec![3, 0, 3], 6).is_err());
        assert!(RecordShape::new(2, 1, vec![3, 2], 6).is_err());
        // Widths whose unchecked sum wraps onto `log_T`, and a width wider than the trace.
        assert!(RecordShape::new(2, 3, vec![usize::MAX, 7], 6).is_err());
        assert!(RecordShape::new(2, 3, vec![7, usize::MAX], 6).is_err());
        assert!(RecordShape::new(2, 3, vec![usize::MAX - 5, 1, 1, 1, 1, 1, 1, 1], 6).is_err());
        assert!(RecordShape::new(2, 3, vec![7], 6).is_err());
        // A trace as wide as the machine word.
        let bits = usize::try_from(usize::BITS).unwrap();
        assert!(RecordShape::new(2, 3, vec![bits / 2; 2], bits).is_err());
    }

    // keep: (b) record placement requires a supported trace exponent
    #[test]
    fn record_shape_refuses_oversized_traces() {
        assert!(RecordShape::new(0, 1, vec![8, 8, 8, 7], 31).is_ok());
        assert!(matches!(
            RecordShape::new(0, 1, vec![8; 4], 32),
            Err(VerifierError::StageClaimSumcheckFailed { reason, .. })
                if reason == TraceExponentError { log_t: 32 }.to_string()
        ));
    }
}
