//! Low-coordinate restrictions of a public binary-field word mask.

use core::cmp::Ordering;
use core::ops::Range;
use jolt_field::JoltField;

#[derive(Clone)]
struct Below<F> {
    high: u64,
    /// MLE of [low < bound_low] at the coordinates already bound.
    low: F,
}

impl<F: JoltField> Below<F> {
    fn new(bound: u64) -> Self {
        Self {
            high: bound,
            low: F::zero(),
        }
    }

    fn bind(&mut self, x: F) {
        self.low = if self.high & 1 == 0 {
            (F::one() + x) * self.low
        } else {
            F::one() + x + x * self.low
        };
        self.high >>= 1;
    }

    fn at(&self, suffix: u64) -> F {
        match suffix.cmp(&self.high) {
            Ordering::Less => F::one(),
            Ordering::Equal => self.low,
            Ordering::Greater => F::zero(),
        }
    }
}

/// Multilinear extension of a union of disjoint half-open word intervals.
/// After all address coordinates have been bound, evaluate at suffix zero.
#[derive(Clone)]
pub struct WordMask<F> {
    bounds: Vec<(Below<F>, Below<F>)>,
}

impl<F: JoltField> WordMask<F> {
    pub fn new(intervals: &[Range<u64>]) -> Self {
        Self {
            bounds: intervals
                .iter()
                .map(|r| (Below::new(r.start), Below::new(r.end)))
                .collect(),
        }
    }

    pub fn bind_low(&mut self, x: F) {
        for (lo, hi) in &mut self.bounds {
            lo.bind(x);
            hi.bind(x);
        }
    }

    pub fn at_suffix(&self, suffix: u64) -> F {
        self.bounds.iter().fold(F::zero(), |sum, (lo, hi)| {
            sum + lo.at(suffix) + hi.at(suffix)
        })
    }

    /// The restricted bounds `(high, low)`, two per interval. `at_suffix(s)`
    /// sums, over them, one when `s < high`, `low` when `s == high`, else zero.
    pub fn bounds(&self) -> impl Iterator<Item = (u64, F)> + '_ {
        self.bounds
            .iter()
            .flat_map(|(lo, hi)| [(lo.high, lo.low), (hi.high, hi.low)])
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use jolt_field::{One, F128};

    // keep: (c) restricted intervals against Boolean interpolation
    #[test]
    fn restricted_intervals_match_boolean_interpolation() {
        let ranges = [0..2, 5..9, 14..16];
        let point = [7, 21, 43, 12].map(F128::from_raw);
        let mut mask = WordMask::new(&ranges);
        for bound in 0..=point.len() {
            for high in 0..(16 >> bound) {
                let expected: F128 = (0..1 << bound)
                    .filter(|low| ranges.iter().any(|r| r.contains(&(high << bound | low))))
                    .map(|low| {
                        point
                            .iter()
                            .take(bound)
                            .enumerate()
                            .fold(F128::one(), |weight, (i, x)| {
                                weight
                                    * if low >> i & 1 == 0 {
                                        F128::one() + *x
                                    } else {
                                        *x
                                    }
                            })
                    })
                    .sum();
                assert_eq!(mask.at_suffix(high), expected);
            }
            if let Some(x) = point.get(bound) {
                mask.bind_low(*x);
            }
        }
    }
}
