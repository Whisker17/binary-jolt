//! List and mutual-correlated-agreement bounds of the affine-combiner paper ("Affine Combiners
//! for Reed-Solomon Proximity Gaps", cited in `docs/book/src/implementation/planners.md`): its
//! Lemma 3.2 (the Johnson bound) and its Theorem 4.10 in the packed one-round form of the proof of
//! its Theorem 5.2.

use std::sync::OnceLock;

use num::bigint::BigUint;
use num::integer::Roots;
use num::{BigInt, One};

use crate::cache::Cache;
use crate::exact::{Dyadic, FIELD_BITS};

/// The combiner paper's Lemma 3.2: the number of words of degree `<= degree` sharing agreement
/// `>= agree` with any word on `n` points, `floor(n (A - D) / (A^2 - n D))`, or `None`
/// outside `0 < A <= n` and `A^2 > n D`.
pub fn johnson(n: u64, degree: u64, agree: u64) -> Option<u64> {
    let (n, degree, agree) = (i128::from(n), i128::from(degree), i128::from(agree));
    let den = agree * agree - n * degree;
    if !(0 < agree && agree <= n) || den <= 0 {
        return None;
    }
    u64::try_from((n * (agree - degree)).div_euclid(den)).ok()
}

/// `floor(sqrt(x))`.
pub fn isqrt(x: u128) -> u128 {
    x.sqrt()
}

/// The intermediate agreement `B = ceil((sqrt(rho) + eta/2) n) - 1` with
/// `eta = A/n - sqrt(rho)`, that is `ceil((A + sqrt(d n)) / 2) - 1`.
fn intermediate(n: u64, degree: u64, agree: u64) -> u64 {
    let product = u128::from(degree) * u128::from(n);
    let s = isqrt(product) as u64;
    if u128::from(s) * u128::from(s) == product {
        (agree + s).div_ceil(2) - 1
    } else {
        agree.midpoint(s)
    }
}

/// `M` of the combiner paper's (4.1) when `M >= 1` and the interpolation inequality (4.5)
/// holds at the witness `(m, D)`, else `None`.
pub fn interpolation_degree(n: u64, degree: u64, agree: u64, m: u64, big_d: u64) -> Option<u64> {
    let ma = u128::from(m) * u128::from(agree);
    let top = ma.checked_sub(u128::from(big_d) + 1)? / u128::from(degree);
    let big_m = u128::from(big_d).min(top);
    if big_m < 1 {
        return None;
    }
    let big_m = big_m as u64;
    let s = (m - 1).min(big_m);
    let holds = interpolation_holds_i128(n, degree, agree, m, big_d, big_m, s)
        .unwrap_or_else(|| interpolation_holds_big(n, degree, agree, m, big_d, big_m, s));
    holds.then_some(big_m)
}

/// The unknowns-versus-equations count of (4.5) in checked `i128`, or `None` on overflow.
fn interpolation_holds_i128(
    n: u64,
    degree: u64,
    agree: u64,
    m: u64,
    big_d: u64,
    big_m: u64,
    s: u64,
) -> Option<bool> {
    let (n, d, m, big_d, big_m, s) = (
        i128::from(n),
        i128::from(degree),
        i128::from(m),
        i128::from(big_d),
        i128::from(big_m),
        i128::from(s),
    );
    let a = m.checked_mul(i128::from(agree))?.checked_sub(big_d)?;
    let b = big_d + 1;
    let tri = big_m.checked_mul(big_m + 1)? / 2;
    let pyr = big_m.checked_mul(big_m + 1)?.checked_mul(2 * big_m + 1)? / 6;
    let unknowns = (big_m + 1)
        .checked_mul(a)?
        .checked_mul(b)?
        .checked_sub(a.checked_add(b.checked_mul(d)?)?.checked_mul(tri)?)?
        .checked_add(d.checked_mul(pyr)?)?;
    let s_tri = s * (s + 1) / 2;
    let s_pyr = s * (s + 1) * (2 * s + 1) / 6;
    let equations = n.checked_mul(
        (s + 1)
            .checked_mul(m)?
            .checked_mul(b)?
            .checked_sub((m + b).checked_mul(s_tri)?)?
            .checked_add(s_pyr)?,
    )?;
    Some(unknowns > equations)
}

fn interpolation_holds_big(
    n: u64,
    degree: u64,
    agree: u64,
    m: u64,
    big_d: u64,
    big_m: u64,
    s: u64,
) -> bool {
    let int = BigInt::from;
    let (n, d, m, big_d, big_m, s) = (int(n), int(degree), int(m), int(big_d), int(big_m), int(s));
    let a = &m * int(agree) - &big_d;
    let b = &big_d + 1;
    let tri = &big_m * (&big_m + 1) / 2;
    let pyr = &big_m * (&big_m + 1) * (2 * &big_m + 1) / 6;
    let unknowns = (&big_m + 1) * &a * &b - (&a + &b * &d) * tri + &d * pyr;
    let s_tri = &s * (&s + 1) / 2;
    let s_pyr = &s * (&s + 1) * (2 * &s + 1) / 6;
    let equations = n * ((&s + 1) * &m * &b - (&m + &b) * s_tri + s_pyr);
    unknowns > equations
}

/// Candidate interpolation witnesses `(m, D)` in the ledger's order. Floats only choose
/// the candidates; [`interpolation_degree`] checks each exactly.
fn interpolation_candidates(n: u64, degree: u64, agree: u64) -> Vec<(u64, u64)> {
    const BASE_M: [u64; 20] = [
        1, 2, 3, 4, 6, 8, 12, 16, 24, 32, 48, 64, 96, 128, 192, 256, 384, 512, 768, 1024,
    ];
    let (nf, df) = (n as f64, degree as f64);
    let eta = agree as f64 / nf - (df / nf).sqrt();
    let m_cap = 4.0_f64.max(6.0 / eta);
    let mut out = Vec::new();
    for m in BASE_M.into_iter().filter(|&m| m as f64 <= m_cap) {
        let half = m as f64 + 0.5;
        let float_top = 4.0 * (half * half) * nf / (3.0 * df) + 4.0;
        let int_top = i128::from(m) * i128::from(agree) - i128::from(degree) - 1;
        let mut big_d: u64 = 1;
        while big_d as f64 <= float_top && i128::from(big_d) <= int_top {
            out.push((m, big_d));
            big_d = if big_d < 8 {
                big_d * 2
            } else {
                big_d + big_d / 2
            };
        }
    }
    out
}

/// The hypotheses of the combiner paper's Theorem 4.10 on the intermediate threshold:
/// `d + 1 < B < A` and `n (d + 1) < B^2` (leanVM's `Admissible`). Any such `B` is allowed,
/// not only the paper's Section 4.1 value.
fn admissible_b(n: u64, degree: u64, agree: u64, b: u64) -> bool {
    degree + 1 < b
        && b < agree
        && u128::from(b) * u128::from(b) > u128::from(n) * u128::from(degree + 1)
}

/// `B = A - 2^i` (`i >= 0`) and the combiner paper's Section 4.1 value, ascending,
/// admissible only (leanVM's `find_witness`).
fn b_candidates(n: u64, degree: u64, agree: u64) -> Vec<u64> {
    let mut out: Vec<u64> = (0..agree.bit_width())
        .map(|i| 1u64 << i)
        .filter(|&p| p < agree)
        .map(|p| agree - p)
        .chain([intermediate(n, degree, agree)])
        .filter(|&b| admissible_b(n, degree, agree, b))
        .collect();
    out.sort_unstable();
    out.dedup();
    out
}

/// The candidate witnesses `(m, D, M)` in search order whose (4.1) and (4.5) hold.
fn interpolation_table(n: u64, degree: u64, agree: u64) -> Vec<(u64, u64, u64)> {
    interpolation_candidates(n, degree, agree)
        .into_iter()
        .filter_map(|(m, big_d)| {
            interpolation_degree(n, degree, agree, m, big_d).map(|big_m| (m, big_d, big_m))
        })
        .collect()
}

/// The second term `D^2 + 4 d^2 M^2 D^3 n^2 / (A - B)^2` of Theorem 4.10 as
/// `(numerator, denominator)`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Second {
    num: BigUint,
    den: BigUint,
}

impl Second {
    fn new(n: u64, degree: u64, agree: u64, b: u64, big_d: u64, big_m: u64) -> Self {
        let big = BigUint::from;
        let gap = big(agree - b);
        let den = &gap * &gap;
        let dd = big(big_d);
        let num = &dd * &dd * &den
            + big(4) * big(degree).pow(2) * big(big_m).pow(2) * dd.pow(3) * big(n).pow(2);
        Second { num, den }
    }

    /// `second * 2^20 <= 2^128`: the term can no longer change a bit count.
    fn negligible(&self) -> bool {
        &self.num << 20 <= &self.den << FIELD_BITS
    }

    fn ceil(&self) -> BigUint {
        (&self.num + &self.den - 1u32) / &self.den
    }
}

/// One application of the combiner paper's Theorem 4.10 (packed) for output degree `d` at agreement
/// `A` on `n` points, at the witness `(m, D, B)`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Mca {
    pub b: u64,
    pub ell_b: u64,
    pub m: u64,
    pub big_d: u64,
    pub big_m: u64,
    pub second: Second,
    /// `(ell_B q + ceil(second)) / q^2`.
    pub error: Dyadic,
}

impl Mca {
    fn new(n: u64, degree: u64, agree: u64, (m, big_d, big_m): (u64, u64, u64), b: u64) -> Self {
        let ell_b = (u128::from(n) * u128::from(b - degree - 1)
            / (u128::from(b) * u128::from(b) - u128::from(n) * u128::from(degree + 1)))
            as u64;
        let second = Second::new(n, degree, agree, b, big_d, big_m);
        let error = Dyadic::new(
            (BigUint::from(ell_b) << FIELD_BITS) + second.ceil(),
            2 * u64::from(FIELD_BITS),
        );
        Mca {
            b,
            ell_b,
            m,
            big_d,
            big_m,
            second,
            error,
        }
    }
}

fn hypotheses(n: u64, degree: u64, agree: u64) -> bool {
    degree >= 1
        && agree < n
        && u128::from(agree) * u128::from(agree) > u128::from(degree) * u128::from(n)
}

/// The combiner paper's Theorem 4.10 at the recorded witness `(m, D, B)`, or `None` when a
/// hypothesis fails. `max{q, C(n, 2)} = q` because `n <= 2^33`.
pub fn affine_mca_at(n: u64, degree: u64, agree: u64, m: u64, big_d: u64, b: u64) -> Option<Mca> {
    assert!(n <= 1 << 33, "C(n, 2) <= q");
    if !hypotheses(n, degree, agree) || !admissible_b(n, degree, agree, b) {
        return None;
    }
    let big_m = interpolation_degree(n, degree, agree, m, big_d)?;
    Some(Mca::new(n, degree, agree, (m, big_d, big_m), b))
}

/// The witness search, `B` free (J section 3). For each admissible `B` in
/// [`b_candidates`], the first candidate `(m, D)` with the least second term, stopping once
/// that term is below `2^-20` of one `1/q` unit; then the `B` of least bound, the smallest
/// on ties.
pub fn affine_mca(n: u64, degree: u64, agree: u64) -> Option<Mca> {
    static CACHE: OnceLock<Cache<(u64, u64, u64), Option<Mca>>> = OnceLock::new();
    assert!(n <= 1 << 33, "C(n, 2) <= q");
    if !hypotheses(n, degree, agree) {
        return None;
    }
    CACHE
        .get_or_init(Cache::new)
        .get_or_insert((n, degree, agree), || {
            let table = interpolation_table(n, degree, agree);
            let mut best: Option<Mca> = None;
            for b in b_candidates(n, degree, agree) {
                let mut pick: Option<((u64, u64, u64), Second)> = None;
                for &(m, big_d, big_m) in &table {
                    let second = Second::new(n, degree, agree, b, big_d, big_m);
                    let stop = second.negligible();
                    if pick.as_ref().is_none_or(|(_, p)| second.num < p.num) {
                        pick = Some(((m, big_d, big_m), second));
                    }
                    if stop {
                        break;
                    }
                }
                let Some((witness, _)) = pick else {
                    continue;
                };
                let found = Mca::new(n, degree, agree, witness, b);
                if best.as_ref().is_none_or(|x| found.error < x.error) {
                    best = Some(found);
                }
            }
            best
        })
}

/// `C(ell, 2) (2^m - 1)^samples / q^samples`: two of `ell` distinct `m`-variable
/// messages agree on `samples` independent univariate samples (commit and out-of-domain samples).
pub fn separation_error(ell: u64, m: u32, samples: u32) -> Dyadic {
    let pairs = BigUint::from(ell) * BigUint::from(ell.saturating_sub(1)) / 2u32;
    let degree = (BigUint::one() << m) - 1u32;
    Dyadic::new(
        pairs * num::pow::pow(degree, samples as usize),
        u64::from(FIELD_BITS) * u64::from(samples),
    )
}

/// A sampled bridge or batching phase in units of `1/q`: the candidate that matches every sample
/// answer fails through the lambda powers (degree `nu`); every other candidate fails
/// through the gamma powers (degree `samples`).
pub fn sample_batching_units(nu: u64, samples: u64, ell: u64) -> u64 {
    (nu + samples * (ell - 1)).max(samples * ell)
}

#[cfg(test)]
#[expect(clippy::unwrap_used, reason = "tests")]
mod tests {
    use num::bigint::BigInt;
    use num::BigRational;

    use super::*;

    #[test]
    fn johnson_hand_values() {
        // floor(16 (9 - 4) / (81 - 64)) = floor(80 / 17) = 4.
        assert_eq!(johnson(16, 4, 9), Some(4));
        // A = n: floor(16 (16 - 4) / (256 - 64)) = 1.
        assert_eq!(johnson(16, 4, 16), Some(1));
        // floor(1024 (40 - 1) / (1600 - 1024)) = floor(39936 / 576) = 69.
        assert_eq!(johnson(1024, 1, 40), Some(69));
        // A^2 = n D is on the Johnson radius, not inside it.
        assert_eq!(johnson(16, 4, 8), None);
        // A > n.
        assert_eq!(johnson(16, 4, 17), None);
    }

    /// The worked example after the combiner paper's Theorem 4.10.
    #[test]
    fn worked_example() {
        let mca = affine_mca_at(1 << 15, 16, 2363, 1, 28, 1543).unwrap();
        assert_eq!((mca.ell_b, mca.big_m), (27, 28));
        let unit = |e: u32| BigRational::new(BigInt::one(), BigInt::one() << e);
        let excess = mca.error.to_rational() - unit(128) * BigRational::from_integer(27.into());
        assert!(unit(212) < excess && excess < unit(211), "{excess}");
    }

    /// At the worked example's `(n, d, A)`, the witness `(m, D) = (1, 1)` fails the
    /// interpolation inequality (4.5).
    #[test]
    fn interpolation_fails_at_one_one() {
        assert_eq!(interpolation_degree(1 << 15, 16, 2363, 1, 1), None);
        assert!(affine_mca_at(1 << 15, 16, 2363, 1, 1, 1543).is_none());
    }

    /// Remark 5.3 of the combiner paper: `(m, D, B) = (3, 49, 567980)` is admissible and
    /// gives `M = 6` and `ell_B = 6` (leanVM's `affine_mca.rs` `worked_example`); the free-`B`
    /// search does at least as well.
    #[test]
    fn remark_5_3() {
        let mca = affine_mca_at(1 << 20, 1 << 18, 576_717, 3, 49, 567_980).unwrap();
        assert_eq!((mca.ell_b, mca.big_m), (6, 6));
        let best = affine_mca(1 << 20, 1 << 18, 576_717).unwrap();
        assert!(best.error <= mca.error);
    }

    /// `B` outside `d + 1 < B < A` or with `B^2 <= n (d + 1)` is rejected.
    #[test]
    fn inadmissible_b_is_rejected() {
        assert!(affine_mca_at(1 << 15, 16, 2363, 1, 28, 2363).is_none());
        assert!(affine_mca_at(1 << 15, 16, 2363, 1, 28, 17).is_none());
    }
}
