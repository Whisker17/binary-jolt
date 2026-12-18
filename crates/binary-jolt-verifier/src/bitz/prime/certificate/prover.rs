//! Host generation of Node prime advice from the native sampler's decisions.

use std::cmp::Reverse;

use binary_jolt_integer::{strong_probable_prime, Modulus, SMALL_PRIMES, TRIAL_DIVISION_BOUND};

use super::{check_witness, gcd, Prime64, PrimeError};

const FIRST_UNSIEVED_ODD: u32 = (TRIAL_DIVISION_BOUND + 1) | 1;

pub(in crate::bitz::prime) fn append_radix(out: &mut Vec<u8>, modulus: &Modulus) {
    let quotient = u128::MAX / modulus.value();
    out.extend_from_slice(&quotient.to_le_bytes());
    out.extend_from_slice(&modulus.squared_radix().to_le_bytes());
}

pub(in crate::bitz::prime) fn append_rejection(out: &mut Vec<u8>, n: u128, test: u32, base: u128) {
    // Rejection advice is optional. Look for an inexpensive factor and let the guest
    // replay the original strong test when the search or the Fermat check fails.
    let factor = (u64::from(FIRST_UNSIEVED_ODD)..4096)
        .step_by(2)
        .find(|&p| n.is_multiple_of(u128::from(p)) && Prime64::is_prime(p));
    if let Some(p) = factor.filter(|&p| Prime64::new(p).fermat_fails(base, n - 1)) {
        out.push(1);
        out.extend_from_slice(&test.to_le_bytes());
        out.extend_from_slice(&p.to_le_bytes());
        out.extend_from_slice(&(n / u128::from(p)).to_le_bytes());
    } else {
        out.push(0);
    }
}

struct Factor {
    value: u128,
    chain: Vec<u8>,
}

pub(in crate::bitz::prime) fn append_chain(
    out: &mut Vec<u8>,
    modulus: &Modulus,
) -> Result<(), PrimeError> {
    let n = modulus.value();
    let mut factors = Vec::new();
    factor(n - 1, &mut factors)?;
    factors.sort_unstable_by_key(|factor| Reverse(factor.value));
    let mut selected = Vec::new();
    let mut remaining = n - 1;
    let mut covered = 1u128;
    let mut factors = factors.as_slice();
    while let Some((factor, tail)) = factors.split_first() {
        let p = factor.value;
        let multiplicity = 1 + tail.iter().take_while(|next| next.value == p).count();
        for _ in 0..multiplicity {
            covered *= p;
            remaining /= p;
        }
        selected.push((
            factor,
            u8::try_from(multiplicity).map_err(|_| PrimeError::Certificate)?,
        ));
        if covered.checked_mul(covered).is_none_or(|square| square > n) {
            break;
        }
        factors = tail
            .get(multiplicity - 1..)
            .ok_or(PrimeError::Certificate)?;
    }
    out.push(u8::try_from(selected.len()).map_err(|_| PrimeError::Certificate)?);
    out.extend_from_slice(&remaining.to_le_bytes());
    for (factor, multiplicity) in selected.into_iter().rev() {
        let p = factor.value;
        let cofactor = (n - 1) / p;
        let witness = find_witness(modulus, p, cofactor)?;
        out.extend_from_slice(&p.to_le_bytes());
        out.push(multiplicity);
        out.extend_from_slice(&cofactor.to_le_bytes());
        out.extend_from_slice(&witness.to_le_bytes());
        out.extend_from_slice(&factor.chain);
    }
    Ok(())
}

fn find_witness(modulus: &Modulus, prime: u128, cofactor: u128) -> Result<u128, PrimeError> {
    // A primitive root works for every factor of a prime's predecessor.
    for a in 2..modulus.value() {
        if check_witness(modulus, prime, cofactor, a)? {
            return Ok(a);
        }
    }
    Err(PrimeError::Certificate)
}

fn factor(mut n: u128, out: &mut Vec<Factor>) -> Result<(), PrimeError> {
    for p in SMALL_PRIMES.map(u128::from) {
        while n.is_multiple_of(p) {
            n /= p;
            out.push(Factor {
                value: p,
                chain: Vec::new(),
            });
        }
    }
    if n == 1 {
        return Ok(());
    }
    let modulus = if let Ok(n) = u64::try_from(n) {
        if Prime64::is_prime(n) {
            out.push(Factor {
                value: u128::from(n),
                chain: Vec::new(),
            });
            return Ok(());
        }
        None
    } else {
        let modulus = Modulus::new(n)?;
        if [2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37]
            .into_iter()
            .try_fold(true, |prime, base| {
                if prime {
                    strong_probable_prime(&modulus, base)
                } else {
                    Ok(false)
                }
            })?
        {
            let mut chain = Vec::new();
            append_radix(&mut chain, &modulus);
            // Miller–Rabin only filters wide composites. Certify the smaller
            // subject before treating it as a prime factor.
            if append_chain(&mut chain, &modulus).is_ok() {
                out.push(Factor { value: n, chain });
                return Ok(());
            }
        }
        Some(modulus)
    };
    let divisor = (1..=16)
        .find_map(|c| {
            if let Some(modulus) = modulus {
                modulus.with_proof_prime(|fq| {
                    let c = fq.from_u64(c);
                    rho(
                        n,
                        fq.from_u64(2),
                        fq.one(),
                        |x| fq.add(fq.square(x), c),
                        |acc, x, y| fq.mul(acc, fq.sub(x, y)),
                        |acc| fq.to_canonical(acc),
                    )
                })
            } else {
                rho(
                    n,
                    2,
                    1,
                    |x| ((x * x) % n + u128::from(c)) % n,
                    |acc, x, y| (acc * x.abs_diff(y)) % n,
                    |acc| acc,
                )
            }
        })
        .or_else(|| {
            (u128::from(FIRST_UNSIEVED_ODD)..)
                .step_by(2)
                .take_while(|&p| p <= n / p)
                .find(|&p| n.is_multiple_of(p))
        })
        .ok_or(PrimeError::Certificate)?;
    factor(divisor, out)?;
    factor(n / divisor, out)
}

/// Brent's cycle search batches the GCDs. If a batch covers both factors,
/// retry that batch one difference at a time.
fn rho<T: Copy>(
    n: u128,
    mut y: T,
    one: T,
    step: impl Fn(T) -> T,
    accumulate: impl Fn(T, T, T) -> T,
    lift: impl Fn(T) -> u128,
) -> Option<u128> {
    // The smaller factor is at most sqrt(n), so rho's collision scale is n^(1/4).
    let rounds = n.bit_width().div_ceil(4) + 2;
    for log in 0..rounds {
        let width = 1u64 << log;
        let x = y;
        for _ in 0..width {
            y = step(y);
        }
        for start in (0..width).step_by(64) {
            let batch = (width - start).min(64);
            let mut saved = y;
            let mut acc = one;
            for _ in 0..batch {
                y = step(y);
                acc = accumulate(acc, x, y);
            }
            let divisor = gcd(lift(acc), n);
            if divisor == n {
                for _ in 0..batch {
                    saved = step(saved);
                    let divisor = gcd(lift(accumulate(one, x, saved)), n);
                    if (2..n).contains(&divisor) {
                        return Some(divisor);
                    }
                }
                return None;
            }
            if divisor > 1 {
                return Some(divisor);
            }
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    // keep: (b) The wide Miller–Rabin filter cannot classify a factor as prime.
    #[test]
    fn factors_a_wide_strong_pseudoprime() {
        let mut factors = Vec::new();
        assert_eq!(
            factor(318_665_857_834_031_151_167_461, &mut factors),
            Ok(())
        );
        let mut values: Vec<_> = factors.into_iter().map(|factor| factor.value).collect();
        values.sort_unstable();
        assert_eq!(values, [399_165_290_221, 798_330_580_441]);
    }
}
