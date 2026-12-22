//! Node-only prime advice. The candidate and every test base still come from the transcript.

#[cfg(not(target_os = "zkvm"))]
pub(super) mod prover;
mod small;

use std::cell::RefCell;

use binary_jolt_integer::{Modulus, SMALL_PRIMES};

use self::small::{gcd, Prime64};
use super::PrimeError;
use crate::bitz::plan::MAX_PRIME_CANDIDATES;

const WORD_BYTES: usize = size_of::<u128>();
const RADIX_BYTES: usize = 2 * WORD_BYTES;
const REJECTED_BYTES: usize =
    RADIX_BYTES + size_of::<u8>() + size_of::<u32>() + size_of::<u64>() + WORD_BYTES;
const FACTOR_BYTES: usize = 3 * WORD_BYTES + size_of::<u8>();

const MAX_FACTORS: usize = {
    let mut factors = 0;
    let mut product = 1u128;
    let mut primes = SMALL_PRIMES.as_slice();
    while let Some((&prime, rest)) = primes.split_first() {
        let Some(next) = product.checked_mul(prime as u128) else {
            break;
        };
        product = next;
        factors += 1;
        primes = rest;
    }
    factors
};

// Each n - 1 has at most one factor above u64::MAX. That factor is odd and
// at most (n - 1)/2, so the chain loses at least a bit down to a 65-bit body.
const MAX_CHAIN_NODES: usize = (u128::BITS - u64::BITS) as usize;
pub(crate) const MAX_ADVICE_BYTES: usize = WORD_BYTES
    + (MAX_PRIME_CANDIDATES as usize - 1) * REJECTED_BYTES
    + MAX_CHAIN_NODES * (RADIX_BYTES + size_of::<u8>() + WORD_BYTES + MAX_FACTORS * FACTOR_BYTES);

pub(super) struct Reader<'a>(&'a [u8]);

impl<'a> Reader<'a> {
    pub(super) fn new(bytes: &'a [u8]) -> Self {
        Self(bytes)
    }

    fn take<const N: usize>(&mut self) -> Result<[u8; N], PrimeError> {
        let (word, rest) = self.0.split_first_chunk().ok_or(PrimeError::Certificate)?;
        self.0 = rest;
        Ok(*word)
    }

    pub(super) fn word(&mut self) -> Result<u128, PrimeError> {
        self.take().map(u128::from_le_bytes)
    }

    fn byte(&mut self) -> Result<u8, PrimeError> {
        self.take().map(|[value]| value)
    }

    pub(super) fn end(self) -> Result<(), PrimeError> {
        if self.0.is_empty() {
            Ok(())
        } else {
            Err(PrimeError::Certificate)
        }
    }

    pub(super) fn radix(&mut self, n: u128) -> Result<Modulus, PrimeError> {
        Ok(Modulus::from_radix_witness(n, self.word()?, self.word()?)?)
    }

    pub(super) fn rejection(&mut self) -> Result<Option<Rejection>, PrimeError> {
        match self.byte()? {
            0 => Ok(None),
            1 => Ok(Some(Rejection {
                test: self.take().map(u32::from_le_bytes)?,
                factor: self.take().map(u64::from_le_bytes)?,
                cofactor: self.word()?,
            })),
            _ => Err(PrimeError::Certificate),
        }
    }
}

#[derive(Clone, Copy)]
pub(super) struct Rejection {
    pub(super) test: u32,
    factor: u64,
    cofactor: u128,
}

impl Rejection {
    /// A strong-test pass implies the Fermat congruence modulo every divisor of n.
    pub(super) fn proves_failure(self, n: u128, base: u128) -> bool {
        u128::from(self.factor).checked_mul(self.cofactor) == Some(n)
            && Prime64::is_prime(self.factor)
            && Prime64::new(self.factor).fermat_fails(base, n - 1)
    }
}

pub(super) fn check_chain(reader: &mut Reader<'_>, modulus: &Modulus) -> Result<(), PrimeError> {
    let n = modulus.value();
    let count = reader.byte()?;
    let remaining = reader.word()?;
    let mut covered = 1u128;
    let mut last = 1;
    for _ in 0..count {
        let prime = reader.word()?;
        let exponent = reader.byte()?;
        let cofactor = reader.word()?;
        let witness = reader.word()?;
        if prime <= last
            || exponent == 0
            || prime.checked_mul(cofactor) != Some(n - 1)
            || !(2..n).contains(&witness)
        {
            return Err(PrimeError::Certificate);
        }
        for _ in 0..exponent {
            covered = covered.checked_mul(prime).ok_or(PrimeError::Certificate)?;
        }
        if let Ok(prime) = u64::try_from(prime) {
            if !Prime64::is_prime(prime) {
                return Err(PrimeError::Certificate);
            }
        } else {
            let next = reader.radix(prime)?;
            check_chain(reader, &next)?;
        }
        if !check_witness(modulus, prime, cofactor, witness)? {
            return Err(PrimeError::Certificate);
        }
        last = prime;
    }
    // Distinct proven prime powers divide n - 1 and cover strictly more than sqrt(n).
    if covered.checked_mul(remaining) != Some(n - 1)
        || covered
            .checked_mul(covered)
            .is_some_and(|square| square <= n)
    {
        return Err(PrimeError::Certificate);
    }
    Ok(())
}

fn check_witness(
    modulus: &Modulus,
    prime: u128,
    cofactor: u128,
    witness: u128,
) -> Result<bool, PrimeError> {
    modulus.with_proof_prime(|fq| {
        let reduced = fq.pow(fq.reduce_u128(witness), cofactor);
        if fq.pow(reduced, prime) != fq.one() {
            return Err(PrimeError::Certificate);
        }
        let difference = fq.to_canonical(fq.sub(reduced, fq.one()));
        Ok(gcd(difference, modulus.value()) == 1)
    })
}

pub(super) enum Replay {
    Native,
    Certified(Option<Vec<u8>>),
    #[cfg(not(target_os = "zkvm"))]
    Record(Vec<u8>),
}

thread_local! {
    static REPLAY: RefCell<Replay> = const { RefCell::new(Replay::Native) };
}

pub(super) enum SamplerReplay {
    Native,
    Certified(Vec<u8>),
    #[cfg(not(target_os = "zkvm"))]
    Record,
}

pub(super) fn sampler_replay() -> Result<SamplerReplay, PrimeError> {
    REPLAY.with_borrow_mut(|replay| match replay {
        Replay::Native => Ok(SamplerReplay::Native),
        Replay::Certified(bytes) => bytes
            .take()
            .map(SamplerReplay::Certified)
            .ok_or(PrimeError::Certificate),
        #[cfg(not(target_os = "zkvm"))]
        Replay::Record(_) => Ok(SamplerReplay::Record),
    })
}

#[cfg(not(target_os = "zkvm"))]
pub(super) fn record(bytes: Vec<u8>) {
    REPLAY.with_borrow_mut(|replay| {
        if let Replay::Record(out) = replay {
            *out = bytes;
        }
    });
}

struct Restore(Replay);

impl Drop for Restore {
    fn drop(&mut self) {
        REPLAY.set(std::mem::replace(&mut self.0, Replay::Native));
    }
}

/// Runs one child verifier with untrusted, single-use prime advice. An arithmetic-free
/// or fixed-prime child carries an empty blob.
pub fn with_certified_prime<R, E>(
    bytes: &[u8],
    invalid: E,
    verify: impl FnOnce() -> Result<R, E>,
) -> Result<R, E> {
    if bytes.len() > MAX_ADVICE_BYTES {
        return Err(invalid);
    }
    let _restore = Restore(REPLAY.replace(Replay::Certified(Some(bytes.to_vec()))));
    let result = verify()?;
    if REPLAY
        .with_borrow(|replay| matches!(replay, Replay::Certified(Some(bytes)) if !bytes.is_empty()))
    {
        return Err(invalid);
    }
    Ok(result)
}

/// Runs native verification and encodes advice for the sampled prime it selected.
#[cfg(not(target_os = "zkvm"))]
pub fn record_prime_advice<R, E>(verify: impl FnOnce() -> Result<R, E>) -> Result<(R, Vec<u8>), E> {
    let _restore = Restore(REPLAY.replace(Replay::Record(Vec::new())));
    let result = verify()?;
    let bytes = REPLAY.with_borrow_mut(|replay| match replay {
        Replay::Record(bytes) => std::mem::take(bytes),
        Replay::Native | Replay::Certified(_) => Vec::new(),
    });
    Ok((result, bytes))
}

#[cfg(not(target_os = "zkvm"))]
pub(crate) fn recording() -> bool {
    REPLAY.with_borrow(|replay| matches!(replay, Replay::Record(_)))
}

#[cfg(test)]
mod tests {
    use super::*;

    // keep: (e) The certificate size guard runs before child verification.
    #[test]
    fn oversized_advice_is_refused_before_verification() {
        let mut verified = false;
        assert_eq!(
            with_certified_prime(
                &vec![0; MAX_ADVICE_BYTES + 1],
                PrimeError::Certificate,
                || {
                    verified = true;
                    Ok(())
                },
            ),
            Err(PrimeError::Certificate)
        );
        assert!(!verified);
    }
}
