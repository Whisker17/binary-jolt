//! The interval prime sampler, over any source of 16-byte squeezes.
//!
//! Candidate and base draws, work debits and trial division are shared by native and Node replay.

use binary_jolt_integer::{
    primality::has_small_prime_factor, sample_below, strong_probable_prime, BitSource, Modulus,
    MIN_MODULUS,
};
use jolt_field::F128;
use jolt_transcript::{FieldTranscript, VerificationError};
use tracing::field::Empty;

use super::{
    certificate::{self, Reader, Rejection, SamplerReplay},
    meter::Meter,
    PrimeError,
};
use crate::bitz::plan::{
    SamplerVersion, BUDGETED_PRIME_RAW_DRAWS, MAX_PRIME_CANDIDATES, SQUEEZE_BYTES,
};

// One squeeze is one `F128` challenge: 16 bytes whose little-endian integer is the element's
// raw value (jolt-transcript's binary codec is a bijection).
const _: () = assert!(SQUEEZE_BYTES == u128::BITS as u64 / 8);

/// A source of [`SQUEEZE_BYTES`]-byte squeezes, each read as a little-endian integer.
pub(super) trait Squeeze {
    fn squeeze(&mut self) -> Result<u128, VerificationError>;
}

/// The native transcript as a [`Squeeze`] source: one `F128` challenge per squeeze.
pub(super) struct TranscriptSqueeze<'a, T>(pub &'a mut T);

impl<T: FieldTranscript<F128>> Squeeze for TranscriptSqueeze<'_, T> {
    fn squeeze(&mut self) -> Result<u128, VerificationError> {
        FieldTranscript::<F128>::challenge(self.0).map(F128::to_raw)
    }
}

/// An admitted sampling interval `[low, high)`: both ends even, so the odd values
/// are `low + 2v + 1` for `v < (high - low) / 2`, and `low >= 2^64`, so each of them is a
/// [`Modulus`].
#[derive(Clone, Copy, Debug)]
pub(super) struct Interval {
    low: u128,
    odd: u128,
}

impl Interval {
    pub(super) fn new(low: u128, high: u128) -> Result<Self, PrimeError> {
        if low < MIN_MODULUS || low >= high || !low.is_multiple_of(2) || !high.is_multiple_of(2) {
            return Err(PrimeError::Interval { low, high });
        }
        Ok(Self {
            low,
            odd: (high - low) / 2,
        })
    }
}

/// Draws by rejection from a [`Squeeze`] source through [`sample_below`]: each attempt takes
/// one squeeze and keeps its low `count` bits. A failed squeeze is latched and reported by
/// [`Self::below`], since [`BitSource`] cannot return an error; the attempt it ends returns
/// zero, which `below` discards.
struct Draws<'a, S: ?Sized> {
    source: &'a mut S,
    remaining: u32,
    failure: Option<PrimeError>,
    meter: Option<&'a mut Meter>,
}

impl<S: Squeeze + ?Sized> BitSource for Draws<'_, S> {
    fn draw_bits(&mut self, count: u32) -> u128 {
        if self.failure.is_some() {
            return 0;
        }
        let Some(remaining) = self.remaining.checked_sub(1) else {
            self.failure = Some(PrimeError::RawDrawsExhausted);
            return 0;
        };
        self.remaining = remaining;
        if let Some(meter) = &mut self.meter {
            if let Err(error) = meter.raw_draw() {
                self.failure = Some(error);
                return 0;
            }
        }
        match self.source.squeeze() {
            Ok(value) if count < u128::BITS => value & ((1 << count) - 1),
            Ok(value) => value,
            Err(VerificationError) => {
                self.failure = Some(PrimeError::Transcript);
                0
            }
        }
    }
}

impl<S: Squeeze + ?Sized> Draws<'_, S> {
    /// A uniform integer in `[0, bound)`, at most `MAX_SAMPLE_ATTEMPTS` squeezes.
    fn below(&mut self, bound: u128) -> Result<u128, PrimeError> {
        let value = sample_below(self, bound);
        if let Some(error) = self.failure {
            return Err(error);
        }
        value.map_err(PrimeError::Draw)
    }
}

/// The first of at most [`MAX_PRIME_CANDIDATES`] uniform odd candidates in
/// `interval` that has no prime factor up to 257 and passes `bases` strong tests, each to a base
/// squeezed after the candidate and the previous test. A candidate stops at its first failing
/// base. Candidates and bases share one draw budget, including rejected range draws.
#[cfg(test)]
pub(super) fn sample_prime<S: Squeeze + ?Sized>(
    source: &mut S,
    interval: Interval,
    sampler: &SamplerVersion,
) -> Result<Modulus, PrimeError> {
    sample(source, interval, sampler, None)
}

pub(super) fn sample<S: Squeeze + ?Sized>(
    source: &mut S,
    interval: Interval,
    sampler: &SamplerVersion,
    meter: Option<&mut Meter>,
) -> Result<Modulus, PrimeError> {
    let span = tracing::info_span!("bitz.prime_search", attempts = Empty);
    let _entered = span.enter();
    let replay = certificate::sampler_replay()?;
    let mut advised = match &replay {
        SamplerReplay::Certified(bytes) => {
            let mut reader = Reader::new(bytes);
            Some((reader.word()?, reader))
        }
        SamplerReplay::Native => None,
        #[cfg(not(target_os = "zkvm"))]
        SamplerReplay::Record => None,
    };
    #[cfg(not(target_os = "zkvm"))]
    let mut recorded = Vec::new();
    let mut draws = Draws {
        source,
        remaining: BUDGETED_PRIME_RAW_DRAWS,
        failure: None,
        meter,
    };
    let mut attempts = 0;
    let result = (|| {
        for attempt in 0..MAX_PRIME_CANDIDATES {
            attempts = attempt + 1;
            let n = interval.low + 2 * draws.below(interval.odd)? + 1;
            if let Some(meter) = &mut draws.meter {
                meter.sieve()?;
            }
            if has_small_prime_factor(n) {
                continue;
            }
            let modulus = match advised.as_mut() {
                Some((_, reader)) => reader.radix(n)?,
                None => Modulus::new(n)?,
            };
            if let Some((_, reader)) = advised.take_if(|(selected, _)| *selected == n) {
                let mut reader = reader;
                certificate::check_chain(&mut reader, &modulus)?;
                reader.end()?;
                let _ = test_bases(&mut draws, &modulus, sampler.mr_bases, true, None)?;
                return Ok(modulus);
            }
            let rejection = match advised.as_mut() {
                Some((_, reader)) => reader.rejection()?,
                None => None,
            };
            let failure = test_bases(&mut draws, &modulus, sampler.mr_bases, false, rejection)?;
            #[cfg(not(target_os = "zkvm"))]
            if matches!(replay, SamplerReplay::Record) {
                certificate::prover::append_radix(&mut recorded, &modulus);
                if let Some((test, base)) = failure {
                    certificate::prover::append_rejection(&mut recorded, n, test, base);
                } else {
                    certificate::prover::append_chain(&mut recorded, &modulus)?;
                    let mut bytes = n.to_le_bytes().to_vec();
                    bytes.append(&mut recorded);
                    certificate::record(bytes);
                }
            }
            if failure.is_none() {
                return if advised.is_some() {
                    Err(PrimeError::Certificate)
                } else {
                    Ok(modulus)
                };
            }
        }
        Err(PrimeError::CandidatesExhausted)
    })();
    let _ = span.record("attempts", attempts);
    result
}

/// Whether the candidate passes `bases` strong tests to bases uniform in `[2, n - 2]`, drawn as
/// `2 + v` with `v < n - 3` one at a time and stopping at the first failure.
fn test_bases<S: Squeeze + ?Sized>(
    draws: &mut Draws<'_, S>,
    modulus: &Modulus,
    bases: u32,
    certified: bool,
    rejection: Option<Rejection>,
) -> Result<Option<(u32, u128)>, PrimeError> {
    let range = modulus.value() - 3;
    for test in 0..bases {
        let base = 2 + draws.below(range)?;
        if let Some(meter) = &mut draws.meter {
            meter.strong_test(modulus.value().bit_width())?;
        }
        if !certified
            && (rejection.is_some_and(|hint| {
                hint.test == test && hint.proves_failure(modulus.value(), base)
            }) || !strong_probable_prime(modulus, base)?)
        {
            return Ok(Some((test, base)));
        }
    }
    Ok(None)
}
