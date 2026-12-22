//! `spartan.integer-prime`: the projection grind and the
//! per-proof prime q that the integer PIOP works modulo.
//!
//! A sampled prime follows the optional projection grind. The sampler derives
//! q from the candidate and base draws. A fixed q comes from the registered
//! version. Neither case sends a modulus.
//!
//! The nonce uses the native codec ([`crate::native_nonce`]) at the planner's
//! [`GrindBits`]; a projection grind above the native cap of 25 bits fails closed.

mod certificate;
#[cfg(not(target_os = "zkvm"))]
pub use certificate::record_prime_advice;
#[cfg(not(target_os = "zkvm"))]
pub(crate) use certificate::recording as recording_prime_advice;
pub use certificate::with_certified_prime;
pub(crate) use certificate::MAX_ADVICE_BYTES;
mod meter;
pub use meter::strong_test_products;
#[cfg(any(test, feature = "prover"))]
mod retry;
#[cfg(all(target_os = "zkvm", feature = "node-row-profile"))]
use crate::node_row_profile::{RowPhase, Span};
#[cfg(feature = "prover")]
pub use retry::{prove_planned, prove_planned_with_search};
mod sampler;
#[cfg(test)]
mod tests;

use binary_jolt_integer::{Modulus, ModulusError, PrimalityError, SampleError};
use binary_jolt_transcript::LaneTranscript;
use jolt_field::F128;
use jolt_transcript::FieldTranscript;
#[cfg(any(test, feature = "test-utils"))]
use jolt_transcript::ProverTranscript;
use thiserror::Error;

use crate::bitz::plan::{BitzVersion, PrimeSource, SamplerVersion, Schedule, MAX_PRIME_CANDIDATES};
use crate::grinding::GrindBits;
use crate::transcript::PayloadError;
use crate::{bitz::front::FrontError, error::BinaryJoltVerifierError, proof::stream::Stream};
use meter::Meter;
use sampler::{sample, Interval, TranscriptSqueeze};

/// A rejected `spartan.integer-prime` sub-batch. Prover and verifier fail alike on every
/// variant except the nonce checks, which only the verifier makes.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Error)]
pub enum PrimeError {
    #[error("projection grind of {bits} bits exceeds the native nonce cap")]
    ProjectionGrind { bits: u8 },
    #[error("missing projection grind nonce")]
    MissingNonce,
    #[error("projection grind nonce without a projection grind")]
    UnexpectedNonce,
    #[error("projection grind nonce outside its admitted range")]
    NonceOutOfRange,
    #[error("projection grind nonce fails its check")]
    GrindFailed,
    #[error("projection grind search exhausted")]
    GrindExhausted,
    #[error("invalid BitZ work reservation")]
    WorkReservation,
    #[error("prime sampler would exceed the BitZ work budget")]
    WorkBudgetExceeded,
    #[error("prime sampler exhausted its projection nonce range at log records {log_records}, log bits {log_bits} ({queries} nonce queries, {discarded} discarded branches, last abort {last_abort:?})")]
    RetryExhausted {
        log_records: u64,
        log_bits: u64,
        queries: u64,
        discarded: u64,
        last_abort: Option<SamplerAbort>,
    },
    #[error("unprotected prime sampler aborted: {0:?}")]
    SingleAttempt(SamplerAbort),
    #[error("sampling interval [{low}, {high}) is not even-ended at or above 2^64")]
    Interval { low: u128, high: u128 },
    #[error("transcript squeeze failed")]
    Transcript,
    #[error("sampler draw failed: {0}")]
    Draw(SampleError),
    #[error("prime sampler exhausted its raw draw budget")]
    RawDrawsExhausted,
    #[error("no prime among {MAX_PRIME_CANDIDATES} candidates")]
    CandidatesExhausted,
    #[error("invalid or unavailable Node prime certificate")]
    Certificate,
    #[error(transparent)]
    Modulus(#[from] ModulusError),
    #[error(transparent)]
    Primality(#[from] PrimalityError),
    #[error(transparent)]
    Payload(#[from] PayloadError),
}

/// An expected sampler failure on an honest trial.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SamplerAbort {
    Work,
    RawDraws,
    Candidates,
    RangeDraw,
}

/// The prover's result of `spartan.integer-prime`: q, and the projection grind nonce the proof
/// carries (absent for a fixed source or a zero-bit grind).
#[cfg(any(test, feature = "prover"))]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ProvenPrime {
    pub modulus: Modulus,
    pub nonce: Option<u32>,
}

/// Proves `spartan.integer-prime` for the planner's `source`: grinds
/// the projection nonce, then runs the sampler that [`verify`] replays.
#[cfg(any(test, feature = "test-utils"))]
pub fn prove<T: FieldTranscript<F128> + ProverTranscript>(
    transcript: &mut T,
    source: PrimeSource,
    sampler: &SamplerVersion,
) -> Result<ProvenPrime, PrimeError> {
    let bits = projection_bits(source)?;
    let nonce = match bits {
        None => None,
        Some(bits) => {
            let nonce = transcript
                .public_grind(u32::from(bits.get()))
                .map_err(|_| PrimeError::GrindExhausted)?
                .ok_or(PrimeError::GrindExhausted)?;
            Some(u32::try_from(nonce).map_err(|_| PrimeError::NonceOutOfRange)?)
        }
    };
    let modulus = bind_prime(transcript, source, sampler, None)?;
    Ok(ProvenPrime { modulus, nonce })
}

/// Replays the sampler in isolation, for a caller without a BitZ schedule.
/// Full proof verification uses [`verify_planned`] with the selected P5 reservation.
#[cfg(any(test, feature = "test-utils"))]
pub fn verify<T: FieldTranscript<F128>>(
    transcript: &mut T,
    source: PrimeSource,
    sampler: &SamplerVersion,
    nonce: Option<u32>,
) -> Result<Modulus, PrimeError> {
    replay(transcript, source, sampler, |_| Ok(nonce), None)
}

/// Verify the submitted branch with the work allowance for the selected P5 schedule.
pub fn verify_planned<T: FieldTranscript<F128> + LaneTranscript>(
    transcript: &mut T,
    schedule: &Schedule,
    version: &BitzVersion,
    nonce: Option<u32>,
) -> Result<Modulus, PrimeError> {
    verify_branch(transcript, schedule, version, |_| Ok(nonce))
}

pub(crate) fn verify_stream<T: FieldTranscript<F128> + LaneTranscript>(
    transcript: &mut T,
    schedule: &Schedule,
    version: &BitzVersion,
    stream: &mut Stream<'_>,
) -> Result<Modulus, BinaryJoltVerifierError> {
    verify_branch(transcript, schedule, version, |bits| stream.nonce(bits))
}

impl From<PrimeError> for BinaryJoltVerifierError {
    fn from(error: PrimeError) -> Self {
        Self::Integer(FrontError::Prime(error))
    }
}

fn verify_branch<T: FieldTranscript<F128> + LaneTranscript, E: From<PrimeError>>(
    transcript: &mut T,
    schedule: &Schedule,
    version: &BitzVersion,
    nonce: impl FnOnce(Option<GrindBits>) -> Result<Option<u32>, E>,
) -> Result<Modulus, E> {
    #[cfg(all(target_os = "zkvm", feature = "node-row-profile"))]
    let _phase = Span::enter(RowPhase::BitzPrime);
    let mut meter = Meter::new(schedule, version, transcript.lane_cursor())?;
    let modulus = replay(
        transcript,
        schedule.prime,
        &version.sampler,
        nonce,
        Some(&mut meter),
    )?;
    record_debit(meter, "verify");
    Ok(modulus)
}

fn replay<T: FieldTranscript<F128>, E: From<PrimeError>>(
    transcript: &mut T,
    source: PrimeSource,
    sampler: &SamplerVersion,
    nonce: impl FnOnce(Option<GrindBits>) -> Result<Option<u32>, E>,
    mut meter: Option<&mut Meter>,
) -> Result<Modulus, E> {
    let bits = projection_bits(source)?;
    match (bits, nonce(bits)?) {
        (None, None) => {}
        (None, Some(_)) => return Err(PrimeError::UnexpectedNonce.into()),
        (Some(_), None) => return Err(PrimeError::MissingNonce.into()),
        (Some(bits), Some(nonce)) => {
            if u64::from(nonce) >= bits.nonce_bound() {
                return Err(PrimeError::NonceOutOfRange.into());
            }
            if let Some(meter) = &mut meter {
                meter.grind()?;
            }
            check_nonce(transcript, bits, u64::from(nonce))?;
        }
    }
    bind_prime(transcript, source, sampler, meter).map_err(E::from)
}

fn check_nonce<T: FieldTranscript<F128>>(
    transcript: &mut T,
    bits: GrindBits,
    nonce: u64,
) -> Result<(), PrimeError> {
    transcript
        .check_submitted_public_grind(u32::from(bits.get()), Some(nonce))
        .map_err(|_| PrimeError::GrindFailed)
}

fn record_debit(meter: Meter, role: &'static str) {
    let (debit, scale) = meter.spent();
    tracing::info!(role, debit = %debit, scale = %scale, "bitz.prime.work");
}

/// The projection grind difficulty: `None` for a fixed source or a zero-bit grind.
pub fn projection_bits(source: PrimeSource) -> Result<Option<GrindBits>, PrimeError> {
    match source {
        PrimeSource::Fixed { .. }
        | PrimeSource::Sampled {
            projection_grind: 0,
            ..
        } => Ok(None),
        PrimeSource::Sampled {
            projection_grind, ..
        } => GrindBits::new(u32::from(projection_grind)).map(Some).ok_or(
            PrimeError::ProjectionGrind {
                bits: projection_grind,
            },
        ),
    }
}

fn bind_prime<T: FieldTranscript<F128>>(
    transcript: &mut T,
    source: PrimeSource,
    sampler: &SamplerVersion,
    meter: Option<&mut Meter>,
) -> Result<Modulus, PrimeError> {
    match source {
        PrimeSource::Fixed { q0, .. } => Ok(Modulus::new(q0)?),
        PrimeSource::Sampled { low, high, .. } => sample(
            &mut TranscriptSqueeze(transcript),
            Interval::new(low, high)?,
            sampler,
            meter,
        ),
    }
}
