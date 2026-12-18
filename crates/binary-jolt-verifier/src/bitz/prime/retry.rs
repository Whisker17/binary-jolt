use binary_jolt_integer::{Modulus, SampleError};
use binary_jolt_transcript::LaneTranscript;
#[cfg(feature = "prover")]
use binary_jolt_transcript::PreparedPow;
use jolt_field::F128;
use jolt_transcript::{FieldTranscript, PublicTrialTranscript};

use super::{
    bind_prime, check_nonce, projection_bits, record_debit, BitzVersion, GrindBits, Meter,
    PrimeError, PrimeSource, ProvenPrime, SamplerAbort, SamplerVersion, Schedule,
};
#[cfg(feature = "prover")]
use crate::transcript::PreparedTranscript;

#[derive(Default)]
pub(super) struct QueryLedger {
    pub(super) nonce_queries: u64,
    pub(super) discarded: u64,
    first_abort: Option<SamplerAbort>,
    pub(super) last_abort: Option<SamplerAbort>,
}

impl QueryLedger {
    fn exhausted(&self, schedule: &Schedule) -> PrimeError {
        PrimeError::RetryExhausted {
            log_records: schedule.sites.outer_rounds,
            log_bits: schedule.sites.inner_rounds,
            queries: self.nonce_queries,
            discarded: self.discarded,
            last_abort: self.last_abort,
        }
    }
}

impl PrimeError {
    fn sampler_abort(self) -> Result<SamplerAbort, Self> {
        match self {
            Self::WorkBudgetExceeded => Ok(SamplerAbort::Work),
            Self::RawDrawsExhausted => Ok(SamplerAbort::RawDraws),
            Self::CandidatesExhausted => Ok(SamplerAbort::Candidates),
            Self::Draw(SampleError::Exhausted { .. }) => Ok(SamplerAbort::RangeDraw),
            Self::ProjectionGrind { .. }
            | Self::MissingNonce
            | Self::UnexpectedNonce
            | Self::NonceOutOfRange
            | Self::GrindFailed
            | Self::GrindExhausted
            | Self::WorkReservation
            | Self::RetryExhausted { .. }
            | Self::SingleAttempt(_)
            | Self::Interval { .. }
            | Self::Transcript
            | Self::Certificate
            | Self::Draw(SampleError::EmptyRange | SampleError::SourceOverflow { .. })
            | Self::Modulus(_)
            | Self::Primality(_)
            | Self::Payload(_) => Err(self),
        }
    }
}

/// Prove the prime phase with the selected P5 reservation, retrying honest sampler aborts.
#[cfg(feature = "prover")]
pub fn prove_planned<T: PreparedTranscript>(
    transcript: &mut T,
    schedule: &Schedule,
    version: &BitzVersion,
) -> Result<ProvenPrime, PrimeError> {
    prove_planned_with_search(transcript, schedule, version, |prepared, bits| {
        Ok(move |first| {
            prepared
                .search_from(u32::from(bits.get()), first)
                .map_err(|_| PrimeError::ProjectionGrind { bits: bits.get() })
        })
    })
}

/// Prove with a backend that returns the least passing nonce in each requested suffix.
/// This phase checks and absorbs the nonce and controls sampler retries.
#[cfg(feature = "prover")]
pub fn prove_planned_with_search<T, S, E>(
    transcript: &mut T,
    schedule: &Schedule,
    version: &BitzVersion,
    prepare_search: impl FnOnce(PreparedPow, GrindBits) -> Result<S, E>,
) -> Result<ProvenPrime, E>
where
    T: PreparedTranscript,
    S: FnMut(u64) -> Result<(Option<u64>, u64), E>,
    E: From<PrimeError>,
{
    let mut ledger = QueryLedger::default();
    let result = prove_with_search(transcript, schedule, version, &mut ledger, |bound, bits| {
        let prepared = bound.prepare_pow().map_err(|_| PrimeError::Transcript)?;
        prepare_search(prepared, bits)
    });
    tracing::info!(
        nonce_queries = ledger.nonce_queries,
        discarded = ledger.discarded,
        first_abort = ?ledger.first_abort,
        "bitz.prime.queries"
    );
    result
}

pub(super) fn prove_with_search<T, S, E>(
    transcript: &mut T,
    schedule: &Schedule,
    version: &BitzVersion,
    ledger: &mut QueryLedger,
    prepare_search: impl FnOnce(&T, GrindBits) -> Result<S, E>,
) -> Result<ProvenPrime, E>
where
    T: FieldTranscript<F128> + LaneTranscript + PublicTrialTranscript,
    S: FnMut(u64) -> Result<(Option<u64>, u64), E>,
    E: From<PrimeError>,
{
    let source = schedule.prime;
    let bits = projection_bits(source)?;
    let meter = Meter::new(schedule, version, transcript.lane_cursor())?;

    let Some(bits) = bits else {
        return transcript
            .public_trial(|trial| run_trial(trial, source, &version.sampler, meter))
            .map(|modulus| ProvenPrime {
                modulus,
                nonce: None,
            })
            .map_err(|err| {
                err.sampler_abort()
                    .map_or_else(|err| err, PrimeError::SingleAttempt)
                    .into()
            });
    };
    let mut search = prepare_search(transcript, bits)?;
    let end = bits.nonce_bound();
    let mut first = 0;
    while first < end {
        let (nonce, queries) = search(first)?;
        ledger.nonce_queries += queries;
        let Some(nonce) = nonce else { break };
        if !(first..end).contains(&nonce) {
            return Err(PrimeError::NonceOutOfRange.into());
        }

        let mut trial_meter = meter;
        let trial = transcript.public_trial(|trial| {
            trial_meter.grind()?;
            // The search and the real nonce check both evaluate the public query.
            ledger.nonce_queries += 1;
            check_nonce(trial, bits, nonce)?;
            run_trial(trial, source, &version.sampler, trial_meter)
        });
        match trial {
            Ok(modulus) => {
                let nonce = u32::try_from(nonce).map_err(|_| PrimeError::NonceOutOfRange)?;
                return Ok(ProvenPrime {
                    modulus,
                    nonce: Some(nonce),
                });
            }
            Err(err) => {
                let abort = err.sampler_abort()?;
                let _ = ledger.first_abort.get_or_insert(abort);
                ledger.last_abort = Some(abort);
                ledger.discarded += 1;
            }
        }
        first = nonce.checked_add(1).ok_or(PrimeError::NonceOutOfRange)?;
    }
    Err(ledger.exhausted(schedule).into())
}

fn run_trial<T: FieldTranscript<F128>>(
    transcript: &mut T,
    source: PrimeSource,
    sampler: &SamplerVersion,
    mut meter: Meter,
) -> Result<Modulus, PrimeError> {
    let modulus = bind_prime(transcript, source, sampler, Some(&mut meter))?;
    record_debit(meter, "prove");
    Ok(modulus)
}
