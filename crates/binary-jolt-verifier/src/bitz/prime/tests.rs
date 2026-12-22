#![expect(clippy::unwrap_used, clippy::panic, reason = "scripted sampler tests")]

//! Injected deterministic squeeze streams for every sampler branch and cap boundary, and
//! prover/verifier runs through the native transcript.
//!
//! The pinned integers were computed independently in Python: `P1` and `P2` are the two least
//! primes above `2^116`, and `LIAR_COMPOSITE = 288230376151711957 * 576460752303423913` has no
//! prime factor up to 257, with `LIARS` strong liars and 3 a witness.

use std::{
    collections::VecDeque,
    fmt::Debug,
    sync::{Arc, Mutex},
    thread::ThreadId,
};
use tracing::{
    field::{Field, Visit},
    span::{Attributes, Id, Record},
    subscriber::Interest,
    Event, Metadata, Subscriber,
};

use binary_jolt_integer::{EncodingError, SampleError, MAX_SAMPLE_ATTEMPTS};
use binary_jolt_transcript::LaneKeccak;
use jolt_transcript::{
    prover_transcript, verifier_transcript, Script as ChallengeScript, ScriptedTranscript,
    Transcript, VerificationError,
};

use super::sampler::{sample_prime, Interval, Squeeze, TranscriptSqueeze};
use super::*;
use crate::bitz::plan::{
    model_plan, BitzVersion, IntegerClass, IntegerShape, Weight, MAX_PRIME_CANDIDATES,
};
use crate::native_nonce;
use crate::transcript::BinaryJoltTranscript;

#[derive(Clone)]
struct SearchSpans {
    thread: ThreadId,
    attempts: Arc<Mutex<Vec<Option<u128>>>>,
}

impl SearchSpans {
    fn install() -> Self {
        let capture = Self {
            thread: std::thread::current().id(),
            attempts: Arc::default(),
        };
        tracing::subscriber::set_global_default(capture.clone()).unwrap();
        capture
    }

    fn take(&self) -> Vec<Option<u128>> {
        std::mem::take(&mut *self.attempts.lock().unwrap())
    }
}

struct AttemptValue<'a>(&'a mut Option<u128>);

impl Visit for AttemptValue<'_> {
    fn record_debug(&mut self, field: &Field, value: &dyn Debug) {
        if field.name() == "attempts" {
            *self.0 = Some(format!("{value:?}").parse().unwrap());
        }
    }
}

impl Subscriber for SearchSpans {
    fn register_callsite(&self, _metadata: &'static Metadata<'static>) -> Interest {
        Interest::sometimes()
    }

    fn enabled(&self, metadata: &Metadata<'_>) -> bool {
        metadata.name() == "bitz.prime_search" && std::thread::current().id() == self.thread
    }

    fn new_span(&self, _attributes: &Attributes<'_>) -> Id {
        let mut attempts = self.attempts.lock().unwrap();
        attempts.push(None);
        Id::from_u64(u64::try_from(attempts.len()).unwrap())
    }

    fn record(&self, id: &Id, values: &Record<'_>) {
        let mut attempts = self.attempts.lock().unwrap();
        values.record(&mut AttemptValue(
            attempts
                .get_mut(usize::try_from(id.into_u64() - 1).unwrap())
                .unwrap(),
        ));
    }

    fn record_follows_from(&self, _span: &Id, _follows: &Id) {}
    fn event(&self, _event: &Event<'_>) {}
    fn enter(&self, _span: &Id) {}
    fn exit(&self, _span: &Id) {}
}

/// The r = 10, L = U/4 interval `[2^116, 2^118)`: `m = 3 * 2^115` odd values, `b = 117`.
const LOW: u128 = 1 << 116;
const HIGH: u128 = 1 << 118;
const ODD: u128 = 3 << 115;
const P1: u128 = 83_076_749_736_557_242_056_487_941_267_521_569;
const P2: u128 = 83_076_749_736_557_242_056_487_941_267_521_713;
const LIAR_COMPOSITE: u128 = 166_153_499_473_114_729_397_025_987_641_827_741;
const LIARS: [u128; 70] = [
    2, 4, 7, 8, 14, 16, 17, 18, 23, 28, 32, 34, 39, 46, 49, 55, 56, 63, 64, 68, 72, 75, 81, 89, 92,
    93, 94, 97, 98, 103, 107, 109, 110, 112, 114, 119, 123, 127, 128, 136, 150, 156, 161, 162, 181,
    184, 185, 186, 191, 194, 196, 197, 206, 207, 211, 218, 219, 220, 224, 229, 238, 239, 246, 247,
    249, 252, 256, 271, 272, 288,
];
const WITNESS: u128 = 3;
/// A base squeeze for `P1` that is rejected: `2^117 - 1 >= P1 - 3`, within `bitlen(P1 - 3)`.
const BASE_REJECT: u128 = (1 << 117) - 1;
const BASES: u32 = 70;
const SAMPLER: SamplerVersion = BitzVersion::DEFAULT.sampler;
/// The fixed prime q0(10) of planner rule P3.
const Q0: u128 = 332_306_998_946_228_008_995_259_932_173_402_113;

/// A scripted squeeze stream that fails once empty.
struct Script(VecDeque<u128>);

impl Squeeze for Script {
    fn squeeze(&mut self) -> Result<u128, VerificationError> {
        self.0.pop_front().ok_or(VerificationError)
    }
}

/// Counts the squeezes of an inner source.
struct Counted<S> {
    inner: S,
    squeezes: u64,
}

impl<S: Squeeze> Squeeze for Counted<S> {
    fn squeeze(&mut self) -> Result<u128, VerificationError> {
        self.squeezes += 1;
        self.inner.squeeze()
    }
}

/// The squeeze that draws candidate `n`, with junk above the 117 kept bits.
fn candidate(n: u128) -> u128 {
    ((n - LOW - 1) / 2) | (0b101 << 120)
}

/// The squeeze that draws base `base`, with junk above the 117 kept bits.
fn base(base: u128) -> u128 {
    (base - 2) | (1 << 125)
}

/// `P1` with 70 passing bases.
fn prime_p1() -> Vec<u128> {
    let mut stream = vec![candidate(P1)];
    stream.extend((0..BASES).map(|i| base(2 + u128::from(i))));
    stream
}

fn run(stream: Vec<u128>) -> (Result<u128, PrimeError>, usize) {
    let mut script = Script(stream.into());
    let interval = Interval::new(LOW, HIGH).unwrap();
    let result = sample_prime(&mut script, interval, &SAMPLER).map(|modulus| modulus.value());
    (result, script.0.len())
}

fn certified(stream: Vec<u128>, advice: &[u8]) -> (Result<u128, PrimeError>, usize) {
    let mut left = 0;
    let result = with_certified_prime(advice, PrimeError::Certificate, || {
        let (result, remaining) = run(stream);
        left = remaining;
        result
    });
    (result, left)
}

fn advice_for(stream: Vec<u128>) -> Vec<u8> {
    record_prime_advice(|| run(stream).0).unwrap().1
}

// keep: (c) Certified and native replay select the same prime and consume the same draws
#[test]
fn certified_replay_matches_ten_thousand_transcripts() {
    let prefix = [
        candidate(LOW + 5),
        candidate(LIAR_COMPOSITE),
        base(2),
        base(WITNESS),
    ];
    let advice = advice_for(prefix.into_iter().chain(prime_p1()).collect());
    let mut state = 1u128;
    for _ in 0..10_000 {
        let mut draws = prefix.to_vec();
        draws.push(candidate(P1));
        for _ in 0..BASES {
            state ^= state << 23;
            state ^= state >> 17;
            state ^= state << 26;
            draws.push(base(2 + state % (P1 - 3)));
        }
        draws.push(candidate(P2));
        let expected = run(draws.clone());
        assert_eq!(expected, (Ok(P1), 1));
        assert_eq!(certified(draws, &advice), expected);
    }
}

// keep: (e) Bad radix witnesses, forged chains and chains for composites are refused
#[expect(
    clippy::indexing_slicing,
    reason = "fixed offsets in a generated certificate fixture"
)]
#[test]
fn certified_replay_refuses_forged_selected_advice() {
    let advice = advice_for(prime_p1());
    assert_eq!(certified(prime_p1(), &[]).0, Err(PrimeError::Certificate));
    for offset in [16, 32] {
        let mut wrong = advice.clone();
        wrong[offset] ^= 1;
        assert_eq!(
            certified(prime_p1(), &wrong).0,
            Err(PrimeError::Modulus(ModulusError::RadixWitness {
                modulus: P1
            }))
        );
    }
    let mut forged = advice.clone();
    forged[98..114].fill(0);
    assert_eq!(
        certified(prime_p1(), &forged).0,
        Err(PrimeError::Certificate)
    );

    let mut composite = LIAR_COMPOSITE.to_le_bytes().to_vec();
    certificate::prover::append_radix(&mut composite, &Modulus::new(LIAR_COMPOSITE).unwrap());
    composite.extend_from_slice(&advice[48..]);
    let draws: Vec<_> = std::iter::once(candidate(LIAR_COMPOSITE))
        .chain(LIARS.into_iter().map(base))
        .collect();
    assert_eq!(run(draws.clone()).0, Ok(LIAR_COMPOSITE));
    assert_eq!(certified(draws, &composite).0, Err(PrimeError::Certificate));
}

// keep: (e) An insufficient factor witness cannot skip a passing base or its next draw
#[expect(
    clippy::indexing_slicing,
    reason = "fixed offset in a generated certificate fixture"
)]
#[test]
fn certified_replay_refuses_insufficient_factor_shortcut() {
    let draws: Vec<_> = [candidate(LIAR_COMPOSITE), base(2), base(WITNESS)]
        .into_iter()
        .chain(prime_p1())
        .collect();
    let mut advice = advice_for(draws.clone());
    let tail = advice.split_off(49);
    advice[48] = 1;
    advice.extend_from_slice(&0u32.to_le_bytes());
    advice.extend_from_slice(&288_230_376_151_711_957u64.to_le_bytes());
    advice.extend_from_slice(&576_460_752_303_423_913u128.to_le_bytes());
    advice.extend_from_slice(&tail);
    assert_eq!(certified(draws.clone(), &advice), run(draws));

    let accepts_liars = std::iter::once(candidate(LIAR_COMPOSITE))
        .chain(LIARS.into_iter().map(base))
        .chain(prime_p1())
        .collect();
    assert_eq!(
        certified(accepts_liars, &advice).0,
        Err(PrimeError::Certificate)
    );
}

// keep: (d) Sampling selects the first passing candidate
#[test]
fn the_first_passing_candidate_is_q() {
    let mut stream = prime_p1();
    stream.push(candidate(P2));
    stream.extend((0..BASES).map(|_| base(2)));
    assert_eq!(run(stream), (Ok(P1), 71));
}

// keep: (e) Trial division rejects small factors before any witness draws
#[test]
fn trial_division_rejects_a_candidate_without_bases() {
    let mut stream = vec![candidate(LOW + 5), candidate(LOW + 9)];
    assert_eq!(((LOW + 5) % 3, (LOW + 9) % 5), (0, 0));
    stream.extend(prime_p1());
    assert_eq!(run(stream), (Ok(P1), 0));
}

// keep: (e) A composite that passes the sieve fails its first witness
#[test]
fn a_composite_past_trial_division_fails_at_its_first_drawn_witness() {
    let mut stream = vec![candidate(LIAR_COMPOSITE), base(WITNESS)];
    stream.extend(prime_p1());
    assert_eq!(run(stream), (Ok(P1), 0));
}

// keep: (e) Witness testing stops at the first failed base
#[test]
fn bases_are_tested_as_drawn_and_stop_at_the_first_failure() {
    let mut stream = vec![candidate(LIAR_COMPOSITE)];
    stream.extend(LIARS[..69].iter().map(|&liar| base(liar)));
    stream.push(base(WITNESS));
    stream.extend(prime_p1());
    assert_eq!(run(stream), (Ok(P1), 0));
}

/// The sampler's probabilistic contract: a composite whose 70 drawn bases are all strong liars
/// is returned. Uniform bases make this at most `4^-70` per composite.
// keep: (d) Sampling implements the protocol's probabilistic stopping rule
#[test]
fn a_composite_passing_every_drawn_base_is_accepted() {
    let mut stream = vec![candidate(LIAR_COMPOSITE)];
    stream.extend(LIARS.iter().map(|&liar| base(liar)));
    assert_eq!(run(stream), (Ok(LIAR_COMPOSITE), 0));
}

// keep: (e) Candidate rejection sampling enforces the attempt limit
#[test]
fn a_candidate_draw_accepts_at_its_last_attempt() {
    let rejected = || ODD | 1 << 127;
    let mut stream = vec![rejected(); MAX_SAMPLE_ATTEMPTS as usize - 1];
    stream.extend(prime_p1());
    assert_eq!(run(stream), (Ok(P1), 0));

    let mut stream = vec![rejected(); MAX_SAMPLE_ATTEMPTS as usize];
    stream.extend(prime_p1());
    let exhausted = PrimeError::Draw(SampleError::Exhausted {
        attempts: MAX_SAMPLE_ATTEMPTS,
    });
    assert_eq!(run(stream), (Err(exhausted), 71));
}

// keep: (e) Witness rejection sampling enforces the attempt limit
#[test]
fn a_base_draw_accepts_at_its_last_attempt() {
    let mut stream = vec![candidate(P1)];
    stream.extend(vec![BASE_REJECT; MAX_SAMPLE_ATTEMPTS as usize - 1]);
    stream.extend((0..BASES).map(|_| base(2)));
    assert_eq!(run(stream), (Ok(P1), 0));

    let mut stream = vec![candidate(P1)];
    stream.extend(vec![BASE_REJECT; MAX_SAMPLE_ATTEMPTS as usize]);
    stream.push(base(2));
    let exhausted = PrimeError::Draw(SampleError::Exhausted {
        attempts: MAX_SAMPLE_ATTEMPTS,
    });
    assert_eq!(run(stream), (Err(exhausted), 1));
}

// keep: (e) Prime sampling enforces the candidate limit
#[test]
fn the_last_admitted_candidate_can_be_q() {
    let spans = SearchSpans::install();
    let composites = MAX_PRIME_CANDIDATES as usize;
    let mut stream = vec![candidate(LOW + 5); composites - 1];
    stream.extend(prime_p1());
    assert_eq!(run(stream), (Ok(P1), 0));
    assert_eq!(spans.take(), [Some(u128::from(MAX_PRIME_CANDIDATES))]);

    let mut stream = vec![candidate(LOW + 5); composites];
    stream.extend(prime_p1());
    assert_eq!(run(stream), (Err(PrimeError::CandidatesExhausted), 71));
    assert_eq!(spans.take(), [Some(u128::from(MAX_PRIME_CANDIDATES))]);

    assert_eq!(run(Vec::new()), (Err(PrimeError::Transcript), 0));
    assert_eq!(spans.take(), [Some(1)]);
    let mut truncated = prime_p1();
    truncated.truncate(40);
    assert_eq!(run(truncated), (Err(PrimeError::Transcript), 0));
    assert_eq!(spans.take(), [Some(1)]);

    let rejected = ODD | 1 << 127;
    let exhausted = PrimeError::Draw(SampleError::Exhausted {
        attempts: MAX_SAMPLE_ATTEMPTS,
    });
    assert_eq!(
        run(vec![rejected; MAX_SAMPLE_ATTEMPTS as usize]),
        (Err(exhausted), 0)
    );
    assert_eq!(spans.take(), [Some(1)]);
}

// keep: (e) Prime sampling rejects a failed transcript squeeze
#[test]
fn a_failed_squeeze_fails_closed() {
    assert_eq!(run(Vec::new()), (Err(PrimeError::Transcript), 0));
    let mut truncated = prime_p1();
    truncated.truncate(40);
    assert_eq!(run(truncated), (Err(PrimeError::Transcript), 0));
}

// keep: (e) Prime sampling rejects out-of-domain intervals
#[test]
fn an_interval_outside_the_contract_is_rejected() {
    for (low, high) in [
        (LOW + 1, HIGH),
        (LOW, HIGH - 1),
        (HIGH, LOW),
        (LOW, LOW),
        (1 << 62, 1 << 63),
    ] {
        assert_eq!(
            Interval::new(low, high).unwrap_err(),
            PrimeError::Interval { low, high }
        );
    }
}

/// A residue's canonical encoding under one sampled prime is not one under a smaller prime.
// keep: (e) Residue decoding enforces the sampled modulus
#[test]
fn a_residue_of_one_prime_is_rejected_under_another() {
    let (p1, p2) = (Modulus::new(P1).unwrap(), Modulus::new(P2).unwrap());
    let encoding = p2.with_proof_prime(|fq| fq.to_le_bytes(fq.from_canonical(P1 + 2).unwrap()));
    p1.with_proof_prime(|fq| {
        assert_eq!(
            fq.from_le_bytes(encoding),
            Err(EncodingError::NotCanonical { value: P1 + 2 })
        );
    });
}

fn sampled(projection_grind: u8) -> PrimeSource {
    PrimeSource::Sampled {
        r_max: 10,
        eighths: 2,
        low: LOW,
        high: HIGH,
        projection_grind,
    }
}

fn prover(seed: u8) -> BinaryJoltTranscript {
    prover_transcript::<LaneKeccak>(&[seed; 32], &7u64)
}

fn verify_seed(seed: u8, source: PrimeSource, nonce: Option<u32>) -> Result<u128, PrimeError> {
    let mut transcript = verifier_transcript::<LaneKeccak>(&[seed; 32], &7u64, &[]);
    verify(&mut transcript, source, &SAMPLER, nonce).map(|modulus| modulus.value())
}

// keep: (d) Prover and verifier agree on the sampled prime and transcript
#[test]
fn prover_and_verifier_derive_the_same_prime_and_state() {
    let source = sampled(8);
    let mut proving = prover(1);
    let proven = prove(&mut proving, source, &SAMPLER).unwrap();
    let nonce = proven.nonce.unwrap();
    let bits = GrindBits::new(8).unwrap();
    let mut wire = Vec::new();
    native_nonce::write(&mut wire, bits, nonce).unwrap();
    assert_eq!(native_nonce::read(&wire, &mut 0, bits), Some(nonce));

    let mut verifying = verifier_transcript::<LaneKeccak>(&[1; 32], &7u64, &[]);
    let modulus = verify(&mut verifying, source, &SAMPLER, Some(nonce)).unwrap();
    assert_eq!(modulus, proven.modulus);
    assert!((LOW..HIGH).contains(&modulus.value()));
    let proved = FieldTranscript::<F128>::challenge(&mut proving).unwrap();
    let verified = FieldTranscript::<F128>::challenge(&mut verifying).unwrap();
    assert_eq!(proved, verified);
}

// keep: (e) Prime sampling charges candidate and base rejections to one limit
#[test]
fn raw_draw_cap_replays_across_candidate_and_base_rejections() {
    let limit = 19_788;
    let range_attempts = MAX_SAMPLE_ATTEMPTS as usize;
    let accepts = 1 + BASES as usize;
    let (candidates, base_rejections) = (
        (limit - accepts) / range_attempts,
        (limit - accepts) % range_attempts,
    );
    let source = sampled(0);
    for (extra, expected, remaining) in [
        (0, Ok(P1), &[][..]),
        (
            1,
            Err(PrimeError::RawDrawsExhausted),
            &[F128::from_raw(base(1 + u128::from(BASES)))][..],
        ),
    ] {
        let mut draws = Vec::new();
        for _ in 0..candidates {
            draws.extend(std::iter::repeat_n((1_u128 << 117) - 1, range_attempts - 1));
            draws.push(candidate(LOW + 5));
        }
        draws.push(candidate(P1));
        draws.extend(std::iter::repeat_n(BASE_REJECT, base_rejections + extra));
        draws.extend((0..BASES).map(|i| base(2 + u128::from(i))));
        let draws: Vec<_> = draws.into_iter().map(F128::from_raw).collect();
        let mut proving = ScriptedTranscript::with_script(prover(1), draws.clone());
        let inner = verifier_transcript::<LaneKeccak>(&[1; 32], &7u64, &[]);
        let mut verifying = ScriptedTranscript::with_script(inner, draws);
        assert_eq!(
            prove(&mut proving, source, &SAMPLER).map(|p| p.modulus.value()),
            expected
        );
        assert_eq!(
            verify(&mut verifying, source, &SAMPLER, None).map(|q| q.value()),
            expected
        );
        assert_eq!(*proving.script(), remaining);
        assert_eq!(*verifying.script(), remaining);
    }
}

// keep: (e) Prime verification rejects wrong or misplaced nonces
#[test]
fn a_wrong_or_misplaced_nonce_is_rejected() {
    let source = sampled(8);
    let nonce = prove(&mut prover(1), source, &SAMPLER)
        .unwrap()
        .nonce
        .unwrap();
    // The prover returns the least passing nonce, so every smaller one fails.
    assert!(nonce > 0);
    assert_eq!(
        verify_seed(1, source, Some(nonce - 1)),
        Err(PrimeError::GrindFailed)
    );
    assert_eq!(verify_seed(1, source, None), Err(PrimeError::MissingNonce));
    assert_eq!(
        verify_seed(1, source, Some(1 << 15)),
        Err(PrimeError::NonceOutOfRange)
    );
    assert_eq!(
        verify_seed(1, sampled(0), Some(0)),
        Err(PrimeError::UnexpectedNonce)
    );
    assert_eq!(
        verify_seed(1, sampled(26), Some(0)),
        Err(PrimeError::ProjectionGrind { bits: 26 })
    );
    assert!(verify_seed(1, sampled(0), None).is_ok());
}

// keep: (d) Fixed primes leave the duplex unchanged
#[test]
fn a_fixed_prime_has_no_transcript_effect() {
    let source = PrimeSource::Fixed {
        r_max: 10,
        q0: Q0,
        witness: 5,
    };
    let mut proving = prover(2);
    let proven = prove(&mut proving, source, &SAMPLER).unwrap();
    assert_eq!((proven.modulus.value(), proven.nonce), (Q0, None));
    assert_eq!(verify_seed(2, source, None), Ok(Q0));
    assert_eq!(
        verify_seed(2, source, Some(0)),
        Err(PrimeError::UnexpectedNonce)
    );

    let mut reference = prover(2);
    let challenge = |t: &mut BinaryJoltTranscript| FieldTranscript::<F128>::challenge(t).unwrap();
    assert_eq!(challenge(&mut proving), challenge(&mut reference));

    let even = PrimeSource::Fixed {
        r_max: 10,
        q0: Q0 + 1,
        witness: 5,
    };
    assert_eq!(
        verify_seed(2, even, None),
        Err(PrimeError::Modulus(ModulusError::Even { modulus: Q0 + 1 }))
    );
}

/// The planner's work charge with every weight but the squeeze's set to zero, and the squeeze
/// weighted to one unit (`W_PERM = 128/16`), is its expected squeeze count (rounded up). The
/// sampler's realized mean over fixed transcript seeds must agree with it.
// keep: (c) Measured squeeze counts agree with the planner charge
#[test]
fn realized_squeezes_match_the_planner_model() {
    let mut version = BitzVersion::DEFAULT;
    version.weights.perm = Weight::new(8, 1);
    version.weights.fq = Weight::new(0, 1);
    version.weights.trial_division = Weight::new(0, 1);
    let mut counts = [0u64; IntegerClass::COUNT];
    counts[0] = 1 << 16;
    let shape = IntegerShape { counts, log_T: 24 };
    let schedule = model_plan(&shape, &version).unwrap().unwrap().schedule;
    let PrimeSource::Sampled { low, high, .. } = schedule.prime else {
        panic!("a full-width M class samples q");
    };
    let model = schedule.sampler_work as f64;

    const SEEDS: u8 = 200;
    let mut total = 0u64;
    for seed in 0..SEEDS {
        let mut transcript = prover(seed);
        let mut source = Counted {
            inner: TranscriptSqueeze(&mut transcript),
            squeezes: 0,
        };
        let q = sample_prime(
            &mut source,
            Interval::new(low, high).unwrap(),
            &version.sampler,
        )
        .unwrap();
        assert!((low..high).contains(&q.value()));
        total += source.squeezes;
    }
    let mean = total as f64 / f64::from(SEEDS);
    assert!(
        (mean / model - 1.0).abs() < 0.1,
        "realized mean {mean} squeezes against the planner's {model}"
    );
}

fn metered_schedule(source: PrimeSource) -> Schedule {
    let mut counts = [0; IntegerClass::COUNT];
    counts[0] = 1;
    let mut schedule = model_plan(&IntegerShape { counts, log_T: 24 }, &BitzVersion::DEFAULT)
        .unwrap()
        .unwrap()
        .schedule;
    schedule.prime = source;
    schedule.work = 0;
    schedule.sampler_work = 0;
    schedule
}

// keep: (e) Prime sampling enforces the work ceiling
#[test]
fn repeated_late_divisor_stops_before_the_work_ceiling() {
    let low = 1u128 << 115;
    let composite = low + 4_875;
    assert_eq!(
        binary_jolt_integer::smallest_small_prime_factor(composite),
        Some(257)
    );
    let draws = std::iter::repeat_n((composite - low - 1) / 2, 4_095)
        .chain([(P1 - low - 1) / 2])
        .chain((0..BASES).map(u128::from))
        .map(F128::from_raw)
        .collect();
    let version = BitzVersion::DEFAULT;
    let mut schedule = metered_schedule(PrimeSource::Sampled {
        r_max: 11,
        eighths: 2,
        low,
        high: 1 << 117,
        projection_grind: 0,
    });
    schedule.work = version.work_budget - 131_072;
    let native = verifier_transcript::<LaneKeccak>(&[1; 32], &7u64, &[]);
    let mut transcript = ScriptedTranscript::with_script(native, draws);
    assert_eq!(
        verify_planned(&mut transcript, &schedule, &version, None),
        Err(PrimeError::WorkBudgetExceeded)
    );
    assert_eq!(transcript.draws().len(), 2_228);
}

// keep: (e) Prime sampling accepts the exact work limit and rejects overrun
#[test]
fn sampler_can_spend_its_entire_allowance() {
    // 80 raw draws span ten blocks, one sieve costs 55 W, and each of
    // seventy tests reserves 155 products for this 117-bit prime.
    let debit = 10 * 153 / 5 + 55 + 70 * 155 * 41 / 25;
    let mut tape = vec![F128::from_raw((1 << 117) - 1); 9];
    tape.extend(prime_p1().into_iter().map(F128::from_raw));
    let mut schedule = metered_schedule(sampled(0));
    schedule.work = BitzVersion::DEFAULT.work_budget - debit;
    schedule.sampler_work = 0;
    for (added, expected) in [(0, Ok(P1)), (1, Err(PrimeError::WorkBudgetExceeded))] {
        let native = verifier_transcript::<LaneKeccak>(&[1; 32], &7u64, &[]);
        let mut transcript = ScriptedTranscript::with_script(native, tape.clone());
        let mut version = BitzVersion::DEFAULT;
        version.work_budget -= added;
        assert_eq!(
            verify_planned(&mut transcript, &schedule, &version, None).map(|q| q.value()),
            expected
        );
        assert_eq!(transcript.draws().len(), 80);
    }
}

// keep: (c) The planned work and draw limits permit sampled-prime prefixes of 33 and 97 blocks
#[cfg(feature = "test-utils")]
#[test]
fn metered_sampler_prefix_reaches_97_blocks() {
    use crate::bitz::plan::plan;
    use crate::test_utils::transcript_inventory::DuplexEventInventory;

    let version = BitzVersion::DEFAULT;
    let mut counts = [0; IntegerClass::COUNT];
    *counts.get_mut(IntegerClass::Mul as usize).unwrap() = 1;
    let schedule = plan(&IntegerShape { counts, log_T: 2 }, &version)
        .unwrap()
        .unwrap()
        .schedule;
    let PrimeSource::Sampled {
        low,
        high,
        projection_grind,
        ..
    } = schedule.prime
    else {
        panic!("a full-width MUL class samples q");
    };

    // OpenSSL independently checked this prime near the end of the selected interval.
    const Q: u128 = (1 << 124) - 59;
    assert!((low..high).contains(&Q));
    let base_range = Q - 3;
    assert!(!base_range.is_power_of_two());

    let mut proving = prover(1);
    let nonce = proving
        .public_grind(u32::from(projection_grind))
        .unwrap()
        .map(|value| u32::try_from(value).unwrap());
    let check_bytes = 8 * usize::from(nonce.is_some());

    for (slow_bases, prefix_draws, prefix_bytes, prefix_blocks) in
        [(1, 257, 4_112, 33), (3, 769, 12_304, 97)]
    {
        let mut tape = vec![F128::from_raw((Q - low - 1) / 2)];
        for base_offset in 0..version.sampler.mr_bases {
            if base_offset < slow_bases {
                tape.extend(std::iter::repeat_n(
                    F128::from_raw(base_range),
                    MAX_SAMPLE_ATTEMPTS as usize - 1,
                ));
            }
            tape.push(F128::from_raw(u128::from(base_offset)));
        }
        let native = verifier_transcript::<LaneKeccak>(&[1; 32], &7u64, &[]);
        let mut transcript = ScriptedTranscript::with_script(native, tape);
        assert_eq!(
            verify_planned(&mut transcript, &schedule, &version, nonce).map(|q| q.value()),
            Ok(Q)
        );
        assert!(transcript.script().is_empty());
        let Some(last_draw) = transcript.draws().get(prefix_draws - 1) else {
            panic!("sampler stopped short of draw {prefix_draws}");
        };
        let (events, _) = transcript
            .events()
            .split_at_checked(last_draw.event + 1)
            .unwrap();
        let prefix = DuplexEventInventory::from_events(events).unwrap();
        assert_eq!(prefix.phases.len(), 1);
        assert_eq!(prefix.field_draws, prefix_draws);
        assert_eq!(prefix.max_phase_bytes, prefix_bytes + check_bytes);
        assert_eq!(prefix.max_phase_blocks, prefix_blocks);
    }
}

#[derive(Clone)]
struct RetryTape {
    success_nonce: Option<u64>,
    nonce: Option<u64>,
    position: usize,
    good: Arc<[u128]>,
}

impl ChallengeScript<F128> for RetryTape {
    const UNPRICED: bool = false;

    fn absorb_bytes(&mut self, bytes: &mut Vec<u8>) {
        if let Ok(word) = <[u8; 8]>::try_from(bytes.as_slice()) {
            self.nonce = Some(u64::from_le_bytes(word));
        }
    }

    fn check_bytes(&mut self, bytes: &mut [u8]) {
        bytes.fill(0);
    }

    fn draw(&mut self, draws: &mut [F128]) {
        for draw in draws {
            if self.nonce == self.success_nonce {
                if let Some(&value) = self.good.get(self.position) {
                    *draw = F128::from_raw(value);
                }
            } else {
                *draw = F128::from_raw(candidate(LOW + 5));
            }
            self.position += 1;
        }
    }
}

// keep: (e) Nonce retry work includes every failed attempt
#[test]
fn retries_preserve_prefix_outputs_and_charge_all_attempts() {
    use super::retry::{prove_with_search, QueryLedger};
    use binary_jolt_transcript::{inspect_prover_lane, inspect_verifier_lane};

    let last = GrindBits::new(1).unwrap().nonce_bound() - 1;
    let version = BitzVersion::DEFAULT;
    let mut schedule = metered_schedule(sampled(1));
    schedule.work = version.work_budget - 20_000;
    for (first_pass, success) in [(3, Some(8)), (last, Some(last)), (3, None)] {
        let tape = RetryTape {
            success_nonce: success,
            nonce: None,
            position: 0,
            good: prime_p1().into(),
        };
        let mut proving = ScriptedTranscript::scripted_by(prover(9), tape.clone());
        proving.send(&42u64);
        let mut ledger = QueryLedger::default();
        let result = prove_with_search(&mut proving, &schedule, &version, &mut ledger, |_, _| {
            Ok(|first| {
                let passing = [first_pass, success.unwrap_or(last)];
                let found = passing.into_iter().find(|&nonce| nonce >= first);
                Ok((found, found.map_or(last + 1, |nonce| nonce + 1) - first))
            })
        });
        let attempts = if success == Some(last) { 1 } else { 2 };
        let queries = success.map_or(last + 3, |nonce| nonce + 1 + attempts);
        assert_eq!(ledger.nonce_queries, queries);
        assert_eq!(proving.narg_string(), &42u64.to_le_bytes());
        let native = verifier_transcript::<LaneKeccak>(&[9; 32], &7u64, &[]);
        let mut verifying = ScriptedTranscript::scripted_by(native, tape);
        verifying.append(&42u64);
        if let Some(nonce) = success {
            assert_eq!(ledger.discarded, attempts - 1);
            let proved = result.unwrap();
            assert_eq!(proved.nonce, Some(u32::try_from(nonce).unwrap()));
            assert_eq!(proved.modulus.value(), P1);
            let verified = verify_planned(&mut verifying, &schedule, &version, proved.nonce);
            assert_eq!(verified, Ok(proved.modulus));
            assert_eq!(proving.events(), verifying.events());
            assert_eq!(proving.script().position, 71);
        } else {
            assert_eq!(ledger.discarded, 2);
            assert_eq!(
                result,
                Err(PrimeError::RetryExhausted {
                    log_records: 0,
                    log_bits: schedule.sites.inner_rounds,
                    queries,
                    discarded: 2,
                    last_abort: Some(SamplerAbort::Work),
                }),
            );
            assert_eq!(proving.script().position, 0);
            assert_eq!(proving.grinds(), []);
        }
        assert_eq!(
            inspect_prover_lane(proving.inner()),
            inspect_verifier_lane(verifying.inner())
        );
    }
}

// keep: (e) Zero-grind paths enforce their single-attempt budget
#[test]
fn fixed_and_zero_grind_have_no_nonce_search() {
    use super::retry::{prove_with_search, QueryLedger};

    type Search = fn(u64) -> Result<(Option<u64>, u64), PrimeError>;

    let mut ledger = QueryLedger::default();
    let tape = prime_p1()
        .into_iter()
        .map(F128::from_raw)
        .collect::<Vec<_>>();
    for (source, allowance, expected) in [
        (
            PrimeSource::Fixed {
                r_max: 10,
                q0: Q0,
                witness: 3,
            },
            0,
            Ok(Q0),
        ),
        (sampled(0), 20_000, Ok(P1)),
        (
            sampled(0),
            1_000,
            Err(PrimeError::SingleAttempt(SamplerAbort::Work)),
        ),
    ] {
        let version = BitzVersion::DEFAULT;
        let mut schedule = metered_schedule(source);
        schedule.work = version.work_budget - allowance;
        let mut proving = ScriptedTranscript::with_script(prover(1), tape.clone());
        let result = prove_with_search(
            &mut proving,
            &schedule,
            &version,
            &mut ledger,
            |_, _| -> Result<Search, PrimeError> {
                panic!("a zero-grind phase cannot prepare a nonce search");
            },
        )
        .map(|prime| {
            assert_eq!(prime.nonce, None);
            prime.modulus.value()
        });
        assert_eq!(result, expected);
        assert_eq!(ledger.nonce_queries, 0);
        assert_eq!(proving.grinds(), []);
    }
}

// keep: (b) Work metering preserves the affordable first nonce and its transcript
#[cfg(feature = "prover")]
#[test]
fn affordable_first_nonce_keeps_the_original_bytes_and_duplex_state() {
    use binary_jolt_transcript::inspect_prover_lane;

    let version = BitzVersion::DEFAULT;
    let source = sampled(8);
    let mut schedule = metered_schedule(source);
    schedule.work = version.work_budget - 50_000;
    let mut original = prover(11);
    let mut metered = prover(11);
    let first = prove(&mut original, source, &version.sampler).unwrap();
    let selected = prove_planned(&mut metered, &schedule, &version).unwrap();

    let public_bytes = |nonce: Option<u32>| {
        let mut wire = Vec::new();
        native_nonce::write(&mut wire, GrindBits::new(8).unwrap(), nonce.unwrap()).unwrap();
        wire
    };
    assert_eq!(first, selected);
    assert_eq!(public_bytes(first.nonce), public_bytes(selected.nonce));
    assert_eq!(original.narg_string(), metered.narg_string());
    assert_eq!(
        inspect_prover_lane(&original),
        inspect_prover_lane(&metered)
    );
}

// keep: (e) A node cannot substitute, truncate, extend or misroute a child's certificate.
#[test]
#[expect(
    clippy::indexing_slicing,
    reason = "generated sampled-prime frame offsets"
)]
fn certified_node_advice_binds_child_kind_and_transcript() {
    use crate::certified_advice::{record_verifier_advice, with_certified_advice};
    use crate::join::union::ChildKind;
    let invalid = PrimeError::Certificate;
    let sample = || run(prime_p1()).0;
    let (expected, bytes) = record_verifier_advice(ChildKind::Base, invalid, sample).unwrap();
    let replay = |bytes: &[u8]| with_certified_advice(ChildKind::Base, bytes, invalid, sample);
    assert_eq!(replay(&bytes), Ok(expected));
    assert!(with_certified_advice(ChildKind::Recursive, &bytes, invalid, sample).is_err());
    assert!(with_certified_advice(ChildKind::Base, &bytes, invalid, || Ok(())).is_err());
    assert!(replay(&[]).is_err());
    assert!(replay(&bytes[..bytes.len() - 1]).is_err());
    let mut extended = bytes.clone();
    extended.push(0);
    assert!(replay(&extended).is_err());
    let length = (extended.len() - 10) as u32;
    extended[6..10].copy_from_slice(&length.to_le_bytes());
    assert!(replay(&extended).is_err());
    let mut other = prime_p1();
    other[0] = candidate(P2);
    let (_, swapped) = record_verifier_advice(ChildKind::Base, invalid, || run(other).0).unwrap();
    assert!(replay(&swapped).is_err());
}

// keep: (e) Both child domains must check the radix witness after accepting its frame.
#[test]
#[expect(
    clippy::indexing_slicing,
    reason = "first radix byte after the frame and candidate"
)]
fn certified_advice_checks_radix_in_both_child_domains() {
    use crate::certified_advice::{record_verifier_advice, with_certified_advice};
    use crate::join::union::ChildKind;
    let invalid = PrimeError::Certificate;
    let sample = || run(prime_p1()).0;
    for kind in [ChildKind::Base, ChildKind::Recursive] {
        let (expected, mut bytes) = record_verifier_advice(kind, invalid, sample).unwrap();
        assert_eq!(
            with_certified_advice(kind, &bytes, invalid, sample),
            Ok(expected)
        );
        bytes[10 + 16] ^= 1;
        let mut sampler_rejected = false;
        let result = with_certified_advice(kind, &bytes, invalid, || {
            let result = sample();
            sampler_rejected = result.is_err();
            result
        });
        assert!(sampler_rejected && result.is_err(), "{kind:?}");
    }
}
