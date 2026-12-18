//! Expected verifier work of the interval sampler replay.
//!
//! With K candidates (geometric, mean `k = E[K]`), s the probability that an odd candidate
//! survives trial division, and `t` the expected cost of one Miller-Rabin test, the charge is
//!
//! `k (W_PERM*16/128 * 2^b/m + W_TD*divisions) + (s k - 1) * L/(L-1) * t + bases*t
//!  + W_TD*(primes - divisions)`,
//!
//! where `2^b/m` is the expected squeezes per candidate, `L/(L-1)` the tests per composite that
//! survives trial division, and the last term completes the prime's full trial division. The
//! term `(s k - 1)` is `(k - 1) rho` with `rho = (s - 1/k)/(1 - 1/k)`, the probability that a
//! composite survives. Transcendental inputs come from the generated interval constants; the
//! evaluation is Q64 integer arithmetic, so prover and verifier get the same charge.

use binary_jolt_integer::SMALL_PRIMES;

use super::arith::Q64;
use super::prime::{IntervalConstants, PrimeSource};
use super::schedule::SPONGE_RATE;
use super::tables::{
    INTERVALS, INTERVAL_EIGHTHS, TRIAL_DIVISIONS_Q64, TRIAL_DIVISION_PRIMES, TRIAL_SURVIVE_Q64,
};
use super::version::{BitzVersion, SamplerVersion, Weight, SQUEEZE_BYTES};
use super::PlanError;

// The generated trial-division constants cover the odd primes of the sampler's list (2 never
// divides a candidate).
const _: () = assert!(TRIAL_DIVISION_PRIMES as usize + 1 == SMALL_PRIMES.len());

/// Modular products of one strong test `a^(n-1) mod n`, `n < 2^bits`, with a 4-bit sliding
/// window: one squaring and seven products for the odd-power table, `bits - 1` squarings, and
/// `ceil((bits-1)/5)` window products in expectation. `ProofPrime::pow` is this algorithm.
fn test_products(bits: u64) -> u64 {
    8 + (bits - 1) + (bits - 1).div_ceil(5)
}

fn weighted(value: Q64, weight: Weight) -> Result<Q64, PlanError> {
    value.scale(weight.num, weight.den)
}

fn interval_constants(r: u8, eighths: u8) -> Result<&'static IntervalConstants, PlanError> {
    usize::from(r)
        .checked_sub(1)
        .and_then(|row| INTERVALS.get(row))
        .and_then(|row| {
            let column = INTERVAL_EIGHTHS.iter().position(|&e| e == eighths)?;
            row.get(column)
        })
        .ok_or(PlanError::Overflow)
}

/// The expected tests of composites that survive trial division, `(s k - 1) L/(L-1)`.
fn composite_tests(
    constants: &IntervalConstants,
    sampler: &SamplerVersion,
) -> Result<Q64, PlanError> {
    let liar = u64::from(sampler.liar_inverse);
    Q64(TRIAL_SURVIVE_Q64)
        .mul(Q64(constants.candidates_q64))?
        .sub(Q64::ONE)?
        .scale(liar, liar - 1)
}

/// The expected charge, rounded up, of replaying the sampler of a sampled source on `[L,U)`
/// with `U = 2^(128-r)` and `L = (eighths/8) U`; zero for a fixed prime.
pub(super) fn expected_charge(
    source: PrimeSource,
    version: &BitzVersion,
) -> Result<u64, PlanError> {
    let PrimeSource::Sampled {
        r_max: r, eighths, ..
    } = source
    else {
        return Ok(0);
    };
    expected_charge_for_interval(r, eighths, version)
}

pub(super) fn expected_charge_for_interval(
    r: u8,
    eighths: u8,
    version: &BitzVersion,
) -> Result<u64, PlanError> {
    let constants = interval_constants(r, eighths)?;
    let weights = &version.weights;
    let sampler = &version.sampler;
    let squeeze = weighted(Q64::ONE, weights.perm)?.scale(SQUEEZE_BYTES, SPONGE_RATE)?;
    // m = (U-L)/2 = (8-eighths) 2^(124-r), so 2^ceil(log2 m)/m = next2(8-eighths)/(8-eighths).
    let odd_share = u64::from(8 - eighths);
    let tries = Q64::ONE.scale(odd_share.next_power_of_two(), odd_share)?;
    let candidates = Q64(constants.candidates_q64);
    let divisions = Q64(TRIAL_DIVISIONS_Q64);
    let test = weighted(Q64::from_int(test_products(128 - u64::from(r))), weights.fq)?
        .add(squeeze.mul(Q64(constants.base_draws_q64))?)?;
    let per_candidate = squeeze
        .mul(tries)?
        .add(weighted(divisions, weights.trial_division)?)?;
    let composite_tests = composite_tests(constants, sampler)?;
    let prime_divisions = Q64::from_int(TRIAL_DIVISION_PRIMES).sub(divisions)?;
    candidates
        .mul(per_candidate)?
        .add(composite_tests.mul(test)?)?
        .add(test.scale(u64::from(sampler.mr_bases), 1)?)?
        .add(weighted(prime_divisions, weights.trial_division)?)?
        .ceil()
}

#[cfg(test)]
mod tests {
    #![expect(clippy::unwrap_used, clippy::panic, reason = "fixed-shape replay")]

    use binary_jolt_integer::field::mul_count;
    use binary_jolt_transcript::LaneKeccak;
    use jolt_transcript::verifier_transcript;

    use super::super::{plan, IntegerClass, IntegerShape};
    use super::*;
    use crate::bitz::prime::verify;

    const SEEDS: u32 = 4096;

    /// The expected modular products of the replay's strong tests (`ProofPrime::mul` calls, as
    /// `binary_jolt_integer::field::mul_count` counts them): expected tests times `test_products`.
    fn expected_products(source: PrimeSource, version: &BitzVersion) -> Result<Q64, PlanError> {
        let PrimeSource::Sampled { r_max, eighths, .. } = source else {
            return Ok(Q64(0));
        };
        let constants = interval_constants(r_max, eighths)?;
        composite_tests(constants, &version.sampler)?
            .add(Q64::from_int(u64::from(version.sampler.mr_bases)))?
            .mul(Q64::from_int(test_products(128 - u64::from(r_max))))
    }

    /// The mean `ProofPrime::mul` count of the real sampler replay at the shapes of 2^20 and
    /// 2^24 full-width records stays at or below the products the planner charges
    /// and within 10% of it. The charge is slightly high by construction: it counts
    /// `bits - 1` squarings where a test spends `bit_width(n - 1) - 2`, charges the first
    /// window as a product, and takes `1/5` window density without the `s` low zero bits of
    /// `d`; a prime also leaves its test early at `-1`.
    // keep: (c) Measured modular products agree with the sampler cost model
    #[test]
    fn replay_products_match_the_planner() {
        let version = BitzVersion::DEFAULT;
        for log_records in [20, 24] {
            let mut counts = [0u64; IntegerClass::COUNT];
            counts[0] = 1 << log_records;
            let shape = IntegerShape { counts, log_T: 24 };
            let schedule = plan(&shape, &version).unwrap().unwrap().schedule;
            let PrimeSource::Sampled {
                r_max,
                eighths,
                low,
                high,
                ..
            } = schedule.prime
            else {
                panic!("2^{log_records} records use a fixed prime");
            };
            let source = PrimeSource::Sampled {
                r_max,
                eighths,
                low,
                high,
                projection_grind: 0,
            };
            let _ = mul_count::take();
            for seed in 0..SEEDS {
                let mut session = [0u8; 32];
                session[..4].copy_from_slice(&seed.to_le_bytes());
                let mut transcript = verifier_transcript::<LaneKeccak>(&session, &7u64, &[]);
                let _q = verify(&mut transcript, source, &version.sampler, None).unwrap();
            }
            let counted = mul_count::take() as f64 / f64::from(SEEDS);
            let priced = expected_products(source, &version).unwrap().0 as f64 / 2f64.powi(64);
            let ratio = counted / priced;
            assert!(
                (0.90..=1.0).contains(&ratio),
                "2^{log_records}: counted {counted:.1} products per replay, priced {priced:.1}"
            );
        }
    }
}
