//! BitZ planner parameters and the named configurations that select them.

use binary_jolt_arith::family::pointer::{PointerError, MAX_CHUNK_BITS};
use binary_jolt_arith::integer::{RecordLayout, M_RECORD_BITS};
use binary_jolt_arith::MAX_CHUNKS;
#[cfg(all(test, feature = "test-utils"))]
use std::cell::Cell;

use super::arith::lcm;
use super::catalog::IntegerClass;
use super::geometry::{P1_LOG_N_LIMIT, R_LOG_LIMIT};
use super::schedule::{schedule_geometry_supported, SPONGE_RATE};
use super::tables::{INTERVALS, INTERVAL_EIGHTHS, OPENING_BYTES, PROTH_PRIMES};
use super::PlanError;

/// Bounds work weights and GKR model constants. The pricing code checks products
/// and sums and returns `PlanError::Overflow` if they exceed the scaled work
/// representation.
const MODEL_CONSTANT_MAX: u64 = 1 << 16;

/// An exact nonnegative rational.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Weight {
    pub num: u64,
    pub den: u64,
}

impl Weight {
    pub const fn new(num: u64, den: u64) -> Self {
        Self { num, den }
    }
}

/// The verifier work model: `W = W_H*(H mults) + W_FQ*(Fq mults) + W_EXP*(exponentiations) +
/// W_PERM*(permutations)`, in GF(2^128) multiplications. `trial_division` is `W_TD`, the
/// sampler's cost of one division by a small prime (an estimate).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct WorkWeights {
    pub h: Weight,
    pub fq: Weight,
    pub exp: Weight,
    pub perm: Weight,
    pub trial_division: Weight,
}

/// The sampler constants that its work charge reads. `mr_bases` is the number
/// of Miller-Rabin bases the prime must pass, which the sampler of `bitz::prime` also reads.
/// `liar_inverse` is the inverse of the strong-liar probability bound (4), which prices
/// `liar_inverse / (liar_inverse - 1)` tests per composite that survives trial division.
///
/// The fixed sampler constants have one owner each: `SQUEEZE_BYTES` and
/// [`MAX_PRIME_CANDIDATES`] and [`BUDGETED_PRIME_RAW_DRAWS`] here, the per-integer attempt cap
/// [`MAX_SAMPLE_ATTEMPTS`](binary_jolt_integer::MAX_SAMPLE_ATTEMPTS) and the trial-division
/// primes [`SMALL_PRIMES`](binary_jolt_integer::SMALL_PRIMES) in `binary_jolt_integer`, which
/// enforces them. `tables.rs` is generated for those primes, and `sampler.rs` checks at compile
/// time that its prime count matches.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SamplerVersion {
    pub mr_bases: u32,
    pub liar_inverse: u32,
}

/// Maximum rate blocks in the sampled-prime phase, including a positive grind's eight-byte
/// check. A fixed prime consumes no squeeze blocks.
pub const MAX_PRIME_PHASE_BLOCKS: u64 = (size_of::<u64>() as u64
    + BUDGETED_PRIME_RAW_DRAWS as u64 * SQUEEZE_BYTES)
    .div_ceil(SPONGE_RATE);

/// Bytes of one sampler squeeze: every candidate and base draw attempt reads 16
/// squeezed bytes as a little-endian integer and keeps its low bits.
pub(crate) const SQUEEZE_BYTES: u64 = 16;

/// Candidate cap of one sampler invocation; exhausting it fails closed.
pub const MAX_PRIME_CANDIDATES: u32 = 4096;
pub const BUDGETED_PRIME_RAW_DRAWS: u32 = 19_788;
const PRIME_MR_BASES: u32 = 70;
const PRIME_LIAR_INVERSE: u32 = 4;

/// Selects the maintained BitZ configurations independently of the registration codec.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BitzConfiguration {
    Default,
    Xbigint,
}

impl BitzConfiguration {
    pub const fn parameters(self) -> BitzVersion {
        match self {
            Self::Default => BitzVersion::DEFAULT,
            Self::Xbigint => BitzVersion {
                xbigint: true,
                work_budget: 131_072,
                ..BitzVersion::DEFAULT
            },
        }
    }
}

/// Every tunable of the BitZ planner. [`BitzVersion::DEFAULT`] holds the default values.
/// `BitzVersion::check` defines the numerical model's domain.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BitzVersion {
    pub(super) xbigint: bool,
    /// `W_BITZ`: cap on BitZ verifier work in `WorkWeights` units.
    pub work_budget: u64,
    /// `AUX_SYMBOL_CAP`: cap on the auxiliary commitment's initial code symbols, in bytes.
    pub aux_symbol_cap: u64,
    /// `AUX_SYMBOL_TARGET`: initial code symbols a small auxiliary root may fill, in bytes.
    pub aux_symbol_target: u64,
    /// P6 lets every root use rates down to `2^-aux_rate_log_floor`.
    pub aux_rate_log_floor: u8,
    /// `AUX_RATE_LOG_MAX`: P6 never uses a rate below `2^-aux_rate_log_max`.
    pub aux_rate_log_max: u8,
    /// `M_RECORD_BITS`: record width target of P7. P7 uses at most `MAX_CHUNKS` pointer chunks
    /// (the native protocol's cap, owned by `binary_jolt_arith`).
    pub record_bits: u32,
    /// `R_LOG_CAP`: largest row exponent of this version, at most the implementation's
    /// `R_LOG_LIMIT`.
    pub r_log_cap: u8,
    /// `LOG_N_MAX`: largest admitted `log2 N`, a capacity restriction of this version, at most
    /// the implementation's P1 limit.
    pub log_n_max: u8,
    pub weights: WorkWeights,
    /// H multiplications per GKR round and per GKR layer at arity two and arity four: the
    /// verifier's normalized counts `A + 1` and `2A - 2`, including
    /// a zero-variable layer's direct child-product check.
    pub gkr_round_h: [u64; 2],
    pub gkr_layer_h: [u64; 2],
    pub sampler: SamplerVersion,
    /// `UNIT_NS` in picoseconds: one work unit on the reference laptop. Reporting only.
    pub unit_ps: u64,
    /// `CONTROL_W`: measured M-free verifier work by log T. Reporting only.
    pub control_work: [(u8, u64); 3],
}

#[cfg(all(test, feature = "test-utils"))]
thread_local! {
    pub(crate) static BIGINT_LAYOUT_SEARCHES: Cell<usize> = const { Cell::new(0) };
}

impl BitzVersion {
    pub const DEFAULT_PROTOCOL: &'static [u8] = Self::BUDGETED_PRIME_PROTOCOL;
    pub const BUDGETED_PRIME_PROTOCOL: &'static [u8] = b"binary-jolt/bitz-integer/default/v1";
    // This label binds the Xbigint placement grammar independently of descriptor versions.
    const XBIGINT_PLACEMENT_PROTOCOL: &'static [u8] = b"binary-jolt/bitz-integer/bigint-fixture/v1";

    pub const BUDGETED_PRIME_DESCRIPTOR_VERSION: u16 = 1;
    pub const DESCRIPTOR_VERSION: u16 = Self::BUDGETED_PRIME_DESCRIPTOR_VERSION;

    pub(crate) const fn protocol(self, live_m: bool) -> &'static [u8] {
        if live_m {
            return b"binary-jolt/bitz-integer/unified-m/v1";
        }
        if self.includes_xbigint() {
            return Self::XBIGINT_PLACEMENT_PROTOCOL;
        }
        Self::DEFAULT_PROTOCOL
    }

    pub const XBIGINT: Self = BitzConfiguration::Xbigint.parameters();

    pub const fn includes_xbigint(self) -> bool {
        self.xbigint
    }

    pub(in crate::bitz) fn bigint_record_layout(
        self,
        log_T: u32,
    ) -> Result<RecordLayout, PointerError> {
        #[cfg(all(test, feature = "test-utils"))]
        BIGINT_LAYOUT_SEARCHES.set(BIGINT_LAYOUT_SEARCHES.get() + 1);
        RecordLayout::new(u64::BITS, log_T, self.record_bits)
    }

    pub const DEFAULT: Self = Self {
        xbigint: false,
        work_budget: 262_144,
        aux_symbol_cap: 1 << 30,
        aux_symbol_target: 1 << 24,
        aux_rate_log_floor: 4,
        aux_rate_log_max: 8,
        record_bits: M_RECORD_BITS,
        r_log_cap: 12,
        log_n_max: P1_LOG_N_LIMIT,
        weights: WorkWeights {
            h: Weight::new(1, 1),
            fq: Weight::new(41, 25),
            exp: Weight::new(15, 1),
            perm: Weight::new(153, 5),
            trial_division: Weight::new(1, 1),
        },
        gkr_round_h: [3, 5],
        gkr_layer_h: [2, 6],
        sampler: SamplerVersion {
            mr_bases: PRIME_MR_BASES,
            liar_inverse: PRIME_LIAR_INVERSE,
        },
        unit_ps: 3859,
        control_work: [(18, 286_000), (20, 361_000), (22, 434_000)],
    };

    /// P5 caps the largest row exponent using the initial table size.
    pub const fn r_log_cap_for(self, log_n: u8) -> u8 {
        let tier = match log_n {
            0..=22 => 9,
            23..=26 => 10,
            27..=28 => 11,
            _ => self.r_log_cap,
        };
        if self.includes_xbigint() || self.r_log_cap < tier {
            self.r_log_cap
        } else {
            tier
        }
    }

    pub(super) fn check_execution_model(&self) -> Result<(), PlanError> {
        self.check()?;
        let defaults = if self.includes_xbigint() {
            Self::XBIGINT
        } else {
            Self::DEFAULT
        };
        if self.work_budget != defaults.work_budget
            || self.aux_symbol_cap != defaults.aux_symbol_cap
            || self.aux_symbol_target != defaults.aux_symbol_target
            || self.aux_rate_log_floor != defaults.aux_rate_log_floor
            || self.aux_rate_log_max != defaults.aux_rate_log_max
            || self.weights.h != defaults.weights.h
            || self.weights.fq != defaults.weights.fq
            || self.weights.exp != defaults.weights.exp
            || self.weights.perm != defaults.weights.perm
            || self.gkr_round_h != defaults.gkr_round_h
            || self.gkr_layer_h != defaults.gkr_layer_h
        {
            return Err(PlanError::FrontierVersion);
        }
        Ok(())
    }

    /// Checks that the frozen lookup tables and cost model can serve the version,
    /// that model constants are at most `MODEL_CONSTANT_MAX`, and that P7's fallback
    /// uses `MAX_CHUNKS` chunks at the given record width.
    ///
    /// P7 takes the least `d <= min(MAX_CHUNKS, log_T)` that fits and otherwise falls back to
    /// that bound, not to `MAX_CHUNKS`. With `log_T < MAX_CHUNKS`, the
    /// candidate `d = log_T` has one-bit chunks, `log_T` pointer bits, and fits whenever
    /// `record_bits >= advice + MAX_CHUNKS - 1`. Requiring that for the widest M advice makes
    /// the fallback occur only at `log_T >= MAX_CHUNKS`, where the two bounds agree.
    ///
    /// The record width also has an upper bound. The native layout (`RecordLayout`, which
    /// the planner calls) cannot build a pointer chunk wider than `MAX_CHUNK_BITS` bits, so
    /// it skips such candidates, while a plain least-`d` rule would take them. A pointer
    /// with a chunk of `MAX_CHUNK_BITS + 1` bits commits at least `2^(MAX_CHUNK_BITS + 1) - 1`
    /// bits, so with `w` the narrowest M advice, no such candidate fits when
    /// `record_bits < w + 2^(MAX_CHUNK_BITS + 1) - 1`. Requiring that makes both rules choose
    /// the same `d` for every M class and `log_T`, and rejects the versions where they differ.
    pub(super) fn check(&self) -> Result<(), PlanError> {
        let weights = [
            self.weights.h,
            self.weights.fq,
            self.weights.exp,
            self.weights.perm,
            self.weights.trial_division,
        ];
        let rate_logs = OPENING_BYTES.len();
        let widest_advice = IntegerClass::ALL
            .iter()
            .filter(|class| class.is_m())
            .map(|class| class.descriptor().advice_bits)
            .max()
            .unwrap_or(0);
        let narrowest_advice = IntegerClass::ALL
            .iter()
            .filter(|class| class.is_m())
            .map(|class| class.descriptor().advice_bits)
            .min()
            .unwrap_or(0);
        let model = |value: u64| value <= MODEL_CONSTANT_MAX;
        let checks = [
            (
                weights
                    .iter()
                    .all(|w| w.den != 0 && model(w.den) && model(w.num)),
                "weight numerator or denominator outside 0..=2^16 (denominator nonzero)",
            ),
            (
                self.gkr_round_h
                    .iter()
                    .chain(&self.gkr_layer_h)
                    .all(|&x| model(x)),
                "GKR constant above 2^16",
            ),
            (
                (1..=R_LOG_LIMIT).contains(&self.r_log_cap),
                "r_log_cap outside the implementation range",
            ),
            (
                usize::from(self.r_log_cap) <= PROTH_PRIMES.len().min(INTERVALS.len()),
                "r_log_cap exceeds generated prime coverage",
            ),
            (
                (1..=P1_LOG_N_LIMIT).contains(&self.log_n_max),
                "log_n_max outside the implementation range",
            ),
            (
                schedule_geometry_supported(self.log_n_max, self.r_log_cap),
                "caps exceed the packed schedule geometry",
            ),
            (
                self.aux_rate_log_floor >= 1
                    && self.aux_rate_log_floor <= self.aux_rate_log_max
                    && usize::from(self.aux_rate_log_max) <= rate_logs,
                "auxiliary rate bounds outside the closing table",
            ),
            (
                u64::from(self.record_bits) + 1 >= u64::from(widest_advice) + MAX_CHUNKS as u64,
                "record_bits below the widest M advice plus MAX_CHUNKS - 1",
            ),
            (
                u64::from(self.record_bits)
                    < u64::from(narrowest_advice) + (1u64 << (MAX_CHUNK_BITS + 1)) - 1,
                "record_bits at or above the narrowest M advice plus 2^(MAX_CHUNK_BITS + 1) - 1",
            ),
            (
                self.sampler.mr_bases == PRIME_MR_BASES
                    && self.sampler.liar_inverse == PRIME_LIAR_INVERSE,
                "sampler must use the certified Miller–Rabin parameters",
            ),
            (!INTERVAL_EIGHTHS.is_empty(), "no interval candidates"),
        ];
        match checks.iter().find(|(ok, _)| !ok) {
            Some(&(_, reason)) => Err(PlanError::InvalidVersion(reason)),
            None => Ok(()),
        }
    }
}

impl Default for BitzVersion {
    fn default() -> Self {
        Self::DEFAULT
    }
}

/// The weights of a version on one integer scale: `scale` is the least common multiple of the
/// weight denominators, and every weight is held as `weight * scale`, so work sums stay exact.
#[derive(Clone, Copy, Debug)]
pub(super) struct Pricing {
    pub scale: u128,
    pub h: u128,
    pub fq: u128,
    pub exp: u128,
    pub perm: u128,
}

impl Pricing {
    pub fn new(weights: &WorkWeights) -> Result<Self, PlanError> {
        let all = [weights.h, weights.fq, weights.exp, weights.perm];
        let scale = all
            .iter()
            .try_fold(1u128, |acc, w| lcm(acc, u128::from(w.den)))
            .ok_or(PlanError::Overflow)?;
        let scaled = |w: Weight| {
            (scale / u128::from(w.den))
                .checked_mul(u128::from(w.num))
                .ok_or(PlanError::Overflow)
        };
        Ok(Self {
            scale,
            h: scaled(weights.h)?,
            fq: scaled(weights.fq)?,
            exp: scaled(weights.exp)?,
            perm: scaled(weights.perm)?,
        })
    }

    /// `ceil(scaled / scale)`: a scaled work total in whole units, rounded up once.
    pub fn units(&self, scaled: u128) -> Result<u64, PlanError> {
        if let (Ok(s), Ok(d)) = (u64::try_from(scaled), u64::try_from(self.scale)) {
            return Ok(s.div_ceil(d));
        }
        u64::try_from(scaled.div_ceil(self.scale)).map_err(|_| PlanError::Overflow)
    }
}
