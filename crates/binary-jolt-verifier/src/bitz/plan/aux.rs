//! P6 auxiliary root and rate, and a stand-in price for its closing.

use serde::{Deserialize, Serialize};

use super::tables::OPENING_BYTES;
use super::version::BitzVersion;
#[cfg(any(test, feature = "test-utils"))]
use super::Levels;
use super::PlanError;

/// Expected proof bytes `whole + frac / 2^128`. Johnson opening sizes are expectations whose
/// denominators divide `2^128`, so this is exact; the derived order is the value order.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
pub struct ExpectedBytes {
    whole: u64,
    frac: u128,
}

impl ExpectedBytes {
    /// Constructs the exact byte count with fractional units of 2^-128 bytes.
    pub const fn new(whole: u64, frac: u128) -> Self {
        Self { whole, frac }
    }

    pub const fn whole(self) -> u64 {
        self.whole
    }

    /// The fractional part, in units of `2^-128` bytes.
    pub const fn fraction(self) -> u128 {
        self.frac
    }

    pub(super) fn add(self, other: Self) -> Result<Self, PlanError> {
        let (frac, carry) = self.frac.overflowing_add(other.frac);
        self.whole
            .checked_add(other.whole)
            .and_then(|whole| whole.checked_add(u64::from(carry)))
            .map(|whole| Self { whole, frac })
            .ok_or(PlanError::Overflow)
    }

    pub(super) fn add_whole(self, bytes: u64) -> Result<Self, PlanError> {
        self.add(Self::new(bytes, 0))
    }
}

/// The P6 root over all nonterminal partial tables.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct AuxRoot {
    /// Committed partial bits before padding.
    pub live_bits: u64,
    /// `log2` of the power-of-two capacity B.
    pub log_capacity: u8,
    /// The initial code rate is `2^-rate_log`.
    pub rate_log: u8,
    /// Closing bytes: root, Johnson opening and linear reduction (a stand-in estimate).
    pub closing: ExpectedBytes,
    /// Initial code-symbol bytes `B 2^rate_log / 8`.
    pub symbol_bytes: u64,
}

impl AuxRoot {
    /// P6's root for a given chain, for tests and benchmarks that fix the levels rather than
    /// run the planner. `None` for a one-level chain or when no rate fits the cap.
    #[cfg(any(test, feature = "test-utils"))]
    pub fn planned(levels: &Levels, version: &BitzVersion) -> Result<Option<Self>, PlanError> {
        let Some(log_capacity) = levels.aux_layout().capacity_log() else {
            return Ok(None);
        };
        Ok(choose_rate(log_capacity, version)?
            .map(|choice| Self::from_choice(levels, log_capacity, choice)))
    }

    /// The chain's root at a given rate, with that rate's stand-in closing.
    #[cfg(any(test, feature = "test-utils"))]
    pub fn at_rate(levels: &Levels, rate_log: u8) -> Result<Option<Self>, PlanError> {
        let Some(log_capacity) = levels.aux_layout().capacity_log() else {
            return Ok(None);
        };
        let symbol_bytes = u64::try_from((1u128 << log_capacity << rate_log) / 8)
            .map_err(|_| PlanError::Overflow)?;
        let choice = RateChoice {
            rate_log,
            closing: closing(log_capacity, rate_log)?,
            symbol_bytes,
        };
        Ok(Some(Self::from_choice(levels, log_capacity, choice)))
    }

    #[cfg(any(test, feature = "test-utils"))]
    fn from_choice(levels: &Levels, log_capacity: u8, choice: RateChoice) -> Self {
        Self {
            live_bits: levels
                .aux_layout()
                .tables()
                .iter()
                .map(|table| 1u64 << table.log_bits())
                .sum(),
            log_capacity,
            rate_log: choice.rate_log,
            closing: choice.closing,
            symbol_bytes: choice.symbol_bytes,
        }
    }
}

/// P6's rate for one root of `2^log_capacity` bits: `(rate_log, closing, symbol bytes)`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct RateChoice {
    pub rate_log: u8,
    pub closing: ExpectedBytes,
    pub symbol_bytes: u64,
}

/// Stand-in closing bytes: 64 for the root, the trace-role Johnson opening at
/// `t = max(1, log2 B - 8)`, and `16 (2 (log2 B - 7) + 128)` for the linear reduction.
fn closing(log_capacity: u8, rate_log: u8) -> Result<ExpectedBytes, PlanError> {
    let t = log_capacity.saturating_sub(8).max(1);
    let missing = PlanError::MissingClosingRow { rate_log, t };
    let opening = OPENING_BYTES
        .get(usize::from(rate_log).wrapping_sub(1))
        .and_then(|row| row.get(usize::from(t) - 1))
        .copied()
        .flatten()
        .ok_or(missing)?;
    let reduction = u64::from(log_capacity)
        .checked_sub(7)
        .map(|rounds| 16 * (2 * rounds + 128))
        .ok_or(PlanError::Overflow)?;
    opening.add_whole(64 + reduction)
}

/// P6 for one root: rates `2^-1` down to `2^-r_top`, where `r_top` is the largest r whose
/// initial symbols `B 2^r / 8` fit `AUX_SYMBOL_TARGET`, clamped to
/// `[aux_rate_log_floor, AUX_RATE_LOG_MAX]`; among those whose symbols fit `AUX_SYMBOL_CAP`,
/// the least closing bytes, ties to the higher rate. `None` when no rate fits the cap.
pub(super) fn choose_rate(
    log_capacity: u8,
    version: &BitzVersion,
) -> Result<Option<RateChoice>, PlanError> {
    let capacity = 1u128
        .checked_shl(u32::from(log_capacity))
        .ok_or(PlanError::Overflow)?;
    let fill = ((u128::from(version.aux_symbol_target) * 8) >> log_capacity)
        .checked_ilog2()
        .map_or(-1, |bits| bits as i64);
    let top = fill
        .max(i64::from(version.aux_rate_log_floor))
        .min(i64::from(version.aux_rate_log_max)) as u8;
    let mut best: Option<RateChoice> = None;
    for rate_log in 1..=top {
        let symbol_bytes =
            u64::try_from((capacity << rate_log) / 8).map_err(|_| PlanError::Overflow)?;
        if symbol_bytes > version.aux_symbol_cap {
            continue;
        }
        let closing = closing(log_capacity, rate_log)?;
        if best.is_none_or(|b| closing < b.closing) {
            best = Some(RateChoice {
                rate_log,
                closing,
                symbol_bytes,
            });
        }
    }
    Ok(best)
}
