//! One-hot cycle pointers of the RV64M records.
//!
//! A record's cycle `σ < 2^(log T)` is split into `d` chunks of balanced
//! widths, widest first, chunk 0 holding the lowest bits. Chunk `u` of width
//! `k_u` is committed as the indicators `e_u(v) = [σ_u = v]` for
//! `0 < v < 2^(k_u)`; `e_u(0) = 1 + Σ_(v>0) e_u(v)` is affine virtual, so a
//! chunk at digit 0, the padding record's pointer, commits no set bit.

use crate::{balanced_widths, LOG_T_MAX, MAX_LOG_K_RAM};
use thiserror::Error;

pub mod packed;

/// The widest chunk a tensor `Table` window can read.
pub const MAX_CHUNK_BITS: u32 = 12;

/// A trace or pointer shape outside its domain, or a cycle the pointer cannot name.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Error)]
pub enum PointerError {
    #[error("trace exponent {log_t} exceeds {LOG_T_MAX}")]
    TraceExponentTooLarge { log_t: u32 },
    #[error("{chunks} chunks cannot split {log_t} cycle bits into widths of 1..={MAX_CHUNK_BITS}")]
    Chunks { log_t: u32, chunks: u32 },
    #[error("cycle {cycle} is not below 2^{log_t}")]
    Cycle { cycle: u64, log_t: u32 },
}

/// The chunk widths of a pointer over `2^(log T)` cycles.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Pointer {
    log_t: u32,
    widths: Vec<u32>,
}

impl Pointer {
    /// Balanced widths of `log_t` bits in `chunks` chunks, larger widths first
    /// For example, `(22, 7)` gives
    /// `4,3,3,3,3,3,3` and `(31, 5)` gives `7,6,6,6,6`.
    pub fn balanced(log_t: u32, chunks: u32) -> Result<Self, PointerError> {
        if log_t > u32::from(LOG_T_MAX) {
            return Err(PointerError::TraceExponentTooLarge { log_t });
        }
        let error = PointerError::Chunks { log_t, chunks };
        let widths = balanced_widths(log_t as usize, chunks as usize).ok_or(error)?;
        Self::with_widths(log_t, widths.into_iter().map(u32::from).collect())
    }

    /// A RAM address pointer with the layout's chunk widths, chunk 0 first.
    /// The widths sum to at most `MAX_LOG_K_RAM`, not the trace bound.
    pub fn from_widths(widths: Vec<u32>) -> Result<Self, PointerError> {
        let log_t = (widths.iter())
            .try_fold(0u32, |sum, &w| sum.checked_add(w))
            .filter(|&log_t| log_t as usize <= MAX_LOG_K_RAM)
            .ok_or(PointerError::Chunks {
                log_t: widths.iter().fold(0, |sum: u32, &w| sum.saturating_add(w)),
                chunks: u32::try_from(widths.len()).unwrap_or(u32::MAX),
            })?;
        Self::with_widths(log_t, widths)
    }

    fn with_widths(log_t: u32, widths: Vec<u32>) -> Result<Self, PointerError> {
        if (widths.iter()).any(|&w| !(1..=MAX_CHUNK_BITS).contains(&w)) {
            let chunks = u32::try_from(widths.len()).unwrap_or(u32::MAX);
            return Err(PointerError::Chunks { log_t, chunks });
        }
        Ok(Self { log_t, widths })
    }

    pub fn log_t(&self) -> u32 {
        self.log_t
    }

    /// Chunk widths `k_u`, chunk 0 (the lowest cycle bits) first.
    pub fn widths(&self) -> &[u32] {
        &self.widths
    }

    /// Committed indicator columns per record: `Σ_u (2^(k_u) − 1)`.
    pub fn committed_bits(&self) -> usize {
        self.widths.iter().map(|&w| (1usize << w) - 1).sum()
    }

    /// Checks that the pointer names `cycle`.
    pub fn check(&self, cycle: u64) -> Result<(), PointerError> {
        if cycle >> self.log_t != 0 {
            return Err(PointerError::Cycle {
                cycle,
                log_t: self.log_t,
            });
        }
        Ok(())
    }

    /// The digits `σ_u` of `cycle`, chunk 0 first, without allocating.
    pub fn digit_iter(&self, cycle: u64) -> Result<impl Iterator<Item = u32> + '_, PointerError> {
        self.check(cycle)?;
        let mut rest = cycle;
        Ok(self.widths.iter().map(move |&w| {
            let digit = (rest & ((1 << w) - 1)) as u32;
            rest >>= w;
            digit
        }))
    }

    /// The digits `σ_u` of `cycle`, chunk 0 first.
    pub fn digits(&self, cycle: u64) -> Result<Vec<u32>, PointerError> {
        Ok(self.digit_iter(cycle)?.collect())
    }

    /// The cycle the digits spell, if every digit fits its chunk.
    pub fn cycle(&self, digits: &[u32]) -> Option<u64> {
        if digits.len() != self.widths.len() {
            return None;
        }
        let mut shift = 0;
        let mut cycle = 0u64;
        for (&digit, &w) in digits.iter().zip(&self.widths) {
            if digit >> w != 0 {
                return None;
            }
            cycle |= u64::from(digit) << shift;
            shift += w;
        }
        Some(cycle)
    }

    /// The committed indicators of `cycle`: per chunk, `e_u(v)` for
    /// `v = 1..2^(k_u)`, chunk 0 first.
    pub fn indicators(&self, cycle: u64) -> Result<Vec<bool>, PointerError> {
        let digits = self.digits(cycle)?;
        Ok(self
            .widths
            .iter()
            .zip(digits)
            .flat_map(|(&w, digit)| (1..1u32 << w).map(move |v| v == digit))
            .collect())
    }
}
