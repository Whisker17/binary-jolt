//! Fallible proof-of-work search within the PCS opening transcript.

use crate::backend::PcsExecutionError;
use binary_jolt_transcript::PreparedPow;
use binary_jolt_verifier::{
    grinding::GrindBits,
    whir::error::{WhirError, WhirPhase},
};
use std::error::Error;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GrindSite {
    pub phase: WhirPhase,
    pub level: usize,
    pub round: usize,
    pub bits: GrindBits,
}

/// An opening search scope. Refusal is checked before snapshot preparation; search
/// failures propagate without a CPU retry or nonce absorption.
pub trait OpeningSearch {
    type Error: Error + Send + Sync + 'static;

    fn validate(&self, site: GrindSite) -> Result<(), PcsExecutionError<Self::Error>>;

    /// Returns the least satisfying nonce in the protocol's bounded domain,
    /// or `None` only if that domain is exhausted.
    fn search(
        &mut self,
        site: GrindSite,
        snapshot: &PreparedPow,
    ) -> Result<Option<u32>, PcsExecutionError<Self::Error>>;
}

pub(crate) fn checked_nonce(
    site: GrindSite,
    snapshot: &PreparedPow,
    nonce: Option<u32>,
) -> Result<u64, WhirError> {
    let GrindSite {
        bits,
        phase,
        level,
        round,
    } = site;
    // An invalid submitted nonce may advance the live transcript during the check.
    nonce
        .map(u64::from)
        .filter(|nonce| {
            *nonce < bits.nonce_bound()
                && snapshot.check_word(*nonce).trailing_zeros() >= u32::from(bits.get())
        })
        .ok_or(WhirError::PhaseProofOfWork {
            phase,
            level,
            round,
        })
}

#[cfg(test)]
#[path = "position_grind_tests.rs"]
mod tests;
