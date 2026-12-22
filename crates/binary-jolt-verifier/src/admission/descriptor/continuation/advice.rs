//! The advised continuation row of each committed Zicclsm configuration.

#[cfg(all(test, feature = "test-utils"))]
use super::super::rows::RV64IM_ZICCLSM_XKECCAK;
#[cfg(feature = "test-utils")]
use super::super::{rows::Named, DomainError, RegistrationDescriptor, SHA3_HASH_SUITE};
#[cfg(all(test, feature = "test-utils"))]
use super::super::{INTEGER_SLOT, KECCAK_SLOT};
#[cfg(all(test, feature = "test-utils"))]
use binary_jolt_arith::Addon;
#[cfg(feature = "test-utils")]
use binary_jolt_arith::Configuration;

#[cfg(all(test, feature = "test-utils"))]
const MIXED_CONFIGURATION: Configuration = RV64IM_ZICCLSM_XKECCAK.with(Addon::Xbigint);

/// The advised continuation row of `configuration`, outside the production block.
#[cfg(feature = "test-utils")]
pub fn continuation_advice_benchmark(
    configuration: Configuration,
) -> Result<RegistrationDescriptor, DomainError> {
    Named::ContinuationAdvice.row(configuration, 2, SHA3_HASH_SUITE)
}

#[cfg(all(test, feature = "test-utils"))]
mod tests;
