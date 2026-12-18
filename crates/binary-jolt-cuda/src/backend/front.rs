//! Resident front lifecycle, private trace commitment handle, M advice
//! and coverage derivation, and `[344, 408)` MiB M gather registration.

pub(crate) mod commit;
pub(crate) mod coverage;
pub(crate) mod registration;
pub(crate) mod setup;

#[cfg(all(test, feature = "test-utils"))]
mod i3_tests;
