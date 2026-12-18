//! Prover reductions for committed BitZ and Xbigint records.

pub(crate) mod bigint;
pub(crate) mod bigint_record;
mod certificate;
pub(crate) mod committed;
pub mod coverage;
pub(crate) mod cycles;
mod members;
pub(crate) mod native;
mod pair;
#[cfg(not(target_os = "zkvm"))]
pub(crate) mod ports;
mod product;
pub mod sources;
#[cfg(not(target_os = "zkvm"))]
pub(crate) mod straddle;

#[cfg(not(target_os = "zkvm"))]
pub use bigint::{memory_words, PortedProvider};
#[cfg(all(feature = "test-utils", not(target_os = "zkvm")))]
pub use bigint::{observe_prefix_memory, port_prefix_exit_fields};

use crate::error::BinaryJoltProverError;
use binary_jolt_verifier::error::BinaryJoltVerifierError;
use jolt_verifier::VerifierError;

fn error(error: VerifierError) -> BinaryJoltProverError {
    BinaryJoltVerifierError::from(error).into()
}

fn failure(reason: impl Into<String>) -> VerifierError {
    VerifierError::StageClaimSumcheckFailed {
        stage: "bitz.bridge".to_owned(),
        reason: reason.into(),
    }
}
