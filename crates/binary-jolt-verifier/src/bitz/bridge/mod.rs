//! The virtual-source bridge (`docs/book/src/protocol/bitz.md`).
//!
//! BitZ ends at weighted claims on virtual sources, `v = Σ_{i,b} ω(i,b) V(i,b)`,
//! whose records point at trace cycles. The bridge turns each into ordinary
//! native source claims in four steps:
//!
//! 1. [`coverage::RegisteredCoverage::register`] combines the fixed endpoints
//!    and class-membership draws after `spartan.outer`.
//!    Endpoints on one native source word share one combined weight
//!    ([`weights::Omega`]).
//! 2. `router.slots` hosts `α Σ_j G_j(b)` in its six word-bit rounds and
//!    exits after them: the prover sends the native residual `c_native` and the
//!    verifier keeps `c_gather = c_prefix - c_native` as a
//!    [`claims::PendingCycleClaim`] ([`crate::stages::hosted::PrefixExit`]).
//! 3. `router.cycles` hosts [`gather::CycleGather`], which reduces the pending
//!    claim to the native source words at `(r_bit, r_3)` and the prover's
//!    pushed weights `W_j(r_3, r_bit)`.
//!    A primitive source without a router output adds its committed `Bits`
//!    column reads at `r_3` to those outputs; `reduce.cycles` authenticates
//!    them ([`reads`]).
//! 4. [`coverage::RecordCheck`] authenticates the pushed weights and aggregate
//!    coverage over the records in `memory.bytecode`, ending at primitive pointer
//!    digit claims.

pub mod bigint;
pub mod bigint_record;
pub mod certificate;
pub mod claims;
pub mod classes;
pub mod committed;
pub mod coverage;
pub mod gather;
pub mod gf;
pub mod offset;
pub mod ports;
pub mod reads;
pub mod records;
pub mod slots;
pub mod straddle;
pub mod verify;
pub mod weights;

use jolt_field::F128;
use jolt_transcript::FieldTranscript;
use jolt_verifier::VerifierError;

/// The bridge's batch name in verifier errors.
const STAGE: &str = "bitz.bridge";

fn failure(reason: impl Into<String>) -> VerifierError {
    VerifierError::StageClaimSumcheckFailed {
        stage: STAGE.to_owned(),
        reason: reason.into(),
    }
}

/// One bridge challenge, with a transcript failure reported as a bridge failure.
/// The draw keeps its caller location, so transcript accounting still
/// attributes it to the bridge file that draws it.
#[track_caller]
fn draw<T: FieldTranscript<F128>>(transcript: &mut T) -> Result<F128, VerifierError> {
    transcript
        .challenge()
        .map_err(|error| failure(error.to_string()))
}
