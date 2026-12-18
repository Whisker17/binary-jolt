//! Batch `router.slots` with the bridge's gathers in its six word-bit rounds
//! (`docs/book/src/protocol/bitz.md`, "The bridge to the trace").
//!
//! One coefficient scales the whole registered gather against the native
//! claim. The six low slot rounds reduce
//! `Σ_b [Σ_u F_slots(b,u) + α Σ_j G_j(b)]`; `G_j` is a six-variable member
//! and is not broadcast over the routing coordinates. After the sixth
//! challenge the proof's `c_native` is absorbed and the remaining eleven
//! rounds continue on it.

use super::claims::{PendingCycleClaim, SourceGather};
use super::weights::WORD_BITS;
use crate::proof::RouterFoldValues;
use crate::stages::hosted::PrefixExit;
use crate::stages::router::slots::verify::{expand, from_upstream, Inputs, Output};
use crate::stages::spartan::lane::Output as SpartanOuterBatchOutput;
use jolt_field::F128;
use jolt_transcript::FieldTranscript;
use jolt_verifier::VerifierError;

mod stream;
pub use stream::{verify_stream, Prefix};

const STAGE: &str = "router.slots";

fn error(reason: String) -> VerifierError {
    VerifierError::StageClaimSumcheckFailed {
        stage: STAGE.to_owned(),
        reason,
    }
}

/// The gathers' degree in each word-bit round: a weight times a source, both
/// multilinear in the bit coordinates.
pub const GATHER_DEGREES: [usize; WORD_BITS] = [2; WORD_BITS];

struct Mix {
    coefficient: F128,
    alphas: Vec<F128>,
    claimed: F128,
}

fn draw_mix(
    transcript: &mut impl FieldTranscript<F128>,
    input: F128,
    gathers: &[SourceGather],
) -> Result<Mix, VerifierError> {
    let mut draw = || {
        transcript
            .challenge()
            .map_err(|source| error(source.to_string()))
    };
    let coefficient = draw()?;
    let alphas = if gathers.is_empty() {
        Vec::new()
    } else {
        vec![draw()?; gathers.len()]
    };
    let claimed = coefficient * input
        + gathers
            .iter()
            .zip(&alphas)
            .map(|(gather, &alpha)| alpha * gather.value)
            .sum::<F128>();
    Ok(Mix {
        coefficient,
        alphas,
        claimed,
    })
}
