//! Batch `spartan.outer` over the lane: draws `tau` and verifies `SpartanOuter`.

use super::spartan_outer::SpartanOuterOutputClaims;
#[cfg(any(test, feature = "test-utils"))]
use super::SpartanLaneBatchInputClaims;
use super::{
    SpartanLaneBatchOutputClaims, SpartanLaneBatchOutputPoints, SpartanLaneBatchSumchecks,
    LANE_ROW_VARIABLES,
};
#[cfg(any(test, feature = "test-utils"))]
use crate::commitment::BitsCommitmentScheme;
use crate::error::BinaryJoltVerifierError;
use crate::grinding::{PhaseSite, VectorChallenges};
use crate::points::PointsError;
#[cfg(any(test, feature = "test-utils"))]
use crate::proof::BatchProof;
#[cfg(any(test, feature = "test-utils"))]
use crate::statement::CheckedInputs;
use jolt_field::F128;
use jolt_transcript::FieldTranscript;
use jolt_verifier::VerifierError;

/// The three wire values of batch `spartan.outer`, in wire order.
pub type LaneValues = SpartanOuterOutputClaims<F128>;

/// Verified outer claims at `ρ_1 ++ r_1`, consumed by batch `router.slots`
/// (`RouterShort`) and, through `r_1`, by batches `router.cycles` and
/// `reduce.cycles`.
pub struct Output {
    /// `az`, `bz`, `cz`: `A`, `B′` and `C″` at `ρ_1 ++ r_1`.
    pub claims: SpartanLaneBatchOutputClaims<F128>,
    /// The shared point `ρ_1 ++ r_1`, low variable first in each part.
    pub points: SpartanLaneBatchOutputPoints<F128>,
}

impl Output {
    /// `ρ_1`, the six row coordinates of the outer point.
    pub fn rho_1(&self) -> Result<&[F128], PointsError> {
        let point = &self.points.spartan_outer.az;
        point
            .get(..LANE_ROW_VARIABLES)
            .ok_or(PointsError::Dimension {
                expected: LANE_ROW_VARIABLES,
                actual: point.len(),
            })
    }

    /// `r_1`, the cycle suffix after the six row coordinates.
    pub fn r_1(&self) -> Result<&[F128], PointsError> {
        let point = &self.points.spartan_outer.az;
        point
            .get(LANE_ROW_VARIABLES..)
            .ok_or(PointsError::Dimension {
                expected: LANE_ROW_VARIABLES,
                actual: point.len(),
            })
    }
}

/// Draws `tau` of `6 + log T` coordinates, row
/// coordinates first, on the protocol transcript.
pub fn from_log_T<T: FieldTranscript<F128>>(
    log_T: usize,
    transcript: &mut T,
    vectors: &mut impl VectorChallenges<T>,
) -> Result<SpartanLaneBatchSumchecks<F128>, BinaryJoltVerifierError> {
    draw_outer(log_T, &[], transcript, vectors).map(|(lane, _)| lane)
}

/// The native and product checks draw independent points under the same grind.
pub fn draw_outer<T: FieldTranscript<F128>>(
    log_T: usize,
    product_rounds: &[usize],
    transcript: &mut T,
    vectors: &mut impl VectorChallenges<T>,
) -> Result<(SpartanLaneBatchSumchecks<F128>, Vec<Vec<F128>>), BinaryJoltVerifierError> {
    let (tau, product) = vectors.phase(transcript, PhaseSite::F2, |draws| {
        draws.outer_points(LANE_ROW_VARIABLES + log_T, product_rounds)
    })?;
    record!(fields("tau", &tau));
    let batch = SpartanLaneBatchSumchecks::new(log_T, tau).map_err(|error| {
        VerifierError::StageClaimSumcheckFailed {
            stage: "spartan.outer".to_owned(),
            reason: error.to_string(),
        }
    })?;
    Ok((batch, product))
}

/// Places the three wire values as the batch's output claims.
pub fn expand(values: &LaneValues) -> SpartanLaneBatchOutputClaims<F128> {
    SpartanLaneBatchOutputClaims {
        spartan_outer: values.clone(),
    }
}

/// Verifies batch `spartan.outer` at the checked cycle exponent.
#[cfg(any(test, feature = "test-utils"))]
pub fn verify<S: BitsCommitmentScheme, T: FieldTranscript<F128>>(
    checked: &CheckedInputs<'_, S>,
    proof: &BatchProof<LaneValues>,
    transcript: &mut T,
    vectors: &mut impl VectorChallenges<T>,
) -> Result<Output, BinaryJoltVerifierError> {
    let batch = from_log_T(checked.log_T(), transcript, vectors)?;
    let challenges = batch.draw_challenges(transcript)?;
    let inputs = SpartanLaneBatchInputClaims {
        spartan_outer: Default::default(),
    };
    let input_points = batch.empty_input_points();
    let claims = expand(&proof.values);
    let (points, _) = batch.verify_hosted(
        &inputs,
        &input_points,
        &challenges,
        &claims,
        &proof.rounds,
        &[],
        transcript,
        &batch.opening_values(&claims),
    )?;
    Ok(Output { claims, points })
}
