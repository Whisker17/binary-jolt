//! Expands and verifies the five short router fold values.
use super::RouterShortLaneInputClaims;
use super::RouterShortOutputClaims;
use super::{
    RouterSlotsBatchInputClaims, RouterSlotsBatchInputPoints, RouterSlotsBatchOutputClaims,
    RouterSlotsBatchOutputPoints, RouterSlotsBatchSumchecks,
};
use crate::commitment::BitsCommitmentScheme;
#[cfg(any(test, feature = "test-utils"))]
use crate::error::BinaryJoltVerifierError;
use crate::points::PointsError;
#[cfg(any(test, feature = "test-utils"))]
use crate::proof::BatchProof;
use crate::proof::RouterFoldValues;
use crate::public::routes::{short_point, RouteTensors};
use crate::stages::memory::read::ports::RamMemoryRead;
use crate::stages::spartan::lane::Output as SpartanOuterBatchOutput;
use crate::statement::CheckedInputs;
#[cfg(any(test, feature = "test-utils"))]
use crate::sumcheck::RoundEvidence;
use jolt_field::F128;
#[cfg(any(test, feature = "test-utils"))]
use jolt_transcript::FieldTranscript;
#[cfg(any(test, feature = "test-utils"))]
use jolt_verifier::VerifierError;
use std::sync::Arc;

/// Verified router folds and their low-variable-first short slots, consumed by batches `router.cycles` through `reduce.cycles`.
pub struct Output {
    /// Seventeen short-slot coordinates consumed by batches `router.cycles`, `memory.read`, `memory.value`, `memory.bytecode` and `reduce.cycles`.
    pub x: Vec<F128>,
    /// Five router folds consumed by batch `router.cycles`.
    pub claims: RouterSlotsBatchOutputClaims<F128>,
    /// The bigint bridge's `c_mem`, sent after the prefix exit, which batch
    /// `memory.read` takes as one target; the prover adds its word weights.
    pub memory: Option<RamMemoryRead<F128>>,
}

impl Output {
    /// Retains verified short cells and recovers the shared low-variable-first slot point.
    /// Invalid compare-router point dimensions return `PointsError`.
    pub fn new(
        claims: RouterSlotsBatchOutputClaims<F128>,
        points: RouterSlotsBatchOutputPoints<F128>,
    ) -> Result<Self, PointsError> {
        let x = short_point(&points.router_short.compare)?;
        record!(fields("x", &x));
        Ok(Self {
            x,
            claims,
            memory: None,
        })
    }
}

/// Concrete short relation and its consumed batch `spartan.outer` cells at `ρ_1 ++ r_1`.
pub struct Inputs {
    pub batch: RouterSlotsBatchSumchecks<F128>,
    pub claims: RouterSlotsBatchInputClaims<F128>,
    pub points: RouterSlotsBatchInputPoints<F128>,
}

/// Converts the batch `spartan.outer` lane cells into the short router relation.
/// Points are low-variable-first; malformed row or cycle dimensions return `PointsError`.
pub fn from_upstream<S: BitsCommitmentScheme>(
    checked: &CheckedInputs<'_, S>,
    spartan_outer: &SpartanOuterBatchOutput,
) -> Result<Inputs, PointsError> {
    from_upstream_with_routes(
        checked,
        spartan_outer,
        checked
            .preprocessing()
            .route_tensors(checked.layout(), checked.families().has_straddle_load())?,
    )
}

/// Converts the batch `spartan.outer` cells using this proof's canonical lane route tensors.
/// The caller derives `routes` from `checked.layout()`; malformed row or
/// cycle dimensions return `PointsError`.
pub fn from_upstream_with_routes<S: BitsCommitmentScheme>(
    checked: &CheckedInputs<'_, S>,
    spartan_outer: &SpartanOuterBatchOutput,
    routes: Arc<RouteTensors>,
) -> Result<Inputs, PointsError> {
    let rho_1 = spartan_outer.rho_1()?;
    let r_1 = spartan_outer.r_1()?;
    if r_1.len() != checked.log_T() {
        return Err(PointsError::Dimension {
            expected: checked.log_T(),
            actual: r_1.len(),
        });
    }
    let batch =
        RouterSlotsBatchSumchecks::new(rho_1.to_vec(), r_1.to_vec(), routes, checked.layout())?;
    let outer = &spartan_outer.claims.spartan_outer;
    let claims = RouterSlotsBatchInputClaims {
        router_short: RouterShortLaneInputClaims {
            az: outer.az,
            bz: outer.bz,
            cz: outer.cz,
        },
    };
    let points = batch.input_points();
    Ok(Inputs {
        batch,
        claims,
        points,
    })
}

/// Expands the five wire folds into canonical router cells.
pub fn expand(values: &RouterFoldValues) -> RouterSlotsBatchOutputClaims<F128> {
    RouterSlotsBatchOutputClaims {
        router_short: RouterShortOutputClaims {
            variant: values.variant,
            shift: values.shift,
            memory: values.memory,
            compare: values.compare,
            branch: values.branch,
        },
    }
}
/// Extracts the five scalar folds in wire order.
pub fn values(claims: &RouterSlotsBatchOutputClaims<F128>) -> RouterFoldValues {
    let c = &claims.router_short;
    RouterFoldValues {
        variant: c.variant,
        shift: c.shift,
        memory: c.memory,
        compare: c.compare,
        branch: c.branch,
    }
}
/// Verifies batch `router.slots` from the batch `spartan.outer` lane values at `ρ_1 ++ r_1`.
/// Invalid points or a failed terminal equation return a batch `router.slots` verifier error.
#[cfg(any(test, feature = "test-utils"))]
pub fn verify<S: BitsCommitmentScheme, T: FieldTranscript<F128>>(
    checked: &CheckedInputs<'_, S>,
    proof: &BatchProof<RouterFoldValues>,
    transcript: &mut T,
    spartan_outer: &SpartanOuterBatchOutput,
) -> Result<Output, BinaryJoltVerifierError> {
    let inputs = from_upstream(checked, spartan_outer).map_err(|error| {
        VerifierError::StageClaimSumcheckFailed {
            stage: "router.slots".to_owned(),
            reason: error.to_string(),
        }
    })?;
    verify_converted(proof, transcript, inputs)
}

#[cfg(any(test, feature = "test-utils"))]
pub use converted::verify_converted;

#[cfg(any(test, feature = "test-utils"))]
mod converted {
    use super::*;

    /// Verifies the same short batch from already converted low-variable-first inputs.
    /// The caller must derive them from the batch `spartan.outer` cells; failed equations return a batch `router.slots` error.
    pub fn verify_converted<T: FieldTranscript<F128>>(
        proof: &BatchProof<RouterFoldValues>,
        transcript: &mut T,
        inputs: Inputs,
    ) -> Result<Output, BinaryJoltVerifierError> {
        let rounds = RoundEvidence::Owned(&proof.rounds);
        let Inputs {
            batch,
            claims: inputs,
            points: input_points,
        } = inputs;
        crate::stages::admit_rounds::<T>(rounds, &batch.geometry()?)?;
        let challenges = batch.draw_challenges(transcript)?;
        let claims = expand(&proof.values);
        batch.validate_output_claims(&claims)?;
        let (points, _) = batch.verify_hosted_with_rounds(
            &inputs,
            &input_points,
            &challenges,
            &claims,
            rounds,
            &[],
            transcript,
            &batch.opening_values(&claims),
        )?;
        Output::new(claims, points).map_err(|error| {
            VerifierError::StageClaimSumcheckFailed {
                stage: "router.slots".to_owned(),
                reason: error.to_string(),
            }
            .into()
        })
    }
}
