//! Batch `spartan.outer` over the one-lane relation: the
//! zero-check `SpartanOuter` alone, `6 + log T` rounds of degree 3.
pub mod spartan_outer;
pub mod verify;
pub use verify::Output;

use crate::points::PointsError;
use crate::statement::LOG_T_MAX;
use jolt_field::{JoltField, Zero, F128};
use jolt_verifier::stages::relations::SumcheckBatch;
pub use spartan_outer::{SpartanOuter, SpartanOuterOutputClaims, LANE_ROW_VARIABLES};

/// Generated member order and low-variable-first geometry of this batch.
#[derive(SumcheckBatch)]
#[sumcheck_batch(round_encoding = "scheduled_width")]
pub struct SpartanLaneBatchSumchecks<F: JoltField> {
    pub spartan_outer: SpartanOuter<F>,
}

impl<F: JoltField> SpartanLaneBatchSumchecks<F> {
    /// The batch at `log_T` over the drawn point `tau` of `6 + log_T`
    /// coordinates, row coordinates first; invalid dimensions return
    /// `PointsError`.
    pub fn new(log_T: usize, tau: Vec<F>) -> Result<Self, PointsError> {
        Ok(Self {
            spartan_outer: SpartanOuter::new(log_T, tau)?,
        })
    }
}

use crate::proof::batch_geometry;
spartan_lane_batch_sumchecks_members!(batch_geometry);

impl SpartanLaneBatchSumchecks<F128> {
    /// Constructs a zero point solely to read the member geometry at `log_T`.
    pub fn for_geometry(log_T: usize) -> Result<Self, PointsError> {
        if !(1..=usize::from(LOG_T_MAX)).contains(&log_T) {
            return Err(PointsError::Dimension {
                expected: usize::from(LOG_T_MAX),
                actual: log_T,
            });
        }
        Self::new(log_T, vec![F128::zero(); LANE_ROW_VARIABLES + log_T])
    }
}
