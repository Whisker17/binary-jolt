//! Batch `router.slots` reduces the outer lane claims over the short slots.
pub mod lane;
pub mod verify;
pub use crate::claims::router_short::RouterShortOutputClaims;
use crate::points::PointsError;
use crate::public::routes::RouteTensors;
use binary_jolt_arith::Layout;
use jolt_field::JoltField;
use jolt_verifier::stages::relations::SumcheckBatch;
pub use lane::{RouterShortChallenges, RouterShortLane, RouterShortLaneInputClaims};
use std::sync::Arc;
pub use verify::Output;
/// Generated member order and low-variable-first geometry of this batch.
#[derive(SumcheckBatch)]
#[sumcheck_batch(round_encoding = "scheduled_width")]
pub struct RouterSlotsBatchSumchecks<F: JoltField> {
    pub router_short: RouterShortLane<F>,
}
impl<F: JoltField> RouterSlotsBatchSumchecks<F> {
    /// `rho_1` and `r_1` are the row and cycle parts of the verified batch `spartan.outer` point.
    /// The short slots bind low variable first; a wrong row width or non-lane `routes` returns `PointsError`.
    pub fn new(
        rho_1: Vec<F>,
        r_1: Vec<F>,
        routes: Arc<RouteTensors>,
        layout: &Layout,
    ) -> Result<Self, PointsError> {
        Ok(Self {
            router_short: RouterShortLane::new(rho_1, r_1, routes, layout)?,
        })
    }
}
impl<F: JoltField> RouterSlotsBatchSumchecks<F> {
    pub fn input_points(&self) -> RouterSlotsBatchInputPoints<F> {
        RouterSlotsBatchInputPoints {
            router_short: self.router_short.input_points(),
        }
    }
}

use crate::proof::batch_geometry;
router_slots_batch_sumchecks_members!(batch_geometry);
