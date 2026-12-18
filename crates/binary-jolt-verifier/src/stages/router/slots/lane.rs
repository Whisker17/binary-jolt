//! Concrete short router relation over the one-lane domain.
use crate::claims::router_short::RouterShortOutputClaims;
use crate::claims::router_short_lane::RouterShortLaneSymbolic;
pub use crate::claims::router_short_lane::{RouterShortChallenges, RouterShortLaneInputClaims};
use crate::ids::{DerivedId, Router, RouterShortDerived, FAMILY};
use crate::points::PointsError;
use crate::proof::DimensionedRelation;
use crate::public::routes::lane::{LaneWeights, ROW_VARIABLES};
use crate::public::routes::{restriction_for, short_point, RouteTables, RouteTensors};
use binary_jolt_arith::{Configuration, Layout};
use jolt_field::JoltField;
use jolt_protocol_traits::expr::SymbolicSumcheck;
use jolt_verifier::{stages::relations::ConcreteSumcheck, VerifierError};
use std::sync::{Arc, OnceLock};

/// Reduces `c.LaneA·az + c.LaneB·bz + cz + ControlOne`, the outer claims at
/// `ρ_1 ++ r_1`, to the five router folds over the low-variable-first short slots.
/// Its shared route tensors must be the lane tensors of the checked layout.
#[derive(Clone)]
pub struct RouterShortLane<F: JoltField> {
    symbolic: RouterShortLaneSymbolic,
    rho_1: Vec<F>,
    r_1: Vec<F>,
    routes: Arc<RouteTensors>,
    tables: OnceLock<(F, F, RouteTables<F>)>,
    configuration: Configuration,
}
impl<F: JoltField> RouterShortLane<F> {
    /// `rho_1` and `r_1` are the row and cycle parts of the verified `spartan.outer`
    /// point. Returns `Dimension` unless `rho_1` has six coordinates.
    pub fn new(
        rho_1: Vec<F>,
        r_1: Vec<F>,
        routes: Arc<RouteTensors>,
        layout: &Layout,
    ) -> Result<Self, PointsError> {
        if rho_1.len() != ROW_VARIABLES {
            return Err(PointsError::Dimension {
                expected: ROW_VARIABLES,
                actual: rho_1.len(),
            });
        }
        Ok(Self {
            symbolic: Self::symbolic_with(()),
            configuration: layout.configuration(),
            rho_1,
            r_1,
            routes,
            tables: OnceLock::new(),
        })
    }
    /// The low-variable-first row coordinates of the outer point.
    pub fn rho_1(&self) -> &[F] {
        &self.rho_1
    }
    /// The low-variable-first cycle coordinates of the outer point.
    pub fn r_1(&self) -> &[F] {
        &self.r_1
    }
    /// The checked layout's lane route tensors shared by all five router reductions.
    pub fn routes(&self) -> &RouteTensors {
        &self.routes
    }
    /// The column weights at `ρ_1` and the drawn lane coefficients.
    pub fn weights(&self, lane_a: F, lane_b: F) -> Result<LaneWeights<F>, PointsError> {
        LaneWeights::new(&self.rho_1, lane_a, lane_b)
    }
    /// The consumed outer point `ρ_1 ++ r_1` of each of `az`, `bz`, `cz`.
    pub fn input_points(&self) -> RouterShortLaneInputClaims<Vec<F>> {
        let point: Vec<F> = self.rho_1.iter().chain(&self.r_1).copied().collect();
        RouterShortLaneInputClaims {
            az: point.clone(),
            bz: point.clone(),
            cz: point,
        }
    }
    /// `RouteWeight(router)` at the short point `x`, sharing one set of route tables
    /// across the five routers at the same point and coefficients.
    pub fn route_weight(
        &self,
        lane_a: F,
        lane_b: F,
        router: Router,
        x: &[F],
    ) -> Result<F, PointsError> {
        if let Some((_, _, tables)) = self
            .tables
            .get()
            .filter(|(a, b, tables)| *a == lane_a && *b == lane_b && tables.is_at(x))
        {
            return self.routes.weight(router, tables, x);
        }
        let tables = self.weights(lane_a, lane_b)?.tables(x)?;
        let weight = self.routes.weight(router, &tables, x);
        drop(self.tables.set((lane_a, lane_b, tables)));
        weight
    }
    fn error(error: PointsError) -> VerifierError {
        VerifierError::StageClaimSumcheckFailed {
            stage: "RouterShort".to_owned(),
            reason: error.to_string(),
        }
    }
}
impl<F: JoltField> ConcreteSumcheck<F> for RouterShortLane<F> {
    fn instance_point_offset(&self, batch_num_vars: usize) -> Result<usize, VerifierError> {
        Self::point_offset(self.rounds(), batch_num_vars)
    }

    type Symbolic = RouterShortLaneSymbolic;
    const EXTERNAL_ID_FAMILY: Option<&'static str> = Some(FAMILY);
    fn symbolic(&self) -> &Self::Symbolic {
        &self.symbolic
    }
    fn derive_opening_points(
        &self,
        point: &[F],
        _: &RouterShortLaneInputClaims<Vec<F>>,
    ) -> Result<RouterShortOutputClaims<Vec<F>>, VerifierError> {
        let restricted =
            |router| restriction_for(router, point, self.configuration).map_err(Self::error);
        Ok(RouterShortOutputClaims {
            variant: restricted(Router::Variant)?,
            shift: restricted(Router::Shift)?,
            memory: restricted(Router::Memory)?,
            compare: restricted(Router::Compare)?,
            branch: restricted(Router::Branch)?,
        })
    }
    #[expect(
        clippy::wildcard_enum_match_arm,
        reason = "foreign derived ids fail closed as missing claims"
    )]
    fn derive_input_term(
        &self,
        id: &DerivedId,
        challenges: &RouterShortChallenges<F>,
    ) -> Result<F, VerifierError> {
        match id {
            DerivedId::RouterShort(RouterShortDerived::ControlOne) => self
                .weights(challenges.lane_a, challenges.lane_b)
                .and_then(|weights| weights.control_one())
                .map_err(Self::error),
            _ => Err(VerifierError::MissingStageClaimDerived { id: (*id).into() }),
        }
    }
    #[expect(
        clippy::wildcard_enum_match_arm,
        reason = "foreign derived ids fail closed as missing claims"
    )]
    fn derive_output_term(
        &self,
        id: &DerivedId,
        _: &RouterShortLaneInputClaims<Vec<F>>,
        outputs: &RouterShortOutputClaims<Vec<F>>,
        challenges: &RouterShortChallenges<F>,
    ) -> Result<F, VerifierError> {
        match id {
            DerivedId::RouterShort(RouterShortDerived::RouteWeight(r)) => {
                let point = short_point(&outputs.compare).map_err(Self::error)?;
                self.route_weight(challenges.lane_a, challenges.lane_b, *r, &point)
                    .map_err(Self::error)
            }
            _ => Err(VerifierError::MissingStageClaimDerived { id: (*id).into() }),
        }
    }
}

impl<F: JoltField> DimensionedRelation<F> for RouterShortLane<F> {
    type Dimensions = ();

    fn symbolic_with(dimensions: Self::Dimensions) -> Self::Symbolic {
        RouterShortLaneSymbolic::new(dimensions)
    }

    fn dimensions(_log_T: usize, _layout: &Layout) -> Self::Dimensions {}
}

#[cfg(test)]
mod tests {
    #![expect(clippy::unwrap_used, reason = "tests require valid setup")]

    use super::*;
    use jolt_field::{Zero, F128};

    // keep: (e) lane routing rejects the wrong row dimension
    #[test]
    fn the_lane_relation_takes_six_row_coordinates_and_lane_tensors() {
        let layout = Layout::new(24, 24, 0).unwrap();
        let lane = Arc::new(RouteTensors::lane(&layout, false).unwrap());
        let zeros = |n| vec![F128::zero(); n];
        assert!(RouterShortLane::new(zeros(6), zeros(2), Arc::clone(&lane), &layout).is_ok());
        assert!(matches!(
            RouterShortLane::new(zeros(5), zeros(2), lane, &layout),
            Err(PointsError::Dimension {
                expected: 6,
                actual: 5
            })
        ));
    }
}
