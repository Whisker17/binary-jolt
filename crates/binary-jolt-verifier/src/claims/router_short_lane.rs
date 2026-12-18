//! Symbolic reduction of the one-lane outer claims to five router folds.
use crate::claims::router_short::RouterShortOutputClaims;
use crate::ids::{
    ChallengeId, DerivedId, FamilyExpr, OpeningId, RelationId, Router, RouterShortChallenge,
    RouterShortDerived, VirtualPolynomial,
};
use crate::public::routes::{ROUTERS, SHORT_VARIABLES};
use jolt_field::Ring;
use jolt_protocol_traits::claims::{InputClaims, SumcheckChallenges};
use jolt_protocol_traits::expr::{challenge, derived, opening, Expr, SymbolicSumcheck};

/// The outer claims `A(ρ_1, r_1)`, `B′(ρ_1, r_1)`, `C″(ρ_1, r_1)`.
#[derive(Clone, Debug, Default, PartialEq, Eq, InputClaims)]
#[protocol(ids = crate::ids)]
#[claims(crate = "jolt_protocol_traits::claims")]
pub struct RouterShortLaneInputClaims<C> {
    #[opening(Az, from = SpartanOuter)]
    pub az: C,
    #[opening(Bz, from = SpartanOuter)]
    pub bz: C,
    #[opening(Cz, from = SpartanOuter)]
    pub cz: C,
}
/// The lane coefficients `c.LaneA`, `c.LaneB`, drawn before the input claim.
#[derive(Clone, Debug, PartialEq, Eq, SumcheckChallenges)]
#[cfg_attr(feature = "allocative", derive(allocative::Allocative))]
#[protocol(ids = crate::ids)]
#[claims(crate = "jolt_protocol_traits::claims")]
pub struct RouterShortChallenges<F> {
    #[challenge(RouterShortChallenge::LaneA)]
    pub lane_a: F,
    #[challenge(RouterShortChallenge::LaneB)]
    pub lane_b: F,
}
/// Input `c.LaneA·az + c.LaneB·bz + cz + ControlOne`; the summand is the sum of five
/// idle-weighted contractions of the lane route tensors.
#[derive(Clone)]
pub struct RouterShortLaneSymbolic;
impl SymbolicSumcheck for RouterShortLaneSymbolic {
    type RelationId = RelationId;
    type OpeningId = OpeningId;
    type DerivedId = DerivedId;
    type ChallengeId = ChallengeId;
    type Shape = ();
    type Challenges<F> = RouterShortChallenges<F>;
    type Inputs<C> = RouterShortLaneInputClaims<C>;
    type Outputs<C> = RouterShortOutputClaims<C>;
    fn new((): ()) -> Self {
        Self
    }
    fn id() -> RelationId {
        RelationId::RouterShort
    }
    fn rounds(&self) -> usize {
        SHORT_VARIABLES
    }
    fn degree(&self) -> usize {
        2
    }
    fn input_expression<F: Ring>(&self) -> FamilyExpr<F> {
        let outer = |polynomial| {
            opening(OpeningId::virtual_polynomial(
                polynomial,
                RelationId::SpartanOuter,
            ))
        };
        challenge(ChallengeId::RouterShort(RouterShortChallenge::LaneA))
            * outer(VirtualPolynomial::Az)
            + challenge(ChallengeId::RouterShort(RouterShortChallenge::LaneB))
                * outer(VirtualPolynomial::Bz)
            + outer(VirtualPolynomial::Cz)
            + derived(DerivedId::RouterShort(RouterShortDerived::ControlOne))
    }
    fn output_expression<F: Ring>(&self) -> FamilyExpr<F> {
        ROUTERS
            .into_iter()
            .map(|r: Router| {
                derived(DerivedId::RouterShort(RouterShortDerived::RouteWeight(r)))
                    * opening(OpeningId::virtual_polynomial(
                        VirtualPolynomial::RouterFold(r),
                        RelationId::RouterShort,
                    ))
            })
            .fold(Expr::zero(), |sum, term| sum + term)
    }
}
