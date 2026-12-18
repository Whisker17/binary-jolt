//! Symbolic one-lane outer zero-check.

use crate::ids::{
    ChallengeId, DerivedId, FamilyExpr, OpeningId, OuterDerived, RelationId, VirtualPolynomial,
};
use jolt_field::{JoltField, Ring};
use jolt_protocol_traits::claims::{InputClaims, NoChallenges, OutputClaims};
use jolt_protocol_traits::expr::{derived, opening, Expr, SymbolicSumcheck};
use serde::{Deserialize, Serialize};
use std::marker::PhantomData;

/// Empty consumed cells for the outer zero-check. The claim derive requires
/// an opening field, so this marker implements the empty resolver directly.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct SpartanOuterInputClaims<C>(PhantomData<C>);
impl<F: JoltField> InputClaims<F, OpeningId> for SpartanOuterInputClaims<F> {
    fn canonical_order(&self) -> Vec<OpeningId> {
        Vec::new()
    }
    fn resolve_input(&self, _id: &OpeningId) -> Option<F> {
        None
    }
}

/// The three lane evaluations `A`, `B′`, `C″` at the outer point `ρ_1 ++ r_1`.
#[derive(Clone, Debug, PartialEq, Eq, OutputClaims, Serialize, Deserialize)]
#[cfg_attr(feature = "allocative", derive(allocative::Allocative))]
#[protocol(ids = crate::ids)]
#[claims(crate = "jolt_protocol_traits::claims")]
#[relation(SpartanOuter)]
pub struct SpartanOuterOutputClaims<C> {
    #[opening(Az)]
    pub az: C,
    #[opening(Bz)]
    pub bz: C,
    #[opening(Cz)]
    pub cz: C,
}

/// The summand is `eq(tau, (i, j))·(A[i, j]·B′[i, j] + C″[i, j])`.
#[derive(Clone)]
pub struct SpartanOuterSymbolic {
    rounds: usize,
}
impl SymbolicSumcheck for SpartanOuterSymbolic {
    type RelationId = RelationId;
    type OpeningId = OpeningId;
    type DerivedId = DerivedId;
    type ChallengeId = ChallengeId;
    type Shape = usize;
    type Challenges<F> = NoChallenges<F>;
    type Inputs<C> = SpartanOuterInputClaims<C>;
    type Outputs<C> = SpartanOuterOutputClaims<C>;
    fn new(rounds: usize) -> Self {
        Self { rounds }
    }
    fn id() -> RelationId {
        RelationId::SpartanOuter
    }
    fn rounds(&self) -> usize {
        self.rounds
    }
    fn degree(&self) -> usize {
        3
    }
    fn input_expression<F: Ring>(&self) -> FamilyExpr<F> {
        Expr::zero()
    }
    fn output_expression<F: Ring>(&self) -> FamilyExpr<F> {
        let weight = derived(DerivedId::SpartanOuter(OuterDerived::EqTau));
        let lane = |polynomial| {
            opening(OpeningId::virtual_polynomial(
                polynomial,
                RelationId::SpartanOuter,
            ))
        };
        weight.clone() * lane(VirtualPolynomial::Az) * lane(VirtualPolynomial::Bz)
            + weight * lane(VirtualPolynomial::Cz)
    }
}
