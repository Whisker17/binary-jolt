//! The committed program image's initial-RAM evaluation.

use crate::ids::{
    ChallengeId, DerivedId, FamilyExpr, ImageInitDerived, OpeningId, PolynomialId, RelationId,
    StaticPolynomial, VirtualPolynomial,
};
use jolt_field::{JoltField, Ring};
use jolt_protocol_traits::claims::{InputClaims, MissingOpeningValue, NoChallenges, OutputClaims};
use jolt_protocol_traits::expr::{opening, Expr, Source, SymbolicSumcheck, Term};
use serde::{Deserialize, Serialize};

#[derive(Clone, Debug, Default, PartialEq, Eq, InputClaims)]
#[protocol(ids = crate::ids)]
#[claims(crate = "jolt_protocol_traits::claims")]
pub struct ImageInitEvalInputClaims<C> {
    #[opening(RamInitialImage, from = ImageInitEval)]
    pub ram_initial_image: C,
}

/// As opening points, `columns` holds one point, which every column shares.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "allocative", derive(allocative::Allocative))]
pub struct ImageInitEvalOutputClaims<C> {
    pub columns: Vec<C>,
}

impl<F: JoltField> OutputClaims<F, OpeningId> for ImageInitEvalOutputClaims<F> {
    fn canonical_order(&self) -> Vec<OpeningId> {
        (0..self.columns.len())
            .map(|lane| {
                OpeningId::static_polynomial(
                    StaticPolynomial::ImageColumn(lane),
                    RelationId::ImageInitEval,
                )
            })
            .collect()
    }

    fn resolve_output(&self, id: &OpeningId) -> Option<F> {
        if id.relation != RelationId::ImageInitEval {
            return None;
        }
        if let PolynomialId::Static(StaticPolynomial::ImageColumn(lane)) = id.polynomial {
            self.columns.get(lane).copied()
        } else {
            None
        }
    }

    fn from_opening_values(
        mut resolve: impl FnMut(&OpeningId) -> Option<F>,
    ) -> Result<Self, MissingOpeningValue<OpeningId>> {
        let columns = (0..256)
            .map(|lane| {
                let id = OpeningId::static_polynomial(
                    StaticPolynomial::ImageColumn(lane),
                    RelationId::ImageInitEval,
                );
                resolve(&id).ok_or(MissingOpeningValue { id })
            })
            .collect::<Result<_, _>>()?;
        Ok(Self { columns })
    }
}

#[derive(Clone)]
pub struct ImageInitEvalSymbolic {
    rounds: usize,
}

impl SymbolicSumcheck for ImageInitEvalSymbolic {
    type RelationId = RelationId;
    type OpeningId = OpeningId;
    type DerivedId = DerivedId;
    type ChallengeId = ChallengeId;
    type Shape = usize;
    type Challenges<F> = NoChallenges<F>;
    type Inputs<C> = ImageInitEvalInputClaims<C>;
    type Outputs<C> = ImageInitEvalOutputClaims<C>;

    fn new(rounds: usize) -> Self {
        Self { rounds }
    }
    fn id() -> RelationId {
        RelationId::ImageInitEval
    }
    fn rounds(&self) -> usize {
        self.rounds
    }
    fn degree(&self) -> usize {
        2
    }
    fn input_expression<F: Ring>(&self) -> FamilyExpr<F> {
        opening(OpeningId::virtual_polynomial(
            VirtualPolynomial::RamInitialImage,
            Self::id(),
        ))
    }
    /// `ShiftEq · Σ_lane WordWeight(lane) · ImageColumn(lane)`, written out as its 256
    /// monomials so that building it allocates one factor list per lane.
    fn output_expression<F: Ring>(&self) -> FamilyExpr<F> {
        let terms = (0..256)
            .map(|lane| Term {
                coefficient: F::one(),
                factors: vec![
                    Source::Derived(DerivedId::ImageInitEval(ImageInitDerived::ShiftEq)),
                    Source::Derived(DerivedId::ImageInitEval(ImageInitDerived::WordWeight(lane))),
                    Source::Opening(OpeningId::static_polynomial(
                        StaticPolynomial::ImageColumn(lane),
                        Self::id(),
                    )),
                ],
            })
            .collect();
        Expr { terms }
    }
}
