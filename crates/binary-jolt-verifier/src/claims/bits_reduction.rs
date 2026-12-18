//! Symbolic reduction of five committed functionals, `IncLink` when a family owns
//! `inc_link`, and the BitZ and straddle column claims, to the layout-width
//! cycle-column values.

use jolt_field::{JoltField, Ring};
use jolt_protocol_traits::claims::{
    ChallengeDrawError, InputClaims, MissingOpeningValue, OutputClaims, SumcheckChallenges,
};
use jolt_protocol_traits::expr::{
    challenge, derived, opening, Expr, Source, SymbolicSumcheck, Term,
};
use serde::{Deserialize, Serialize};

use crate::ids::{
    BitsReductionChallenge, BitsReductionDerived, ChallengeId, CommittedPolynomial, DerivedId,
    FamilyExpr, OpeningId, PolynomialId, RelationId,
};

#[derive(Clone, Debug, Default, PartialEq, Eq, InputClaims)]
#[protocol(ids = crate::ids)]
#[claims(crate = "jolt_protocol_traits::claims")]
pub struct BitsReductionInputClaims<C> {
    #[opening(committed = VariantBits, from = RouterCycleVariant)]
    pub variant_bits: C,
    #[opening(committed = PosRa0, from = RouterCycleShift)]
    pub pos_ra_0: C,
    #[opening(committed = PosRa1, from = RouterCycleShift)]
    pub pos_ra_1: C,
    #[opening(committed = ShouldBranch, from = RouterCycleBranch)]
    pub should_branch: C,
    #[opening(committed = Inc, from = RegistersValEvaluation)]
    pub inc: C,
    /// The links' shared `Inc(r_bit, r_3)`, which the GF, CL and Keccak link
    /// outputs supply.
    #[opening(committed = Inc, from = LinkCycleInc)]
    pub inc_link: Option<C>,
    /// `Σ_c γ_c Bits[c](r_3)` over the BitZ bridge's column reads.
    #[opening(committed = BridgeColumns, from = BitzBridge)]
    pub bridge: Option<C>,
}

/// As opening values, `columns[c]` is the claim on transmitted column `c`; as opening points,
/// `columns` holds one point, which every column shares.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "allocative", derive(allocative::Allocative))]
pub struct BitsReductionOutputClaims<C> {
    pub columns: Vec<C>,
}
/// The opening of transmitted column `column`, produced by this relation.
fn column_opening(column: usize) -> OpeningId {
    OpeningId::committed(
        CommittedPolynomial::Column(column),
        RelationId::BitsReduction,
    )
}
/// Resolves a column opening by its index, so evaluating the output costs one lookup per column.
impl<F: JoltField> OutputClaims<F, OpeningId> for BitsReductionOutputClaims<F> {
    fn opening_values(&self) -> Vec<F> {
        self.columns.clone()
    }
    fn canonical_order(&self) -> Vec<OpeningId> {
        (0..self.columns.len()).map(column_opening).collect()
    }
    fn resolve_output(&self, id: &OpeningId) -> Option<F> {
        if id.relation != RelationId::BitsReduction {
            return None;
        }
        if let PolynomialId::Committed(CommittedPolynomial::Column(column)) = id.polynomial {
            self.columns.get(column).copied()
        } else {
            None
        }
    }
    fn from_opening_values(
        mut resolve: impl FnMut(&OpeningId) -> Option<F>,
    ) -> Result<Self, MissingOpeningValue<OpeningId>> {
        let columns = (0..)
            .map_while(|column| resolve(&column_opening(column)))
            .collect();
        Ok(Self { columns })
    }
}

/// A claimed functional `Σ_c w_c Bits[c](r_3)` with sparse column support.
#[derive(Clone, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "allocative", derive(allocative::Allocative))]
pub struct BitsColumnClaim<F> {
    pub support: Vec<(usize, F)>,
    pub value: F,
}

#[derive(Clone, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "allocative", derive(allocative::Allocative))]
pub struct BitsReductionChallenges<F> {
    pub variant_bits: F,
    pub pos_ra_0: F,
    pub pos_ra_1: F,
    pub should_branch: F,
    pub inc: F,
    /// `c.IncLink`, drawn after `c.Inc` only when the direct link owns `inc_link`.
    pub inc_link: Option<F>,
    /// `c.Bridge`, drawn only when a BitZ bridge reads columns.
    pub bridge: Option<F>,
    pub straddle: Option<BitsColumnClaim<F>>,
}

impl<F: JoltField> SumcheckChallenges<F, ChallengeId> for BitsReductionChallenges<F> {
    /// Takes five scalars, then `c.IncLink` if a sixth is supplied; the
    /// relation's draw supplies it only when linked, and sets `c.Bridge` itself.
    fn from_transcript_values<I: Iterator<Item = F>>(
        mut values: I,
    ) -> Result<Self, ChallengeDrawError> {
        let mut populated = 0;
        let mut next = || {
            let value = values.next().ok_or(ChallengeDrawError::StreamExhausted {
                required: 5,
                populated,
            })?;
            populated += 1;
            Ok::<F, ChallengeDrawError>(value)
        };
        let [variant_bits, pos_ra_0, pos_ra_1, should_branch, inc] =
            [next()?, next()?, next()?, next()?, next()?];
        Ok(Self {
            variant_bits,
            pos_ra_0,
            pos_ra_1,
            should_branch,
            inc,
            inc_link: values.next(),
            bridge: None,
            straddle: None,
        })
    }
    #[expect(
        clippy::wildcard_enum_match_arm,
        reason = "foreign challenge ids are not carried"
    )]
    fn resolve_challenge(&self, id: &ChallengeId) -> Option<F> {
        match id {
            ChallengeId::BitsReduction(challenge) => match challenge {
                BitsReductionChallenge::VariantBits => Some(self.variant_bits),
                BitsReductionChallenge::PosRa0 => Some(self.pos_ra_0),
                BitsReductionChallenge::PosRa1 => Some(self.pos_ra_1),
                BitsReductionChallenge::ShouldBranch => Some(self.should_branch),
                BitsReductionChallenge::Inc => Some(self.inc),
                BitsReductionChallenge::IncLink => self.inc_link,
                BitsReductionChallenge::Bridge => self.bridge,
            },
            _ => None,
        }
    }
}

/// The summand is `Σ_y (Σ_u c_u l_u(y) eq(t_u,j)) Bits[y,j]`.
#[derive(Clone)]
pub struct BitsReductionSymbolic {
    rounds: usize,
    pub(crate) columns: usize,
    /// Whether the input carries `c.IncLink · inc_link`.
    pub(crate) linked: bool,
    /// Whether the input carries `c.Bridge · bridge`.
    pub(crate) bridged: bool,
    pub(crate) straddled: bool,
}

impl SymbolicSumcheck for BitsReductionSymbolic {
    type RelationId = RelationId;
    type OpeningId = OpeningId;
    type DerivedId = DerivedId;
    type ChallengeId = ChallengeId;
    type Shape = (usize, usize);
    type Challenges<F> = BitsReductionChallenges<F>;
    type Inputs<C> = BitsReductionInputClaims<C>;
    type Outputs<C> = BitsReductionOutputClaims<C>;

    fn new((rounds, columns): Self::Shape) -> Self {
        Self {
            rounds,
            columns,
            linked: false,
            bridged: false,
            straddled: false,
        }
    }
    fn id() -> RelationId {
        RelationId::BitsReduction
    }
    fn rounds(&self) -> usize {
        self.rounds
    }
    fn degree(&self) -> usize {
        2
    }
    fn input_expression<F: Ring>(&self) -> FamilyExpr<F> {
        let cells = [
            (
                BitsReductionChallenge::VariantBits,
                CommittedPolynomial::VariantBits,
                RelationId::RouterCycleVariant,
            ),
            (
                BitsReductionChallenge::PosRa0,
                CommittedPolynomial::PosRa0,
                RelationId::RouterCycleShift,
            ),
            (
                BitsReductionChallenge::PosRa1,
                CommittedPolynomial::PosRa1,
                RelationId::RouterCycleShift,
            ),
            (
                BitsReductionChallenge::ShouldBranch,
                CommittedPolynomial::ShouldBranch,
                RelationId::RouterCycleBranch,
            ),
            (
                BitsReductionChallenge::Inc,
                CommittedPolynomial::Inc,
                RelationId::RegistersValEvaluation,
            ),
        ];
        let mut linear: FamilyExpr<F> = cells
            .into_iter()
            .map(|(coefficient, polynomial, source)| {
                challenge(ChallengeId::BitsReduction(coefficient))
                    * opening(OpeningId::committed(polynomial, source))
            })
            .fold(Expr::zero(), |sum, term| sum + term);
        if self.linked {
            linear = linear
                + challenge(ChallengeId::BitsReduction(BitsReductionChallenge::IncLink))
                    * opening(OpeningId::committed(
                        CommittedPolynomial::Inc,
                        RelationId::LinkCycleInc,
                    ));
        }
        if self.bridged {
            linear = linear
                + challenge(ChallengeId::BitsReduction(BitsReductionChallenge::Bridge))
                    * opening(OpeningId::committed(
                        CommittedPolynomial::BridgeColumns,
                        RelationId::BitzBridge,
                    ));
        }
        if self.straddled {
            linear = linear
                + derived(DerivedId::BitsReduction(
                    BitsReductionDerived::StraddleColumns,
                ));
        }
        linear
            + challenge(ChallengeId::BitsReduction(BitsReductionChallenge::PosRa0))
                * derived(DerivedId::BitsReduction(BitsReductionDerived::PosZero(0)))
            + challenge(ChallengeId::BitsReduction(BitsReductionChallenge::PosRa1))
                * derived(DerivedId::BitsReduction(BitsReductionDerived::PosZero(1)))
    }
    /// `Σ_y ColumnWeight(y) · Column(y)`, one monomial per column.
    fn output_expression<F: Ring>(&self) -> FamilyExpr<F> {
        let terms = (0..self.columns)
            .map(|column| Term {
                coefficient: F::one(),
                factors: vec![
                    Source::Derived(DerivedId::BitsReduction(
                        BitsReductionDerived::ColumnWeight(column),
                    )),
                    Source::Opening(column_opening(column)),
                ],
            })
            .collect();
        Expr { terms }
    }
}
