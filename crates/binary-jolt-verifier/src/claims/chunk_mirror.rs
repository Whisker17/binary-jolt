//! Symbolic mirror one-hot test of the trace chunks at the terminal cycle point.
use crate::ids::{
    ChallengeId, ChunkMirrorDerived, DerivedId, FamilyExpr, OpeningId, RelationId,
    VirtualPolynomial,
};
use jolt_field::{JoltField, Ring};
use jolt_protocol_traits::claims::{
    ChallengeDrawError, InputClaims, OutputClaims, SumcheckChallenges,
};
use jolt_protocol_traits::expr::{derived, opening, Expr, SymbolicSumcheck};
use serde::{Deserialize, Serialize};
use std::marker::PhantomData;

/// `ChunkMirror` consumes no opening: its input claim is the public `D.MirrorInput`.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct ChunkMirrorInputClaims<C>(PhantomData<C>);

impl<F: JoltField> InputClaims<F, OpeningId> for ChunkMirrorInputClaims<F> {
    fn canonical_order(&self) -> Vec<OpeningId> {
        Vec::new()
    }
    fn resolve_input(&self, _id: &OpeningId) -> Option<F> {
        None
    }
}

/// `MirrorChunk(c) = Chunk_c(a_c, r_6)` and `MirrorFlip(c) = Chunk_c(1 + a_c, r_6)`
/// in `Layout::certified_chunks()` order; both are projections of the column vector.
#[derive(Clone, Debug, PartialEq, Eq, OutputClaims, Serialize, Deserialize)]
#[cfg_attr(feature = "allocative", derive(allocative::Allocative))]
#[protocol(ids = crate::ids)]
#[claims(crate = "jolt_protocol_traits::claims")]
#[relation(ChunkMirror)]
pub struct ChunkMirrorOutputClaims<C> {
    #[opening(MirrorChunk)]
    pub chunks: Vec<C>,
    #[opening(MirrorFlip)]
    pub flips: Vec<C>,
}

/// The `N_cert` independent coefficients `μ_c`, in chunk order. They have no
/// challenge id; expressions read them through `D.MirrorWeight(c)`.
#[derive(Clone, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "allocative", derive(allocative::Allocative))]
pub struct ChunkMirrorChallenges<F> {
    pub mu: Vec<F>,
}

impl<F: JoltField> SumcheckChallenges<F, ChallengeId> for ChunkMirrorChallenges<F> {
    /// Takes every supplied scalar; the relation's draw supplies exactly `N_cert`.
    fn from_transcript_values<I: Iterator<Item = F>>(
        values: I,
    ) -> Result<Self, ChallengeDrawError> {
        Ok(Self {
            mu: values.collect(),
        })
    }
    fn resolve_challenge(&self, _id: &ChallengeId) -> Option<F> {
        None
    }
}

/// The summand is `eq(r_3, j) Σ_c μ_c Chunk_c(a_c, j) Chunk_c(1 + a_c, j)`.
#[derive(Clone)]
pub struct ChunkMirrorSymbolic {
    rounds: usize,
    chunks: usize,
}

impl ChunkMirrorSymbolic {
    /// The number of chunks `N_cert`.
    pub fn chunks(&self) -> usize {
        self.chunks
    }
}

impl SymbolicSumcheck for ChunkMirrorSymbolic {
    type RelationId = RelationId;
    type OpeningId = OpeningId;
    type DerivedId = DerivedId;
    type ChallengeId = ChallengeId;
    type Shape = (usize, usize);
    type Challenges<F> = ChunkMirrorChallenges<F>;
    type Inputs<C> = ChunkMirrorInputClaims<C>;
    type Outputs<C> = ChunkMirrorOutputClaims<C>;
    fn new((rounds, chunks): Self::Shape) -> Self {
        Self { rounds, chunks }
    }
    fn id() -> RelationId {
        RelationId::ChunkMirror
    }
    fn rounds(&self) -> usize {
        self.rounds
    }
    fn degree(&self) -> usize {
        3
    }
    fn input_expression<F: Ring>(&self) -> FamilyExpr<F> {
        derived(DerivedId::ChunkMirror(ChunkMirrorDerived::MirrorInput))
    }
    fn output_expression<F: Ring>(&self) -> FamilyExpr<F> {
        let sum = (0..self.chunks)
            .map(|c| {
                derived(DerivedId::ChunkMirror(ChunkMirrorDerived::MirrorWeight(c)))
                    * opening(OpeningId::virtual_polynomial(
                        VirtualPolynomial::MirrorChunk(c),
                        RelationId::ChunkMirror,
                    ))
                    * opening(OpeningId::virtual_polynomial(
                        VirtualPolynomial::MirrorFlip(c),
                        RelationId::ChunkMirror,
                    ))
            })
            .fold(Expr::zero(), |sum, term| sum + term);
        derived(DerivedId::ChunkMirror(ChunkMirrorDerived::EqCycle)) * sum
    }
}
