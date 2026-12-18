//! The claims one level hands to the next (the opening in
//! `docs/book/src/02-commitment.md`): the query claims batched by
//! powers of `λ_i`, and the univariate samples of the next message batched by
//! powers of a separate `γ_i`.

use super::{
    challenge::ClaimCoefficients,
    code::QueryWeights,
    error::{try_vec, WhirError, WhirPart},
    field::OpeningElement,
    sample::sample_weight,
};
use jolt_field::Zero;

pub(super) struct ClaimBatch {
    pub(super) offset: usize,
    pub(super) c: usize,
    pub(super) positions: Vec<usize>,
    pub(super) values: Vec<OpeningElement>,
    /// Univariate samples `(z, ĝ(z))` of the next level's message.
    pub(super) samples: Vec<(OpeningElement, OpeningElement)>,
}

impl ClaimBatch {
    /// `Σ_j λ^j·c_{x_j}` over the queries, plus `Σ_s γ^s·y_s` over the
    /// univariate samples.
    pub(super) fn combination(
        &self,
        lambda: OpeningElement,
        gamma: OpeningElement,
    ) -> OpeningElement {
        ClaimCoefficients::weighted_sum(lambda, self.values.iter().copied())
            + ClaimCoefficients::weighted_sum(gamma, self.samples.iter().map(|(_, value)| *value))
    }

    pub(super) fn weight(
        &self,
        lambda: OpeningElement,
        gamma: OpeningElement,
        q: &[OpeningElement],
    ) -> Result<OpeningElement, WhirError> {
        // A point of the wrong length gives zero query weights; scheduled
        // levels never produce one.
        let queries = QueryWeights::new(q).filter(|_| q.len() == self.c);
        let mut samples = try_vec(WhirPart::LaneValues, self.samples.len())?;
        for &(z, _) in &self.samples {
            samples.push(
                sample_weight(z, q)
                    .filter(|_| q.len() == self.c)
                    .ok_or(WhirError::ClosingIdentityMismatch)?,
            );
        }
        let terms = self.positions.iter().map(|&x| {
            queries
                .as_ref()
                .map_or_else(OpeningElement::zero, |queries| queries.at(x as u32))
        });
        Ok(ClaimCoefficients::weighted_sum(lambda, terms)
            + ClaimCoefficients::weighted_sum(gamma, samples.into_iter()))
    }
}
