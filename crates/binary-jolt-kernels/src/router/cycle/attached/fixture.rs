//! A single pairwise group over supplied source tables, for tests that build
//! attachment banks without a router core's deferred sources.

use super::{
    AttachmentGroup, CycleAttachmentChannel, CycleAttachmentError, CycleAttachments, Source,
};
use crate::router::cycle::SparseCycleColumn;
use jolt_field::F128;

/// A source allocation transferred to the native cycle evaluator.
/// Dense sources retain every off-record value; sparse sources require zero
/// Boolean values outside the supplied support.
pub enum CycleSourceColumn {
    Dense(Vec<F128>),
    Sparse(SparseCycleColumn),
}

impl CycleAttachments {
    /// One group pairing source `i` with weight `i`, reporting every source.
    pub fn new(
        sources: Vec<CycleSourceColumn>,
        weights: Vec<SparseCycleColumn>,
        log_t: usize,
    ) -> Result<Self, CycleAttachmentError> {
        if sources.len() != weights.len() {
            return Err(CycleAttachmentError::Count {
                sources: sources.len(),
                weights: weights.len(),
            });
        }
        let group = AttachmentGroup::pairwise(sources.len());
        let sources = (sources.into_iter())
            .map(|source| match source {
                CycleSourceColumn::Dense(values) => Source::Dense(values),
                CycleSourceColumn::Sparse(values) => Source::Sparse(values),
            })
            .collect();
        Self::checked(sources, weights, vec![group], log_t)
    }

    /// The first group's channel, the only one of a [`Self::new`] bank.
    pub fn channel(&self) -> CycleAttachmentChannel {
        self.channels().swap_remove(0)
    }
}
