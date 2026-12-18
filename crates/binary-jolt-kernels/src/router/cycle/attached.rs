use super::sparse::{SparseCycleColumn, SparseCycleError, SparsePairs};
use super::{
    CycleProgress, CycleSources, DenseRoundPlan, RouterError, RoutersCycleCore, SourceLayout,
};
use crate::par::{PartIter, Parts};
use crate::round::recipe;
use crate::round::{bind_pair, BinaryField};
use jolt_field::{Accumulator, F128Accumulator, One, F128};
use jolt_poly::UnivariatePoly;
use jolt_sumcheck::SumcheckError;
use rayon::prelude::*;
use std::sync::{Arc, OnceLock};
use thiserror::Error;
#[cfg(feature = "trace-timing")]
use tracing::Level;

/// Invalid attached source geometry or an unavailable native completion.
#[derive(Clone, Debug, PartialEq, Eq, Error)]
pub enum CycleAttachmentError {
    #[error(transparent)]
    Sparse(#[from] SparseCycleError),
    #[error("attached cycle source count {sources} differs from weight count {weights}")]
    Count { sources: usize, weights: usize },
    #[error("attached cycle column {column} has {actual} entries, expected {expected}")]
    Length {
        column: usize,
        expected: usize,
        actual: usize,
    },
    #[error("attached cycle round {round} has not completed")]
    MissingRound { round: usize },
    #[error("attached cycle endpoints have not completed")]
    MissingEndpoints,
    #[error("attached cycle sources have not been materialized")]
    MissingSources,
    #[error("attached cycle completion was published twice")]
    DuplicateCompletion,
    #[error("attached cycle term or endpoint names column {index} outside its bank")]
    Index { index: usize },
}

enum Source {
    Dense(Vec<F128>),
    Sparse(SparseCycleColumn),
    Deferred(usize),
}

impl Source {
    fn len(&self) -> Option<usize> {
        match self {
            Self::Dense(values) => Some(values.len()),
            Self::Sparse(values) => Some(values.domain_len()),
            Self::Deferred(_) => None,
        }
    }

    /// Each absent source is produced by the accompanying deferred lift, in order.
    fn deferred(sources: Vec<Option<SparseCycleColumn>>) -> Vec<Self> {
        let mut deferred = 0;
        sources
            .into_iter()
            .map(|source| {
                source.map_or_else(
                    || {
                        deferred += 1;
                        Self::Deferred(deferred - 1)
                    },
                    Self::Sparse,
                )
            })
            .collect()
    }
}

/// One term `coefficient · Σ_j W_weight(j) S_source(j)` of a group's sum,
/// with `S = 1` when `source` is `None`.
#[derive(Clone, Copy)]
pub struct AttachmentTerm {
    pub source: Option<usize>,
    pub weight: usize,
    pub coefficient: F128,
}

/// A bound value a group's channel reports once the core finishes.
#[derive(Clone, Copy)]
pub enum AttachmentEndpoint {
    Source(usize),
    Weight(usize),
}

/// One hosted member's sum over the shared source and weight banks, and the
/// endpoints it reads back.
pub struct AttachmentGroup {
    pub terms: Vec<AttachmentTerm>,
    pub endpoints: Vec<AttachmentEndpoint>,
}

impl AttachmentGroup {
    /// Pairs source `i` with weight `i` at unit coefficient for each of
    /// `columns` columns, reporting every source.
    pub fn pairwise(columns: usize) -> Self {
        Self {
            terms: (0..columns)
                .map(|index| AttachmentTerm {
                    source: Some(index),
                    weight: index,
                    coefficient: F128::one(),
                })
                .collect(),
            endpoints: (0..columns).map(AttachmentEndpoint::Source).collect(),
        }
    }
}

struct Completion {
    rounds: Vec<OnceLock<[F128; 2]>>,
    endpoints: OnceLock<Vec<F128>>,
}

/// Read-only completion consumed by a hosted descriptor after native evaluation.
#[derive(Clone)]
pub struct CycleAttachmentChannel(Arc<Completion>);

impl CycleAttachmentChannel {
    fn new(log_t: usize) -> Self {
        Self(Arc::new(Completion {
            rounds: (0..log_t).map(|_| OnceLock::new()).collect(),
            endpoints: OnceLock::new(),
        }))
    }

    /// Recovers the linear coefficient from the hosted member's incoming claim,
    /// as ordinary quadratic sumcheck requires, even for an inconsistent witness.
    pub fn round(
        &self,
        round: usize,
        claim: F128,
    ) -> Result<UnivariatePoly<F128>, CycleAttachmentError> {
        let &[constant, leading] = self
            .0
            .rounds
            .get(round)
            .and_then(OnceLock::get)
            .ok_or(CycleAttachmentError::MissingRound { round })?;
        Ok(UnivariatePoly::new(
            recipe::binary_attachment(&BinaryField, claim, [constant, leading]).to_vec(),
        ))
    }

    pub fn endpoints(&self) -> Result<&[F128], CycleAttachmentError> {
        self.0
            .endpoints
            .get()
            .map(Vec::as_slice)
            .ok_or(CycleAttachmentError::MissingEndpoints)
    }
}

struct Group {
    endpoints: Vec<AttachmentEndpoint>,
    channel: CycleAttachmentChannel,
}

/// A term's weight and coefficient, and the group whose sum it enters.
#[derive(Clone, Copy)]
struct TermUse {
    weight: usize,
    coefficient: F128,
    group: usize,
}

/// Ordinary degree-two sums `Σ_t c_t Σ_j W_t(j) S_t(j)`, one per group,
/// evaluated in native cycle chunks over shared source and weight banks.
/// Each source is stored and folded once, however many terms read it.
/// This object has no transcript, scheduler, or equality polynomial.
pub struct CycleAttachments {
    sources: Vec<Source>,
    weights: Vec<SparseCycleColumn>,
    /// The terms that read each source, in source order.
    uses: Vec<Vec<TermUse>>,
    /// The terms whose source is the constant one.
    constants: Vec<TermUse>,
    groups: Vec<Group>,
    log_t: usize,
    dense_layout: SourceLayout,
}

impl CycleAttachments {
    /// Several groups over shared banks. Each absent source is produced by the
    /// accompanying deferred lift, in source order; supplied sparse sources
    /// keep their ordinary fold schedule. Channels follow group order.
    pub fn grouped(
        sources: Vec<Option<SparseCycleColumn>>,
        weights: Vec<SparseCycleColumn>,
        groups: Vec<AttachmentGroup>,
        log_t: usize,
    ) -> Result<Self, CycleAttachmentError> {
        Self::checked(Source::deferred(sources), weights, groups, log_t)
    }

    fn checked(
        sources: Vec<Source>,
        weights: Vec<SparseCycleColumn>,
        groups: Vec<AttachmentGroup>,
        log_t: usize,
    ) -> Result<Self, CycleAttachmentError> {
        let domain = SparseCycleColumn::new(log_t, Vec::new())?.domain_len();
        for (column, actual) in sources
            .iter()
            .map(Source::len)
            .chain(weights.iter().map(|weight| Some(weight.domain_len())))
            .enumerate()
        {
            if let Some(actual) = actual.filter(|&length| length != domain) {
                return Err(CycleAttachmentError::Length {
                    column,
                    expected: domain,
                    actual,
                });
            }
        }
        let mut uses = vec![Vec::new(); sources.len()];
        let mut constants = Vec::new();
        let mut channels = Vec::with_capacity(groups.len());
        for (index, group) in groups.into_iter().enumerate() {
            for term in &group.terms {
                if term.weight >= weights.len() {
                    return Err(CycleAttachmentError::Index { index: term.weight });
                }
                let entry = TermUse {
                    weight: term.weight,
                    coefficient: term.coefficient,
                    group: index,
                };
                match term.source {
                    Some(source) => uses
                        .get_mut(source)
                        .ok_or(CycleAttachmentError::Index { index: source })?
                        .push(entry),
                    None => constants.push(entry),
                }
            }
            for endpoint in &group.endpoints {
                let (index, bank) = match *endpoint {
                    AttachmentEndpoint::Source(index) => (index, sources.len()),
                    AttachmentEndpoint::Weight(index) => (index, weights.len()),
                };
                if index >= bank {
                    return Err(CycleAttachmentError::Index { index });
                }
            }
            channels.push(Group {
                endpoints: group.endpoints,
                channel: CycleAttachmentChannel::new(log_t),
            });
        }
        Ok(Self {
            sources,
            weights,
            uses,
            constants,
            groups: channels,
            log_t,
            dense_layout: SourceLayout::Dense,
        })
    }

    pub(super) fn has_dense(&self) -> bool {
        self.sources
            .iter()
            .any(|source| matches!(source, Source::Dense(_)))
    }

    // Compaction truncates each bank without reducing its allocation.
    pub(super) fn has_large_banks(&self) -> bool {
        self.sources
            .iter()
            .any(|source| matches!(source, Source::Dense(values) if values.capacity() >= 1 << 24))
    }

    pub(super) fn dense_len(&self) -> Option<usize> {
        self.sources.iter().find_map(|source| match source {
            Source::Dense(values) => Some(values.len()),
            Source::Sparse(_) | Source::Deferred(_) => None,
        })
    }

    pub(super) fn dense_layout(&self) -> SourceLayout {
        self.dense_layout
    }

    pub(super) fn set_dense_layout(&mut self, layout: SourceLayout) {
        self.dense_layout = layout;
    }

    /// Whether deferred sources should materialize now at `bound_len`.
    pub(super) fn should_materialize_deferred(&self, bound_len: usize, log_t: usize) -> bool {
        let deferred = self.deferred_count();
        if deferred == 0 {
            return false;
        }
        let remaining = log_t.saturating_sub(bound_len);
        if remaining <= 21 || bound_len >= 5 {
            return true;
        }
        let cycles = 1_usize << log_t;
        let pair_cycles = 2_usize << bound_len;
        let mut active_cycles = 0_usize;
        for (source, uses) in self.sources.iter().zip(&self.uses) {
            if !matches!(source, Source::Deferred(_)) {
                continue;
            }
            for term in uses {
                let w = &self.weights[term.weight];
                if w.is_dense() {
                    return true;
                }
                active_cycles =
                    active_cycles.saturating_add(w.entry_count().saturating_mul(pair_cycles));
            }
        }
        active_cycles >= deferred.saturating_mul(cycles) / 2
    }

    fn deferred_count(&self) -> usize {
        self.sources
            .iter()
            .filter(|source| matches!(source, Source::Deferred(_)))
            .count()
    }

    pub(super) fn materialize(
        &mut self,
        tables: Vec<Vec<F128>>,
        layout: SourceLayout,
    ) -> Result<(), SumcheckError<F128>> {
        let expected = self.deferred_count();
        if tables.len() != expected {
            return Err(SumcheckError::backend(CycleAttachmentError::Count {
                sources: tables.len(),
                weights: expected,
            }));
        }
        for (source, table) in self
            .sources
            .iter_mut()
            .filter(|source| matches!(source, Source::Deferred(_)))
            .zip(tables)
        {
            *source = Source::Dense(table);
        }
        self.dense_layout = layout;
        Ok(())
    }

    pub fn channels(&self) -> Vec<CycleAttachmentChannel> {
        self.groups
            .iter()
            .map(|group| group.channel.clone())
            .collect()
    }

    pub(crate) fn prepare(&mut self, bind: Option<F128>) -> Result<(), SumcheckError<F128>> {
        if let Some(challenge) = bind {
            self.weights
                .par_iter_mut()
                .try_for_each(|weight| weight.bind(challenge).map_err(SumcheckError::backend))?;
            self.sources
                .par_iter_mut()
                .try_for_each(|source| match source {
                    Source::Sparse(column) => {
                        column.bind(challenge).map_err(SumcheckError::backend)
                    }
                    Source::Dense(_) | Source::Deferred(_) => Ok(()),
                })?;
        }
        Ok(())
    }

    /// This round's pass over the plan's chunks. Each chunk task receives
    /// its slice of every dense source from the pass's own parallel split.
    pub(super) fn round(&mut self, plan: DenseRoundPlan) -> AttachmentRound<'_> {
        #[cfg(feature = "trace-timing")]
        self.trace_round(plan.chunk_pairs());
        let Self {
            sources,
            weights,
            uses,
            constants,
            groups,
            ..
        } = self;
        let mut dense = Vec::new();
        let views = (sources.iter_mut())
            .map(|source| match source {
                Source::Dense(values) => {
                    dense.push(values.as_mut_slice());
                    SourceView::Dense(dense.len() - 1)
                }
                Source::Sparse(column) => SourceView::Sparse(column),
                Source::Deferred(index) => SourceView::Deferred(*index),
            })
            .collect();
        AttachmentRound {
            pass: AttachmentPass {
                sources: views,
                uses,
                constants,
                weights,
                chunk_pairs: plan.chunk_pairs(),
                groups: groups.len(),
            },
            chunks: DenseChunks {
                sources: dense,
                stride: plan.stride(),
                prefix: plan.prefix(),
                chunks: plan.chunks(),
            },
        }
    }

    #[cfg(feature = "trace-timing")]
    fn trace_round(&self, tile_pairs: usize) {
        if !tracing::enabled!(Level::INFO) {
            return;
        }
        let terms = (self.constants.iter().map(|term| (None, term))).chain(
            (self.uses.iter().enumerate())
                .flat_map(|(source, uses)| uses.iter().map(move |term| (Some(source), term))),
        );
        for (column, (source, term)) in terms.enumerate() {
            let weight = &self.weights[term.weight];
            let pairs = weight.domain_len() / 2;
            let round = self.log_t - weight.domain_len().ilog2() as usize;
            let source_dense = source.is_none_or(|source| match &self.sources[source] {
                Source::Dense(_) | Source::Deferred(_) => true,
                Source::Sparse(source) => source.is_dense(),
            });
            let (visited_pairs, active_pairs, occupied_tiles) = weight.tile_activity(tile_pairs);
            tracing::info!(
                name: "router.cycles.attachment_pairs",
                column,
                round,
                pairs,
                visited_pairs,
                active_pairs,
                tile_pairs,
                tiles = pairs.div_ceil(tile_pairs),
                occupied_tiles,
                source_dense,
                weight_dense = weight.is_dense(),
            );
        }
    }

    pub(crate) fn publish_round(
        &self,
        round: usize,
        AttachmentSums(sums): AttachmentSums,
    ) -> Result<(), SumcheckError<F128>> {
        if sums.len() != self.groups.len() {
            return Err(SumcheckError::backend(CycleAttachmentError::Count {
                sources: sums.len(),
                weights: self.groups.len(),
            }));
        }
        for (group, coefficients) in self.groups.iter().zip(sums) {
            group
                .channel
                .0
                .rounds
                .get(round)
                .ok_or_else(|| {
                    SumcheckError::backend(CycleAttachmentError::MissingRound { round })
                })?
                .set(coefficients.map(Accumulator::reduce))
                .map_err(|_| SumcheckError::backend(CycleAttachmentError::DuplicateCompletion))?;
        }
        Ok(())
    }

    pub(super) fn compact_with_plan(
        &mut self,
        plan: DenseRoundPlan,
        compact_now: bool,
    ) -> Result<(), SumcheckError<F128>> {
        let plan = if compact_now {
            plan.compact_now()
        } else {
            plan
        };
        self.sources
            .par_iter_mut()
            .try_for_each(|source| match source {
                Source::Dense(source) => plan.compact(source).map_err(SumcheckError::backend),
                Source::Sparse(_) | Source::Deferred(_) => Ok(()),
            })?;
        self.dense_layout = plan.next_layout();
        Ok(())
    }

    pub(crate) fn finish(&mut self, challenge: F128) -> Result<(), SumcheckError<F128>> {
        self.prepare(Some(challenge))?;
        #[cfg(feature = "trace-timing")]
        self.trace_round(1);
        let sources = self
            .sources
            .iter()
            .map(|source| match source {
                Source::Dense(source) => Ok(bind_pair(source[0], source[1], challenge)),
                Source::Sparse(source) => source.value().map_err(SumcheckError::backend),
                Source::Deferred(_) => {
                    Err(SumcheckError::backend(CycleAttachmentError::MissingSources))
                }
            })
            .collect::<Result<Vec<_>, _>>()?;
        let weights = self
            .weights
            .iter()
            .map(|weight| weight.value().map_err(SumcheckError::backend))
            .collect::<Result<Vec<_>, _>>()?;
        for group in &self.groups {
            let endpoints = group
                .endpoints
                .iter()
                .map(|endpoint| match *endpoint {
                    AttachmentEndpoint::Source(index) => sources[index],
                    AttachmentEndpoint::Weight(index) => weights[index],
                })
                .collect();
            group
                .channel
                .0
                .endpoints
                .set(endpoints)
                .map_err(|_| SumcheckError::backend(CycleAttachmentError::DuplicateCompletion))?;
        }
        self.sources.clear();
        self.weights.clear();
        Ok(())
    }
}

impl RoutersCycleCore {
    /// Adds ordinary source terms before group configuration. Their numerical
    /// work shares the native round pass without changing native messages.
    pub fn with_attachments(mut self, attachments: CycleAttachments) -> Result<Self, RouterError> {
        if self.configuration.is_some()
            || self.tables.attachments.is_some()
            || self.progress != CycleProgress::Round(0)
        {
            return Err(RouterError::GroupAlreadyConfigured);
        }
        if attachments.log_t != self.tables.log_t {
            return Err(RouterError::PointLength {
                expected: self.tables.log_t,
                actual: attachments.log_t,
            });
        }
        let expected = self.tables.sources.deferred_extras();
        if attachments.deferred_count() != expected
            || (matches!(self.tables.sources, CycleSources::Deferred(_))
                && attachments
                    .sources
                    .iter()
                    .any(|source| matches!(source, Source::Dense(_))))
        {
            return Err(RouterError::TableLength {
                table: "deferred attached sources",
                expected,
                actual: attachments.deferred_count(),
            });
        }
        self.tables.attachments = Some(attachments);
        Ok(self)
    }
}

enum SourceView<'a> {
    /// The source's slot among each chunk's dense slices.
    Dense(usize),
    Sparse(&'a SparseCycleColumn),
    Deferred(usize),
}

/// The read-only side of one round's pass, shared by every chunk task.
struct AttachmentPass<'a> {
    sources: Vec<SourceView<'a>>,
    uses: &'a [Vec<TermUse>],
    constants: &'a [TermUse],
    weights: &'a [SparseCycleColumn],
    chunk_pairs: usize,
    groups: usize,
}

/// The dense sources of a round, split at chunk boundaries: chunk `c` of a
/// source is its first `prefix` values from `c · stride`.
#[derive(Default)]
struct DenseChunks<'a> {
    sources: Vec<&'a mut [F128]>,
    stride: usize,
    prefix: usize,
    chunks: usize,
}

impl<'a> Parts for DenseChunks<'a> {
    type Part = Vec<&'a mut [F128]>;

    fn parts(&self) -> usize {
        self.chunks
    }

    fn split(self, mid: usize) -> (Self, Self) {
        let Self {
            sources,
            stride,
            prefix,
            chunks,
        } = self;
        let (left, right) = (sources.into_iter())
            .map(|values| values.split_at_mut((mid * stride).min(values.len())))
            .unzip();
        let half = |sources, chunks| Self {
            sources,
            stride,
            prefix,
            chunks,
        };
        (half(left, mid), half(right, chunks - mid))
    }

    fn part(self) -> Self::Part {
        let prefix = self.prefix;
        (self.sources.into_iter())
            .map(|values| values.split_at_mut(prefix.min(values.len())).0)
            .collect()
    }
}

impl<'a> AttachmentPass<'a> {
    /// `term`'s weighted pairs in chunk `chunk`.
    fn weighted(&self, term: &TermUse, chunk: usize) -> SparsePairs<'a> {
        let start = chunk * self.chunk_pairs;
        self.weights[term.weight].pairs_in(start..start + self.chunk_pairs)
    }
}

/// One round of attached sums: each chunk task binds its dense slices and
/// adds into its worker's group sums.
pub(crate) struct AttachmentRound<'a> {
    pass: AttachmentPass<'a>,
    chunks: DenseChunks<'a>,
}

pub(crate) struct AttachmentTile<'r, 'a> {
    pass: &'r AttachmentPass<'a>,
    dense: Vec<&'a mut [F128]>,
}

/// Each group's `[constant, leading]` partial sums.
pub(crate) struct AttachmentSums(Vec<[F128Accumulator; 2]>);

impl AttachmentSums {
    pub(crate) fn new(groups: usize) -> Self {
        Self(vec![[F128Accumulator::default(); 2]; groups])
    }

    pub(crate) fn merge(mut self, other: Self) -> Self {
        for (sums, other) in self.0.iter_mut().zip(other.0) {
            sums[0].merge(other[0]);
            sums[1].merge(other[1]);
        }
        self
    }
}

impl<'a> AttachmentRound<'a> {
    pub(crate) fn groups(&self) -> usize {
        self.pass.groups
    }

    /// One tile per plan chunk, in chunk order.
    pub(crate) fn tiles(
        &mut self,
    ) -> impl IndexedParallelIterator<Item = AttachmentTile<'_, 'a>> + '_ {
        let pass = &self.pass;
        PartIter(std::mem::take(&mut self.chunks)).map(move |dense| AttachmentTile { pass, dense })
    }
}

mod stream;
use stream::DeferredTermCursor;
pub(crate) use stream::DeferredTileStreamer;

impl<'a> AttachmentTile<'_, 'a> {
    /// Marks both rows of every pair in chunk `chunk` that a deferred source's
    /// term weights: the preview rows this tile reads.
    pub(crate) fn mark_deferred_rows(&self, chunk: usize, rows: &mut [bool]) {
        let start = chunk * self.pass.chunk_pairs;
        for (source, uses) in self.pass.sources.iter().zip(self.pass.uses) {
            if matches!(source, SourceView::Deferred(_)) {
                for term in uses {
                    for (pair, _) in self.pass.weighted(term, chunk) {
                        let row = 2 * (pair - start);
                        rows[row..row + 2].fill(true);
                    }
                }
            }
        }
    }

    /// Accumulates constant and sparse attachment terms for chunk `chunk` and
    /// returns a tile streamer for any deferred attachment terms with live pairs.
    /// Used only in deferred rounds (where no dense attached sources exist).
    pub(crate) fn prepare_tiled_deferred(
        &self,
        chunk: usize,
        AttachmentSums(sums): &mut AttachmentSums,
    ) -> Option<DeferredTileStreamer<'a>> {
        let pass = self.pass;
        let start = chunk * pass.chunk_pairs;
        let pairs = start..start + pass.chunk_pairs;
        for term in pass.constants {
            for (_, weight) in pass.weighted(term, chunk) {
                Self::add(
                    &mut sums[term.group],
                    [F128::one(); 2],
                    weight,
                    term.coefficient,
                );
            }
        }
        let mut cursors = Vec::new();
        for (source, uses) in pass.sources.iter().zip(pass.uses) {
            match *source {
                SourceView::Deferred(extra) => {
                    for &term in uses {
                        let mut cursor = pass.weighted(&term, chunk);
                        if let Some(first) = cursor.next() {
                            cursors.push(DeferredTermCursor {
                                extra,
                                term,
                                cursor,
                                peeked: first,
                            });
                        }
                    }
                }
                SourceView::Sparse(column) => {
                    for term in uses {
                        let mut source = column.pairs_in(pairs.clone());
                        for (pair, weight) in pass.weighted(term, chunk) {
                            Self::add(
                                &mut sums[term.group],
                                source.take_ordered_pair(pair),
                                weight,
                                term.coefficient,
                            );
                        }
                    }
                }
                SourceView::Dense(_) => {
                    debug_assert!(false, "deferred rounds have no dense attachment sources");
                }
            }
        }
        DeferredTileStreamer::new(cursors)
    }

    /// Accumulates chunk `chunk`. Each term walks its own cursors over its
    /// weight and source, found by binary search inside the tile.
    pub(crate) fn accumulate(
        self,
        chunk: usize,
        bind_dense: bool,
        challenge: F128,
        preview: &[Vec<F128>],
        AttachmentSums(sums): &mut AttachmentSums,
    ) {
        let Self { pass, mut dense } = self;
        let start = chunk * pass.chunk_pairs;
        let pairs = start..start + pass.chunk_pairs;
        let weight = |term: &TermUse| pass.weighted(term, chunk);
        for term in pass.constants {
            for (_, weight) in weight(term) {
                Self::add(
                    &mut sums[term.group],
                    [F128::one(); 2],
                    weight,
                    term.coefficient,
                );
            }
        }
        for (source, uses) in pass.sources.iter().zip(pass.uses) {
            match *source {
                SourceView::Dense(slot) => {
                    let values = &mut *dense[slot];
                    // A bound source folds every pair once, whatever its terms;
                    // only weighted pairs contribute, with both source endpoints.
                    if bind_dense {
                        F128::fold_adjacent_assign(values, challenge);
                    }
                    for term in uses {
                        for (pair, weight) in weight(term) {
                            let source =
                                DenseRoundPlan::pair::<false>(values, pair - start, challenge);
                            Self::add(&mut sums[term.group], source, weight, term.coefficient);
                        }
                    }
                }
                SourceView::Deferred(index) => {
                    let values = &preview[index];
                    for term in uses {
                        for (pair, weight) in weight(term) {
                            let row = 2 * (pair - start);
                            Self::add(
                                &mut sums[term.group],
                                [values[row], values[row + 1]],
                                weight,
                                term.coefficient,
                            );
                        }
                    }
                }
                SourceView::Sparse(column) => {
                    for term in uses {
                        let mut source = column.pairs_in(pairs.clone());
                        for (pair, weight) in weight(term) {
                            Self::add(
                                &mut sums[term.group],
                                source.take_ordered_pair(pair),
                                weight,
                                term.coefficient,
                            );
                        }
                    }
                }
            }
        }
    }

    fn add(
        sums: &mut [F128Accumulator; 2],
        [lo, hi]: [F128; 2],
        [w_lo, w_hi]: [F128; 2],
        coefficient: F128,
    ) {
        let constant = recipe::bit_product_constant([lo, hi], [w_lo, w_hi]);
        let leading = recipe::rank_one_leading(&BinaryField, [lo, hi], [w_lo, w_hi]);
        if coefficient == F128::one() {
            sums[0].fmadd(constant.left, constant.right);
            sums[1].fmadd(leading.left, leading.right);
        } else {
            sums[0].fmadd(coefficient * constant.left, constant.right);
            sums[1].fmadd(coefficient * leading.left, leading.right);
        }
    }
}

#[cfg(any(test, feature = "test-utils"))]
mod fixture;
#[cfg(any(test, feature = "test-utils"))]
pub use fixture::CycleSourceColumn;
#[cfg(test)]
mod tests;
