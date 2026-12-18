use super::aos::{dense_sources_tail, AdditiveStorage, ConstantTail, SelectorColumns};
use super::attached::{AttachmentSums, DeferredTileStreamer};
use super::{
    router_error, CycleAttachments, CycleTables, DenseRoundPlan, RoutersCycleCore, SourceLayout,
    ZERO,
};
use crate::error::BinaryJoltKernelError;
use crate::par::CycleChunks;
use crate::router::lift::{
    BoundLifts, CycleLiftScratch, DeferredCycleLift, DeferredExtras, SparseTileCursors, TILE,
};
use crate::router::shape::{RouterError, RouterShape};
use crate::source::OptionalGroup;
use jolt_field::F128;
use jolt_sumcheck::SumcheckError;
use rayon::prelude::*;

pub(super) enum CycleSources {
    Dense(Vec<Vec<F128>>),
    Deferred(Box<DeferredSources>),
}

pub(super) struct DeferredSources {
    lift: DeferredCycleLift,
    bound: Vec<F128>,
    lifts: BoundLifts,
    /// Variant includes all committed digits. Retain its lifted values across
    /// the first two binds so each cycle's digits are decoded only once.
    cached_shape: Option<(usize, Vec<F128>)>,
}

pub(super) struct SourcePreview {
    scratch: CycleLiftScratch,
    pub(super) banks: Vec<Vec<F128>>,
    /// The rows an attachment term reads; only tiles holding one evaluate the
    /// extras.
    pub(super) live: Vec<bool>,
}

impl RoutersCycleCore {
    /// Computes early CPU rounds directly from packed source tiles. Allocates
    /// the persistent source tables once the first two variables have bound.
    pub fn new_deferred(
        group: OptionalGroup,
        shapes: &[RouterShape],
        r_cycle: &[F128],
        x: &[F128],
        lift: DeferredCycleLift,
    ) -> Result<Self, RouterError> {
        let lifts = lift.bound_lifts(&[]);
        let sources = CycleSources::Deferred(Box::new(DeferredSources {
            lift,
            bound: Vec::with_capacity(2),
            lifts,
            cached_shape: None,
        }));
        Self::new_with_sources(group, shapes, r_cycle, x, sources)
    }
}

impl CycleSources {
    pub(super) fn deferred_extras(&self) -> usize {
        match self {
            Self::Dense(_) => 0,
            Self::Deferred(sources) => sources.lift.extras,
        }
    }

    pub(super) fn validate(&self, shapes: usize, cycles: usize) -> Result<(), RouterError> {
        let actual = match self {
            Self::Dense(tables) => tables.len(),
            Self::Deferred(sources) => sources.lift.shapes,
        };
        if actual != shapes {
            return Err(RouterError::TableLength {
                table: "router source tables",
                expected: shapes,
                actual,
            });
        }

        let bad_length = match self {
            Self::Dense(tables) => tables.iter().map(Vec::len).find(|&n| n != cycles),
            Self::Deferred(sources) => {
                (sources.lift.cycles != cycles).then_some(sources.lift.cycles)
            }
        };
        if let Some(actual) = bad_length {
            return Err(RouterError::TableLength {
                table: "router source",
                expected: cycles,
                actual,
            });
        }
        Ok(())
    }

    pub(super) fn take_dense(&mut self) -> Result<Vec<Vec<F128>>, SumcheckError<F128>> {
        match self {
            Self::Dense(tables) => Ok(std::mem::take(tables)),
            Self::Deferred(_) => Err(router_error(RouterError::GroupFinalTransition)),
        }
    }

    pub(super) fn tail_info(&self) -> (usize, Option<Vec<F128>>) {
        match self {
            Self::Dense(tables) => dense_sources_tail(tables),
            Self::Deferred(sources) => (
                sources.lift.tail_start(),
                sources.lift.tail_shapes().map(|s| s.to_vec()),
            ),
        }
    }
}

impl DeferredSources {
    pub(super) fn preview(&self, length: usize) -> SourcePreview {
        SourcePreview {
            scratch: self.lift.scratch(),
            banks: (0..self.lift.shapes + self.lift.extras)
                .map(|_| vec![ZERO; length])
                .collect(),
            live: vec![false; length],
        }
    }

    pub(super) fn tile_scratch(&self) -> CycleLiftScratch {
        self.lift.scratch()
    }

    pub(super) fn sparse_cursors(
        &self,
        start_row: usize,
        rows: usize,
    ) -> Option<SparseTileCursors<'_>> {
        let shift = self.bound.len();
        self.lift.sparse_cursors(
            (start_row << shift)..((start_row + rows) << shift),
            &self.bound,
        )
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "tile range, row/extra masks, tile buffers, scratch, and sparse cursors"
    )]
    pub(super) fn fill_tile_masked(
        &self,
        start: usize,
        len: usize,
        row_masks: &[u32; 5],
        extra_mask: u64,
        outputs: &mut [[F128; TILE]],
        scratch: &mut CycleLiftScratch,
        sparse_cursors: Option<&mut SparseTileCursors<'_>>,
    ) {
        let mut masks = *row_masks;
        if let (Some((shape, bank)), &[challenge]) = (&self.cached_shape, self.bound.as_slice()) {
            let tile = &mut outputs[*shape][..2 * len];
            tile.copy_from_slice(&bank[2 * start..2 * (start + len)]);
            F128::fold_adjacent_assign(tile, challenge);
            // The cached values already include this shape's sparse overlays.
            masks[*shape] = 0;
        }
        self.lift.fill_tile_masked(
            start,
            &self.bound,
            &self.lifts,
            len,
            &masks,
            extra_mask,
            outputs,
            scratch,
            sparse_cursors,
        );
    }

    pub(super) fn set_cached_shape(
        &mut self,
        shape: usize,
        mut bank: Vec<F128>,
        tail: Option<&ConstantTail>,
    ) {
        // A boundary pair in the next round may also need one fully constant pair.
        if let Some(tail) = tail {
            bank[tail.start..tail.start.next_multiple_of(4)].fill(tail.sources[shape]);
        }
        self.cached_shape = Some((shape, bank));
    }

    /// Fills the preview from output row `start`, evaluating the extras only in
    /// tiles with a `live` row.
    pub(super) fn fill_preview(&self, start: usize, preview: &mut SourcePreview) {
        let mut outputs: Vec<_> = preview.banks.iter_mut().map(Vec::as_mut_slice).collect();
        let live = Some(preview.live.as_slice());
        self.lift.fill(
            start,
            &self.bound,
            &self.lifts,
            &mut outputs,
            &mut preview.scratch,
            live,
            None,
        );
    }
}

pub(super) fn stream_deferred_extras(
    extras: &DeferredExtras,
    streamer: &mut DeferredTileStreamer<'_>,
    chunk_pair_end: usize,
    scratch: &mut CycleLiftScratch,
    sums: &mut AttachmentSums,
) {
    let block = extras.block();
    let tile_pairs = (TILE / (2 * block)).max(1);
    let mut indices = Vec::new();
    while let Some(start) = streamer.min_next_pair() {
        let end = (start + tile_pairs).min(chunk_pair_end);
        if scratch.extras().len() <= 64 {
            let mask = streamer.active_extras(end);
            if block < TILE {
                extras.fill_tile(2 * start, 2 * (end - start), mask, scratch);
            } else {
                extras.fill_pair(start, mask, scratch);
            }
        } else {
            streamer.active_indices(end, &mut indices);
            extras.fill_indices(2 * start, 2 * (end - start), &indices, scratch);
        }
        streamer.accumulate_tile(start, end, scratch.extras(), sums);
    }
}

impl CycleTables {
    /// Prepares sources and deferred extras for the current round.
    /// Returns `(source_bind, bind_attachments)`: `source_bind` is `Some(r)` when
    /// dense native sources should bind in place during `accumulate`;
    /// `bind_attachments` is `true` when dense attachment sources should bind in
    /// place during `accumulate`.
    pub(super) fn prepare_sources(
        &mut self,
        bind: Option<F128>,
    ) -> Result<(Option<F128>, bool), SumcheckError<F128>> {
        if let CycleSources::Deferred(pending) = &mut self.sources {
            pending.bound.extend(bind);
            // Tiny domains must materialize by their last message, before finish.
            if pending.bound.len() == 2.min(self.log_t - 1) {
                let geometry = CycleChunks::new(self.log_t, pending.bound.len())
                    .map_err(BinaryJoltKernelError::from)?;
                let live_limit = self.const_tail.as_ref().map_or(usize::MAX, |tail| {
                    if bind.is_some() {
                        tail.start.div_ceil(2)
                    } else {
                        tail.start
                    }
                });
                // A general second round may have left the first round's cache untouched.
                let previous_len = 2 * (pending.lift.cycles >> pending.bound.len());
                let previous = pending
                    .cached_shape
                    .take()
                    .filter(|(_, bank)| bank.len() == previous_len)
                    .zip(bind);
                let fuse = pending.lift.extras > 0
                    && self.attachments.as_ref().is_none_or(|att| {
                        att.should_materialize_deferred(pending.bound.len(), self.log_t)
                    });
                let mut sources = pending.lift.materialize_banks(
                    &pending.bound,
                    geometry.chunk_len(),
                    live_limit,
                    fuse,
                    previous,
                );
                // The next round reads pairs in chunks of this round's pair geometry;
                // keeping that stride lets later binds halve each chunk's prefix in
                // place, so the bank compacts once instead of on every bind.
                let pairs = CycleChunks::new(self.log_t, pending.bound.len() + 1)
                    .map_err(BinaryJoltKernelError::from)?
                    .chunk_len();
                let next_layout = SourceLayout::Strided {
                    stride: 2 * pairs,
                    prefix: 2 * pairs,
                };
                if fuse {
                    let banks = sources.split_off(pending.lift.shapes);
                    self.attachments
                        .as_mut()
                        .ok_or_else(|| router_error(RouterError::GroupNotConfigured))?
                        .materialize(banks, next_layout)?;
                }
                let old = std::mem::replace(&mut self.sources, CycleSources::Dense(sources));
                self.source_layout = next_layout;
                if let CycleSources::Deferred(old) = old {
                    if !fuse && old.lift.extras > 0 {
                        self.deferred_extras = Some(DeferredExtras::new(old.lift, old.bound));
                    }
                }
            } else if bind.is_some() {
                pending.lifts = pending.lift.bound_lifts(&pending.bound);
            }
            return Ok((None, false));
        }

        if let Some(mut extras) = self.deferred_extras.take() {
            if let Some(challenge) = bind {
                extras.bind(challenge);
            }
            let should_mat = self
                .attachments
                .as_ref()
                .is_none_or(|att| att.should_materialize_deferred(extras.bound_len(), self.log_t));
            if should_mat {
                let banks = extras.materialize();
                if let Some(attachments) = &mut self.attachments {
                    attachments.materialize(banks, SourceLayout::Dense)?;
                } else {
                    return Err(router_error(RouterError::GroupNotConfigured));
                }
            } else {
                self.deferred_extras = Some(extras);
            }
            return Ok((bind, false));
        }

        let has_dense = self
            .attachments
            .as_ref()
            .is_some_and(CycleAttachments::has_dense);
        Ok((bind, bind.is_some() && has_dense))
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "post-round compaction across native, attachment, selector, and additive banks"
    )]
    pub(super) fn finish_bind_round(
        &mut self,
        round: usize,
        plan: DenseRoundPlan,
        chunk_pairs: usize,
        att_plan: Option<DenseRoundPlan>,
        bind_att: bool,
        aos_plan: Option<DenseRoundPlan>,
        add_plan: Option<DenseRoundPlan>,
    ) -> Result<(), SumcheckError<F128>> {
        let single = CycleChunks::new(self.log_t, round + 2)
            .map_or(true, |next| next.chunk_len() == next.len());
        let plan = match plan.next_layout() {
            SourceLayout::Strided { .. } if single => plan.compact_now(),
            SourceLayout::Strided { .. } | SourceLayout::Dense => plan,
        };
        if let CycleSources::Dense(sources) = &mut self.sources {
            sources
                .par_iter_mut()
                .try_for_each(|source| plan.compact(source).map_err(SumcheckError::backend))?;
        }
        self.source_layout = plan.next_layout();
        let fallback_layout = match self.source_layout {
            SourceLayout::Strided { .. } => SourceLayout::Strided {
                stride: 2 * chunk_pairs,
                prefix: 2 * chunk_pairs,
            },
            SourceLayout::Dense => SourceLayout::Dense,
        };
        if let Some(terms) = &mut self.attachments {
            if let Some(ap) = att_plan {
                if bind_att {
                    terms
                        .compact_with_plan(ap, matches!(self.source_layout, SourceLayout::Dense))?;
                } else {
                    terms.set_dense_layout(fallback_layout);
                }
            }
        }
        if let SelectorColumns::Aos(aos) = &mut self.columns {
            if let Some(aplan) = aos_plan {
                aos.compact_with_plan(aplan, single)?;
            } else {
                aos.layout = fallback_layout;
            }
        }
        if let Some(additive) = &mut self.additive {
            if additive.active {
                if let Some(aplan) = add_plan {
                    additive.column.compact_with_plan(aplan, single)?;
                } else if let AdditiveStorage::Dense { layout, .. } = &mut additive.column {
                    *layout = fallback_layout;
                }
            }
        }
        if let Some(tail) = &mut self.const_tail {
            tail.start = tail.start.div_ceil(2);
        }
        Ok(())
    }
}
