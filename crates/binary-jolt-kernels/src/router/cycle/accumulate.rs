use super::aos::{
    chunk_tail_weight, read_aos_pair, read_dense_additive_pair, read_source_pair, AdditiveStorage,
    ChunkTail, FastLazyGather, SelectorColumns,
};
use super::attached::{AttachmentRound, AttachmentSums};
use super::early::{can_use_early_buckets, EarlyScratch, TileOptRows};
use super::sources::stream_deferred_extras;
use super::{
    additive_terms, router_table_error, CycleSources, CycleTables, DenseRoundPlan, Job, Partial,
    RoundSums, SourceLayout, WeightedRecipe, SHAPES_PER_BATCH, ZERO,
};
use crate::error::BinaryJoltKernelError;
use crate::par::CycleChunks;
use crate::round::eq::eq_round;
use crate::round::{linear_at_nodes, quadratic, quadratic_at_nodes};
use crate::router::lift::TILE;
use jolt_field::{Accumulator, F128Accumulator, F128};
use jolt_sumcheck::SumcheckError;
use jolt_utils::unsafe_allocate_zero_vec;
use rayon::iter::Either;
use rayon::prelude::*;

impl CycleTables {
    #[expect(
        clippy::too_many_arguments,
        reason = "per-round dispatch across source, selector, additive, and attachment bind flags"
    )]
    pub(super) fn accumulate<const BIND: bool, const CACHE: bool>(
        &mut self,
        source_bind: Option<F128>,
        bind: Option<F128>,
        bind_cols: bool,
        bind_add: bool,
        bind_att: bool,
        round: usize,
        weighted: Option<&WeightedRecipe>,
    ) -> Result<(), SumcheckError<F128>> {
        match (self.columns.is_lazy(), weighted.is_some()) {
            (_, true) => self.accumulate_support::<BIND, CACHE, true, true>(
                source_bind,
                bind,
                bind_cols,
                bind_add,
                bind_att,
                round,
                weighted,
            ),
            (true, false) => self.accumulate_support::<BIND, CACHE, true, false>(
                source_bind,
                bind,
                bind_cols,
                bind_add,
                bind_att,
                round,
                weighted,
            ),
            (false, false) => self.accumulate_support::<BIND, CACHE, false, false>(
                source_bind,
                bind,
                bind_cols,
                bind_add,
                bind_att,
                round,
                weighted,
            ),
        }
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "per-round dispatch across source, selector, additive, and attachment bind flags"
    )]
    fn accumulate_support<
        const BIND: bool,
        const CACHE: bool,
        const SKIP: bool,
        const GROUP: bool,
    >(
        &mut self,
        source_bind: Option<F128>,
        bind: Option<F128>,
        bind_cols: bool,
        bind_add: bool,
        bind_att: bool,
        round: usize,
        weighted: Option<&WeightedRecipe>,
    ) -> Result<(), SumcheckError<F128>> {
        if eq_round(&self.eq)?.linear_evals().1 == ZERO {
            self.accumulate_endpoint::<BIND, CACHE, true, SKIP, GROUP>(
                source_bind,
                bind,
                bind_cols,
                bind_add,
                bind_att,
                round,
                weighted,
            )
        } else {
            self.accumulate_endpoint::<BIND, CACHE, false, SKIP, GROUP>(
                source_bind,
                bind,
                bind_cols,
                bind_add,
                bind_att,
                round,
                weighted,
            )
        }
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "per-round accumulation across native, selector, additive, and attachment passes"
    )]
    fn accumulate_endpoint<
        const BIND: bool,
        const CACHE: bool,
        const SINGULAR: bool,
        const SKIP: bool,
        const GROUP: bool,
    >(
        &mut self,
        source_bind: Option<F128>,
        bind: Option<F128>,
        bind_cols: bool,
        bind_add: bool,
        bind_att: bool,
        round: usize,
        weighted: Option<&WeightedRecipe>,
    ) -> Result<(), SumcheckError<F128>> {
        let geometry =
            CycleChunks::new(self.log_t, round + 1).map_err(BinaryJoltKernelError::from)?;
        let pairs = geometry.len();
        let count = self.recipe.columns.len();
        let (storage, layout) = match &self.sources {
            CycleSources::Dense(sources) => (sources[0].len(), self.source_layout),
            CycleSources::Deferred(_) => (2 * pairs, SourceLayout::Dense),
        };
        let plan = DenseRoundPlan::new::<BIND>(storage, pairs, geometry.chunk_len(), layout)
            .map_err(SumcheckError::backend)?;
        let stride = plan.stride();
        let prefix = plan.prefix();
        let chunk_pairs = plan.chunk_pairs();
        let block_len = self.eq.e_in_current_len();
        debug_assert_eq!(chunk_pairs % block_len, 0);
        let chunks = plan.chunks();

        let mut jobs = Vec::with_capacity(count * chunks);
        let deferred = match &mut self.sources {
            CycleSources::Dense(sources) => {
                for (shape, source) in sources.iter_mut().enumerate() {
                    for (chunk, values) in source.chunks_exact_mut(stride).enumerate() {
                        jobs.push(Job {
                            chunk,
                            shape,
                            values: &mut values[..prefix],
                        });
                    }
                }
                None
            }
            CycleSources::Deferred(sources) => {
                for chunk in 0..chunks {
                    for shape in 0..count {
                        jobs.push(Job {
                            chunk,
                            shape,
                            values: &mut [],
                        });
                    }
                }
                Some(&**sources)
            }
        };
        jobs.sort_unstable_by_key(|job| (job.chunk, job.shape));
        let partial_len = count * chunks * 8;
        let partials = &mut self.partials[..partial_len];
        let column_count = self.columns.num_polys();

        let (aos_plan, aos_chunks, lazy_reader, early_branches) = match &mut self.columns {
            SelectorColumns::Lazy(lazy) => {
                let reader = lazy
                    .round_reader(2 * pairs, column_count)
                    .map_err(router_table_error)?;
                let branches = lazy.lazy_branches().ok();
                (
                    None,
                    Either::Right((0..chunks).into_par_iter().map(|_| &mut [][..])),
                    Some(reader),
                    branches,
                )
            }
            SelectorColumns::Aos(aos) => {
                let (aplan, a_stride, a_prefix) = if bind_cols {
                    let aplan = DenseRoundPlan::new::<true>(
                        aos.rows.len(),
                        pairs,
                        geometry.chunk_len(),
                        aos.layout,
                    )
                    .map_err(SumcheckError::backend)?;
                    (Some(aplan), aplan.stride(), aplan.prefix())
                } else {
                    (None, 2 * chunk_pairs, 2 * chunk_pairs)
                };
                (
                    aplan,
                    Either::Left(
                        aos.rows
                            .par_chunks_mut(a_stride)
                            .map(move |slice| &mut slice[..a_prefix]),
                    ),
                    None,
                    None,
                )
            }
        };

        let active_add_shape = self.additive.as_ref().filter(|a| a.active).map(|a| a.shape);
        let empty_f128_slice: fn(usize) -> &'static mut [F128] = |_| &mut [];
        let (add_plan, add_chunks, lazy_add_reader, early_add_branches) = match &mut self.additive {
            Some(additive) if additive.active => match &mut additive.column {
                AdditiveStorage::Lazy(_) => {
                    let reader = additive.column.round_reader(2 * pairs)?;
                    let branches = additive.column.lazy_branches();
                    (
                        None,
                        Either::Right((0..chunks).into_par_iter().map(empty_f128_slice)),
                        Some((additive.shape, reader)),
                        branches.map(|b| (additive.shape, b)),
                    )
                }
                AdditiveStorage::Dense { values, layout } => {
                    let (aplan, a_stride, a_prefix) = if bind_add {
                        let aplan = DenseRoundPlan::new::<true>(
                            values.len(),
                            pairs,
                            geometry.chunk_len(),
                            *layout,
                        )
                        .map_err(SumcheckError::backend)?;
                        (Some(aplan), aplan.stride(), aplan.prefix())
                    } else {
                        (None, 2 * chunk_pairs, 2 * chunk_pairs)
                    };
                    (
                        aplan,
                        Either::Left(
                            values
                                .par_chunks_mut(a_stride)
                                .map(move |slice| &mut slice[..a_prefix]),
                        ),
                        None,
                        None,
                    )
                }
            },
            _ => (
                None,
                Either::Right((0..chunks).into_par_iter().map(empty_f128_slice)),
                None,
                None,
            ),
        };

        let early_width = if GROUP {
            weighted
                .zip(early_branches)
                .filter(|(w, b)| can_use_early_buckets(&w.roles, b, early_add_branches))
                .map_or(0, |(_, b)| b.width())
        } else {
            0
        };
        let fast_lazy = (CACHE && early_width == 0)
            .then(|| early_branches.and_then(FastLazyGather::new))
            .flatten();
        let fast_lazy_ref = fast_lazy.as_ref();

        let recipe = &self.recipe;
        let inner_weights = self.eq.e_in_current();
        let outer_weights = self.eq.e_out_current();
        let e_in_sum: F128 = inner_weights.iter().copied().sum();
        let challenge = source_bind.or(bind).unwrap_or(ZERO);

        let tail_ref = self.const_tail.as_ref();
        let tail_pre = tail_ref.map_or(usize::MAX, |t| t.start);
        let tail_post = if BIND && tail_pre != usize::MAX {
            tail_pre.div_ceil(2)
        } else {
            tail_pre
        };
        let tail_pair = if tail_post != usize::MAX {
            tail_post.div_ceil(2)
        } else {
            usize::MAX
        };
        let tail_sel_row = tail_ref.map_or([ZERO; 8], |t| t.selectors);
        let tail_add_val = tail_ref.and_then(|t| t.additive).unwrap_or(ZERO);

        let def_extras = self.deferred_extras.as_ref();
        let (att_plan, mut attachment_round) = match &mut self.attachments {
            Some(terms) => {
                let ap = if let Some(att_len) = terms.dense_len() {
                    let p = if bind_att {
                        DenseRoundPlan::new::<true>(
                            att_len,
                            pairs,
                            geometry.chunk_len(),
                            terms.dense_layout(),
                        )
                    } else {
                        DenseRoundPlan::new::<false>(
                            att_len,
                            pairs,
                            chunk_pairs,
                            SourceLayout::Dense,
                        )
                    }
                    .map_err(SumcheckError::backend)?;
                    Some(p)
                } else {
                    None
                };
                let round_plan = ap.unwrap_or(plan);
                (ap, Some(terms.round(round_plan)))
            }
            None => (None, None),
        };
        let groups = attachment_round.as_ref().map_or(0, AttachmentRound::groups);
        let attachment_tiles = match &mut attachment_round {
            Some(round) => Either::Left(round.tiles().map(Some)),
            None => Either::Right((0..chunks).into_par_iter().map(|_| None)),
        };

        let tiled_deferred = GROUP && early_width != 0 && deferred.is_some() && count == 5;
        let cache_shape = if tiled_deferred && self.log_t >= 3 {
            weighted.map(|w| w.roles.sources()[0])
        } else {
            None
        };
        let mut cached_bank = cache_shape.map(|_| unsafe_allocate_zero_vec(2 * pairs));
        let cached_chunks = match &mut cached_bank {
            Some(bank) => Either::Left(bank.par_chunks_mut(2 * chunk_pairs)),
            None => Either::Right((0..chunks).into_par_iter().map(empty_f128_slice)),
        };

        let (attachment_sums, total_tail_weight) = jobs
            .par_chunks_mut(count)
            .zip(partials.par_chunks_mut(count * 8))
            .zip(attachment_tiles)
            .zip(aos_chunks)
            .zip(add_chunks)
            .zip(cached_chunks)
            .enumerate()
            .fold(
                || {
                    let preview = (!tiled_deferred)
                        .then(|| deferred.map(|source| source.preview(prefix)))
                        .flatten();
                    let tile_scratch = if tiled_deferred {
                        deferred.map(|source| source.tile_scratch())
                    } else {
                        def_extras.map(|extras| extras.scratch())
                    };
                    let early = (early_width != 0).then(EarlyScratch::boxed);
                    (
                        preview,
                        tile_scratch,
                        early,
                        AttachmentSums::new(groups),
                        ZERO,
                    )
                },
                |(mut scratch, mut tile_scratch, mut early, mut sums, mut tail_weight),
                 (
                    chunk,
                    (((((jobs, partials), attachment), aos_slice), add_slice), variant_slice),
                )| {
                    let chunk_pair_start = chunk * chunk_pairs;
                    let live_pairs = tail_pair.saturating_sub(chunk_pair_start).min(chunk_pairs);
                    let local_tail_pre = if BIND {
                        tail_pre.saturating_sub(4 * chunk_pair_start)
                    } else {
                        tail_post.saturating_sub(2 * chunk_pair_start)
                    };
                    let local_tail_post = tail_post.saturating_sub(2 * chunk_pair_start);

                    if live_pairs < chunk_pairs {
                        tail_weight += chunk_tail_weight(
                            chunk_pair_start,
                            live_pairs,
                            chunk_pairs,
                            block_len,
                            inner_weights,
                            outer_weights,
                            e_in_sum,
                        );
                    }

                    let mut streamer = None;
                    let preview = if tiled_deferred {
                        if let Some(attachment) = attachment {
                            streamer = attachment.prepare_tiled_deferred(chunk, &mut sums);
                        }
                        None
                    } else if let Some(extras) = def_extras {
                        if let Some(attachment) = attachment {
                            if let Some(mut s) = attachment.prepare_tiled_deferred(chunk, &mut sums)
                            {
                                if let Some(lift_scratch) = tile_scratch.as_mut() {
                                    stream_deferred_extras(
                                        extras,
                                        &mut s,
                                        chunk_pair_start + chunk_pairs,
                                        lift_scratch,
                                        &mut sums,
                                    );
                                }
                            }
                        }
                        None
                    } else {
                        let preview = deferred.zip(scratch.as_mut()).map(|(source, preview)| {
                            preview.live.fill(false);
                            let mut any_attached = false;
                            if let Some(attachment) = &attachment {
                                attachment.mark_deferred_rows(chunk, &mut preview.live);
                                any_attached = preview.live.contains(&true);
                            }
                            if live_pairs > 0 || any_attached {
                                source.fill_preview(chunk * prefix, preview);
                            }
                            preview.banks.as_slice()
                        });
                        if let Some(attachment) = attachment {
                            attachment.accumulate(
                                chunk,
                                bind_att,
                                challenge,
                                preview.map_or(&[], |banks| &banks[count..]),
                                &mut sums,
                            );
                        }
                        preview
                    };
                    partials.fill(Partial::default());
                    if live_pairs == 0 && streamer.is_none() {
                        return (scratch, tile_scratch, early, sums, tail_weight);
                    }

                    let chunk_tail = ChunkTail {
                        pre: local_tail_pre,
                        post: local_tail_post,
                        selectors: tail_sel_row,
                        additive: tail_add_val,
                    };
                    let live_blocks = live_pairs.div_ceil(block_len);

                    if GROUP && early_width != 0 {
                        if let (Some(weighted), Some(branches), Some(early_buf)) =
                            (weighted, early_branches, early.as_deref_mut())
                        {
                            let mut stack_totals = [Partial::default(); 5];
                            let mut stack_inner = [Partial::default(); 5];
                            if let (Some(deferred_src), Some(lift_scratch)) =
                                (deferred.filter(|_| tiled_deferred), tile_scratch.as_mut())
                            {
                                let tile_pairs = (TILE / (2 * early_width)).min(block_len);
                                let mut tile_out = [[ZERO; TILE]; 5];
                                let mut opt_rows = TileOptRows::default();
                                let mut sparse_cursors = deferred_src
                                    .sparse_cursors(2 * chunk_pair_start, 2 * live_pairs);
                                let opt = branches.source();
                                let add_shape = early_add_branches.map(|(s, _)| s);
                                for block_idx in 0..live_blocks {
                                    let block = block_idx * block_len;
                                    let block_live = (live_pairs - block).min(block_len);
                                    stack_inner.fill(Partial::default());
                                    for tile_off in (0..block_live).step_by(tile_pairs) {
                                        let cur_pairs = tile_pairs.min(block_live - tile_off);
                                        let tile_pair_start = chunk_pair_start + block + tile_off;
                                        let tile_pair_end = tile_pair_start + cur_pairs;
                                        let mut row_masks = if early_width == 1 {
                                            opt_rows.fill::<1>(
                                                &weighted.roles,
                                                opt,
                                                early_add_branches,
                                                tile_pair_start,
                                                cur_pairs,
                                            )
                                        } else {
                                            opt_rows.fill::<2>(
                                                &weighted.roles,
                                                opt,
                                                early_add_branches,
                                                tile_pair_start,
                                                cur_pairs,
                                            )
                                        };
                                        if let Some(cache_s) = cache_shape {
                                            let tile_rows = 2 * cur_pairs;
                                            row_masks[cache_s] = u32::MAX >> (32 - tile_rows);
                                        }
                                        let extra_mask = streamer
                                            .as_ref()
                                            .map_or(0, |s| s.active_extras(tile_pair_end));
                                        if row_masks == [0; 5] && extra_mask == 0 {
                                            continue;
                                        }
                                        deferred_src.fill_tile_masked(
                                            2 * tile_pair_start,
                                            2 * cur_pairs,
                                            &row_masks,
                                            extra_mask,
                                            &mut tile_out,
                                            lift_scratch,
                                            sparse_cursors.as_mut(),
                                        );
                                        if extra_mask != 0 {
                                            if let Some(s) = streamer.as_mut() {
                                                s.accumulate_tile(
                                                    tile_pair_start,
                                                    tile_pair_end,
                                                    lift_scratch.extras(),
                                                    &mut sums,
                                                );
                                            }
                                        }
                                        if let Some(cache_s) = cache_shape {
                                            let dst_start = 2 * (block + tile_off);
                                            let dst_len = 2 * cur_pairs;
                                            variant_slice[dst_start..dst_start + dst_len]
                                                .copy_from_slice(&tile_out[cache_s][..dst_len]);
                                        }
                                        if row_masks == [0; 5] {
                                            continue;
                                        }
                                        let weights =
                                            &inner_weights[tile_off..tile_off + cur_pairs];
                                        if early_width == 1 {
                                            early_buf.push_tile_cached::<SINGULAR, 1, TILE>(
                                                &weighted.roles,
                                                branches,
                                                add_shape,
                                                &opt_rows,
                                                weights,
                                                &mut tile_out,
                                                &mut stack_inner,
                                            );
                                        } else {
                                            early_buf.push_tile_cached::<SINGULAR, 2, TILE>(
                                                &weighted.roles,
                                                branches,
                                                add_shape,
                                                &opt_rows,
                                                weights,
                                                &mut tile_out,
                                                &mut stack_inner,
                                            );
                                        }
                                    }
                                    early_buf.flush_into_totals::<SINGULAR>(
                                        early_width,
                                        &weighted.roles,
                                        branches,
                                        early_add_branches,
                                        outer_weights[(chunk_pair_start + block) / block_len],
                                        &mut stack_inner,
                                        &mut stack_totals,
                                    );
                                }
                                if let Some(mut s) = streamer {
                                    let chunk_pair_end = chunk_pair_start + chunk_pairs;
                                    while let Some(next_pair) = s.min_next_pair() {
                                        let cur_pairs = tile_pairs.min(chunk_pair_end - next_pair);
                                        let tile_pair_end = next_pair + cur_pairs;
                                        let extra_mask = s.active_extras(tile_pair_end);
                                        deferred_src.fill_tile_masked(
                                            2 * next_pair,
                                            2 * cur_pairs,
                                            &[0; 5],
                                            extra_mask,
                                            &mut tile_out,
                                            lift_scratch,
                                            None,
                                        );
                                        s.accumulate_tile(
                                            next_pair,
                                            tile_pair_end,
                                            lift_scratch.extras(),
                                            &mut sums,
                                        );
                                    }
                                }
                            } else {
                                for block_idx in 0..live_blocks {
                                    let block = block_idx * block_len;
                                    let block_live = (live_pairs - block).min(block_len);
                                    stack_inner.fill(Partial::default());
                                    for (offset, &weight) in
                                        inner_weights[..block_live].iter().enumerate()
                                    {
                                        let local_pair = block + offset;
                                        let pair = chunk_pair_start + local_pair;
                                        let mut raw_sources = [[ZERO; 2]; 5];
                                        for (shape, job) in jobs.iter_mut().enumerate() {
                                            raw_sources[shape] = if let Some(banks) = preview {
                                                let row = 2 * local_pair;
                                                [banks[job.shape][row], banks[job.shape][row + 1]]
                                            } else {
                                                let tv =
                                                    tail_ref.map_or(ZERO, |t| t.sources[job.shape]);
                                                read_source_pair::<BIND>(
                                                    job.values,
                                                    local_pair,
                                                    challenge,
                                                    local_tail_pre,
                                                    tv,
                                                )
                                            };
                                        }
                                        if early_width == 1 {
                                            early_buf.push_pair::<SINGULAR, 1>(
                                                &weighted.roles,
                                                branches,
                                                early_add_branches,
                                                pair,
                                                weight,
                                                &raw_sources,
                                                &mut stack_inner,
                                            );
                                        } else {
                                            early_buf.push_pair::<SINGULAR, 2>(
                                                &weighted.roles,
                                                branches,
                                                early_add_branches,
                                                pair,
                                                weight,
                                                &raw_sources,
                                                &mut stack_inner,
                                            );
                                        }
                                    }
                                    early_buf.flush_into_totals::<SINGULAR>(
                                        early_width,
                                        &weighted.roles,
                                        branches,
                                        early_add_branches,
                                        outer_weights[(chunk_pair_start + block) / block_len],
                                        &mut stack_inner,
                                        &mut stack_totals,
                                    );
                                }
                            }
                            let n = if SINGULAR { 5 } else { 4 };
                            partials[..n].copy_from_slice(&stack_totals[..n]);
                            return (scratch, tile_scratch, early, sums, tail_weight);
                        }
                    }

                    for (batch, ((jobs, partials), recipe)) in jobs
                        .chunks_mut(SHAPES_PER_BATCH)
                        .zip(partials.chunks_mut(SHAPES_PER_BATCH * 8))
                        .zip(&recipe.batches)
                        .enumerate()
                    {
                        let batch_add_shape = active_add_shape.and_then(|shape| {
                            (shape / SHAPES_PER_BATCH == batch).then_some(shape % SHAPES_PER_BATCH)
                        });
                        let mut stack_totals = [[Partial::default(); 5]; SHAPES_PER_BATCH];
                        let mut stack_inner = [[Partial::default(); 5]; SHAPES_PER_BATCH];
                        for block_idx in 0..live_blocks {
                            let block = block_idx * block_len;
                            let block_live = (live_pairs - block).min(block_len);
                            for sums in stack_inner.iter_mut().take(jobs.len()) {
                                sums.fill(Partial::default());
                            }
                            for (offset, &weight) in inner_weights[..block_live].iter().enumerate()
                            {
                                let local_pair = block + offset;
                                let pair = chunk_pair_start + local_pair;
                                let mut cached = [(ZERO, ZERO); 8];
                                if !aos_slice.is_empty() {
                                    // Bind AoS only on batch 0 (<=8 columns covers all shapes in batch 0).
                                    read_aos_pair(
                                        aos_slice,
                                        column_count,
                                        bind_cols && batch == 0,
                                        local_pair,
                                        challenge,
                                        chunk_tail,
                                        &mut cached,
                                    );
                                } else if CACHE {
                                    if let Some(fast) = fast_lazy_ref {
                                        fast.lo_hi_all(pair, &mut cached);
                                    } else if let Some(reader) = &lazy_reader {
                                        reader.lo_hi_all(pair, &mut cached[..column_count]);
                                    }
                                }
                                let sides = |column| {
                                    if CACHE || !aos_slice.is_empty() {
                                        cached[column]
                                    } else if let Some(reader) = &lazy_reader {
                                        reader.lo_hi(column, pair)
                                    } else {
                                        (ZERO, ZERO)
                                    }
                                };
                                let supported = |value| !SKIP || value != (ZERO, ZERO);
                                let factor = |(lo, hi)| [lo, lo + hi];
                                let mut cached_sources = [[ZERO; 2]; SHAPES_PER_BATCH];
                                for (shape, job) in jobs.iter_mut().enumerate() {
                                    let [lo, hi] = if let Some(banks) = preview {
                                        let row = 2 * local_pair;
                                        [banks[job.shape][row], banks[job.shape][row + 1]]
                                    } else {
                                        let tv = tail_ref.map_or(ZERO, |t| t.sources[job.shape]);
                                        read_source_pair::<BIND>(
                                            job.values,
                                            local_pair,
                                            challenge,
                                            local_tail_pre,
                                            tv,
                                        )
                                    };
                                    cached_sources[shape] = [lo, lo + hi];
                                }
                                let source = |shape: usize| cached_sources[shape];
                                let add_flags = batch_add_shape.map(|local_shape| {
                                    let flags = if !add_slice.is_empty() {
                                        read_dense_additive_pair(
                                            add_slice, bind_add, local_pair, challenge, chunk_tail,
                                        )
                                    } else if let Some((_, ref reader)) = lazy_add_reader {
                                        reader.lo_hi(0, pair)
                                    } else {
                                        (ZERO, ZERO)
                                    };
                                    (local_shape, flags)
                                });
                                if GROUP {
                                    if let Some(weighted) = weighted {
                                        let values = weighted
                                            .roles
                                            .nodes_with::<SINGULAR, SKIP>(&cached_sources, &cached);
                                        if values[0] != ZERO {
                                            stack_inner[0][0].0.fmadd(values[0], weight);
                                        }
                                        if values[1] != ZERO {
                                            stack_inner[0][1].0.fmadd(values[1], weight);
                                        }
                                        if values[2] != ZERO {
                                            stack_inner[0][2].0.fmadd(values[2], weight);
                                        }
                                        if values[3] != ZERO {
                                            stack_inner[0][3].0.fmadd(values[3], weight);
                                        }
                                        if SINGULAR && values[4] != ZERO {
                                            stack_inner[0][4].0.fmadd(values[4], weight);
                                        }
                                        if let Some((shape, flags)) = add_flags {
                                            if supported(flags) {
                                                let terms = additive_terms::<SINGULAR>(
                                                    source(shape),
                                                    flags,
                                                    4,
                                                );
                                                if terms[0] != ZERO {
                                                    stack_inner[0][0].0.fmadd(terms[0], weight);
                                                }
                                                if terms[2] != ZERO {
                                                    stack_inner[0][2].0.fmadd(terms[2], weight);
                                                }
                                                if terms[3] != ZERO {
                                                    stack_inner[0][3].0.fmadd(terms[3], weight);
                                                }
                                                if SINGULAR && terms[4] != ZERO {
                                                    stack_inner[0][4].0.fmadd(terms[4], weight);
                                                }
                                            }
                                        }
                                    }
                                } else {
                                    if let Some((shape, flags)) = add_flags {
                                        if supported(flags) {
                                            let terms = additive_terms::<SINGULAR>(
                                                source(shape),
                                                flags,
                                                recipe.degrees[shape],
                                            );
                                            for (sum, value) in
                                                stack_inner[shape].iter_mut().zip(terms)
                                            {
                                                if value != ZERO {
                                                    sum.0.fmadd(value, weight);
                                                }
                                            }
                                        }
                                    }
                                    for member in &recipe.singles {
                                        let right = sides(member.column);
                                        if !supported(right) {
                                            continue;
                                        }
                                        let left = source(member.shape);
                                        let right = factor(right);
                                        let sums = &mut stack_inner[member.shape];
                                        sums[0].0.fmadd(left[0] * right[0], weight);
                                        sums[1].0.fmadd(left[1] * right[1], weight);
                                        if SINGULAR {
                                            sums[4].0.fmadd(
                                                (left[0] + left[1]) * (right[0] + right[1]),
                                                weight,
                                            );
                                        }
                                    }
                                    for member in &recipe.doubles {
                                        let first = sides(member.columns[0]);
                                        let last = sides(member.columns[1]);
                                        if !supported(first) || !supported(last) {
                                            continue;
                                        }
                                        let left = quadratic(source(member.shape), factor(last));
                                        let right = factor(first);
                                        let node =
                                            quadratic_at_nodes(left)[0] * linear_at_nodes(right)[0];
                                        let values = [left[0] * right[0], left[2] * right[1], node];
                                        let sums = &mut stack_inner[member.shape];
                                        for (sum, value) in sums.iter_mut().zip(values) {
                                            if value != ZERO {
                                                sum.0.fmadd(value, weight);
                                            }
                                        }
                                        if SINGULAR {
                                            sums[4].0.fmadd(
                                                (left[0] + left[1] + left[2])
                                                    * (right[0] + right[1]),
                                                weight,
                                            );
                                        }
                                    }
                                    for group in &recipe.triples {
                                        let first = sides(group.columns[0]);
                                        let second = sides(group.columns[1]);
                                        if !supported(first) || !supported(second) {
                                            continue;
                                        }
                                        let left = quadratic(factor(first), factor(second));
                                        let left_nodes = quadratic_at_nodes(left);
                                        let mut weighted_left = None;
                                        for member in &group.members {
                                            let last = sides(member.column);
                                            if !supported(last) {
                                                continue;
                                            }
                                            let weighted_left =
                                                weighted_left.get_or_insert_with(|| {
                                                    let mut values = [
                                                        left[0] * weight,
                                                        left[2] * weight,
                                                        left_nodes[0] * weight,
                                                        left_nodes[1] * weight,
                                                        ZERO,
                                                    ];
                                                    if SINGULAR {
                                                        values[4] =
                                                            (left[0] + left[1] + left[2]) * weight;
                                                    }
                                                    values
                                                });
                                            let right =
                                                quadratic(source(member.shape), factor(last));
                                            let right_nodes = quadratic_at_nodes(right);
                                            let values = [
                                                right[0],
                                                right[2],
                                                right_nodes[0],
                                                right_nodes[1],
                                            ];
                                            let sums = &mut stack_inner[member.shape];
                                            for ((sum, &left), right) in sums
                                                .iter_mut()
                                                .zip(weighted_left.iter())
                                                .zip(values)
                                            {
                                                sum.0.fmadd(left, right);
                                            }
                                            if SINGULAR {
                                                sums[4].0.fmadd(
                                                    weighted_left[4],
                                                    right[0] + right[1] + right[2],
                                                );
                                            }
                                        }
                                    }
                                }
                            }
                            let outer = outer_weights[(chunk_pair_start + block) / block_len];
                            for ((totals, inner), &points) in stack_totals
                                .iter_mut()
                                .zip(&stack_inner)
                                .zip(&recipe.degrees)
                                .take(if GROUP { 1 } else { jobs.len() })
                            {
                                let points = if GROUP { 4 } else { points };
                                for (total, inner) in
                                    totals[..points].iter_mut().zip(&inner[..points])
                                {
                                    let v = inner.0.reduce();
                                    if v != ZERO {
                                        total.0.fmadd(v, outer);
                                    }
                                }
                                if SINGULAR {
                                    let v = inner[4].0.reduce();
                                    if v != ZERO {
                                        totals[4].0.fmadd(v, outer);
                                    }
                                }
                            }
                        }
                        for (output, totals) in
                            partials.as_chunks_mut::<8>().0.iter_mut().zip(stack_totals)
                        {
                            output[..if SINGULAR { 5 } else { 4 }]
                                .copy_from_slice(&totals[..if SINGULAR { 5 } else { 4 }]);
                        }
                    }
                    (scratch, tile_scratch, early, sums, tail_weight)
                },
            )
            .map(|(_, _, _, sums, tw)| (sums, tw))
            .reduce(
                || (AttachmentSums::new(groups), ZERO),
                |(ls, ltw), (rs, rtw)| (ls.merge(rs), ltw + rtw),
            );
        drop(attachment_round);
        if let Some(terms) = &self.attachments {
            terms.publish_round(round, attachment_sums)?;
        }
        for shape in 0..if GROUP { 1 } else { count } {
            let mut sums = [F128Accumulator::default(); 5];
            for chunk in partials.chunks_exact(count * 8) {
                for (sum, partial) in sums[..if SINGULAR { 5 } else { 4 }]
                    .iter_mut()
                    .zip(&chunk[shape * 8..shape * 8 + if SINGULAR { 5 } else { 4 }])
                {
                    sum.merge(partial.0);
                }
            }
            self.sums[shape] = RoundSums {
                nodes: std::array::from_fn(|node| sums[node].reduce()),
                endpoint: if SINGULAR {
                    Some(sums[4].reduce())
                } else {
                    None
                },
            };
        }
        if total_tail_weight != ZERO {
            if let Some(tail) = &self.const_tail {
                tail.apply_round_sums::<GROUP, SINGULAR>(
                    total_tail_weight,
                    weighted,
                    &self.recipe,
                    active_add_shape,
                    &mut self.sums,
                );
            }
        }
        drop(jobs);
        if let (Some(shape_idx), Some(bank), CycleSources::Deferred(pending)) =
            (cache_shape, cached_bank, &mut self.sources)
        {
            pending.set_cached_shape(shape_idx, bank, tail_ref);
        }
        if BIND {
            self.finish_bind_round(
                round,
                plan,
                chunk_pairs,
                att_plan,
                bind_att,
                aos_plan,
                add_plan,
            )?;
        }
        Ok(())
    }
}
