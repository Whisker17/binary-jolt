use super::cycles::CycleArithmetic;
use super::extras::ExtrasLiftTiles;
use super::sparse::{SparseLift, SparseTileCursors};
use super::tables::{BoundLifts, ScaledTable};
use super::tail::{detect_deferred_tail, DeferredTail};
use super::{
    bind_in_place, bind_into, chunk_views, empty_extra, eq_prefix_4, setup, Plan,
    RetainedWordLifts, WordTile, TILE, ZERO,
};
use crate::par::{piece_len, CycleChunks};
use crate::round::bind_pair;
use crate::router::cycle::CycleSupport;
use crate::router::shape::{RouterError, RouterShape};
use crate::source::{CycleSource, SourceDimensions, ValidatedTrace};
use binary_jolt_arith::BitLinearMap;
use jolt_field::F128;
use jolt_utils::unsafe_allocate_zero_vec;
use rayon::prelude::*;
use std::ops::Range;
use std::sync::{Arc, OnceLock};

/// A checked source plan for native shapes and additional attached sources.
/// The cycle group can replay it before allocating its first folded tables.
pub struct DeferredCycleLift {
    tiles: Box<dyn CycleLiftTiles>,
    sparse: Vec<SparseLift>,
    tail_start: usize,
    tail_shapes: Option<Vec<F128>>,
    pub(crate) cycles: usize,
    pub(crate) shapes: usize,
    pub(crate) extras: usize,
}

#[derive(Clone, Copy)]
enum NativeSkip {
    None,
    One(usize),
}

impl NativeSkip {
    #[inline]
    fn skips(self, shape: usize) -> bool {
        match self {
            Self::None => false,
            Self::One(s) => s == shape,
        }
    }

    fn masks(self, shapes: usize) -> Option<[u32; 5]> {
        match self {
            Self::None => None,
            Self::One(s) if s < 5 && shapes <= 5 => {
                let mut m = [u32::MAX; 5];
                m[s] = 0;
                Some(m)
            }
            Self::One(_) => None,
        }
    }
}

impl DeferredCycleLift {
    /// Adds the two weighted scalar sources to a native shape's lift.
    pub fn with_sparse_sources(
        mut self,
        shape: usize,
        support: Arc<[CycleSupport; 2]>,
        weights: [F128; 2],
    ) -> Result<Self, RouterError> {
        if shape >= self.shapes {
            return Err(RouterError::Column {
                column: shape,
                columns: self.shapes,
            });
        }
        if support.iter().any(|column| !column.is_empty()) {
            for column in support.iter() {
                if let Some(last) = column.last() {
                    self.tail_start = self.tail_start.max(last.saturating_add(1));
                }
            }
            self.sparse.push(SparseLift {
                shape,
                support,
                weights,
            });
        }
        Ok(self)
    }

    /// First cycle of the verified constant suffix across all native shapes and
    /// sparse overlays, or `cycles` when no suffix is constant.
    pub(crate) fn tail_start(&self) -> usize {
        self.tail_start.min(self.cycles)
    }

    /// Constant lifted native shape values on `tail_start()..cycles`, if any.
    pub(crate) fn tail_shapes(&self) -> Option<&[F128]> {
        (self.tail_start < self.cycles)
            .then_some(self.tail_shapes.as_deref())
            .flatten()
    }

    pub(crate) fn scratch(&self) -> CycleLiftScratch {
        self.tiles.scratch()
    }

    pub(crate) fn bound_lifts(&self, bound: &[F128]) -> BoundLifts {
        self.tiles.bound_lifts(bound)
    }

    /// Writes the bound values of output rows `start..` into `outputs`, the
    /// shapes' banks then the extras'. With `live`, a tile evaluates the extras
    /// only if one of its rows is marked; the other extras rows keep stale values.
    #[expect(
        clippy::too_many_arguments,
        reason = "tile start, bound challenges, pre-scaled lifts, outputs, scratch, liveness, optional skip"
    )]
    pub(crate) fn fill(
        &self,
        start: usize,
        bound: &[F128],
        lifts: &BoundLifts,
        outputs: &mut [&mut [F128]],
        scratch: &mut CycleLiftScratch,
        live: Option<&[bool]>,
        skip_shape: Option<usize>,
    ) {
        let skip = skip_shape.map_or(NativeSkip::None, NativeSkip::One);
        self.fill_with_skip(start, bound, lifts, outputs, scratch, live, skip);
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "tile start, bound challenges, pre-scaled lifts, outputs, scratch, liveness, native skip"
    )]
    fn fill_with_skip(
        &self,
        start: usize,
        bound: &[F128],
        lifts: &BoundLifts,
        outputs: &mut [&mut [F128]],
        scratch: &mut CycleLiftScratch,
        live: Option<&[bool]>,
        skip: NativeSkip,
    ) {
        self.tiles
            .fill(start, bound, lifts, outputs, scratch, live, skip);
        let stack_prefix = eq_prefix_4(bound);
        let mut heap_prefix = None;
        for sparse in &self.sparse {
            if skip.skips(sparse.shape) {
                continue;
            }
            let out = &mut outputs[sparse.shape];
            let first = start << bound.len();
            let end = (start + out.len()) << bound.len();
            let low_mask = (1_usize << bound.len()) - 1;
            for (support, weight) in sparse.support.iter().zip(sparse.weights) {
                for (cycle, value) in support.entries_in(first..end) {
                    let row = (cycle >> bound.len()) - start;
                    let eq = if let Some(p) = &stack_prefix {
                        p[cycle & low_mask]
                    } else {
                        let p = heap_prefix.get_or_insert_with(|| super::eq_table(bound, None));
                        p[cycle & low_mask]
                    };
                    out[row] += eq * weight * value;
                }
            }
        }
    }

    /// Creates chunk-scoped sparse overlay cursors for `cycles` in tiled deferred rounds.
    /// Returns `None` when no sparse overlay has entries in `cycles`.
    pub(crate) fn sparse_cursors(
        &self,
        cycles: Range<usize>,
        bound: &[F128],
    ) -> Option<SparseTileCursors<'_>> {
        SparseTileCursors::new(&self.sparse, cycles, bound)
    }

    /// Evaluates one single L1D tile (`len <= TILE / (1 << bound.len())`) of native shapes
    /// selected by per-shape row bitmasks `row_masks` directly into `outputs[shape][..len]`,
    /// skipping inactive shapes, inactive rows, and words only read by inactive rows.
    /// When `extra_mask != 0`, evaluates the active extras into `scratch.extras[e][..len]`.
    #[expect(
        clippy::too_many_arguments,
        reason = "tile offset, bound challenges, pre-scaled lifts, masks, tile buffers, and sparse cursors"
    )]
    pub(crate) fn fill_tile_masked(
        &self,
        start: usize,
        bound: &[F128],
        lifts: &BoundLifts,
        len: usize,
        row_masks: &[u32; 5],
        extra_mask: u64,
        outputs: &mut [[F128; TILE]],
        scratch: &mut CycleLiftScratch,
        sparse_cursors: Option<&mut SparseTileCursors<'_>>,
    ) {
        self.tiles.fill_tile_masked(
            start, bound, lifts, len, row_masks, extra_mask, outputs, scratch,
        );
        if let Some(cursors) = sparse_cursors {
            cursors.apply_tile(start, len, row_masks, outputs);
        } else if !self.sparse.is_empty() && bound.len() > 2 {
            let first = start << bound.len();
            let end = (start + len) << bound.len();
            let mut prefix = None;
            for sparse in &self.sparse {
                let mask = row_masks.get(sparse.shape).copied().unwrap_or(u32::MAX);
                if mask == 0 {
                    continue;
                }
                let out = &mut outputs[sparse.shape][..len];
                for (support, weight) in sparse.support.iter().zip(sparse.weights) {
                    for (cycle, value) in support.entries_in(first..end) {
                        let row = (cycle >> bound.len()) - start;
                        if row < 32 && (mask & (1_u32 << row)) == 0 {
                            continue;
                        }
                        let prefix = prefix.get_or_insert_with(|| super::eq_table(bound, None));
                        let low = cycle & (prefix.len() - 1);
                        out[row] += prefix[low] * weight * value;
                    }
                }
            }
        }
    }

    /// Share the trace word lifts when attachments become dense at the same
    /// bind. Only native sources have a certified constant suffix.
    pub(crate) fn materialize_banks(
        &self,
        bound: &[F128],
        chunk: usize,
        live_limit: usize,
        include_extras: bool,
        previous: Option<((usize, Vec<F128>), F128)>,
    ) -> Vec<Vec<F128>> {
        let len = self.cycles >> bound.len();
        let native_limit = live_limit.min(len);
        let fill_chunks = if include_extras { len } else { native_limit }.div_ceil(chunk);
        let live_skip = previous
            .as_ref()
            .map_or(NativeSkip::None, |((idx, _), _)| NativeSkip::One(*idx));
        let total = self.shapes + if include_extras { self.extras } else { 0 };
        let mut banks: Vec<_> = (0..total).map(|_| unsafe_allocate_zero_vec(len)).collect();
        let lifts = self.bound_lifts(bound);
        let suffix =
            (include_extras && native_limit < len).then(|| super::extras::build_eq_prefix(bound));
        let mut views = chunk_views(&mut banks, chunk);
        // A single worker can reuse one scratch buffer across every chunk.
        let grain = if rayon::current_num_threads() == 1 {
            fill_chunks.max(1)
        } else {
            piece_len(fill_chunks)
        };
        views[..fill_chunks * total]
            .par_chunks_mut(total)
            .with_min_len(grain)
            .enumerate()
            .for_each_init(
                || self.scratch(),
                |scratch, (index, outputs)| {
                    let start = index * chunk;
                    if start >= native_limit {
                        if let Some((prefix, sums)) = &suffix {
                            self.materialize_extras_chunk(
                                start,
                                prefix,
                                sums,
                                &mut outputs[self.shapes..],
                                scratch,
                            );
                        }
                        return;
                    }
                    // The cached shape includes sparse overlays. Bind it once in
                    // the same work unit that lifts the remaining native shapes.
                    if let Some(((shape, bank), r)) = &previous {
                        let end = (start + chunk).min(native_limit);
                        let pairs = bank[2 * start..2 * end].as_chunks::<2>().0;
                        for (out, &[lo, hi]) in outputs[*shape].iter_mut().zip(pairs) {
                            *out = if lo == hi { lo } else { bind_pair(lo, hi, *r) };
                        }
                    }
                    self.fill_with_skip(
                        start,
                        bound,
                        &lifts,
                        outputs,
                        scratch,
                        if include_extras { None } else { Some(&[]) },
                        live_skip,
                    );
                },
            );
        banks
    }

    pub(super) fn fill_extras_tile(
        &self,
        start: usize,
        len: usize,
        eq_prefix: &[F128],
        eq_sum: F128,
        extra_mask: u64,
        scratch: &mut CycleLiftScratch,
    ) {
        self.tiles
            .fill_extras_tile(start, len, eq_prefix, eq_sum, extra_mask, scratch);
    }

    pub(super) fn fill_extras_pair(
        &self,
        pair: usize,
        eq_prefix: &[F128],
        eq_tile_sums: &[F128],
        extra_mask: u64,
        scratch: &mut CycleLiftScratch,
    ) {
        self.tiles
            .fill_extras_pair(pair, eq_prefix, eq_tile_sums, extra_mask, scratch);
    }

    pub(super) fn materialize_extras_chunk(
        &self,
        start_row: usize,
        eq_prefix: &[F128],
        eq_tile_sums: &[F128],
        outputs: &mut [&mut [F128]],
        scratch: &mut CycleLiftScratch,
    ) {
        self.tiles
            .materialize_extras_chunk(start_row, eq_prefix, eq_tile_sums, outputs, scratch);
    }

    #[cfg(any(test, feature = "test-utils"))]
    pub(crate) fn materialize(&self, bound: &[F128], chunk: usize) -> Vec<Vec<F128>> {
        let mut banks = self.materialize_banks(bound, chunk, usize::MAX, false, None);
        if self.extras > 0 {
            banks.extend(super::extras::materialize_extras_banks(self, bound));
        }
        banks
    }

    #[cfg(any(test, feature = "test-utils"))]
    pub fn materialize_tables(&self) -> Vec<Vec<F128>> {
        let chunk = CycleChunks::new(self.cycles.ilog2() as usize, 0)
            .map_or(self.cycles, |geometry| geometry.chunk_len());
        self.materialize(&[], chunk)
    }
}

/// Defers the shape tables, retaining only the requested primitive word lifts.
pub fn source_lift_deferred<S: CycleSource>(
    trace: &ValidatedTrace<S>,
    shapes: &[RouterShape],
    x: &[F128],
    retain: impl FnMut(usize) -> bool,
) -> Result<(DeferredCycleLift, RetainedWordLifts), RouterError> {
    source_lift_deferred_with(trace, shapes, x, 0, |_| Ok(empty_extra), retain)
}

/// Defers both the native shape tables and the dense attachment tables.
/// `setup_callback` receives the sorted source word IDs once. Its callback
/// receives an extra index below `extras`, a tile's first cycle and that tile's
/// lifted words in setup order, and writes the extra's values at the tile's
/// cycles. The callback must describe the verifier's source polynomial; this is
/// a prover contract.
pub fn source_lift_deferred_with<S, C>(
    trace: &ValidatedTrace<S>,
    shapes: &[RouterShape],
    x: &[F128],
    extras: usize,
    setup_callback: impl FnOnce(&[usize]) -> Result<C, RouterError>,
    mut retain: impl FnMut(usize) -> bool,
) -> Result<(DeferredCycleLift, RetainedWordLifts), RouterError>
where
    S: CycleSource,
    C: Fn(usize, usize, &BitLinearMap<F128>, WordTile<'_>, &mut [F128]) + Send + Sync + 'static,
{
    if shapes.is_empty() {
        return Err(RouterError::EmptyShapes);
    }
    let source = trace.source();
    let (lift, plan) = setup(&SourceDimensions::from_source(source.as_ref()), shapes, x)?;
    let geometry = CycleChunks::new(source.cycles().ilog2() as usize, 0)?;
    let words: Vec<_> = plan.trace.iter().map(|word| word.word).collect();
    let callback = setup_callback(&words)?;
    let (words, tile_only): (Vec<_>, Vec<_>) = words.into_iter().partition(|&word| retain(word));
    let mut rows: Vec<_> = plan
        .shapes
        .iter()
        .filter(|shape| shape.row_table.is_some())
        .map(|_| unsafe_allocate_zero_vec(source.bytecode_rows()))
        .collect();
    if !rows.is_empty() {
        plan.rows(source.as_ref(), &lift, &mut rows, geometry.chunk_len());
    }
    let arithmetic = CycleArithmetic::new(&plan);
    let tail = detect_deferred_tail(source.as_ref(), &plan, &arithmetic, &lift, &rows);
    let tail_start = tail.as_ref().map_or(source.cycles(), |t| t.start);
    let tail_shapes = tail.as_ref().map(|t| t.shapes.clone());
    let tables = if words.is_empty() {
        Vec::new()
    } else {
        let scaled = ScaledTable::from_lift(&lift);
        words
            .iter()
            .map(|&word| {
                let mut table = unsafe_allocate_zero_vec(source.cycles());
                let lift_len = tail_start.min(source.cycles());
                let last_val = (lift_len < source.cycles())
                    .then(|| scaled.eval(source.trace_word(word, source.cycles() - 1)));
                table[..lift_len]
                    .par_chunks_mut(geometry.chunk_len())
                    .enumerate()
                    .for_each(|(chunk, out)| {
                        let mut raw = [0; TILE];
                        let start = chunk * geometry.chunk_len();
                        for (tile, out) in out.chunks_mut(TILE).enumerate() {
                            let len = out.len();
                            source.trace_word_block(word, start + tile * TILE, &mut raw[..len]);
                            for (value, &word) in out.iter_mut().zip(&raw[..len]) {
                                if word != 0 {
                                    *value = scaled.eval(word);
                                }
                            }
                        }
                    });
                if let Some(val) = last_val.filter(|&val| val != ZERO) {
                    table[lift_len..]
                        .par_chunks_mut(geometry.chunk_len())
                        .for_each(|chunk| chunk.fill(val));
                }
                table
            })
            .collect()
    };
    let base_lifts = BoundLifts::new(&lift, &[]);
    let deferred = DeferredCycleLift {
        tiles: Box::new(DeferredTiles {
            source: Arc::clone(source),
            lift: lift.clone(),
            base_lifts,
            plan,
            arithmetic,
            rows,
            tail,
            extra_count: extras,
            callback,
        }),
        sparse: Vec::new(),
        tail_start,
        tail_shapes,
        cycles: source.cycles(),
        shapes: shapes.len(),
        extras,
    };
    Ok((
        deferred,
        RetainedWordLifts {
            lift,
            words,
            tables,
            tile_only,
        },
    ))
}

pub(crate) struct CycleLiftScratch {
    pub(super) columns: usize,
    pub(super) digits: Vec<u16>,
    pub(super) words: Vec<[F128; TILE]>,
    pub(super) lazy: Vec<OnceLock<[F128; TILE]>>,
    pub(super) values: Vec<[F128; TILE]>,
    pub(super) extras: Vec<[F128; TILE]>,
}

impl CycleLiftScratch {
    #[inline]
    pub(crate) fn extras(&self) -> &[[F128; TILE]] {
        &self.extras
    }
}

trait CycleLiftTiles: ExtrasLiftTiles + Send + Sync {
    fn scratch(&self) -> CycleLiftScratch;
    fn bound_lifts(&self, bound: &[F128]) -> BoundLifts;
    #[expect(
        clippy::too_many_arguments,
        reason = "tile start, bound challenges, pre-scaled lifts, outputs, scratch, liveness, native skip"
    )]
    fn fill(
        &self,
        start: usize,
        bound: &[F128],
        lifts: &BoundLifts,
        outputs: &mut [&mut [F128]],
        scratch: &mut CycleLiftScratch,
        live: Option<&[bool]>,
        skip: NativeSkip,
    );
    #[expect(
        clippy::too_many_arguments,
        reason = "tile offset, bound challenges, pre-scaled lifts, masks, and tile buffers"
    )]
    fn fill_tile_masked(
        &self,
        start: usize,
        bound: &[F128],
        lifts: &BoundLifts,
        len: usize,
        row_masks: &[u32; 5],
        extra_mask: u64,
        outputs: &mut [[F128; TILE]],
        scratch: &mut CycleLiftScratch,
    );
}

pub(super) struct DeferredTiles<S, C> {
    pub(super) source: Arc<S>,
    pub(super) lift: BitLinearMap<F128>,
    pub(super) base_lifts: BoundLifts,
    pub(super) plan: Plan,
    pub(super) arithmetic: CycleArithmetic,
    pub(super) rows: Vec<Vec<F128>>,
    pub(super) tail: Option<DeferredTail>,
    pub(super) extra_count: usize,
    pub(super) callback: C,
}

impl<S, C> CycleLiftTiles for DeferredTiles<S, C>
where
    S: CycleSource,
    C: Fn(usize, usize, &BitLinearMap<F128>, WordTile<'_>, &mut [F128]) + Send + Sync,
{
    fn scratch(&self) -> CycleLiftScratch {
        let columns = self.arithmetic.columns;
        let words = self.plan.trace.len();
        CycleLiftScratch {
            columns,
            digits: vec![0; TILE * columns],
            words: vec![[ZERO; TILE]; words],
            lazy: vec![OnceLock::new(); if self.extra_count == 0 { 0 } else { words }],
            values: vec![[ZERO; TILE]; self.plan.shapes.len()],
            extras: vec![[ZERO; TILE]; self.extra_count],
        }
    }

    fn bound_lifts(&self, bound: &[F128]) -> BoundLifts {
        BoundLifts::new(&self.lift, bound)
    }

    fn fill(
        &self,
        start: usize,
        bound: &[F128],
        lifts: &BoundLifts,
        outputs: &mut [&mut [F128]],
        scratch: &mut CycleLiftScratch,
        live: Option<&[bool]>,
        skip: NativeSkip,
    ) {
        let block = 1 << bound.len();
        let len = outputs[0].len();
        let skip_masks = skip.masks(self.plan.shapes.len());
        for offset in (0..len).step_by(TILE / block) {
            let count = TILE.min((len - offset) * block);
            let cycle = (start + offset) * block;
            let rows = offset..offset + count / block;
            let need_extras = self.extra_count > 0
                && live.is_none_or(|live| !live.is_empty() && live[rows.clone()].contains(&true));
            if let Some(tail) = &self.tail {
                if cycle >= tail.start {
                    for (s, (&value, target)) in
                        tail.shapes.iter().zip(outputs.iter_mut()).enumerate()
                    {
                        if !skip.skips(s) {
                            target[rows.clone()].fill(value);
                        }
                    }
                    if need_extras {
                        for (&value, slot) in tail.words.iter().zip(&mut scratch.words) {
                            slot[..count].fill(value);
                        }
                        let words = WordTile::ready(&scratch.words, count);
                        for (extra, output) in scratch.extras.iter_mut().enumerate() {
                            (self.callback)(extra, cycle, &self.lift, words, &mut output[..count]);
                        }
                        for (source, target) in scratch
                            .extras
                            .iter()
                            .zip(outputs[tail.shapes.len()..].iter_mut())
                        {
                            bind_into(&source[..count], &mut target[rows.clone()], bound);
                        }
                    }
                    continue;
                }
            }
            let digits = &mut scratch.digits[..count * scratch.columns];
            if !need_extras && (bound.len() == 1 || bound.len() == 2) {
                self.arithmetic.fill_bound(
                    &self.plan,
                    &*self.source,
                    lifts,
                    &self.rows,
                    cycle,
                    count,
                    bound,
                    skip_masks.as_ref().map(|m| m.as_slice()),
                    digits,
                    &mut scratch.words,
                    &mut scratch.values,
                );
                let out_rows = count / block;
                for (s, (source, target)) in
                    scratch.values.iter().zip(outputs.iter_mut()).enumerate()
                {
                    if !skip.skips(s) {
                        target[rows.clone()].copy_from_slice(&source[..out_rows]);
                    }
                }
                continue;
            }
            if need_extras && (bound.len() == 1 || bound.len() == 2) {
                self.arithmetic.trace_with_lifts(
                    &self.plan,
                    &*self.source,
                    lifts,
                    cycle,
                    count,
                    skip_masks.as_ref().map(|m| m.as_slice()),
                    true,
                    digits,
                    &mut scratch.words,
                );
                let words = WordTile::ready(&scratch.words, count);
                for (extra, output) in scratch.extras.iter_mut().enumerate() {
                    (self.callback)(extra, cycle, &self.lift, words, &mut output[..count]);
                }
                for (source, target) in scratch
                    .extras
                    .iter()
                    .zip(outputs[self.plan.shapes.len()..].iter_mut())
                {
                    bind_into(&source[..count], &mut target[rows.clone()], bound);
                }
                let masks = skip_masks.as_ref().map(|m| m.as_slice());
                CycleArithmetic::bind_words_in_place(
                    &self.plan,
                    count,
                    bound,
                    masks,
                    &mut scratch.words,
                );
                self.arithmetic.shapes_from_bound_words(
                    &self.plan,
                    &*self.source,
                    &self.rows,
                    cycle,
                    count,
                    bound,
                    masks,
                    digits,
                    &scratch.words,
                    &mut scratch.values,
                );
                let out_rows = count / block;
                for (s, (source, target)) in
                    scratch.values.iter().zip(outputs.iter_mut()).enumerate()
                {
                    if !skip.skips(s) {
                        target[rows.clone()].copy_from_slice(&source[..out_rows]);
                    }
                }
                continue;
            }
            self.arithmetic.trace_with_lifts(
                &self.plan,
                &*self.source,
                lifts,
                cycle,
                count,
                skip_masks.as_ref().map(|m| m.as_slice()),
                need_extras,
                digits,
                &mut scratch.words,
            );
            self.arithmetic.shapes(
                &self.plan,
                &*self.source,
                &self.rows,
                cycle,
                count,
                digits,
                &scratch.words,
                &mut scratch.values,
            );
            let extras = if need_extras {
                let words = WordTile::ready(&scratch.words, count);
                for (extra, output) in scratch.extras.iter_mut().enumerate() {
                    (self.callback)(extra, cycle, &self.lift, words, &mut output[..count]);
                }
                scratch.extras.as_slice()
            } else {
                &[]
            };
            let values = scratch.values.iter().chain(extras);
            for (s, (source, target)) in values.zip(outputs.iter_mut()).enumerate() {
                if s < self.plan.shapes.len() && skip.skips(s) {
                    continue;
                }
                bind_into(&source[..count], &mut target[rows.clone()], bound);
            }
        }
    }

    fn fill_tile_masked(
        &self,
        start: usize,
        bound: &[F128],
        lifts: &BoundLifts,
        len: usize,
        row_masks: &[u32; 5],
        extra_mask: u64,
        outputs: &mut [[F128; TILE]],
        scratch: &mut CycleLiftScratch,
    ) {
        let block = 1 << bound.len();
        let count = len * block;
        debug_assert!(count <= TILE);
        let cycle = start * block;
        let any_native = row_masks != &[0; 5];
        if let Some(tail) = &self.tail {
            if cycle >= tail.start {
                if any_native {
                    for (s, (&value, target)) in
                        tail.shapes.iter().zip(outputs.iter_mut()).enumerate()
                    {
                        if row_masks.get(s).copied().unwrap_or(u32::MAX) != 0 {
                            target[..len].fill(value);
                        }
                    }
                }
                if extra_mask != 0 && self.extra_count > 0 {
                    for (&value, slot) in tail.words.iter().zip(&mut scratch.words) {
                        slot[..count].fill(value);
                    }
                    let words = WordTile::ready(&scratch.words, count);
                    for (extra, output) in scratch.extras.iter_mut().enumerate() {
                        if (extra_mask & (1_u64 << extra.min(63))) == 0 {
                            continue;
                        }
                        (self.callback)(extra, cycle, &self.lift, words, &mut output[..count]);
                        bind_in_place(&mut output[..count], len, bound);
                    }
                }
                return;
            }
        }
        let digits = &mut scratch.digits[..count * scratch.columns];
        if extra_mask == 0 {
            if !any_native {
                return;
            }
            if bound.is_empty() {
                self.arithmetic.trace_with_lifts(
                    &self.plan,
                    &*self.source,
                    lifts,
                    cycle,
                    count,
                    Some(row_masks),
                    false,
                    digits,
                    &mut scratch.words,
                );
                self.arithmetic.shapes_masked(
                    &self.plan,
                    &*self.source,
                    &self.rows,
                    cycle,
                    count,
                    Some(row_masks),
                    digits,
                    &scratch.words,
                    outputs,
                );
            } else {
                self.arithmetic.fill_bound(
                    &self.plan,
                    &*self.source,
                    lifts,
                    &self.rows,
                    cycle,
                    count,
                    bound,
                    Some(row_masks),
                    digits,
                    &mut scratch.words,
                    outputs,
                );
            }
            return;
        }
        let words = if any_native {
            self.arithmetic.trace_with_lifts(
                &self.plan,
                &*self.source,
                lifts,
                cycle,
                count,
                Some(row_masks),
                true,
                digits,
                &mut scratch.words,
            );
            WordTile::ready(&scratch.words, count)
        } else {
            self.extra_words(cycle, count, &mut scratch.lazy, false)
        };
        for (extra, output) in scratch.extras.iter_mut().enumerate() {
            if (extra_mask & (1_u64 << extra.min(63))) == 0 {
                continue;
            }
            (self.callback)(extra, cycle, &self.lift, words, &mut output[..count]);
            bind_in_place(&mut output[..count], len, bound);
        }
        if !any_native {
            return;
        }
        if bound.is_empty() {
            self.arithmetic.shapes_masked(
                &self.plan,
                &*self.source,
                &self.rows,
                cycle,
                count,
                Some(row_masks),
                digits,
                &scratch.words,
                outputs,
            );
        } else {
            CycleArithmetic::bind_words_in_place(
                &self.plan,
                count,
                bound,
                Some(row_masks),
                &mut scratch.words,
            );
            self.arithmetic.shapes_from_bound_words(
                &self.plan,
                &*self.source,
                &self.rows,
                cycle,
                count,
                bound,
                Some(row_masks),
                digits,
                &scratch.words,
                outputs,
            );
        }
    }
}

#[cfg(all(test, feature = "test-utils"))]
mod tests {
    #![expect(
        clippy::unwrap_used,
        reason = "the synthetic source obeys admitted geometry"
    )]

    use super::{source_lift_deferred, source_lift_deferred_with};
    use crate::oracle::mle_at;
    use crate::packed::scatter::ScatterPlan;
    use crate::router::claims::claims_pass;
    use crate::router::lift::WordTile;
    use crate::router::shape::synthetic_router_shapes;
    use crate::source::{CycleSource, ValidatedTrace};
    use crate::synth::{SynthProfile, SyntheticTrace};
    use binary_jolt_arith::BitLinearMap;
    use jolt_field::F128;
    use std::sync::Arc;

    #[test]
    fn deferred_native_and_attachment_tiles_match_their_packed_mles() {
        let log_t = 8;
        let bit = 39;
        let source = Arc::new(SyntheticTrace::new(SynthProfile::AllRows, log_t, 16, 37).unwrap());
        let trace = ValidatedTrace::new(Arc::clone(&source)).unwrap();
        let shapes = synthetic_router_shapes().unwrap();
        let coordinate =
            |index: usize, digit: usize| F128::from_raw(((index >> digit) & 1) as u128);
        let mut point = vec![F128::from_raw(7); shapes[0].slots()];
        for (position, value) in point[..6].iter_mut().enumerate() {
            *value = coordinate(bit, position);
        }
        let (lift, retained) = source_lift_deferred_with(
            &trace,
            &shapes,
            &point,
            1,
            |words| {
                let slot = words.binary_search(&3).unwrap();
                Ok(
                    move |_, _, _: &BitLinearMap<F128>, words: WordTile<'_>, out: &mut [F128]| {
                        out.copy_from_slice(words.word(slot));
                    },
                )
            },
            |word| word == 1,
        )
        .unwrap();
        assert_eq!(retained.word_indices(), &[1]);
        let bit_at =
            |word, row| F128::from_raw(u128::from((source.trace_word(word, row) >> bit) & 1));
        let challenges = [F128::from_raw(11), F128::from_raw(19)];
        for bound in [0, 1, 2] {
            let geometry = 1 << (log_t - bound);
            let chunk = 64.min(geometry);
            let banks = lift.materialize(&challenges[..bound], chunk);
            for (bank, word) in [(1, 0), (shapes.len(), 3)] {
                let packed: Vec<_> = (0..source.cycles()).map(|row| bit_at(word, row)).collect();
                for (row, &value) in banks[bank].iter().enumerate() {
                    let mut cycle = challenges[..bound].to_vec();
                    cycle.extend((0..log_t - bound).map(|digit| coordinate(row, digit)));
                    assert_eq!(value, mle_at(&packed, &cycle).unwrap());
                }
            }
        }
    }

    // keep: (c) independent bit-oracle check transferred from eager lift/cycles.rs
    #[test]
    fn tile_only_words_feed_sources_and_endpoints_without_a_retained_table() {
        let source = Arc::new(SyntheticTrace::new(SynthProfile::AllRows, 6, 16, 37).unwrap());
        let trace = Arc::new(ValidatedTrace::new(Arc::clone(&source)).unwrap());
        let shapes = synthetic_router_shapes().unwrap();
        let bit = 39;
        let cycle = 61;
        let coordinate =
            |index: usize, position: usize| F128::from_raw(((index >> position) & 1) as u128);
        let mut point = vec![F128::from_raw(7); shapes[0].slots()];
        for (position, value) in point[..6].iter_mut().enumerate() {
            *value = coordinate(bit, position);
        }
        let (deferred, lifts) =
            source_lift_deferred(&trace, &shapes, &point, |word| word == 1).unwrap();
        let source_tables = deferred.materialize_tables();
        assert_eq!(lifts.word_indices(), &[1]);
        let bit_at =
            |word, row| F128::from_raw(u128::from((source.trace_word(word, row) >> bit) & 1));
        assert_eq!(source_tables[1].len(), source.cycles());
        for (row, &value) in source_tables[1].iter().enumerate() {
            assert_eq!(value, bit_at(0, row));
        }
        let scatter = ScatterPlan::new(Arc::clone(&trace)).unwrap();
        let cycle_point: [F128; 6] = std::array::from_fn(|position| coordinate(cycle, position));
        let output = claims_pass(&trace, &lifts, &[3, 1, 0], &scatter, &cycle_point).unwrap();
        assert_eq!(
            output.trace_words,
            [3, 1, 0].map(|word| bit_at(word, cycle))
        );
    }
}
