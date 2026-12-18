//! The opening's backend commands over the resident rows, level 0's tree and
//! the kept later levels (`super::levels`).

use std::ffi::c_void;
use std::ptr;
use std::sync::Arc;

use binary_jolt_arith::{BitsRow, SHEET_COLUMNS};
use binary_jolt_pcs::backend::{
    AffineLevelInput, GrindSearch, LevelZeroFold, LevelZeroFolds, LevelZeroOracle,
    LevelZeroQueries, OracleBinding, TerminalFold,
};
use binary_jolt_pcs::commit::StaticProverState;
use binary_jolt_pcs::levels::{
    JoinEncode, JoinTail, JoinedLevels, LevelEncode, LevelInduction, LevelSamples,
};
use binary_jolt_pcs::opening_search::GrindSite;
use binary_jolt_pcs::query::{LevelZeroQueryRequest, QueryReadback, QueryReply};
use binary_jolt_transcript::schedule::{EndState, Run, Schedule as TranscriptSchedule};
use binary_jolt_transcript::PreparedPow;
use binary_jolt_verifier::whir::merkle::Digest;
use binary_jolt_verifier::whir::params::Schedule;
use jolt_field::F128;
use tracing::{span::EnteredSpan, Span};

use super::fold::{record, ScalarFold};
use super::levels::{KeptLevels, StoredOracle};
use super::stream::{QueryQueue, QueryReads};
use super::{
    backend, geometry, grind_on, refuse, rows_offset, run, ArenaLaunch, DeviceFold, Failure,
    FoldedWhirError, RowsClaim, WhirArena, WhirStream, LEAF_BYTES, LEAF_WORDS, LOW_BITS,
    REGENERATE_BLOCKS, REGENERATE_GROUP,
};
use super::{StaticCache, StaticKey, DIGEST_BYTES};
use crate::device::context::lock;
use crate::device::launch::blocks_for;
use crate::device::{telemetry, ProofContext};

/// Read-only view of the packed committed trace as F128 fields. The borrower
/// must keep this view alive until the commands that read it have completed.
#[derive(Debug)]
pub(crate) struct ResidentTraceRows<'a> {
    ctx: &'a ProofContext,
    claim: &'a RowsClaim,
    address: usize,
    fields: usize,
}

impl<'a> ResidentTraceRows<'a> {
    pub(crate) fn new(
        ctx: &'a ProofContext,
        claim: &'a RowsClaim,
        expected_rows: usize,
    ) -> Result<Self, FoldedWhirError> {
        if !claim.claim.staged || !claim.belongs_to(ctx.whir_workspace()) {
            return Err(FoldedWhirError::Binding);
        }
        if claim.rows() != expected_rows {
            return Err(FoldedWhirError::Rows {
                rows: claim.rows(),
                expected: expected_rows,
            });
        }
        let device = ctx.device();
        let offset = rows_offset(&device.plan, expected_rows)
            .and_then(|offset| usize::try_from(offset).ok())
            .ok_or(FoldedWhirError::Binding)?;
        let address = device
            .arena
            .addr()
            .checked_add(offset)
            .ok_or(FoldedWhirError::Geometry)?;
        let fields = expected_rows
            .checked_mul(size_of::<BitsRow>() / size_of::<F128>())
            .ok_or(FoldedWhirError::Geometry)?;
        Ok(Self {
            ctx,
            claim,
            address,
            fields,
        })
    }

    pub(crate) fn len(&self) -> usize {
        self.fields
    }

    pub(crate) fn device(&self) -> *const c_void {
        ptr::without_provenance(self.address)
    }

    pub(crate) fn belongs_to(&self, ctx: &ProofContext) -> bool {
        self.ctx.same_context(ctx) && self.claim.belongs_to(ctx.whir_workspace())
    }

    /// Evaluates the 256 columns of committed sheet `sheet` at `point` directly from
    /// resident arena memory (never reading host `FamilyTables`).
    pub(crate) fn evaluate_sheet(
        &self,
        sheet: usize,
        cycles: usize,
        point: &[F128],
    ) -> Result<[F128; SHEET_COLUMNS], FoldedWhirError> {
        let end_row = sheet
            .checked_add(1)
            .and_then(|s| s.checked_mul(cycles))
            .ok_or(FoldedWhirError::Geometry)?;
        if end_row > self.claim.rows() {
            return Err(FoldedWhirError::Rows {
                rows: self.claim.rows(),
                expected: end_row,
            });
        }
        let sheet_bytes = sheet
            .checked_mul(cycles)
            .and_then(|rows| rows.checked_mul(size_of::<BitsRow>()))
            .ok_or(FoldedWhirError::Geometry)?;
        let addr = self
            .address
            .checked_add(sheet_bytes)
            .ok_or(FoldedWhirError::Geometry)?;
        super::snapshot::columns::evaluate_resident_sheet(self.ctx, addr as u64, cycles, point)
    }
}

/// The rows and tree that survive COMMIT, level 0's fold while it runs and
/// the kept later levels. Opening needs nothing else.
pub(super) struct ResidentLevelZero {
    stream: Arc<dyn WhirStream>,
    arena: WhirArena,
    binding: OracleBinding,
    fold: Option<OpeningFold>,
    levels: Option<KeptLevels>,
    query_reads: QueryQueue,
    other: Option<Box<Self>>,
    static_active: bool,
}

enum OpeningFold {
    Affine(DeviceFold),
    KeptOverflow(Vec<F128>),
    Scalar(ScalarFold),
    Closing(ScalarFold),
}

impl ResidentLevelZero {
    pub(super) fn new(
        stream: Arc<dyn WhirStream>,
        arena: WhirArena,
        binding: OracleBinding,
    ) -> Self {
        Self {
            stream,
            arena,
            binding,
            fold: None,
            levels: None,
            query_reads: QueryQueue::default(),
            other: None,
            static_active: false,
        }
    }

    fn scalar_setup(
        &mut self,
        input: AffineLevelInput,
    ) -> Result<(ScalarFold, Vec<ArenaLaunch>), Failure> {
        if self.fold.is_some() {
            return refuse(FoldedWhirError::Binding);
        }
        let stream = &*self.stream;
        match input {
            AffineLevelInput::Zero(request) if request.is_for(&self.binding) => {
                ScalarFold::prepare_zero(stream, &self.arena, &request)
            }
            AffineLevelInput::Zero(_) => refuse(FoldedWhirError::Binding),
            AffineLevelInput::Induced(request) => self
                .levels
                .as_mut()
                .ok_or_else(|| backend(FoldedWhirError::Binding))?
                .prepare_scalar(stream, &self.arena, &request),
            AffineLevelInput::Joined(request) => {
                let fold = self
                    .levels
                    .as_mut()
                    .ok_or_else(|| backend(FoldedWhirError::Binding))?
                    .prepare_scalar_join(stream, &self.arena, &request)?;
                if stream.context().is_some() {
                    telemetry::whir_interleaves(1);
                }
                Ok(fold)
            }
        }
    }

    /// The span of a fold call: level 0's, or a kept later level's.
    fn fold_span(&self) -> EnteredSpan {
        if self
            .levels
            .as_ref()
            .is_some_and(|levels| levels.level() > 0)
        {
            tracing::info_span!("cuda.whir.open.fold_levels").entered()
        } else {
            tracing::info_span!("cuda.whir.open.fold").entered()
        }
    }

    // The retained level still names the previous input until prepare runs.
    fn window_span(&self, zero: bool) -> EnteredSpan {
        if !zero {
            tracing::info_span!("cuda.whir.open.fold_levels").entered()
        } else if self.static_active {
            tracing::info_span!("cuda.whir.static_bind").entered()
        } else {
            tracing::info_span!("cuda.whir.open.fold").entered()
        }
    }

    fn query_span(&self, request: &LevelZeroQueryRequest) -> Span {
        if !request.is_for(&self.binding) {
            tracing::info_span!("cuda.whir.open.queries")
        } else if self.static_active {
            tracing::info_span!("cuda.whir.static_gather")
        } else if self.arena.retain_codeword {
            tracing::info_span!("cuda.whir.open.retained_level_zero")
        } else {
            tracing::info_span!("cuda.whir.open.regen")
        }
    }

    fn submit_query(&self, request: &LevelZeroQueryRequest) -> Result<QueryReads, Failure> {
        if !request.is_for(&self.binding) {
            let kept = self
                .levels
                .as_ref()
                .and_then(|levels| levels.gather(&*self.stream, &self.arena, request));
            return kept.unwrap_or_else(|| refuse(FoldedWhirError::Binding));
        }
        if self.arena.retain_codeword {
            let arena = &self.arena;
            return StoredOracle {
                leaves: arena.layout.leaves().map_err(geometry)?,
                leaf_words: arena.leaf_words,
                codeword: arena.codeword.offset,
                tree: arena.tree.offset,
                capacity: arena.capacity,
            }
            .gather(&*self.stream, arena, request, |bank| bank);
        }
        let arena = &self.arena;
        let (queries, siblings) = (request.queries(), request.siblings());
        let indices = request.indices();
        let leaves = arena.layout.leaves().map_err(geometry)?;
        let nodes = 2 * leaves - 1;
        let (positions, digests) = indices.split_at(queries.min(indices.len()));
        if queries == 0
            || queries > arena.capacity.queries()
            || siblings > arena.capacity.siblings()
            || indices.len() != queries + siblings
            || request.leaf_words() != LEAF_WORDS as usize
            || request.output_words() != queries * LEAF_WORDS as usize + siblings * 4
            || positions.iter().any(|&position| position >= leaves)
            || digests.iter().any(|&node| node >= nodes)
        {
            return refuse(FoldedWhirError::Bounds);
        }
        let (index_at, steps_at, digests_at) = (
            arena.open_indices.offset,
            arena.open_steps.offset,
            arena.open_digests.offset,
        );
        let log_positions = arena.layout.logs().0;
        let highs = 1_u64 << (log_positions - log_positions.min(LOW_BITS));
        let launch_queries = u32::try_from(queries).map_err(geometry)?;
        let groups = u64::from(launch_queries.div_ceil(REGENERATE_GROUP));
        let target = (REGENERATE_BLOCKS / groups).clamp(1, highs);
        let mut launches = vec![ArenaLaunch::Regenerate {
            message: arena.rows.offset,
            tables: arena.banks.tables,
            steps: steps_at,
            positions: index_at,
            leaves: arena.groups.offset,
            domain: leaves,
            log_positions,
            queries: launch_queries,
            slabs: 1 << target.ilog2(),
        }];
        if siblings > 0 {
            let count = siblings as u64;
            launches.push(ArenaLaunch::Digests {
                nodes: arena.tree.offset,
                nodes_len: nodes,
                indices: index_at,
                indices_len: indices.len() as u64,
                output: digests_at,
                first: queries as u64,
                count,
                blocks: blocks_for(count * 4).map_err(geometry)?,
            });
        }
        arena.admit(&launches).map_err(backend)?;
        let stream = &*self.stream;
        stream.upload(index_at, indices).map_err(backend)?;
        let steps = if arena.steps.is_empty() {
            &[0, 0][..]
        } else {
            &arena.steps
        };
        stream.upload(steps_at, steps).map_err(backend)?;
        let group_bytes = queries as u64 * LEAF_BYTES;
        stream
            .zero(arena.groups.offset, group_bytes)
            .map_err(backend)?;
        run(stream, &launches)?;
        Ok(QueryReads([
            (arena.groups.offset, queries * LEAF_WORDS as usize),
            (digests_at, siblings * 4),
        ]))
    }
}

impl LevelZeroOracle for ResidentLevelZero {
    type Error = FoldedWhirError;
    type Commands = Self;

    fn with_open<R>(
        mut self,
        finish: impl FnOnce(&mut Self) -> Result<R, Failure>,
    ) -> Result<R, Failure> {
        finish(&mut self)
    }
}

impl LevelZeroQueries for ResidentLevelZero {
    type Error = FoldedWhirError;

    fn prepare_static(
        &mut self,
        state: &StaticProverState,
    ) -> Result<Option<OracleBinding>, Failure> {
        let Some(layout) = self
            .arena
            .static_layout
            .as_ref()
            .filter(|_| self.other.is_none())
        else {
            return refuse(FoldedWhirError::Binding);
        };
        let arena = &layout.arena;
        if state.geometry() != layout.geometry
            || state.hash_suite() != arena.layout.hash_suite()
            || state.rows().len() != arena.row_count
        {
            return refuse(FoldedWhirError::Binding);
        }
        let key = StaticKey {
            geometry: state.geometry(),
            suite: state.hash_suite(),
            root: state.root(),
        };
        if layout
            .expected
            .as_ref()
            .is_some_and(|expected| expected != &key)
        {
            return refuse(FoldedWhirError::Binding);
        }
        let mut cache = lock(&layout.cache);
        StaticCache::stage(
            &mut cache,
            &*self.stream,
            arena.rows.offset,
            &key,
            state.rows(),
        )
        .map_err(backend)?;
        if matches!(*cache, Some(StaticCache::Staged(_))) {
            let _span =
                tracing::info_span!("cuda.whir.static_commit", bytes = arena.rows.bytes).entered();
            let launches = arena.encoding().map_err(backend)?;
            arena.admit(&launches).map_err(backend)?;
            self.stream
                .upload(arena.scratch.offset, &layout.bases)
                .map_err(backend)?;
            run(&*self.stream, &launches)?;
            let mut root = [0; 4];
            self.stream
                .download(arena.tree.end() - DIGEST_BYTES, &mut root)
                .map_err(backend)?;
            if root.map(u64::to_le_bytes).as_flattened() != key.root {
                *cache = None;
                return refuse(FoldedWhirError::Binding);
            }
            *cache = Some(StaticCache::Authenticated(key));
        }
        let binding = layout.binding.clone();
        self.other = Some(Box::new(Self {
            static_active: true,
            ..Self::new(Arc::clone(&self.stream), arena.clone(), binding.clone())
        }));
        Ok(Some(binding))
    }

    fn select_static(&mut self, active: bool) -> Result<(), Failure> {
        if self.static_active != active {
            let Some(mut other) = self.other.take() else {
                return refuse(FoldedWhirError::Binding);
            };
            std::mem::swap(self, &mut other);
            std::mem::swap(&mut self.query_reads, &mut other.query_reads);
            self.other = Some(other);
        }
        Ok(())
    }

    fn compact_bridges(&self) -> bool {
        self.keeps_scalar_levels()
    }

    fn keeps_scalar_levels(&self) -> bool {
        self.other.is_some() || self.stream.context().is_some()
    }

    fn gather(&mut self, request: LevelZeroQueryRequest) -> Result<QueryReadback, Failure> {
        let _span = self.query_span(&request).entered();
        self.submit_query(&request)?.download(&*self.stream)
    }

    fn enqueue_gather(&mut self, request: LevelZeroQueryRequest) -> Result<QueryReply, Failure> {
        let Some(oracle) = self.arena.readback_oracle else {
            return self.gather(request).map(QueryReply::Ready);
        };
        let _span = self.query_span(&request).entered();
        let reads = self.submit_query(&request)?;
        if let Some(index) = self
            .stream
            .defer_download(&mut self.query_reads, oracle, reads.0)
            .map_err(backend)?
        {
            Ok(QueryReply::Deferred(index))
        } else {
            Ok(QueryReply::Ready(reads.download(&*self.stream)?))
        }
    }

    fn collect_gathers(&mut self) -> Result<Vec<QueryReadback>, Failure> {
        let _span = tracing::info_span!("cuda.whir.open.query_readback").entered();
        let words = self
            .stream
            .collect_downloads(&self.query_reads)
            .map_err(backend)?;
        self.query_reads = QueryQueue::default();
        Ok(words.into_iter().map(QueryReadback::new).collect())
    }

    fn searches_grinds(&self) -> bool {
        true
    }

    /// Grinds every opening nonce on the device from the prepared Keccak
    /// lanes in the "WHIR open" region's grind part. The kernel finds the
    /// least passing nonce in `[0, bits.nonce_bound())`; PCS checks it before
    /// absorbing it. Span `cuda.whir.open.grind` times the upload, launch and
    /// the 24-byte control readback.
    fn search_grind(
        &mut self,
        site: GrindSite,
        snapshot: &PreparedPow,
    ) -> Result<GrindSearch, Failure> {
        let span = tracing::info_span!("cuda.whir.open.grind");
        if !span.is_disabled() {
            self.stream.sync_compute().map_err(backend)?;
        }
        let _span = span.entered();
        grind_on(&*self.stream, &self.arena, site, snapshot).map(GrindSearch::Answered)
    }

    fn folds_level_zero(&self) -> bool {
        true
    }

    fn folds_snapshot_level_zero(&self) -> bool {
        self.folds_level_zero()
    }

    fn batches_affine_levels(&self) -> bool {
        self.stream
            .context()
            .is_some_and(|ctx| ctx.device().plan.whir_schedule.is_some())
    }

    fn run_affine_level(
        &mut self,
        input: AffineLevelInput,
        schedule: &TranscriptSchedule,
        start: &EndState,
    ) -> Result<Run, Failure> {
        let Some(ctx) = self.stream.context().filter(|_| self.fold.is_none()) else {
            return refuse(FoldedWhirError::Binding);
        };
        let joined = matches!(&input, AffineLevelInput::Joined(_));
        let zero = matches!(&input, AffineLevelInput::Zero(_));
        let _span = self.window_span(zero);
        let (fold, launches) = match input {
            AffineLevelInput::Zero(request) if request.is_for(&self.binding) => {
                DeviceFold::prepare_zero(&*self.stream, &self.arena, &request)?
            }
            AffineLevelInput::Induced(request) => {
                let Some(levels) = self.levels.as_mut() else {
                    return refuse(FoldedWhirError::Binding);
                };
                levels.prepare(&*self.stream, &self.arena, &request)?
            }
            AffineLevelInput::Joined(request) => {
                let Some(levels) = self.levels.as_mut() else {
                    return refuse(FoldedWhirError::Binding);
                };
                levels.prepare_join(&*self.stream, &self.arena, &request)?
            }
            AffineLevelInput::Zero(_) => return refuse(FoldedWhirError::Binding),
        };
        let rounds = fold.rounds();
        let mut overflow = self
            .levels
            .as_ref()
            .is_some_and(|levels| levels.keeps(levels.level()))
            .then(|| vec![F128::default(); rounds]);
        self.stream.fence_into_compute().map_err(backend)?;
        let _batch = (zero && !self.static_active)
            .then(|| tracing::info_span!("cuda.whir.open.level_zero_batch").entered());
        let (fold, receipt) = match super::batch::run(
            ctx,
            &self.arena,
            fold,
            &launches,
            schedule,
            start,
            overflow.as_deref_mut(),
        ) {
            Ok(result) => result,
            Err(err) => {
                let _ = ctx.sync();
                return Err(err);
            }
        };
        if zero && !self.static_active {
            telemetry::whir_level_zero_rounds(rounds as u64);
        }
        self.fold = Some(match overflow {
            Some(values) => OpeningFold::KeptOverflow(values),
            None => OpeningFold::Affine(fold),
        });
        if joined {
            telemetry::whir_interleaves(1);
        }
        Ok(receipt)
    }

    fn run_scalar_window(
        &mut self,
        input: Option<AffineLevelInput>,
        schedule: &TranscriptSchedule,
        start: &EndState,
    ) -> Result<Run, Failure> {
        let zero = matches!(&input, Some(AffineLevelInput::Zero(_)));
        let _span = self.window_span(zero);
        let closing = input.is_none();
        let (fold, setup) = if let Some(input) = input {
            self.scalar_setup(input)?
        } else {
            let Some(OpeningFold::Closing(fold)) = self.fold.take() else {
                return refuse(FoldedWhirError::Binding);
            };
            (fold, Vec::new())
        };
        if closing != fold.closing_window() {
            return refuse(FoldedWhirError::Geometry);
        }
        let ctx = self
            .stream
            .context()
            .ok_or_else(|| backend(FoldedWhirError::Binding))?;
        let rounds = fold.rounds();
        self.stream.fence_into_compute().map_err(backend)?;
        let _batch = (zero && !self.static_active)
            .then(|| tracing::info_span!("cuda.whir.open.level_zero_batch").entered());
        let (fold, receipt) =
            match super::batch::run_scalar(ctx, &self.arena, fold, &setup, schedule, start) {
                Ok(result) => result,
                Err(err) => {
                    let _ = ctx.sync();
                    return Err(err);
                }
            };
        self.fold = (!closing).then_some(OpeningFold::Scalar(fold));
        telemetry::whir_scalar_windows(1);
        if zero && !self.static_active {
            telemetry::whir_level_zero_rounds(rounds as u64);
        }
        Ok(receipt)
    }

    /// Writes the bridge weight into the fold parts and reduces the first
    /// round's record; the rows stay read-only. Span `cuda.whir.open.fold`
    /// times each of the fold's calls.
    fn begin_level_zero(&mut self, request: LevelZeroFold) -> Result<[F128; 4], Failure> {
        let _span = tracing::info_span!("cuda.whir.open.fold").entered();
        if !request.is_for(&self.binding) || self.fold.is_some() {
            return refuse(FoldedWhirError::Binding);
        }
        let (fold, record) = DeviceFold::begin(&*self.stream, &self.arena, &request)?;
        self.fold = Some(OpeningFold::Affine(fold));
        Ok(record)
    }

    fn bind_level_zero(&mut self, challenges: [F128; 2]) -> Result<Option<[F128; 4]>, Failure> {
        let _span = self.fold_span();
        let Some(OpeningFold::Affine(fold)) = self.fold.as_mut() else {
            return refuse(FoldedWhirError::Binding);
        };
        fold.bind(&*self.stream, &self.arena, challenges)
    }

    fn folds_level_zero_scalar(&self) -> bool {
        true
    }

    fn begin_scalar_level(
        &mut self,
        input: AffineLevelInput,
    ) -> Result<Option<[F128; 2]>, Failure> {
        let _span = tracing::info_span!("cuda.whir.open.fold_levels").entered();
        let (fold, launches) = self.scalar_setup(input)?;
        let (fold, record) = fold.begin_prepared(&*self.stream, &self.arena, &launches)?;
        self.fold = Some(OpeningFold::Scalar(fold));
        Ok(record)
    }

    fn begin_level_zero_scalar(
        &mut self,
        request: LevelZeroFold,
    ) -> Result<Option<[F128; 2]>, Failure> {
        let _span = self.fold_span();
        if !request.is_for(&self.binding) || self.fold.is_some() {
            return refuse(FoldedWhirError::Binding);
        }
        let (fold, record) = ScalarFold::begin(&*self.stream, &self.arena, &request)?;
        self.fold = Some(OpeningFold::Scalar(fold));
        Ok(record)
    }

    fn bind_level_zero_scalar(&mut self, challenge: F128) -> Result<Option<[F128; 2]>, Failure> {
        let _span = self.fold_span();
        match self.fold.as_mut() {
            Some(OpeningFold::Scalar(fold)) => fold.bind(&*self.stream, &self.arena, challenge),
            Some(OpeningFold::Closing(fold)) => {
                let next = fold.bind(&*self.stream, &self.arena, challenge)?;
                if next.is_none() {
                    self.fold = None;
                }
                Ok(next)
            }
            _ => refuse(FoldedWhirError::Binding),
        }
    }

    fn finish_terminal(
        &mut self,
        rounds: usize,
        scheduled: bool,
    ) -> Result<Option<TerminalFold>, Failure> {
        if !self.keeps_scalar_levels() {
            return Ok(None);
        }
        let _span = self.fold_span();
        if self
            .levels
            .as_ref()
            .is_some_and(|levels| levels.keeps(levels.level()))
        {
            return refuse(FoldedWhirError::Binding);
        }
        let (fold, terminal) = match self.fold.take() {
            Some(OpeningFold::Affine(fold)) => {
                fold.finish_terminal(&*self.stream, &self.arena, rounds, scheduled)?
            }
            Some(OpeningFold::Scalar(fold)) => {
                fold.finish_terminal(&*self.stream, &self.arena, rounds, scheduled)?
            }
            _ => return refuse(FoldedWhirError::Binding),
        };
        if self.stream.context().is_some() {
            telemetry::whir_terminal_d2h(size_of_val(terminal.message.as_slice()) as u64);
        }
        self.fold = Some(OpeningFold::Closing(fold));
        Ok(Some(terminal))
    }

    fn finish_level_zero(&mut self) -> Result<LevelZeroFolds, Failure> {
        let _span = self.fold_span();
        let level = self.levels.as_ref().map_or(0, KeptLevels::level);
        if self
            .levels
            .as_ref()
            .is_some_and(|levels| levels.keeps(level))
        {
            return refuse(FoldedWhirError::Binding);
        }
        if self.keeps_scalar_levels() {
            return refuse(FoldedWhirError::Binding);
        }
        match self.fold.take() {
            Some(OpeningFold::Affine(fold)) => fold.finish(&*self.stream, &self.arena),
            Some(OpeningFold::Scalar(fold)) => fold.finish(&*self.stream, &self.arena),
            _ => refuse(FoldedWhirError::Binding),
        }
    }

    /// Plans the later levels in the fold part once, before level 0's fold.
    fn keeps_later_levels(&mut self, schedule: &Schedule) -> bool {
        if self.fold.is_some() || self.levels.is_some() {
            return false;
        }
        self.levels = KeptLevels::plan(&self.arena, schedule);
        self.levels.is_some()
    }

    fn keeps_affine_prefix(
        &mut self,
        schedule: &Schedule,
        export_level: usize,
        entrance_queries: Option<usize>,
    ) -> bool {
        let Some(queries) = entrance_queries else {
            return export_level.checked_add(1) == Some(schedule.levels().len())
                && self.keeps_later_levels(schedule);
        };
        if self.fold.is_some() || self.levels.is_some() {
            return false;
        }
        self.levels = KeptLevels::plan_prefix(&self.arena, schedule, export_level, queries);
        self.levels.is_some()
    }

    /// Plans a join's kept trace levels, joined oracle and tail in the fold
    /// part once, before level 0's fold.
    fn keeps_joined_levels(&mut self, levels: &JoinedLevels<'_>) -> bool {
        if self.fold.is_some() || self.levels.is_some() {
            return false;
        }
        self.levels = KeptLevels::plan_join(&self.arena, levels);
        self.levels.is_some()
    }

    fn induces_static_join(&self) -> bool {
        self.stream.context().is_some()
            && self
                .levels
                .as_ref()
                .is_some_and(KeptLevels::induces_static_join)
    }

    /// Interleaves and encodes the joined message. Span
    /// `cuda.whir.open.regen_ntt` times it as it does a kept level's encode.
    fn encode_join(&mut self, request: JoinEncode<'_>) -> Result<Digest, Failure> {
        let _span = tracing::info_span!("cuda.whir.open.regen_ntt").entered();
        let Some(levels) = self.levels.as_mut().filter(|_| self.fold.is_none()) else {
            return refuse(FoldedWhirError::Binding);
        };
        self.arena.entrance = self
            .other
            .as_ref()
            .filter(|other| other.static_active && other.fold.is_none())
            .and_then(|other| other.levels.as_ref())
            .and_then(KeptLevels::entrance);
        levels.encode_join(&*self.stream, &self.arena, &request)
    }

    /// Builds the joined weight and reduces the tail's first record. Span
    /// `cuda.whir.open.fold_levels`.
    fn begin_join(&mut self, request: JoinTail) -> Result<[F128; 4], Failure> {
        let _span = tracing::info_span!("cuda.whir.open.fold_levels").entered();
        let Some(levels) = self.levels.as_mut().filter(|_| self.fold.is_none()) else {
            return refuse(FoldedWhirError::Binding);
        };
        let (fold, launches) = levels.prepare_join(&*self.stream, &self.arena, &request)?;
        run(&*self.stream, &launches)?;
        if self.stream.context().is_some() {
            telemetry::whir_interleaves(1);
        }
        let record = record(&*self.stream, &self.arena.banks)?;
        self.fold = Some(OpeningFold::Affine(fold));
        Ok(record)
    }

    fn finish_kept_level(&mut self) -> Result<Vec<F128>, Failure> {
        let _span = self.fold_span();
        let level = self.levels.as_ref().map(KeptLevels::level);
        if !level.is_some_and(|level| self.levels.as_ref().is_some_and(|l| l.keeps(level))) {
            return refuse(FoldedWhirError::Binding);
        }
        match self.fold.take() {
            Some(OpeningFold::KeptOverflow(values)) => Ok(values),
            Some(OpeningFold::Affine(fold)) => fold.finish_kept(&*self.stream, &self.arena),
            Some(OpeningFold::Scalar(fold)) => {
                let _ = fold.finish_kept(&self.arena)?;
                Ok(Vec::new())
            }
            _ => refuse(FoldedWhirError::Binding),
        }
    }

    /// Encodes the held message with the additive NTT, then hashes its tree.
    /// Span `cuda.whir.open.regen_ntt` times the upload, launches and the
    /// 32-byte root readback.
    fn encode_level(&mut self, request: LevelEncode<'_>) -> Result<Digest, Failure> {
        let _span = tracing::info_span!("cuda.whir.open.regen_ntt").entered();
        let Some(levels) = self.levels.as_mut().filter(|_| self.fold.is_none()) else {
            return refuse(FoldedWhirError::Binding);
        };
        levels.encode(&*self.stream, &self.arena, &request)
    }

    fn level_samples(&mut self, request: LevelSamples) -> Result<Vec<F128>, Failure> {
        let _span = tracing::info_span!("cuda.whir.open.fold_levels").entered();
        let Some(levels) = self.levels.as_ref().filter(|_| self.fold.is_none()) else {
            return refuse(FoldedWhirError::Binding);
        };
        levels.samples(&*self.stream, &self.arena, &request)
    }

    /// Induces the next weight in place and reduces the level's first record.
    /// Span `cuda.whir.open.fold_levels` times each kept level's fold calls.
    fn begin_level(&mut self, request: LevelInduction) -> Result<[F128; 4], Failure> {
        let _span = tracing::info_span!("cuda.whir.open.fold_levels").entered();
        let Some(levels) = self.levels.as_mut().filter(|_| self.fold.is_none()) else {
            return refuse(FoldedWhirError::Binding);
        };
        let (fold, record) = levels.begin(&*self.stream, &self.arena, &request)?;
        self.fold = Some(OpeningFold::Affine(fold));
        Ok(record)
    }
}
