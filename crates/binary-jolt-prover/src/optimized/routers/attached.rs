mod identity;
pub(crate) use identity::CycleIdentityPlan;
#[cfg(all(test, feature = "test-utils"))]
use identity::ReadEndpoint;
use identity::{ReadExtraction, SourceIdentity};

use super::links::{LinkBanks, LinkCycleTerms, LinkExtras};
use super::*;
use crate::bitz::bridge::native::ReflectedPairs;
use crate::bitz::bridge::sources::{
    Fetched, NativeAffine, NativeKind, ReadColumn, ReadColumns, SourceColumn,
};
use crate::plane::BinaryJoltWitness;
use crate::public_tables::advice_imm;
use crate::stages::hosted::device::{CycleProjectionSpec, CycleTermsSpec};
use binary_jolt_arith::BitLinearMap;
use binary_jolt_kernels::router::claims::{
    claims_pass_with_grouped_reads, GroupedReads, PackedReadGroup, PackedReadMask,
    MAX_PACKED_READ_BITS,
};
use binary_jolt_kernels::router::cycle::{
    AttachmentGroup, AttachmentTerm, CycleAttachmentChannel, CycleAttachments, SparseCycleColumn,
};
use binary_jolt_kernels::router::lift::{
    source_lift_deferred, source_lift_deferred_with, DeferredCycleLift, RetainedWordLifts, WordTile,
};
use binary_jolt_verifier::bitz::bridge::claims::SourceGather;
use binary_jolt_verifier::bitz::bridge::claims::{SourceId, SourceShape};
use binary_jolt_verifier::bitz::bridge::gather::SourceIndex;
use binary_jolt_verifier::bitz::bridge::reads::Read;
use binary_jolt_verifier::points::WordLift;
use jolt_field::One;
use jolt_kernels::ApplyState;
use jolt_poly::TensorEqTable;
use std::cell::RefCell;
#[cfg(test)]
use std::sync::atomic::Ordering;
use std::sync::Weak;

#[derive(Default)]
pub(crate) struct CycleCompletion {
    channel: OnceLock<CompletionChannel>,
    extraction: OnceLock<CycleReadClaims>,
}

enum CompletionChannel {
    Host(CycleAttachmentChannel),
}

pub(crate) struct CycleReadClaims {
    pub point: Vec<F128>,
    pub equality: TensorEqTable<F128>,
    pub reads: Vec<F128>,
}

impl CycleCompletion {
    pub fn round(
        &self,
        round: usize,
        claim: F128,
    ) -> Result<UnivariatePoly<F128>, SumcheckError<F128>> {
        match self.channel.get().ok_or(RouterAdapterError::Unfinished)? {
            CompletionChannel::Host(channel) => {
                channel.round(round, claim).map_err(SumcheckError::backend)
            }
        }
    }

    pub fn sources(&self) -> Result<&[F128], SumcheckError<F128>> {
        match self.channel.get().ok_or(RouterAdapterError::Unfinished)? {
            CompletionChannel::Host(channel) => channel.endpoints().map_err(SumcheckError::backend),
        }
    }

    pub fn claims(&self) -> Result<&CycleReadClaims, SumcheckError<F128>> {
        self.extraction
            .get()
            .ok_or_else(|| RouterAdapterError::Unfinished.into())
    }
}

pub(crate) struct CycleProjectionData {
    pub gathers: Vec<SourceGather>,
    pub alphas: Vec<F128>,
    pub record_cycles: Arc<Vec<usize>>,
}

pub(crate) struct RegisterCycleTerms {
    pub columns: Vec<SourceColumn>,
    pub weights: Vec<SparseCycleColumn>,
    /// Present for a binary gather, even before its first join. For shared
    /// sources, separate terms preserve each family's shared cycle indices.
    pub extra_weights: Option<Vec<(usize, SparseCycleColumn)>>,
    pub reads: ReadColumns,
    pub completion: Arc<CycleCompletion>,
    pub r_bit: Vec<F128>,
    pub projection: Option<CycleProjectionData>,
}

impl<D: DigitWord> CycleState<D> {
    fn check_registration_open(&self) -> Result<(), KernelError<F128>> {
        if matches!(self, Self::Unprepared) {
            Ok(())
        } else {
            Err(KernelError::Lifecycle {
                resource: "router cycle terms",
                violation: LifecycleViolation::AlreadyTaken,
            })
        }
    }
}

impl<D: DigitWord> ApplyState<RegisterCycleTerms> for BinaryProofState<D> {
    type Output = Result<(), KernelError<F128>>;

    fn apply_state(&mut self, request: RegisterCycleTerms) -> Self::Output {
        self.cycle.check_registration_open()?;
        self.cycle = CycleState::Registered(Box::new(request));
        Ok(())
    }
}

impl<D: DigitWord> BinaryProofState<D> {
    /// The bridge's registered router inputs before the native core takes them.
    pub fn device_cycle_terms(&self) -> Option<CycleTermsSpec<'_>> {
        let CycleState::Registered(terms) = &self.cycle else {
            return None;
        };
        Some(CycleTermsSpec {
            group_key: Arc::as_ptr(&terms.completion).addr(),
            r_bit: &terms.r_bit,
            columns: &terms.columns,
            weights: &terms.weights,
            extra_weights: terms.extra_weights.as_deref().unwrap_or_default(),
            read_columns: &terms.reads.columns,
            read_order: &terms.reads.order,
        })
    }

    /// The bridge's mapped-gather projection inputs before the router core takes them.
    pub fn device_cycle_projection(&self) -> Option<CycleProjectionSpec<'_>> {
        let CycleState::Registered(terms) = &self.cycle else {
            return None;
        };
        let proj = terms.projection.as_ref()?;
        Some(CycleProjectionSpec {
            gathers: &proj.gathers,
            alphas: &proj.alphas,
            record_cycles: &proj.record_cycles,
        })
    }
}

pub(super) struct AttachedReads {
    reads: ReadExtraction,
    completion: Arc<CycleCompletion>,
    words: Vec<(usize, usize)>,
}

pub(super) struct AttachedLift {
    pub(super) source: DeferredCycleLift,
    pub(super) words: RetainedWordLifts,
    pub(super) terms: Option<CycleAttachments>,
    pub(super) reads: Option<AttachedReads>,
}

enum AttachedEvaluation {
    NativeWord(usize),
    NativeAffine {
        word: usize,
        read: usize,
        relation: NativeAffine,
    },
    ReadColumn(SourceColumn),
    /// The Advice or Imm output of one row projection over `witness`: the
    /// pair's `lead` extra fetches each tile row, and the other reads it back.
    Fetched {
        column: SourceColumn,
        witness: Arc<BinaryJoltWitness>,
        field: usize,
        lead: bool,
    },
}

impl AttachedEvaluation {
    /// Pairs the lazy Advice and Imm columns over one witness into one row
    /// projection. A lone fetched column keeps reading its own rows.
    fn share_fetched_rows(extras: &mut [Self]) {
        let fetched = |field: Fetched| {
            extras.iter().position(|extra| {
                matches!(extra, Self::ReadColumn(column)
                    if column.values.fetched().is_some_and(|(own, _)| own == field))
            })
        };
        let (Some(advice), Some(imm)) = (fetched(Fetched::Advice), fetched(Fetched::Imm)) else {
            return;
        };
        let witness = |index: usize| match &extras[index] {
            Self::ReadColumn(column) => column.values.fetched().map(|(_, w)| Arc::clone(w)),
            _ => None,
        };
        let (Some(witness), Some(other)) = (witness(advice), witness(imm)) else {
            return;
        };
        if !Arc::ptr_eq(&witness, &other) {
            return;
        }
        for (index, field) in [(advice, 0), (imm, 1)] {
            if let Self::ReadColumn(column) = &extras[index] {
                extras[index] = Self::Fetched {
                    column: column.clone(),
                    witness: Arc::clone(&witness),
                    field,
                    lead: index == advice.min(imm),
                };
            }
        }
    }
}

/// Writes a source's words at a tile's cycles: lifted at `r_bit` for a word
/// source, embedded for a scalar one.
fn write_source(
    source: SourceId,
    lift: &BitLinearMap<F128>,
    words: impl Iterator<Item = u64>,
    out: &mut [F128],
) {
    match source.shape() {
        SourceShape::Word => {
            for (out, word) in out.iter_mut().zip(words) {
                *out = lift.evaluate(word);
            }
        }
        SourceShape::Scalar => {
            for (out, word) in out.iter_mut().zip(words) {
                *out = source.embed_scalar(word);
            }
        }
    }
}

/// One tile's fetched `[Advice, Imm]` rows on this thread. `DeferredTiles::fill`
/// evaluates a tile's extras in index order on one thread, so the pair's
/// follower finds its lead's rows here; at most one tile is held.
#[derive(Default)]
struct FetchedTile {
    key: Option<(usize, usize, usize)>,
    rows: Vec<[u64; 2]>,
}

/// The deferred callbacks for one tile run on the same thread. The weak
/// reference keeps the cache key unique without retaining the replay.
#[derive(Default)]
struct ReflectedTile {
    owner: Weak<ReflectedPairs>,
    start: usize,
    rows: Vec<[u64; 3]>,
}

impl ReflectedTile {
    fn rows(&mut self, pairs: &Arc<ReflectedPairs>, start: usize, count: usize) -> &[[u64; 3]] {
        if self.owner.as_ptr() != Arc::as_ptr(pairs)
            || self.start != start
            || self.rows.len() != count
        {
            self.rows.resize(count, [0; 3]);
            pairs.tile(start, &mut self.rows);
            self.owner = Arc::downgrade(pairs);
            self.start = start;
        }
        &self.rows
    }
}

thread_local! {
    static REFLECTED_TILE: RefCell<ReflectedTile> = RefCell::default();
    static FETCHED_TILE: RefCell<FetchedTile> = RefCell::default();
}

pub(crate) fn clear_router_tile_caches() -> Result<(), &'static str> {
    let clear = || -> Result<(), &'static str> {
        let reflected = REFLECTED_TILE.with(|cell| {
            cell.try_borrow_mut()
                .map(|mut tile| *tile = ReflectedTile::default())
                .map_err(|_| "router REFLECTED_TILE cache still borrowed during cleanup")
        });
        let fetched = FETCHED_TILE.with(|cell| {
            cell.try_borrow_mut()
                .map(|mut tile| *tile = FetchedTile::default())
                .map_err(|_| "router FETCHED_TILE cache still borrowed during cleanup")
        });
        reflected.and(fetched)
    };
    let mut error = clear().err();
    for worker_result in rayon::broadcast(|_| clear()) {
        if let Err(err) = worker_result {
            let _ = error.get_or_insert(err);
        }
    }
    match error {
        None => Ok(()),
        Some(err) => Err(err),
    }
}

#[cfg(feature = "test-utils")]
pub(crate) fn router_tile_caches_empty() -> bool {
    let empty = || {
        let reflected = REFLECTED_TILE.with(|cell| {
            let tile = cell.borrow();
            tile.owner.strong_count() == 0
                && tile.owner.weak_count() == 0
                && tile.start == 0
                && tile.rows.is_empty()
                && tile.rows.capacity() == 0
        });
        let fetched = FETCHED_TILE.with(|cell| {
            let tile = cell.borrow();
            tile.key.is_none() && tile.rows.is_empty() && tile.rows.capacity() == 0
        });
        reflected && fetched
    };
    empty() && rayon::broadcast(|_| empty()).into_iter().all(|ok| ok)
}

#[cfg(feature = "test-utils")]
pub(crate) fn seed_router_tile_caches_for_test() {
    let seed = || {
        REFLECTED_TILE.with(|cell| {
            let mut tile = cell.borrow_mut();
            tile.start = 1;
            tile.rows = vec![[1, 2, 3]];
        });
        FETCHED_TILE.with(|cell| {
            let mut tile = cell.borrow_mut();
            tile.key = Some((1, 1, 1));
            tile.rows = vec![[4, 5]];
        });
    };
    seed();
    let _ = rayon::broadcast(|_| seed());
}

impl FetchedTile {
    /// The rows at `count` cycles from `start`. The lead fetches them; the
    /// follower reuses the lead's rows for the same tile, else fetches.
    #[expect(
        clippy::expect_used,
        reason = "the witness replay rejects an invalid fetch at every cycle"
    )]
    fn rows(
        &mut self,
        witness: &Arc<BinaryJoltWitness>,
        lead: bool,
        start: usize,
        count: usize,
    ) -> &[[u64; 2]] {
        let key = Some((Arc::as_ptr(witness) as usize, start, count));
        if lead || self.key != key {
            self.rows.clear();
            let rows = &mut self.rows;
            witness
                .fetched_rows(start, count, |row| {
                    rows.push(advice_imm(row.expect("validated bytecode fetch")));
                })
                .expect("validated bytecode fetch");
        }
        self.key = if lead { key } else { None };
        &self.rows
    }
}

impl RegisterCycleTerms {
    pub(crate) fn has_extra_weights(&self) -> bool {
        self.extra_weights
            .as_ref()
            .is_some_and(|weights| !weights.is_empty())
    }

    pub(crate) fn take_attachment(&mut self) -> (Vec<SparseCycleColumn>, AttachmentGroup) {
        let mut group = AttachmentGroup::pairwise(self.columns.len());
        let mut weights = std::mem::take(&mut self.weights);
        for (slot, column) in self.extra_weights.take().into_iter().flatten() {
            group.terms.push(AttachmentTerm {
                source: Some(slot),
                weight: weights.len(),
                coefficient: F128::one(),
            });
            weights.push(column);
        }
        (weights, group)
    }

    /// Return the source slots for the appended registration and the number
    /// of reads preceding it in the wire stream.
    pub(crate) fn join(&mut self, other: Self) -> Result<(Vec<usize>, usize), KernelError<F128>> {
        if self.r_bit != other.r_bit {
            return Err(KernelError::Lifecycle {
                resource: "router cycle terms",
                violation: LifecycleViolation::PointMismatch,
            });
        }
        if other.has_extra_weights()
            || other.columns.len() != other.weights.len()
            || self.columns.len() != self.weights.len()
        {
            return Err(KernelError::InvariantViolation {
                reason: "expected an unjoined router cycle registration",
            });
        }
        if other.extra_weights.is_some() && self.extra_weights.is_none() {
            self.extra_weights = Some(Vec::new());
        }
        self.projection = None;
        let reads = self.reads.order.len();
        let read_columns = self.reads.columns.len();
        let index = SourceIndex::new(self.columns.iter().map(|column| column.source))
            .map_err(KernelError::backend)?;
        let mut slots = Vec::with_capacity(other.columns.len());
        for (column, weights) in other.columns.into_iter().zip(other.weights) {
            if let Some(slot) = index.lookup(column.source) {
                // Both columns hold the same trace values; keep the one
                // already read, so the lift fetches no row twice.
                if column.values.retained_bytes() > self.columns[slot].values.retained_bytes() {
                    self.columns[slot] = column;
                }
                if let Some(extra) = &mut self.extra_weights {
                    if self.weights[slot].domain_len() != weights.domain_len() {
                        return Err(KernelError::InvariantViolation {
                            reason: "joined cycle weight domain mismatch",
                        });
                    }
                    extra.push((slot, weights));
                } else {
                    self.weights[slot]
                        .add(weights)
                        .map_err(KernelError::backend)?;
                }
                slots.push(slot);
            } else {
                slots.push(self.columns.len());
                self.columns.push(column);
                self.weights.push(weights);
            }
        }
        self.reads.columns.extend(other.reads.columns);
        self.reads.order.extend(
            other
                .reads
                .order
                .into_iter()
                .map(|index| read_columns + index),
        );
        Ok((slots, reads))
    }

    /// Checks the registration against the core's trace and point, prepares
    /// its sparse sources, and plans its native extraction.
    fn banks<D: DigitWord>(
        mut self,
        trace: &ValidatedTrace<TraceView<D>>,
        x: &[F128],
        log_t: usize,
    ) -> Result<BridgeBanks, KernelError<F128>> {
        if x.get(..6) != Some(self.r_bit.as_slice()) {
            return Err(KernelError::Lifecycle {
                resource: "router cycle terms",
                violation: LifecycleViolation::PointMismatch,
            });
        }
        let length = 1usize << log_t;
        if trace.source().cycles() != length {
            return Err(KernelError::InvariantViolation {
                reason: "attached source trace domain mismatch",
            });
        }
        let (weights, group) = self.take_attachment();
        let identity = CycleIdentityPlan::new(self.reads, &self.columns, trace.source().as_ref())?;
        let mut sources = Vec::with_capacity(self.columns.len());
        let mut word_lift = None;
        let mut words = Vec::new();
        for (slot, column) in self.columns.iter().enumerate() {
            if let SourceIdentity::NativeWord(word) = identity.sources[slot] {
                words.push((word, slot));
            }
            let source = if let Some(entries) = column.values.sparse_entries() {
                let entries = match column.source.shape() {
                    SourceShape::Scalar => entries
                        .iter()
                        .map(|&(cycle, value)| (cycle, column.source.embed_scalar(value)))
                        .collect(),
                    SourceShape::Word => {
                        let lift = match &word_lift {
                            Some(lift) => lift,
                            None => word_lift
                                .insert(WordLift::new(&self.r_bit).map_err(KernelError::backend)?),
                        };
                        entries
                            .iter()
                            .map(|&(cycle, value)| (cycle, lift.evaluate(value)))
                            .collect()
                    }
                };
                Some(SparseCycleColumn::new(log_t, entries).map_err(KernelError::backend)?)
            } else {
                None
            };
            tracing::info!(
                source = ?column.source,
                domain = length,
                retained_bytes = source.as_ref().map_or(0, SparseCycleColumn::retained_bytes),
                deferred = source.is_none(),
                owner = "native cycle sources",
                "native attached allocation inventory"
            );
            sources.push(source);
        }
        #[cfg(feature = "trace-timing")]
        for (column, source) in self.columns.iter().enumerate() {
            tracing::info!(name: "router.cycles.attachment_source", column, source = ?source.source);
        }
        let deferred = (self.columns.into_iter().zip(identity.sources).zip(&sources))
            .filter_map(|(column, prepared)| prepared.is_none().then_some(column))
            .collect();
        Ok(BridgeBanks {
            deferred,
            sources,
            weights,
            group,
            reads: AttachedReads {
                reads: identity.reads,
                completion: self.completion,
                words,
            },
        })
    }
}

/// The bridge's banks: its deferred columns with their identities, every
/// column's sparse source, and the terms pairing sources with weights.
struct BridgeBanks {
    deferred: Vec<(SourceColumn, SourceIdentity)>,
    sources: Vec<Option<SparseCycleColumn>>,
    weights: Vec<SparseCycleColumn>,
    group: AttachmentGroup,
    reads: AttachedReads,
}

impl AttachedEvaluation {
    /// Resolves each deferred column against the tile's `native_words`.
    fn resolve(
        deferred: Vec<(SourceColumn, SourceIdentity)>,
        native_words: &[usize],
    ) -> Result<Vec<Self>, RouterError> {
        let native_slot = |word| {
            native_words
                .binary_search(&word)
                .map_err(|_| RouterError::MissingRetainedWord { word })
        };
        let mut extras = deferred
            .into_iter()
            .map(|(column, source)| match source {
                SourceIdentity::NativeWord(word) => Ok(Self::NativeWord(native_slot(word)?)),
                SourceIdentity::NativeAffine(relation) => match relation.read_word() {
                    Some(read) => Ok(Self::NativeAffine {
                        word: native_slot(relation.native_word())?,
                        read: native_slot(read)?,
                        relation,
                    }),
                    None => Ok(Self::ReadColumn(column)),
                },
                SourceIdentity::Independent { .. } => Ok(Self::ReadColumn(column)),
            })
            .collect::<Result<Vec<_>, RouterError>>()?;
        Self::share_fetched_rows(&mut extras);
        Ok(extras)
    }

    fn fill(&self, start: usize, lift: &BitLinearMap<F128>, words: WordTile<'_>, out: &mut [F128]) {
        match self {
            Self::NativeWord(word) => out.copy_from_slice(words.word(*word)),
            Self::NativeAffine {
                word,
                read,
                relation,
            } => {
                let operands = words.word(*word).iter().zip(words.word(*read));
                for (out, (&native, &read)) in out.iter_mut().zip(operands) {
                    *out = relation.evaluate(native, read);
                }
            }
            Self::ReadColumn(column) => {
                if let Some((pairs, field)) = column.values.reflected() {
                    REFLECTED_TILE.with_borrow_mut(|tile| {
                        let rows = tile.rows(pairs, start, out.len());
                        write_source(column.source, lift, rows.iter().map(|row| row[field]), out);
                    });
                } else {
                    let values = (start..).map(|cycle| column.values.word(cycle));
                    write_source(column.source, lift, values, out);
                }
            }
            Self::Fetched {
                column,
                witness,
                field,
                lead,
            } => FETCHED_TILE.with_borrow_mut(|tile| {
                #[cfg(test)]
                let _ = witness
                    .id
                    .fetch_counts()
                    .cells
                    .fetch_add(out.len(), Ordering::Relaxed);
                let rows = tile.rows(witness, *lead, start, out.len());
                let values = rows.iter().map(|row| row[*field]);
                write_source(column.source, lift, values, out);
            }),
        }
    }
}

/// Lifts the router sources with the bridge's columns and the links'
/// columns as extras of one tile pass, and groups their terms: the bridge's
/// pairwise group first, then one group per link.
pub(super) fn lift<D: DigitWord>(
    bridge: Option<RegisterCycleTerms>,
    links: Option<LinkCycleTerms>,
    trace: &ValidatedTrace<TraceView<D>>,
    (shapes, x): (&[RouterShape], &[F128]),
    log_t: usize,
) -> Result<AttachedLift, KernelError<F128>> {
    let inc = |word| word == TraceLayout::inc_word();
    if bridge.is_none() && links.is_none() {
        let (source, words) =
            source_lift_deferred(trace, shapes, x, inc).map_err(BinaryJoltKernelError::from)?;
        return Ok(AttachedLift {
            source,
            words,
            terms: None,
            reads: None,
        });
    }
    let bridge = bridge
        .map(|terms| terms.banks(trace, x, log_t))
        .transpose()?;
    if links
        .as_ref()
        .is_some_and(|links| x.get(..6) != Some(links.r_bit()))
    {
        return Err(KernelError::Lifecycle {
            resource: "router cycle links",
            violation: LifecycleViolation::PointMismatch,
        });
    }
    let (mut sources, mut weights, deferred, reads, mut groups) = match bridge {
        Some(banks) => (
            banks.sources,
            banks.weights,
            banks.deferred,
            Some(banks.reads),
            vec![banks.group],
        ),
        None => Default::default(),
    };
    let (link_extras, channels) = match links {
        Some(links) => {
            let banks = links
                .into_banks((sources.len(), weights.len()))
                .map_err(KernelError::backend)?;
            sources.extend(banks.sources);
            weights.extend(banks.weights);
            groups.extend(banks.groups);
            (Some(banks.extras), banks.channels)
        }
        None => (None, Vec::new()),
    };
    let bridge_extras = deferred.len();
    let extras = bridge_extras + link_extras.as_ref().map_or(0, LinkExtras::len);
    let (source, retained) = source_lift_deferred_with(
        trace,
        shapes,
        x,
        extras,
        move |native_words| {
            let bridge = AttachedEvaluation::resolve(deferred, native_words)?;
            let mut link_extras = link_extras;
            if let Some(links) = &mut link_extras {
                links.bind_words(native_words);
            }
            Ok(
                move |extra: usize,
                      start: usize,
                      lift: &BitLinearMap<F128>,
                      words: WordTile<'_>,
                      out: &mut [F128]| {
                    match (bridge.get(extra), &link_extras) {
                        (Some(evaluation), _) => evaluation.fill(start, lift, words, out),
                        (None, Some(links)) => {
                            links.fill(extra - bridge_extras, start, words, out);
                        }
                        (None, None) => {}
                    }
                },
            )
        },
        inc,
    )
    .map_err(BinaryJoltKernelError::from)?;
    let attachments =
        CycleAttachments::grouped(sources, weights, groups, log_t).map_err(KernelError::backend)?;
    let mut published = attachments.channels().into_iter();
    if let Some(reads) = &reads {
        let channel = published.next().ok_or(KernelError::InvariantViolation {
            reason: "the bridge's attachment group is absent",
        })?;
        reads
            .completion
            .channel
            .set(CompletionChannel::Host(channel))
            .map_err(|_| KernelError::InvariantViolation {
                reason: "router cycle terms prepared twice",
            })?;
    }
    LinkBanks::connect(channels, published).map_err(BinaryJoltKernelError::from)?;
    Ok(AttachedLift {
        source,
        words: retained,
        terms: Some(attachments),
        reads,
    })
}

impl<D: DigitWord> HostLifts<D> {
    /// Native extraction shares its equality plan and source endpoints with attached terms.
    pub(super) fn extract_attached(
        self,
        cycle_point: &[F128],
    ) -> Result<Extracted, SumcheckError<F128>> {
        let Self {
            trace,
            lifts,
            plan,
            attached,
            straddle_load,
        } = self;
        let words = host_extracted_words(straddle_load);
        let attached_values = attached
            .as_ref()
            .map(|reads| reads.completion.sources())
            .transpose()?;
        let shared_word = |word| {
            attached.as_ref().and_then(|reads| {
                reads
                    .words
                    .iter()
                    .find(|&&(index, _)| index == word)
                    .and_then(|&(_, slot)| {
                        attached_values.and_then(|values| values.get(slot)).copied()
                    })
            })
        };
        let requested: Vec<_> = words
            .iter()
            .copied()
            .filter(|word| shared_word(*word).is_none())
            .collect();
        let (output, reads, equality) = if let Some(attached) = &attached {
            let inc = lifts
                .word(TraceLayout::inc_word())
                .ok_or(RouterAdapterError::MissingIncLift)?;
            let native_inc: Vec<_> = attached
                .reads
                .columns
                .iter()
                .map(|column| {
                    column
                        .values
                        .native_for(NativeKind::read(Read::Inc), trace.source().as_ref())
                })
                .collect();
            let projections: Vec<_> = attached
                .reads
                .columns
                .iter()
                .map(|column| match column.read {
                    Read::Column(index) => column.values.packed_bit(index),
                    Read::Inc => None,
                })
                .collect();
            let mut representatives: Vec<usize> = Vec::new();
            let mut members: Vec<Vec<(usize, usize)>> = Vec::new();
            let mut independent = Vec::new();
            for (read, projection) in projections.iter().enumerate() {
                if let Some(projection) = projection {
                    let group = representatives.iter().position(|&index| {
                        projections[index]
                            .as_ref()
                            .is_some_and(|other| projection.same_word(other))
                    });
                    let group = group.unwrap_or_else(|| {
                        representatives.push(read);
                        members.push(Vec::new());
                        members.len() - 1
                    });
                    members[group].push((projection.bit(), read));
                } else {
                    independent.push(read);
                }
            }
            let packed_words = representatives
                .iter()
                .map(|&index| {
                    projections[index].ok_or(SumcheckError::MissingEvaluationSource {
                        kind: "immutable packed read",
                    })
                })
                .collect::<Result<Vec<_>, _>>()?;
            let mut masks = Vec::new();
            let mut packed_order = Vec::new();
            let mut offset = 0;
            for members in &mut members {
                members.sort_unstable();
                let mut group_masks = Vec::new();
                let mut remaining = members.as_slice();
                while let Some(&(start, _)) = remaining.first() {
                    let count =
                        remaining.partition_point(|&(bit, _)| bit < start + MAX_PACKED_READ_BITS);
                    let width = remaining[count - 1].0 - start + 1;
                    let mask = PackedReadMask::new(start, width)
                        .ok_or(KernelError::<F128>::InvariantViolation {
                            reason: "compiled packed read mask leaves its word",
                        })
                        .map_err(SumcheckError::backend)?;
                    group_masks.push(mask);
                    packed_order.extend(
                        remaining[..count]
                            .iter()
                            .map(|&(bit, read)| (read, offset + bit - start)),
                    );
                    offset += width;
                    remaining = &remaining[count..];
                }
                masks.push(group_masks);
            }
            let groups: Vec<_> = masks
                .iter()
                .map(|masks| PackedReadGroup { masks })
                .collect();
            let extracted = claims_pass_with_grouped_reads(
                &trace,
                &lifts,
                &requested,
                &plan,
                cycle_point,
                &GroupedReads {
                    reads: &|index: usize, cycle: usize| {
                        let read = independent[index];
                        let column = &attached.reads.columns[read];
                        match column.read {
                            Read::Inc if native_inc[read] => inc[cycle],
                            Read::Inc => lifts.lift_word(column.values.word(cycle)),
                            Read::Column(_) => {
                                F128::from_raw(u128::from(column.values.word(cycle) & 1))
                            }
                        }
                    },
                    read_count: independent.len(),
                    groups: &groups,
                    packed_words: &|group: usize, cycle: usize| packed_words[group].word(cycle),
                },
            )
            .map_err(BinaryJoltKernelError::from)?;
            let mut reads = vec![F128::from_raw(0); attached.reads.columns.len()];
            for (read, value) in independent.into_iter().zip(extracted.reads) {
                reads[read] = value;
            }
            for (read, packed) in packed_order {
                reads[read] = extracted.packed_bits[packed];
            }
            (extracted.output, reads, extracted.equality)
        } else {
            return Err(RouterAdapterError::Unfinished.into());
        };
        let mut extracted = output.trace_words.into_iter();
        let trace_words: Vec<_> = words
            .into_iter()
            .map(|word| {
                shared_word(word)
                    .or_else(|| extracted.next())
                    .map(|value| (word, value))
                    .ok_or(RouterAdapterError::MissingTraceWord { word })
            })
            .collect::<Result<_, _>>()?;
        if let Some(attached) = attached {
            let ordered =
                attached
                    .reads
                    .output(attached.completion.sources()?, &reads, &trace_words)?;
            attached
                .completion
                .extraction
                .set(CycleReadClaims {
                    point: cycle_point.to_vec(),
                    equality,
                    reads: ordered,
                })
                .map_err(|_| RouterAdapterError::Unfinished)?;
        }
        let inc = lifts
            .into_word(TraceLayout::inc_word())
            .ok_or(RouterAdapterError::MissingIncLift)?;
        Ok(Extracted {
            trace_words,
            bytecode_words: output.bytecode_words,
            tables: ExtractedTables::Host {
                inc,
                row_weights: output.row_weights,
            },
        })
    }
}

impl<D: DigitWord> HostLifts<D> {
    /// Extract the claims and retain the Inc lift for memory checking.
    pub(super) fn extract(self, cycle_point: &[F128]) -> Result<Extracted, SumcheckError<F128>> {
        let _extraction = tracing::info_span!("router.cycles.endpoint_extraction").entered();
        if self.attached.is_some() {
            return self.extract_attached(cycle_point);
        }
        let Self {
            trace,
            lifts,
            plan,
            attached: _,
            straddle_load,
        } = self;
        let words = host_extracted_words(straddle_load);
        let output = claims_pass(&trace, &lifts, &words, &plan, cycle_point)
            .map_err(BinaryJoltKernelError::from)?;
        let trace_words = words.into_iter().zip(output.trace_words).collect();
        let inc = lifts
            .into_word(TraceLayout::inc_word())
            .ok_or(RouterAdapterError::MissingIncLift)?;
        Ok(Extracted {
            trace_words,
            bytecode_words: output.bytecode_words,
            tables: ExtractedTables::Host {
                inc,
                row_weights: output.row_weights,
            },
        })
    }
}

#[cfg(all(test, feature = "test-utils"))]
#[path = "attached/tests.rs"]
mod tests;
