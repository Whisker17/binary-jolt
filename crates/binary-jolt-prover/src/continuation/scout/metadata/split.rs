//! Reopen the first affected origin. Complete stable ranges need only their
//! aggregate. Scalar work is confined to ambiguous ranges and cut fragments.

use std::{ops::Range, time::Instant};

use binary_jolt_arith::CycleFacts;
use binary_jolt_isa::{PortCall, PortWords, Stride};
use binary_jolt_tracer::segment::{Census, ReplayContext, ReplayCursor, SegmentData, SEGMENT_ROWS};
use jolt_riscv::RamAccess;
use thiserror::Error;
use tracing::info_span;

use super::{
    super::{lower, PortEvent},
    BitsCommitmentProver, Captured, Checked, ChunkCutter, ChunkingError, Declaration, Directory,
    Effects, Generation, Metrics, Receipt, Trial, Unbound,
};
use crate::error::CapacityError;

pub(super) struct Replay<'a> {
    pub directory: &'a Directory,
    pub data: &'a SegmentData,
    pub context: &'a ReplayContext,
}

pub(super) struct Step {
    single: bool,
    fact: CycleFacts,
    event: Option<PortEvent>,
    cursor: ReplayCursor,
}

#[derive(Default)]
pub(super) struct Scratch {
    segment: Option<usize>,
    pub(super) rows: Vec<Step>,
}

impl Scratch {
    pub(super) fn load<S: BitsCommitmentProver>(
        &mut self,
        view: &Replay<'_>,
        i: usize,
        cut: &ChunkCutter<'_, S>,
        metrics: &mut Metrics,
    ) -> Checked<()> {
        if self.segment == Some(i) {
            return Ok(());
        }
        self.segment = None;
        self.rows.clear();
        self.rows
            .try_reserve_exact(SEGMENT_ROWS)
            .map_err(|_| ChunkingError::HostMemory)?;
        let first = view.directory.cursor(i)?;
        let last = view.directory.cursor(i + 1)?;
        let bytecode = cut.preprocessing.bytecode();
        metrics.replayed_segments += 1;
        view.context.replay(
            view.directory.fragment(i, view.data)?,
            first,
            last,
            |row, cursor| {
                metrics.replayed_rows += 1;
                let cycle = first
                    .checkpoint
                    .row
                    .checked_add(self.rows.len() as u64)
                    .ok_or(ChunkingError::Dimension)?;
                if cycle.checked_add(1) != Some(cursor.checkpoint.row) {
                    return Err(ChunkingError::Dimension);
                }
                let (fact, crossing) = lower(
                    bytecode,
                    usize::try_from(cycle).map_err(|_| ChunkingError::Dimension)?,
                    &row.row,
                    row.second_word,
                )?;
                let event = row.port.map(PortEvent::Call).or(crossing);
                self.rows.push(Step {
                    single: event.is_none() && !matches!(row.row.ram_access(), RamAccess::NoOp),
                    fact,
                    event,
                    cursor,
                });
                Ok(())
            },
        )?;
        if self.rows.last().map(|row| row.cursor) != Some(last) {
            return Err(ChunkingError::Dimension);
        }
        self.segment = Some(i);
        Ok(())
    }
}

fn append<S: BitsCommitmentProver>(
    cutter: &mut ChunkCutter<'_, S>,
    operation: &[Step],
) -> Checked<Option<usize>> {
    for (offset, step) in operation.iter().enumerate() {
        if !cutter.append_source(step.fact, step.event.as_ref())? {
            return Ok(Some(offset));
        }
        if cutter
            .caps
            .as_ref()
            .is_none_or(|caps| caps.nonzero().iter().any(|&n| n < 0))
        {
            return Err(ChunkingError::Dimension);
        }
    }
    Ok(None)
}

impl<S: BitsCommitmentProver> Trial<'_, S> {
    pub(super) fn operation(&mut self, rows: &[Step]) -> Checked<()> {
        let exit = rows.last().ok_or(ChunkingError::Dimension)?.cursor;
        if !Stride::FULL.is_text_pc(exit.checkpoint.pc) {
            return Err(ChunkingError::Dimension);
        }
        // Only an unaligned operation can leave accepted rows behind on refusal.
        let saved = (rows.len() > 1)
            .then(|| self.cutter.fork_origin())
            .transpose()?;
        if let Some(offset) = append(&mut self.cutter, rows)? {
            if let Some(origin) = saved {
                self.cutter = origin;
            }
            let refused = if self.cutter.row_count() == 0 {
                Some(offset)
            } else {
                self.close(false)?;
                append(&mut self.cutter, rows)?
            };
            if let Some(fact) = refused {
                return Err(CapacityError::Operation {
                    chunk: self.cutter.index,
                    fact,
                }
                .into());
            }
        }
        let mut hashes = [0; 4];
        for step in rows {
            if let Some(PortEvent::Call(port)) = &step.event {
                if let PortCall::Keccak(call) = port.call {
                    hashes[call.index()] += 1;
                }
            }
        }
        self.advance(
            &exit,
            hashes,
            rows.iter().filter(|s| s.single).count() as u64,
        )
    }

    pub(super) fn resolve(
        &mut self,
        view: &Replay<'_>,
        i: usize,
        scratch: &mut Scratch,
        metrics: &mut Metrics,
    ) -> Checked<()> {
        scratch.load(view, i, &self.cutter, metrics)?;
        let from = scratch
            .rows
            .partition_point(|step| step.cursor.checkpoint.row <= self.cursor.checkpoint.row);
        let entry = if from == 0 {
            view.directory.cursor(i)?
        } else {
            scratch.rows[from - 1].cursor
        };
        if entry != self.cursor {
            return Err(ChunkingError::Dimension);
        }
        for operation in
            scratch.rows[from..].split_inclusive(|step| Stride::FULL.is_text_pc(step.fact.next_pc))
        {
            self.operation(operation)?;
        }
        Ok(())
    }

    fn stable(&mut self, census: &Census, counts: &[u64], effects: &Effects) -> bool {
        let Some(caps) = &self.cutter.caps else {
            return false;
        };
        let policy = caps.caps();
        // Optional family or BitZ predicates can fail inside an otherwise
        // admissible interval. Only the joint K ceiling is monotone.
        policy.log_bitz_bits.is_none()
            && policy.family_rows.is_none()
            && caps.valid_segment(census, &effects.minimum, effects.touched)
            && self.cutter.try_segment(census, counts)
    }
}

// Two decoded fragments, one descending search, and the domain overlay.
// At most three ports and 42 old + 25 output words per source operation.
pub(super) fn retry_scratch_bytes(width: usize) -> usize {
    let port_heap = 3 * size_of::<PortWords>() + (42 + 25) * size_of::<u64>();
    SEGMENT_ROWS
        * (2 * (size_of::<Step>() + port_heap) + size_of::<Candidate>() + size_of::<usize>())
        + width * size_of::<u64>()
}

struct Candidate {
    end: ReplayCursor,
    census: Census,
    keccak: [u64; 4],
    single_words: u64,
    changes: usize,
}

/// One descending search, restricted to an immutable origin and one fragment.
/// Each record occurs in the undo list once, even with a candidate at every row.
struct Search<'a, S: BitsCommitmentProver> {
    segment: usize,
    origin: ReplayCursor,
    entry: ReplayCursor,
    cutter: ChunkCutter<'a, S>,
    hashes: [u64; 4],
    single_words: u64,
    candidates: Vec<Candidate>,
    counts: Vec<u64>,
    changes: Vec<usize>,
}

impl<'a, S: BitsCommitmentProver> Search<'a, S> {
    fn collect(
        trial: &mut Trial<'a, S>,
        segment: usize,
        rows: &[Step],
        latest: u64,
    ) -> Checked<Self> {
        let cutter = trial.cutter.fork_origin()?;
        let entry = trial.cursor;
        let hashes = trial.keccak;
        let single_words = trial.single_words;
        let base = cutter
            .record_budget()
            .ok_or(ChunkingError::Dimension)?
            .current_totals()
            .0;
        let initial = cutter
            .caps
            .as_ref()
            .ok_or(ChunkingError::Dimension)?
            .nonzero();
        let mut counts = vec![0; base.len()];
        let mut changes = Vec::with_capacity(rows.len());
        let mut candidates = Vec::with_capacity(rows.len());
        let from = rows.partition_point(|s| s.cursor.checkpoint.row <= entry.checkpoint.row);
        for operation in rows[from..].split_inclusive(|s| Stride::FULL.is_text_pc(s.fact.next_pc)) {
            let end = operation.last().ok_or(ChunkingError::Dimension)?.cursor;
            if end.checkpoint.row > latest {
                break;
            }
            trial.operation(operation)?;
            if trial.cutter.index != cutter.index {
                return Err(ChunkingError::Dimension);
            }
            let caps = trial.cutter.caps.as_ref().ok_or(ChunkingError::Dimension)?;
            let mut census = Census {
                rows: end.checkpoint.row - entry.checkpoint.row,
                highest_word: caps
                    .access()
                    .checked_sub(1)
                    .ok_or(ChunkingError::Dimension)?,
                ..Census::default()
            };
            for ((delta, &before), &after) in census
                .nonzero_delta
                .iter_mut()
                .zip(initial)
                .zip(caps.nonzero())
            {
                *delta = after.checked_sub(before).ok_or(ChunkingError::Dimension)?;
            }
            let current = trial
                .cutter
                .record_budget()
                .ok_or(ChunkingError::Dimension)?
                .current_totals()
                .0;
            for (i, ((total, &start), &now)) in counts.iter_mut().zip(base).zip(current).enumerate()
            {
                let next = now.checked_sub(start).ok_or(ChunkingError::Dimension)?;
                let n = next.checked_sub(*total).ok_or(ChunkingError::Dimension)?;
                if n > operation.len() as u64 {
                    return Err(ChunkingError::Dimension);
                }
                changes.extend(std::iter::repeat_n(i, n as usize));
                *total = next;
            }
            candidates.push(Candidate {
                end,
                census,
                keccak: trial.keccak,
                single_words: trial.single_words,
                changes: changes.len(),
            });
        }
        Ok(Self {
            segment,
            origin: trial.start,
            entry,
            cutter,
            hashes,
            single_words,
            candidates,
            counts,
            changes,
        })
    }

    fn rewind(&mut self, trial: &mut Trial<'a, S>, latest: u64) -> Checked<()> {
        trial.cutter = self.cutter.fork_origin()?;
        trial.cursor = self.entry;
        trial.keccak = self.hashes;
        trial.single_words = self.single_words;
        self.candidates.truncate(
            self.candidates
                .partition_point(|p| p.end.checkpoint.row <= latest),
        );
        if let Some(candidate) = self.candidates.last() {
            for i in self.changes.drain(candidate.changes..) {
                self.counts[i] = self.counts[i]
                    .checked_sub(1)
                    .ok_or(ChunkingError::Dimension)?;
            }
            if !trial
                .cutter
                .apply_segment(&candidate.census, &self.counts, true)
            {
                return Err(ChunkingError::Dimension);
            }
            trial.cursor = candidate.end;
            trial.keccak = candidate.keccak;
            trial.single_words = candidate.single_words;
        }
        Ok(())
    }
}

struct Work<'a, S: BitsCommitmentProver> {
    search: Option<Search<'a, S>>,
    target: Scratch,
    other: Scratch,
}

#[derive(Debug, Clone)]
pub(in crate::continuation) struct Excess {
    pub chunk: usize,
    pub phase: &'static str,
    pub required_bytes: u64,
    pub conflicts: Vec<Range<u64>>,
}

pub(in crate::continuation) enum Decision {
    Accept,
    Reject(Excess),
    /// Latest permitted end for this prefix, supplied by the fit decision.
    Shorten {
        excess: Excess,
        latest: u64,
    },
}

#[derive(Debug, Error)]
pub(in crate::continuation) enum AdmissionError {
    #[error(transparent)]
    Cut(#[from] ChunkingError),
    #[error("no legal capacity split for {0:?}")]
    Capacity(Excess),
    #[error("split for {excess:?} failed: {cause}")]
    Split {
        excess: Excess,
        #[source]
        cause: Box<ChunkingError>,
    },
    #[error("the fit decision refers to a stale source or invalid range")]
    Stale,
}

pub(in crate::continuation) struct Bound<'a> {
    source: Captured<'a>,
    cuts: Vec<Declaration>,
    receipts: Vec<Receipt>,
    metrics: Metrics,
}

impl Bound<'_> {
    #[cfg(feature = "test-utils")]
    pub(super) fn into_metrics(self) -> Metrics {
        self.metrics
    }

    pub(in crate::continuation) fn cuts(&self) -> &[Declaration] {
        &self.cuts
    }
    pub(in crate::continuation) fn metrics(&self) -> &Metrics {
        &self.metrics
    }
    pub(in crate::continuation) fn source(&self) -> &Captured<'_> {
        &self.source
    }
    pub(in crate::continuation) fn receipts(&self) -> &[Receipt] {
        &self.receipts
    }
}

struct Choice {
    cause: Option<ChunkingError>,
    excess: Excess,
    latest: u64,
}

impl Captured<'_> {
    fn segment_at(&self, row: u64) -> usize {
        self.directory
            .checkpoints()
            .partition_point(|entry| entry.checkpoint.row <= row)
            .saturating_sub(1)
    }

    fn view(&self) -> Replay<'_> {
        Replay {
            directory: &self.directory,
            data: &self.data,
            context: &self.replay,
        }
    }
}

impl<'a, S: BitsCommitmentProver> Unbound<'a, S> {
    fn receipts(&mut self) -> Checked<Vec<Receipt>> {
        self.source.directory.forget();
        for origin in &self.trial.origins {
            self.source.directory.remember(&origin.cursor)?;
        }
        let source = &self.source;
        let mut cursor = source.directory.cursor(0)?;
        let mut snapshot = None;
        let mut receipts = Vec::with_capacity(self.trial.cuts.len());
        for cut in &self.trial.cuts {
            if cut.start != cursor || cut.snapshot_in != snapshot {
                return Err(ChunkingError::Dimension);
            }
            receipts.push(source.directory.receipt(
                source.generation.id,
                &cursor,
                &cut.end,
                &source.data,
            )?);
            cursor = cut.end;
            snapshot = cut.snapshot_out;
        }
        if cursor != source.directory.cursor(source.directory.len())? || snapshot.is_some() {
            return Err(ChunkingError::Dimension);
        }
        Ok(receipts)
    }

    fn aggregate(&mut self, range: Range<usize>) -> Checked<bool> {
        let source = &self.source;
        let end = source.directory.cursor(range.end)?;
        let summary = source.directory.summary(range, &source.data)?;
        if !self
            .trial
            .stable(&summary.census, &summary.counts, &summary.effects)
        {
            return Ok(false);
        }
        self.trial
            .advance(&end, summary.effects.flavours, summary.effects.single_words)?;
        Ok(true)
    }

    fn replan(&mut self, index: usize, latest: u64, work: &mut Work<'a, S>) -> Checked<()> {
        self.trial.restore(index)?;
        let mut i = self.source.segment_at(self.trial.cursor.checkpoint.row);
        let last = self.source.directory.len();
        let mut force = Some(latest);
        let segment = self.source.segment_at(latest);
        if let Some(search) = work.search.as_mut().filter(|search| {
            search.segment == segment
                && search.origin == self.trial.start
                && search.cutter.index == index
        }) {
            search.rewind(&mut self.trial, latest)?;
            self.metrics.reused_prefixes += 1;
            i = segment;
        } else {
            work.search = None;
        }
        while i < last {
            let entry = self.source.directory.cursor(i)?;
            let next = self.source.directory.cursor(i + 1)?;
            if force == Some(self.trial.cursor.checkpoint.row) {
                self.trial.close(false)?;
                force = None;
            }
            let crossing = force.is_some_and(|at| next.checkpoint.row > at);
            if entry == self.trial.cursor && !crossing {
                let room = self.trial.cutter.row_limit() - self.trial.cutter.row_count();
                let max_row = entry
                    .checkpoint
                    .row
                    .saturating_add(room as u64)
                    .min(force.unwrap_or(u64::MAX));
                let mut end = self.source.segment_at(max_row).min(last);
                while end > i + 1 {
                    if self.aggregate(i..end)? {
                        break;
                    }
                    end = i + (end - i) / 2;
                }
                if end > i + 1 {
                    i = end;
                    continue;
                }
                let dir = &self.source.directory;
                let effects = dir.effects(i)?;
                if self.trial.stable(
                    &dir.segment(i)?.census,
                    dir.counts(i, &self.source.data)?,
                    &effects,
                ) {
                    self.trial
                        .advance(&next, effects.flavours, effects.single_words)?;
                    i += 1;
                    continue;
                }
            }
            let scratch = if crossing {
                if work.search.is_none() {
                    work.target.load(
                        &self.source.view(),
                        i,
                        &self.trial.cutter,
                        &mut self.metrics,
                    )?;
                    work.search = Some(Search::collect(
                        &mut self.trial,
                        i,
                        &work.target.rows,
                        latest,
                    )?);
                }
                if self.trial.cutter.row_count() == 0 {
                    return Err(CapacityError::Operation {
                        chunk: index,
                        fact: 0,
                    }
                    .into());
                }
                self.trial.close(false)?;
                force = None;
                &mut work.target
            } else {
                &mut work.other
            };
            self.trial
                .resolve(&self.source.view(), i, scratch, &mut self.metrics)?;
            i += 1;
        }
        self.trial.close(true)
    }

    /// Consumes the only mutable plan. The decision always sees a complete,
    /// source-bound candidate and cannot shorten a fixed or already bound stream.
    pub(in crate::continuation) fn bind(
        mut self,
        generation: Generation,
        fixed: bool,
        mut fit: impl FnMut(&Captured<'_>, &[Declaration], &[Receipt]) -> Decision,
    ) -> Result<Bound<'a>, AdmissionError> {
        if generation != self.source.generation {
            return Err(AdmissionError::Stale);
        }
        let mut stack: Vec<Choice> = Vec::new();
        let mut work = Work {
            search: None,
            target: Scratch::default(),
            other: Scratch::default(),
        };
        loop {
            let now = Instant::now();
            let receipts = info_span!("trace.cut.emission").in_scope(|| self.receipts());
            let elapsed = now.elapsed();
            self.metrics.guest_and_emission += elapsed;
            let receipts = receipts?;
            match fit(&self.source, &self.trial.cuts, &receipts) {
                Decision::Accept => {
                    return Ok(Bound {
                        source: self.source,
                        cuts: self.trial.cuts,
                        receipts,
                        metrics: self.metrics,
                    })
                }
                Decision::Reject(failure) => return Err(AdmissionError::Capacity(failure)),
                Decision::Shorten { excess, latest } => {
                    if fixed {
                        return Err(AdmissionError::Capacity(excess));
                    }
                    let cut = self
                        .trial
                        .cuts
                        .get(excess.chunk)
                        .ok_or(AdmissionError::Stale)?;
                    if latest >= cut.geometry.end {
                        return Err(AdmissionError::Stale);
                    }
                    stack.truncate(stack.partition_point(|c| c.excess.chunk < excess.chunk));
                    stack.push(Choice {
                        excess,
                        latest,
                        cause: None,
                    });
                }
            }
            let now = Instant::now();
            let retry =
                info_span!("trace.cut.boundary").in_scope(|| self.retry(&mut stack, &mut work));
            let elapsed = now.elapsed();
            self.metrics.retry_time += elapsed;
            self.metrics.boundary_time += elapsed;
            retry?;
        }
    }

    fn retry(
        &mut self,
        stack: &mut Vec<Choice>,
        work: &mut Work<'a, S>,
    ) -> Result<(), AdmissionError> {
        loop {
            let root = stack.len() == 1;
            let choice = stack.last_mut().ok_or(AdmissionError::Stale)?;
            let index = choice.excess.chunk;
            let origin = self
                .trial
                .origins
                .get(index)
                .ok_or(AdmissionError::Stale)?
                .cursor;
            if choice.latest <= origin.checkpoint.row {
                let failed = stack.pop().ok_or(AdmissionError::Stale)?;
                if stack.is_empty() {
                    return Err(match failed.cause {
                        Some(cause) => AdmissionError::Split {
                            excess: failed.excess,
                            cause: Box::new(cause),
                        },
                        None => AdmissionError::Capacity(failed.excess),
                    });
                }
                continue;
            }
            if let Some(horizon) = self.trial.origins[index].cutter.horizon {
                let suffix = self
                    .source
                    .directory
                    .cursor(self.source.directory.len())?
                    .checkpoint
                    .row
                    - choice.latest;
                let required = index as u64 + 1 + suffix.div_ceil(self.trial.cutter.cycles as u64);
                if required > u64::from(horizon) {
                    if root {
                        return Err(AdmissionError::Split {
                            excess: choice.excess.clone(),
                            cause: Box::new(CapacityError::Horizon { chunks: horizon }.into()),
                        });
                    }
                    let _ = stack.pop();
                    continue;
                }
            }
            self.metrics.retries += 1;
            let attempt = self.replan(index, choice.latest, work);
            choice.latest = self
                .trial
                .cuts
                .get(index)
                .map_or(choice.latest, |c| c.geometry.end)
                .min(choice.latest)
                .saturating_sub(1);
            match attempt {
                Ok(()) => return Ok(()),
                Err(
                    error @ (ChunkingError::Capacity(
                        CapacityError::Operation { .. }
                        | CapacityError::Horizon { .. }
                        | CapacityError::Resource(_)
                        | CapacityError::Plan { .. }
                        | CapacityError::Geometry { .. },
                    )
                    | ChunkingError::RamSize { .. }),
                ) => {
                    choice.cause = Some(error);
                }
                Err(cause) => {
                    return Err(AdmissionError::Split {
                        excess: choice.excess.clone(),
                        cause: Box::new(cause),
                    })
                }
            }
        }
    }
}
