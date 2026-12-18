//! The fact side of [`ChunkBuilder`]: it buffers facts under the record budget,
//! chooses each cut and hands the cut chunk's facts to [`ChunkAssembler`].

use binary_jolt_arith::CycleFacts;
use binary_jolt_arith::TraceExponent;
#[cfg(all(feature = "test-utils", not(target_os = "zkvm")))]
use binary_jolt_isa::PortCycle;
use binary_jolt_isa::Stride;
use binary_jolt_tracer::segment::{Census, RecordDomains};
use binary_jolt_verifier::{
    bitz::bigint::BigintHeader, continuation::Continuation, statement::Statement,
};
use rayon::prelude::{IntoParallelRefIterator, ParallelExtend, ParallelIterator};

use super::{
    budget::{access_extent, ChunkCensus, DeferredSegment, JointBudget, RecordBudget},
    caps::{Capped, CutAt},
    fit,
    port_events::PortEvent,
    resources, ChunkAssembler, ChunkBuilder, ChunkEnd, ChunkingError,
};
#[cfg(all(feature = "test-utils", not(target_os = "zkvm")))]
use super::{port_events, port_families};
use crate::{commitment::BitsCommitmentProver, error::CapacityError, prover::ProverPreprocessing};
#[cfg(all(feature = "test-utils", not(target_os = "zkvm")))]
use binary_jolt_kernels::memory::ports::RamPortWord;
#[cfg(all(feature = "test-utils", not(target_os = "zkvm")))]
use common::jolt_device::MemoryLayout;

mod fixed;
mod greedy;
use super::capacity::CapacityProfile;
use greedy::Greedy;
mod source;
pub(super) use fixed::RamPlan;
pub(super) use source::CutterBatchSnapshot;
mod ports;
use ports::PortQueue;
pub(super) use ports::PortRam;

/// Buffers a chunk's facts and chooses its cut. A cutter from
/// [`ChunkBuilder::into_stages`] keeps cutting the next chunk while its
/// [`ChunkAssembler`] builds the previous one.
pub struct ChunkCutter<'a, S: BitsCommitmentProver> {
    pub(super) preprocessing: &'a ProverPreprocessing<S>,
    pub(super) statement: &'a Statement,
    ram: RamPlan<'a>,
    pub(super) cycles: usize,
    pub(super) log_T: TraceExponent,
    pub(super) rows: Vec<CycleFacts>,
    /// The index of the chunk being filled.
    pub(super) index: usize,
    state: State,
    greedy: Option<Box<Greedy>>,
    aligned: Option<AlignedPrefix>,
    scouting: bool,
    ports: PortQueue,
    pub(super) budget: Option<RecordBudget>,
    pub(super) joint: Option<JointBudget>,
    /// The chunk-count cap: the advised execution's, else the registration's.
    pub(super) horizon: Option<u32>,
    /// See [`ChunkBuilder::with_memory_limit`].
    pub(super) memory_limit: Option<u64>,
    /// Whether the next chunk's facts fill while a cut chunk builds, so each
    /// build is priced with a full next buffer.
    overlapped: bool,
    /// See [`ChunkBuilder::with_caps`].
    pub(super) caps: Option<Box<Capped>>,
}

enum State {
    Open,
    Refused(Box<ChunkingError>),
    Failed,
}

/// A chunk whose cut is chosen, with the facts, port events and record
/// census its build needs. Only the [`ChunkAssembler`] split from the same
/// builder builds it, in cut order.
pub struct CutChunk {
    pub(super) prefix_rows: usize,
    pub(super) index: usize,
    /// The chunk's executed facts, before padding.
    pub(super) rows: Vec<CycleFacts>,
    pub(super) ending: ChunkEnd,
    pub(super) port_events: Vec<PortEvent>,
    /// The chunk's records, when the builder enforces a record budget.
    pub(super) census: Option<ChunkCensus>,
    /// Facts the cutter may hold while this chunk builds: those after the cut,
    /// or a full next buffer for a cutter from [`ChunkBuilder::into_stages`].
    /// The facts left after the next chunk's own cut, while it waits for this
    /// build, are not counted.
    pub(super) held: usize,
    /// The refusal of the facts that start the successor. It is reported
    /// after this chunk's build, which serial building reaches first.
    pub(super) successor: Result<(), ChunkingError>,
    pub(super) sizing: Option<CutRam>,
    pub(super) access_words: Option<u64>,
    pub(super) record_counts: Vec<u64>,
}

pub(super) struct CutRam {
    pub(super) declared: Option<CapacityProfile>,
    pub(super) exponent: Option<u8>,
    pub(super) snapshot_out: Option<u8>,
    pub(super) ram_cap: Option<u8>,
    pub(super) family_rows: Option<u64>,
}

#[derive(Default)]
struct AlignedPrefix {
    rows: usize,
    words: u64,
}

/// Prices a stream of supplied facts without retaining its witness.
pub struct AdmissionCutter<'a, S: BitsCommitmentProver> {
    pub(super) cutter: ChunkCutter<'a, S>,
}

/// The number of executed rows in a cut and the result of admitting its first
/// successor row. As in the assembly path, a successful cut can precede a
/// successor refusal.
pub struct AdmittedCut {
    terminal: bool,
    declared: Option<CapacityProfile>,
    pub rows: usize,
    pub successor: Result<(), ChunkingError>,
    census: Option<ChunkCensus>,
    ram_words: u64,
    log_K_ram: Option<u8>,
}

impl AdmittedCut {
    /// EOF can close an interior cut before returning the terminal suffix.
    pub fn is_terminal(&self) -> bool {
        self.terminal
    }

    pub fn declared_profile(&self) -> Option<&CapacityProfile> {
        self.declared.as_ref()
    }

    #[cfg(all(feature = "test-utils", not(target_os = "zkvm")))]
    pub(super) fn port_fixture<'a>(
        rows: &[CycleFacts],
        io: &MemoryLayout,
        start: usize,
        calls: &'a [PortCycle],
    ) -> Result<(Self, impl Iterator<Item = (usize, RamPortWord)> + use<'a>), ChunkingError> {
        let mut cut = Self {
            terminal: false,
            rows: rows.len(),
            successor: Ok(()),
            census: None,
            declared: None,
            ram_words: access_extent(rows),
            log_K_ram: None,
        };
        let (end, events) = port_events(io, start, port_families(calls, &[]))?;
        cut.ram_words = cut.ram_words.max(end);
        Ok((cut, events))
    }

    #[cfg(all(feature = "test-utils", not(target_os = "zkvm")))]
    pub(super) fn include_ram_words(&mut self, end: u64) {
        self.ram_words = self.ram_words.max(end);
    }

    /// Maximum RAM address accessed by the admitted prefix, plus one. Include
    /// the public RAM regions and predecessor extent when sizing the proof.
    pub fn accessed_ram_words(&self) -> u64 {
        self.ram_words
    }

    /// RAM exponent for this admitted prefix when using the joint budget.
    pub fn log_K_ram(&self) -> Option<u8> {
        self.log_K_ram
    }

    /// Counts declared by the Xbigint header for the admitted prefix. The
    /// compact prover checks these counts against its resident M and bigint records.
    pub fn bigint_header(&self) -> Option<BigintHeader> {
        self.census.as_ref().map(|census| BigintHeader {
            counts: census.bigint,
            integer_counts: census.m,
        })
    }
}

impl CutChunk {
    pub fn is_terminal(&self) -> bool {
        matches!(self.ending, ChunkEnd::Terminal(_))
    }

    /// Executed facts in this cut, excluding padding and any successor
    /// facts buffered for the next cut.
    pub fn admitted_rows(&self) -> usize {
        self.prefix_rows + self.rows.len()
    }

    pub(super) fn accessed_ram_words(&self) -> u64 {
        self.access_words
            .unwrap_or_else(|| access_extent(&self.rows))
    }

    /// The exact RAM exponent when the cutter applies chunk caps.
    pub fn log_K_ram(&self) -> Option<u8> {
        self.sizing.as_ref().and_then(|ram| ram.exponent)
    }
}

impl<'a, S: BitsCommitmentProver> ChunkCutter<'a, S> {
    pub(super) fn new(
        preprocessing: &'a ProverPreprocessing<S>,
        statement: &'a Statement,
        ram_exponents: Option<&'a [u8]>,
        log_T: TraceExponent,
        mut budget: Option<RecordBudget>,
        horizon: Option<u32>,
        memory_limit: Option<u64>,
    ) -> Self {
        let ram = ram_exponents.map_or(RamPlan::Automatic, RamPlan::Legacy);
        let joint = budget.as_mut().and_then(|budget| {
            budget.joint(
                preprocessing.verifier(),
                preprocessing.bytecode().rows(),
                statement,
                log_T,
                ram.pin(0),
            )
        });
        Self {
            preprocessing,
            statement,
            ram,
            cycles: log_T.cycles(),
            log_T,
            rows: Vec::new(),
            index: 0,
            state: State::Open,
            greedy: None,
            aligned: None,
            scouting: false,
            ports: PortQueue::default(),
            budget,
            joint,
            horizon,
            memory_limit,
            overlapped: false,
            caps: None,
        }
    }

    pub(super) fn failed(&self) -> bool {
        !matches!(self.state, State::Open)
    }

    pub(super) fn fail(&mut self) {
        self.state = State::Failed;
    }

    fn check_open(&mut self) -> Result<(), ChunkingError> {
        if !self.failed() {
            return Ok(());
        }
        match std::mem::replace(&mut self.state, State::Failed) {
            State::Refused(error) => Err(*error),
            State::Failed | State::Open => Err(ChunkingError::Dimension),
        }
    }

    pub(super) fn overlapped(mut self) -> Self {
        self.overlapped = true;
        self
    }

    /// Returns a nonterminal chunk only when the incoming fact proves a successor exists.
    /// A cut precedes any straddling block or call that would exceed its class budget.
    /// Buffered overflow starts the next chunk.
    pub(super) fn push(&mut self, fact: CycleFacts) -> Result<Option<CutChunk>, ChunkingError> {
        let result = self.push_checked(fact, None);
        if result.is_err() {
            self.fail();
        }
        result
    }

    fn push_checked(
        &mut self,
        fact: CycleFacts,
        source_port: Option<&PortEvent>,
    ) -> Result<Option<CutChunk>, ChunkingError> {
        if self.has_run_profile() {
            return self.push_profiled(fact, source_port);
        }
        let index = self.index;
        self.push_row(fact, source_port)
            .map_err(|error| self.ram.refusal(index, error))
    }

    fn push_row(
        &mut self,
        fact: CycleFacts,
        source_port: Option<&PortEvent>,
    ) -> Result<Option<CutChunk>, ChunkingError> {
        self.check_open()?;
        let full = self.row_count() == self.row_limit();
        let preprocessing = self.preprocessing;
        let io = &self.statement.device.memory_layout;
        let ports = match source_port {
            Some(event) => PortRam::source(event, io)?,
            None if self.scouting => PortRam::default(),
            None => self
                .ports
                .ram_at(self.row_count(), &fact, io, preprocessing.bytecode())?,
        };
        let refused = !full
            && (!self.caps_admit(&fact, ports)?
                || self.budget.as_mut().is_some_and(|budget| {
                    !budget.accept_checked(&fact, ports, self.joint.as_mut(), preprocessing)
                }));
        let extent = ports.bound_extent();
        if refused && (self.row_count() == 0 || self.fixed_rows().is_some()) {
            return Err(CapacityError::Operation {
                chunk: self.index,
                fact: self.row_count(),
            }
            .into());
        }
        if !full && !refused {
            self.push_fact(fact, extent, source_port)?;
            return Ok(None);
        }
        let mut chunk = self.cut(ChunkEnd::Cut)?;
        let ports = match source_port {
            Some(event) => PortRam::source(event, io)?,
            None => self.ports.bound_ram(extent, io),
        };
        let pinned_ram = self.pinned_ram();
        let restarted = self.budget.as_mut().is_none_or(|budget| {
            budget.restart_checked(
                &self.rows,
                &fact,
                ports,
                self.joint.as_mut(),
                preprocessing,
                pinned_ram,
            )
        });
        chunk.successor = match restarted.then(|| self.caps_restart(&fact, ports)) {
            Some(Ok(true)) => self.push_fact(fact, extent, source_port),
            Some(Err(error)) => Err(error),
            Some(Ok(false)) | None => Err(CapacityError::Operation {
                chunk: self.index,
                fact: self.row_count(),
            }
            .into()),
        };
        chunk.successor = chunk
            .successor
            .map_err(|error| self.ram.refusal(self.index, error));
        if chunk.successor.is_err() {
            // Compact callers read the refusal after consuming the cut. The witness
            // pipeline must deliver its predecessor before the next input fails.
            if self.aligned.is_some() {
                self.fail();
            } else if let Err(error) = std::mem::replace(&mut chunk.successor, Ok(())) {
                self.state = State::Refused(Box::new(error));
            }
        }
        Ok(Some(chunk))
    }

    /// Whether the cutter has cut nothing and buffers no fact.
    pub(super) fn is_fresh(&self) -> bool {
        !self.failed() && self.index == 0 && self.row_count() == 0
    }

    pub(super) fn row_count(&self) -> usize {
        self.aligned.as_ref().map_or(0, |prefix| prefix.rows)
            + self.greedy.as_ref().map_or(0, |g| g.prefix_rows())
            + self.rows.len()
    }

    pub(super) fn fold_aligned(&mut self, rows: usize, words: u64) {
        if let Some(prefix) = &mut self.aligned {
            prefix.rows += rows + self.rows.len();
            prefix.words = prefix.words.max(words);
            for row in self.rows.drain(..) {
                prefix.words = prefix.words.max(row.ram_word_index.saturating_add(1));
            }
        }
    }

    pub(super) fn pinned_ram(&self) -> Option<u8> {
        self.ram.pin(self.index)
    }

    pub(super) fn current_log_K_ram(&self) -> Option<u8> {
        self.joint
            .as_ref()
            .and_then(JointBudget::current_ram_exponent)
            .or_else(|| self.pinned_ram())
            .or_else(|| {
                self.caps.as_ref().and_then(|caps| {
                    caps.minimum(self.preprocessing.bytecode().configuration(), caps.access())
                        .ok()
                })
            })
    }

    /// The cap check before `fact` joins the chunk being filled.
    fn caps_admit(&self, fact: &CycleFacts, ports: PortRam<'_>) -> Result<bool, ChunkingError> {
        self.caps.as_ref().map_or(Ok(true), |caps| {
            caps.admits(
                self.preprocessing.verifier(),
                self.budget.as_ref(),
                fact,
                fact.ram_word_index,
                ports,
                self.pinned_ram(),
            )
        })
    }

    /// The cap check of a restarted chunk, whose carried suffix and first new
    /// fact the record budget has counted.
    fn caps_restart(&self, fact: &CycleFacts, ports: PortRam<'_>) -> Result<bool, ChunkingError> {
        self.caps.as_ref().map_or(Ok(true), |caps| {
            caps.restarts(
                self.preprocessing.verifier(),
                self.budget.as_ref(),
                fact,
                fact.ram_word_index,
                ports,
                self.pinned_ram(),
            )
        })
    }

    fn push_fact(
        &mut self,
        fact: CycleFacts,
        extent: Option<u64>,
        source_port: Option<&PortEvent>,
    ) -> Result<(), ChunkingError> {
        let previous_capacity = self.rows.capacity();
        if self.aligned.is_none() {
            self.reserve_fact()?;
        }
        let io = &self.statement.device.memory_layout;
        let ports = match source_port {
            Some(event) => PortRam::source(event, io)?,
            None => self.ports.bound_ram(extent, io),
        };
        if let Some(caps) = &mut self.caps {
            caps.accept(&fact, fact.ram_word_index, ports);
        }
        if !self.scouting {
            self.ports.accepted += usize::from(ports.has_event());
        }
        if let Some(prefix) = &mut self.aligned {
            if Stride::FULL.is_text_pc(fact.next_pc) {
                prefix.rows += 1 + self.rows.len();
                prefix.words = prefix
                    .words
                    .max(extent.unwrap_or(0))
                    .max(fact.ram_word_index.saturating_add(1));
                for row in self.rows.drain(..) {
                    prefix.words = prefix.words.max(row.ram_word_index.saturating_add(1));
                }
                return Ok(());
            }
            self.rows.push(fact);
            return Ok(());
        }
        self.rows.push(fact);
        if self.rows.capacity() != previous_capacity {
            resources::record_facts(&self.rows, self.index);
        }
        Ok(())
    }

    /// Makes room for one more fact, growing the buffer as `Vec::push` would
    /// but up to `cycles` entries only.
    pub(super) fn reserve_fact(&mut self) -> Result<(), ChunkingError> {
        if self.rows.len() < self.rows.capacity() {
            return Ok(());
        }
        let capacity = self
            .rows
            .capacity()
            .saturating_mul(2)
            .max(4)
            .min(self.cycles)
            .max(self.rows.len() + 1);
        self.reserve_facts(capacity)
    }

    /// Grows the fact buffer to `capacity` entries once the budget admits that
    /// buffer, so a refusal comes before the allocator is asked for it.
    fn reserve_facts(&mut self, capacity: usize) -> Result<(), ChunkingError> {
        fit::check_facts(self.index, capacity, self.memory_limit)?;
        self.rows
            .reserve_exact(capacity.saturating_sub(self.rows.len()));
        Ok(())
    }

    /// Same as calling `push` on each fact in order up to the first one that
    /// returns a chunk; returns that chunk and the facts after it, which the
    /// caller passes again.
    pub fn extend<'f>(
        &mut self,
        mut facts: &'f [CycleFacts],
    ) -> Result<(Option<CutChunk>, &'f [CycleFacts]), ChunkingError> {
        self.check_open()?;
        if self.fixed_rows().is_some()
            || self.caps.is_some()
            || self.preprocessing.bytecode().configuration().zicclsm()
        {
            for (pushed, &fact) in facts.iter().enumerate() {
                if let Some(chunk) = self.push(fact)? {
                    return Ok((Some(chunk), &facts[pushed + 1..]));
                }
            }
            return Ok((None, &[]));
        }
        while !facts.is_empty() {
            let prefix = self.ports.scalar_prefix(self.rows.len(), facts.len())?;
            if prefix != 0 {
                let (cut, rest) = self.extend_scalar(&facts[..prefix])?;
                facts = &facts[prefix - rest.len()..];
                if cut.is_some() || facts.is_empty() {
                    return Ok((cut, facts));
                }
            }
            if let Some((&fact, rest)) = facts.split_first() {
                facts = rest;
                if let Some(cut) = self.push(fact)? {
                    return Ok((Some(cut), facts));
                }
            }
        }
        Ok((None, facts))
    }

    fn extend_scalar<'f>(
        &mut self,
        facts: &'f [CycleFacts],
    ) -> Result<(Option<CutChunk>, &'f [CycleFacts]), ChunkingError> {
        let room = self.cycles.saturating_sub(self.rows.len());
        let fill = &facts[..room.min(facts.len())];
        if self.rows.capacity() < self.cycles {
            if let Err(error) = self.reserve_facts(self.cycles) {
                self.fail();
                return Err(error);
            }
            resources::record_facts(&self.rows, self.index);
        }
        let before = self.rows.len();
        let fits = self
            .budget
            .as_mut()
            .is_none_or(|budget| self.joint.is_none() && budget.accept_all(fill));
        let preprocessing = self.preprocessing;
        match &mut self.budget {
            // Joint placement need not be monotone. Check each key in prefix order.
            Some(budget) if !fits => self.rows.extend(fill.iter().copied().take_while(|fact| {
                budget.accept_checked(fact, PortRam::default(), self.joint.as_mut(), preprocessing)
            })),
            Some(_) | None => self.rows.par_extend(fill.par_iter().copied()),
        }
        let rest = &facts[self.rows.len() - before..];
        match rest.split_first() {
            None => Ok((None, rest)),
            Some((&fact, rest)) => Ok((self.push(fact)?, rest)),
        }
    }

    /// Cuts the final chunk, Single or Last, padded with `stall` when given
    /// (see [`ChunkBuilder::finish_with_stall`]).
    pub fn finish(mut self, stall: Option<CycleFacts>) -> Result<CutChunk, ChunkingError> {
        let cut = self.finish_at(stall)?;
        if !matches!(cut.ending, ChunkEnd::Terminal(_)) {
            return Err(ChunkingError::Dimension);
        }
        Ok(cut)
    }

    /// At EOF, repeat with the same stall until the returned cut is terminal.
    pub fn finish_next(&mut self, stall: Option<CycleFacts>) -> Result<CutChunk, ChunkingError> {
        let result = self.finish_at(stall);
        if !matches!(&result, Ok(cut) if !cut.is_terminal()) {
            self.fail();
        }
        result
    }

    fn finish_at(&mut self, stall: Option<CycleFacts>) -> Result<CutChunk, ChunkingError> {
        let index = self.index;
        if self.has_run_profile() {
            return self.end_profiled(stall);
        }
        self.check_finish()
            .and_then(|()| self.cut(ChunkEnd::Terminal(stall)))
            .map_err(|error| self.ram.refusal(index, error))
    }

    fn check_finish(&mut self) -> Result<(), ChunkingError> {
        self.check_open()?;
        if self.index >= u32::MAX as usize || self.ram.length().is_some_and(|n| n != self.index + 1)
        {
            return Err(ChunkingError::Dimension);
        }
        Ok(())
    }

    fn check_cut(&self, terminal: bool) -> Result<(), ChunkingError> {
        let metadata = self.preprocessing.verifier().program().metadata();
        let index = self.index;
        if let Some(chunks) = self.horizon {
            let cap = chunks as usize;
            if index >= cap || (!terminal && index + 1 >= cap) {
                return Err(CapacityError::Horizon { chunks }.into());
            }
        }
        if !terminal && index == 0 {
            Continuation::check_admission(
                metadata.profile.configuration(),
                metadata.pad_index.is_some(),
                self.log_T.get(),
                5,
            )
            .map_err(|_| ChunkingError::UnsupportedExecution)?;
        }
        // At most u32::MAX chunks, matching the execution cap's wire width.
        if index >= u32::MAX as usize || self.ram.length().is_some_and(|n| index >= n) {
            return Err(ChunkingError::Dimension);
        }
        Ok(())
    }

    /// A nonterminal chunk shorter than `T` ends in PAD, which the verifier
    /// requires the program to carry.
    fn check_short(&self, end: usize) -> Result<(), ChunkingError> {
        let metadata = self.preprocessing.verifier().program().metadata();
        if end < self.cycles && metadata.pad_index.is_none() {
            return Err(ChunkingError::UnsupportedExecution);
        }
        Ok(())
    }

    fn cut(&mut self, ending: ChunkEnd) -> Result<CutChunk, ChunkingError> {
        let terminal = matches!(ending, ChunkEnd::Terminal(_));
        self.check_cut(terminal)?;
        let index = self.index;
        let prefix = self.aligned.as_ref();
        let prefix_rows = prefix.map_or(0, |prefix| prefix.rows);
        let buffered = if terminal {
            self.rows.len()
        } else {
            self.rows
                .iter()
                .rposition(|fact| Stride::FULL.is_text_pc(fact.next_pc))
                .map_or(0, |i| i + 1)
        };
        let end = prefix_rows + buffered;
        self.check_endpoint(end, terminal)?;
        if !terminal && end == 0 {
            return Err(ChunkingError::Dimension);
        }
        if !terminal {
            self.check_short(end)?;
        }
        let census = self
            .budget
            .as_ref()
            .map(|budget| budget.checked_chunk_counts(&self.rows[buffered..]))
            .transpose()?;
        let declared = census
            .as_ref()
            .map(CapacityProfile::for_chunk)
            .transpose()
            .map_err(|_| ChunkingError::Dimension)?;
        let geometry = declared.as_ref().map(ChunkCensus::from_profile);
        if let Some((budget, shape)) = self
            .budget
            .as_ref()
            .zip(geometry.as_ref())
            .filter(|_| self.joint.is_none())
        {
            if terminal && index == 0 && !budget.fits_single()
                || !budget.plans_geometry(shape, self.log_T.get())
            {
                return Err(CapacityError::Plan { chunk: index }.into());
            }
        }
        let at = CutAt {
            joint: self.joint.as_ref(),
            chunk: index,
            pinned: self.pinned_ram(),
            terminal,
        };
        let (emitted, carried) = self.rows.split_at(buffered);
        let record_counts = if self.scouting {
            self.record_budget()
                .map(|budget| budget.emitted_counts(carried))
                .transpose()?
                .unwrap_or_default()
        } else {
            Vec::new()
        };
        let words = prefix
            .map_or(0, |prefix| prefix.words)
            .max(access_extent(emitted));
        let sizing = if let Some(caps) = &mut self.caps {
            let exponent = caps.cut(
                self.preprocessing.verifier(),
                words,
                geometry.as_ref(),
                carried,
                at,
            )?;
            Some(CutRam {
                declared,
                exponent: Some(exponent),
                ram_cap: caps.caps().log_K_ram,
                family_rows: caps.caps().family_rows,
                snapshot_out: if terminal { None } else { caps.snapshot() },
            })
        } else {
            declared.map(|profile| CutRam {
                declared: Some(profile),
                exponent: None,
                ram_cap: None,
                family_rows: None,
                snapshot_out: None,
            })
        };
        let port_events = self.ports.cut(end, terminal)?.collect();
        let mut rows = std::mem::take(&mut self.rows);
        if !terminal {
            self.rows = rows.split_off(buffered);
        }
        if let Some(prefix) = &mut self.aligned {
            *prefix = AlignedPrefix::default();
        }
        self.index += 1;
        Ok(CutChunk {
            prefix_rows,
            index,
            rows,
            ending,
            port_events,
            census,
            held: if self.overlapped && !terminal {
                self.cycles
            } else {
                self.rows.len()
            },
            successor: Ok(()),
            sizing,
            access_words: Some(words),
            record_counts,
        })
    }
}

impl<S: BitsCommitmentProver> AdmissionCutter<'_, S> {
    /// Accounts for one supplied fact and emits a cut after seeing its successor.
    pub fn push(&mut self, fact: CycleFacts) -> Result<Option<AdmittedCut>, ChunkingError> {
        self.cutter
            .push(fact)
            .map(|cut| cut.map(AdmittedCut::from_cut))
    }

    pub fn finish(self) -> Result<usize, ChunkingError> {
        Ok(self.finish_admitted()?.rows)
    }

    pub fn finish_admitted(self) -> Result<AdmittedCut, ChunkingError> {
        self.cutter.finish(None).map(AdmittedCut::from_cut)
    }
}

impl AdmittedCut {
    fn from_cut(cut: CutChunk) -> Self {
        Self {
            terminal: cut.is_terminal(),
            rows: cut.admitted_rows(),
            ram_words: cut.accessed_ram_words(),
            log_K_ram: cut.log_K_ram(),
            census: cut.census,
            successor: cut.successor,
            declared: cut.sizing.and_then(|s| s.declared),
        }
    }
}

impl<'a, S: BitsCommitmentProver> ChunkBuilder<'a, S> {
    /// The host allowance for the allocations priced by `with_memory_limit`.
    pub fn build_memory_limit(&self) -> Option<u64> {
        self.cut.memory_limit
    }

    /// Selects admission without retaining witness facts, before ingesting
    /// the first row. A caller must build its witness from the same execution.
    pub fn into_admission(self) -> Result<AdmissionCutter<'a, S>, ChunkingError> {
        self.into_admission_parts().map(|(cutter, _)| cutter)
    }

    pub(super) fn into_admission_parts(
        mut self,
    ) -> Result<(AdmissionCutter<'a, S>, ChunkAssembler<'a, S>), ChunkingError> {
        if self.cut.caps.is_none() {
            self.cut.caps = Some(Box::new(self.capped(Default::default())?));
        }
        Ok((
            AdmissionCutter {
                cutter: self.cut.compact()?,
            },
            self.assembly,
        ))
    }
}

impl<'a, S: BitsCommitmentProver> ChunkBuilder<'a, S> {
    /// Splits the builder so one thread cuts the next chunk while another
    /// builds the previous one. Pass every [`CutChunk`] to the returned
    /// assembler in cut order. The cutter may fill the next chunk's facts
    /// during each build, so each build is priced with that full buffer
    /// against [`Self::with_memory_limit`].
    pub fn into_stages(self) -> (ChunkCutter<'a, S>, ChunkAssembler<'a, S>) {
        (self.cut.overlapped(), self.assembly)
    }
}

#[cfg(all(test, feature = "test-utils"))]
#[expect(clippy::unwrap_used, reason = "the continuation fixture must succeed")]
mod prepared_tests {
    use super::{ChunkBuilder, ChunkingError};
    use crate::witness_fixtures::support::{program_facts_under, Program};
    use binary_jolt_arith::Configuration;
    use binary_jolt_isa::{KeccakCall, PortCall, PortCycle};
    use binary_jolt_verifier::program::ProgramMode;
    use rand::{rngs::StdRng, Rng, SeedableRng};

    // keep: (a) admission refuses unordered calls and calls before its next row with a typed error
    #[test]
    fn admission_port_queue_uses_its_buffered_rows() {
        use binary_jolt_arith::TraceExponent;
        let (statement, preprocessing, _, facts) = program_facts_under(
            Program::CountingLoop,
            6,
            ProgramMode::Committed,
            Configuration::RV64I,
        );
        let mut rng = StdRng::seed_from_u64(0);
        let cycles = [[0, usize::MAX], [1, usize::MAX], [usize::MAX; 2]]
            .into_iter()
            .chain((0..64).map(|_| rng.gen::<[usize; 2]>()));
        for [first, second] in cycles {
            let mut cutter = ChunkBuilder::new(
                &preprocessing,
                &statement,
                TraceExponent::literal::<6>(),
                None,
                &(),
            )
            .unwrap()
            .into_admission()
            .unwrap();
            assert!(cutter.push(*facts.first().unwrap()).unwrap().is_none());
            let calls = [first, second].map(|cycle| PortCycle {
                cycle,
                call: PortCall::Keccak(KeccakCall::KeccakF),
                ports: Vec::new(),
            });
            let result = cutter.queue_port_calls(&calls);
            if (1..second).contains(&first) {
                assert!(matches!(result, Ok(())), "{result:?}");
            } else {
                assert!(
                    matches!(result, Err(ChunkingError::Dimension)),
                    "{result:?}"
                );
            }
        }
    }
}
