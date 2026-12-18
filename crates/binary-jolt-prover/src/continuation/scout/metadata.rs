//! Checkpoint-only admission. No device or proof state exists until the complete
//! stream has passed the caller's placement decision.

mod journal;
pub(in crate::continuation) mod ranges;
pub(in crate::continuation) mod split;
#[cfg(test)]
mod tests;

use std::time::{Duration, Instant};

use binary_jolt_arith::{integer::placement::RecordPlacement, Bytecode};
use binary_jolt_isa::{
    AdmittedAdviceElf, BigintFlavour, DecodeMode, ImageWords, KeccakCall, PortCall,
};
use binary_jolt_tracer::{
    segment::{
        CheckpointScout, PortRecord, ReplayContext, ReplayCursor, SegmentData, SegmentError,
        TerminalEffect,
    },
    BinaryJoltProgram, SourceTracerBackend,
};
use binary_jolt_verifier::{
    admission::descriptor::RegistrationDescriptor,
    advice::AdviceRegion,
    bitz::bigint::BigintHeader,
    continuation::Role,
    error::BinaryJoltVerifierError,
    hash_suite::HashSuite,
    public::bytecode::HaltSuccessor,
    statement::{FamilyDescriptor, Statement, TraceExponent},
};
use common::jolt_device::{MemoryConfig, MemoryLayout};
use jolt_program::execution::TraceInputs;
use tracing::info_span;

use super::{
    check_execution_header, BitsCommitmentProver, ChunkBuilder, ChunkCutter, ChunkingError,
    PlannedCut,
};
use crate::continuation::{budget::PlacementWork, fit};
use journal::Journal;
#[cfg(test)]
use journal::Probe;
use ranges::{Changes, Directory, Effects, Receipt};
#[cfg(feature = "test-utils")]
use split::{AdmissionError, Decision};
use split::{Replay, Scratch};

type Checked<T> = Result<T, ChunkingError>;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::continuation) struct Generation {
    pub id: u64,
    pub key: [u8; 32],
    pub suite: HashSuite,
    pub log_T: TraceExponent,
}

pub(in crate::continuation) struct Advice<'a> {
    pub framed: &'a [u8],
}

/// Hard limits for the entire execution. One directory indexes exactly one slab.
pub(in crate::continuation) struct Reservation {
    pub segments: usize,
    pub tape_words: usize,
    pub ports: usize,
    pub post_words: usize,
}

pub(in crate::continuation) struct Source<'a> {
    pub generation: Generation,
    pub program: &'a BinaryJoltProgram,
    pub memory: MemoryConfig,
    pub advice: Option<Advice<'a>>,
    pub horizon: u32,
    pub expected_halt_pc: Option<u64>,
    pub reserve: Reservation,
}

#[derive(Default, Clone, Debug)]
pub struct Metrics {
    #[cfg(test)]
    probes: Vec<Probe>,
    #[cfg(test)]
    placement_rows: Vec<u64>,
    pub segments: usize,
    pub transitions: u64,
    pub reasons: [u64; 6],
    pub rollbacks: usize,
    pub guest_time: Option<Duration>,
    pub capture_wall: Duration,
    pub probe_time: Duration,
    pub retry_scratch_bytes: usize,
    pub close_time: Duration,
    pub placement_misses: u64,
    pub placement: PlacementWork,
    pub placement_time: Duration,
    pub guest_and_emission: Duration,
    pub boundary_time: Duration,
    pub replayed_rows: u64,
    pub replayed_segments: usize,
    pub retries: usize,
    pub reused_prefixes: usize,
    pub retry_time: Duration,
    pub resident_bytes: usize,
}

impl Metrics {
    /// Signed guest subtraction, or an inclusive ceiling for a single pass.
    pub fn emission_ns(&self) -> i128 {
        self.guest_and_emission.as_nanos() as i128
            - self.guest_time.unwrap_or_default().as_nanos() as i128
    }

    pub fn residual_ns(&self) -> i128 {
        self.emission_ns() - self.probe_time.as_nanos() as i128
    }
}

enum CaptureOrder {
    Single,
    GuestFirst,
    GuestLast,
}

fn time_guest(guest: &mut CheckpointScout) -> Checked<Duration> {
    let _span = info_span!("trace.guest").entered();
    let now = Instant::now();
    while guest.next_guest()?.is_some() {
        guest.release_checkpoints();
    }
    Ok(now.elapsed())
}

#[derive(Debug, PartialEq, Eq)]
pub(in crate::continuation) struct Declaration {
    pub geometry: PlannedCut,
    pub start: ReplayCursor,
    pub end: ReplayCursor,
    pub snapshot_in: Option<u8>,
    pub snapshot_out: Option<u8>,
    pub histogram: [i64; 65],
    pub single_words: u64,
    pub access_words: u64,
    pub records: BigintHeader,
    pub domains: Vec<u64>,
    pub keccak: [u64; 4],
    pub straddles: [u64; 2],
    pub families: FamilyDescriptor,
}

impl Declaration {
    fn validate_payload(&self) -> Checked<()> {
        let start = self.start;
        let end = self.end;
        let mut calls = 0_u128;
        let mut old = 0_u128;
        let mut written = 0_u128;
        let mut account = |call: PortCall, n: u64| {
            let n = u128::from(n);
            calls += n;
            for port in call.ports() {
                let words = n * port.words as u128;
                old += words;
                if port.access.writes() {
                    written += words;
                }
            }
        };
        for (call, n) in KeccakCall::ALL.into_iter().zip(self.keccak) {
            account(PortCall::Keccak(call), n);
        }
        for (i, n) in self.records.counts.into_iter().enumerate() {
            let flavour = BigintFlavour::from_index(i as u8).ok_or(ChunkingError::Dimension)?;
            account(PortCall::Bigint(flavour), n);
        }
        let crossing = self.straddles.iter().copied().map(u128::from).sum::<u128>();
        let delta = |a: u64, b: u64| {
            b.checked_sub(a)
                .map(u128::from)
                .ok_or(ChunkingError::Dimension)
        };
        let rows = delta(start.checkpoint.row, end.checkpoint.row)?;
        let words = delta(start.checkpoint.tape_cursor, end.checkpoint.tape_cursor)?;
        let posts = delta(start.post_cursor, end.post_cursor)?;
        let ports = delta(start.port_cursor, end.port_cursor)?;
        let single = u128::from(self.single_words);
        if ports != calls
            || ports + crossing + single > rows
            || posts != written
            || words != old + 2 * crossing + single
        {
            return Err(ChunkingError::Dimension);
        }
        Ok(())
    }
}

struct Origin<'a, S: BitsCommitmentProver> {
    cutter: ChunkCutter<'a, S>,
    cursor: ReplayCursor,
}

struct Trial<'a, S: BitsCommitmentProver> {
    cutter: ChunkCutter<'a, S>,
    start: ReplayCursor,
    cursor: ReplayCursor,
    keccak: [u64; 4],
    single_words: u64,
    cuts: Vec<Declaration>,
    origins: Vec<Origin<'a, S>>,
}

impl<'a, S: BitsCommitmentProver> Trial<'a, S> {
    fn new(cutter: ChunkCutter<'a, S>, start: &ReplayCursor) -> Checked<Self> {
        let start = *start;
        let first = Origin {
            cutter: cutter.fork_origin()?,
            cursor: start,
        };
        Ok(Self {
            cutter,
            start,
            cursor: start,
            keccak: [0; 4],
            single_words: 0,
            cuts: Vec::new(),
            origins: vec![first],
        })
    }

    fn advance(
        &mut self,
        exit: &ReplayCursor,
        flavours: [u64; 4],
        single_words: u64,
    ) -> Checked<()> {
        if self
            .start
            .checkpoint
            .row
            .checked_add(self.cutter.row_count() as u64)
            != Some(exit.checkpoint.row)
        {
            return Err(ChunkingError::Dimension);
        }
        for (total, n) in self.keccak.iter_mut().zip(flavours) {
            *total = total.checked_add(n).ok_or(ChunkingError::Dimension)?;
        }
        self.single_words = self
            .single_words
            .checked_add(single_words)
            .ok_or(ChunkingError::Dimension)?;
        self.cursor = *exit;
        Ok(())
    }

    fn close(&mut self, terminal: bool) -> Checked<()> {
        let caps = self.cutter.caps.as_ref().ok_or(ChunkingError::Dimension)?;
        let snapshot_in = caps.snapshot();
        let histogram = *caps.nonzero();
        if histogram.iter().any(|&n| n < 0) {
            return Err(ChunkingError::Dimension);
        }
        let cut = self.cutter.close_prefix(terminal)?;
        let role = match (cut.index == 0, terminal) {
            (true, true) => Role::Single,
            (true, false) => Role::First,
            (false, true) => Role::Last,
            (false, false) => Role::Middle,
        };
        let snapshot_out = if terminal {
            None
        } else {
            self.cutter.caps.as_ref().and_then(|caps| caps.snapshot())
        };
        let end = self.cursor;
        if end.checkpoint.row.checked_sub(self.start.checkpoint.row)
            != Some(cut.admitted_rows() as u64)
            || cut.index != self.cuts.len()
            || snapshot_in.is_some() != role.has_input()
            || snapshot_out.is_some() != role.has_output()
        {
            return Err(ChunkingError::Dimension);
        }
        let log_K_ram = cut.log_K_ram().ok_or(ChunkingError::Dimension)?;
        let census = cut.census.as_ref().ok_or(ChunkingError::Dimension)?;
        let checked = check_execution_header(
            self.cutter.preprocessing,
            self.cutter.statement,
            self.cutter.log_T,
            log_K_ram,
            end.checkpoint.pc,
        )?;
        let verifier = self.cutter.preprocessing.verifier();
        let registration = verifier
            .registration()
            .map_err(BinaryJoltVerifierError::from)?;
        if let Some(row) = registration {
            if snapshot_in
                .into_iter()
                .chain(snapshot_out)
                .any(|n| n > row.fields().statement_caps.snapshot_bits_max)
            {
                return Err(ChunkingError::Dimension);
            }
        }
        let families =
            fit::checked_families(cut.index, role, registration, &checked, Some(census))?;
        let [plain, xor, sha3, keccak] = self.keccak;
        let hashes = [sha3 + keccak, plain + xor];
        let records = BigintHeader {
            counts: census.bigint,
            integer_counts: census.m,
        };
        if hashes != census.calls.keccak.map(|n| n as u64) {
            return Err(ChunkingError::Dimension);
        }
        let declaration = Declaration {
            start: self.start,
            end,
            geometry: PlannedCut {
                end: end.checkpoint.row,
                role,
                log_K_ram,
            },
            snapshot_in,
            snapshot_out,
            histogram,
            records,
            keccak: self.keccak,
            single_words: self.single_words,
            straddles: census.straddle_totals(),
            access_words: cut.accessed_ram_words(),
            domains: cut.record_counts,
            families,
        };
        declaration.validate_payload()?;
        self.cuts.push(declaration);
        if !terminal {
            self.keccak = [0; 4];
            self.single_words = 0;
            self.start = end;
            self.origins.push(Origin {
                cutter: self.cutter.fork_origin()?,
                cursor: end,
            });
        }
        Ok(())
    }

    fn restore(&mut self, index: usize) -> Checked<()> {
        let origin = self.origins.get(index).ok_or(ChunkingError::Dimension)?;
        self.cutter = origin.cutter.fork_origin()?;
        self.start = origin.cursor;
        self.cursor = origin.cursor;
        self.keccak = [0; 4];
        self.single_words = 0;
        self.cuts.truncate(index);
        self.origins.truncate(index + 1);
        Ok(())
    }
}

pub(in crate::continuation) struct Captured<'a> {
    pub generation: Generation,
    pub genesis: &'a Statement,
    pub registration: Option<&'a RegistrationDescriptor>,
    pub horizon: u32,
    pub advice: Option<(AdviceRegion, &'a [u8])>,
    pub data: SegmentData,
    pub directory: Directory,
    replay: ReplayContext,
    terminal: TerminalEffect,
}

pub(in crate::continuation) struct Unbound<'a, S: BitsCommitmentProver> {
    source: Captured<'a>,
    trial: Trial<'a, S>,
    metrics: Metrics,
}

impl<'a, S: BitsCommitmentProver> ChunkBuilder<'a, S> {
    pub(in crate::continuation) fn capture_checkpoints(
        self,
        source: Source<'a>,
    ) -> Checked<Unbound<'a, S>> {
        self.capture(source, CaptureOrder::Single)
    }

    /// Only the timing audit runs the identical guest twice. Ordinary capture
    /// reports a conservative inclusive ceiling until a baseline is available.
    pub(in crate::continuation) fn capture_paired(
        self,
        source: Source<'a>,
        guest_first: bool,
    ) -> Checked<Unbound<'a, S>> {
        let order = if guest_first {
            CaptureOrder::GuestFirst
        } else {
            CaptureOrder::GuestLast
        };
        self.capture(source, order)
    }

    /// Host-only paired sample for the external timing audit, including binding.
    #[cfg(feature = "test-utils")]
    pub fn audit_cut_emission(
        self,
        program: &'a BinaryJoltProgram,
        memory: MemoryConfig,
        framed: &'a [u8],
        reserve: [usize; 4],
    ) -> Result<Metrics, ChunkingError> {
        self.audit_cut_emission_ordered(program, memory, framed, reserve, true)
    }

    /// Runs the paired audit in the specified order, retaining signed elapsed differences.
    #[cfg(feature = "test-utils")]
    pub fn audit_cut_emission_ordered(
        self,
        program: &'a BinaryJoltProgram,
        memory: MemoryConfig,
        framed: &'a [u8],
        [segments, tape_words, ports, post_words]: [usize; 4],
        guest_first: bool,
    ) -> Result<Metrics, ChunkingError> {
        let verifier = self.assembly.preprocessing.verifier();
        let generation = Generation {
            id: 0,
            key: *verifier.program().binding_digest(),
            suite: verifier.hash_suite(),
            log_T: self.cut.log_T,
        };
        let expected = self.cut.cycles as u64;
        let plan = self.capture_paired(
            Source {
                generation,
                program,
                memory,
                advice: Some(Advice { framed }),
                horizon: 1,
                expected_halt_pc: None,
                reserve: Reservation {
                    segments,
                    tape_words,
                    ports,
                    post_words,
                },
            },
            guest_first,
        )?;
        let bound = plan
            .bind(generation, true, |_, _, _| Decision::Accept)
            .map_err(|error| match error {
                AdmissionError::Cut(error) => error,
                _ => ChunkingError::Dimension,
            })?;
        if bound.cuts().len() != 1 || bound.cuts()[0].geometry.end != expected {
            return Err(ChunkingError::Dimension);
        }
        Ok(bound.into_metrics())
    }

    fn capture(self, source: Source<'a>, order: CaptureOrder) -> Checked<Unbound<'a, S>> {
        let caps = self
            .cut
            .caps
            .as_ref()
            .map(|caps| caps.caps())
            .unwrap_or_default();
        if !self.cut.is_fresh() || self.assembly.advice.is_some() || source.horizon == 0 {
            return Err(ChunkingError::UnsupportedExecution);
        }
        let mut builder = self.with_caps(caps.strict())?;
        builder.prepare_scout()?;
        let prep = builder.assembly.preprocessing;
        let genesis = builder.assembly.statement;
        let verifier = prep.verifier();
        let entry_pc = verifier.program().metadata().entry_pc;
        if source.generation.key != *verifier.program().binding_digest()
            || source.generation.suite != verifier.hash_suite()
            || source.generation.log_T != builder.cut.log_T
        {
            return Err(ChunkingError::Dimension);
        }
        let bytecode = prep.bytecode();
        let profile = bytecode.configuration().source_profile();
        if source.program.profile() != profile {
            return Err(ChunkingError::UnsupportedExecution);
        }
        let admitted = AdmittedAdviceElf::decode(
            source.program.elf_bytes(),
            source.memory,
            &profile,
            DecodeMode::DataHoles,
        )
        .map_err(|_| ChunkingError::UnsupportedExecution)?;
        if admitted.image().entry_address != entry_pc
            || MemoryLayout::try_new(&admitted.memory_config())
                .map_err(|_| ChunkingError::Dimension)?
                != genesis.device.memory_layout
            || admitted
                .image()
                .image_words(bytecode.lowest_address())
                .map_err(|_| ChunkingError::Dimension)?
                != prep.image()
        {
            return Err(ChunkingError::Dimension);
        }
        let mut decoded = Bytecode::preprocess_image(
            &admitted.image().instructions,
            bytecode.lowest_address(),
            bytecode.configuration(),
        )
        .map_err(|_| ChunkingError::UnsupportedExecution)?;
        if bytecode.pad_index().is_some() {
            decoded = decoded
                .with_continuations()
                .map_err(|_| ChunkingError::UnsupportedExecution)?;
        }
        if decoded.grid() != bytecode.grid() || decoded.rows() != bytecode.rows() {
            return Err(ChunkingError::Dimension);
        }
        drop(decoded);
        let mut backend = SourceTracerBackend::for_bytecode(bytecode, DecodeMode::DataHoles)
            .with_misaligned_accesses(bytecode.configuration().zicclsm())
            .with_program_end_limit(genesis.device.memory_layout.stack_end);
        let advice = if let Some(advice) = source.advice {
            let region = builder.seed_checkpoints(advice.framed, source.horizon)?;
            backend = backend.with_protected_words(admitted.protected_words().clone());
            Some((region, advice.framed))
        } else {
            verifier
                .check_advice_profile(false)
                .map_err(BinaryJoltVerifierError::from)?;
            builder.cut.horizon = Some(source.horizon);
            None
        };
        drop(admitted);
        let mut cutter = builder.cut.start_scouting()?;
        if let Some(joint) = &mut cutter.joint {
            joint.seed(
                cutter
                    .caps
                    .as_ref()
                    .ok_or(ChunkingError::Dimension)?
                    .nonzero(),
            )?;
        }
        let domains = cutter.record_domains()?;
        let width = domains.count();
        let framed = advice.map_or(&[][..], |(_, bytes)| bytes);
        let reserve = source.reserve;
        let start = |domains| -> Checked<CheckpointScout> {
            let inputs = TraceInputs::new(
                genesis.device.inputs.clone(),
                framed.to_vec(),
                vec![],
                source.memory,
            );
            let mut scout = backend.start_checkpoint_scout(
                source.program,
                inputs,
                domains,
                Some(&builder.assembly.initial_ram),
            )?;
            scout.reserve(
                reserve.segments,
                reserve.tape_words,
                reserve.ports,
                reserve.post_words,
            )?;
            if scout.cursor().checkpoint.pc != entry_pc
                || scout.device().memory_layout != genesis.device.memory_layout
                || scout.device().untrusted_advice != framed
            {
                return Err(ChunkingError::Dimension);
            }

            Ok(scout)
        };
        let mut metrics = Metrics::default();
        // Reserve both fresh slabs before either pass. Neither can reuse the
        // other's faulted tape, ports or record pages, regardless of order.
        let first = start(domains)?;
        let (mut scout, mut guest) = match order {
            CaptureOrder::Single => (first, None),
            CaptureOrder::GuestFirst => (start(cutter.record_domains()?)?, Some(first)),
            CaptureOrder::GuestLast => (first, Some(start(cutter.record_domains()?)?)),
        };
        drop(builder.assembly);
        if let (CaptureOrder::GuestFirst, Some(baseline)) = (&order, &mut guest) {
            metrics.guest_time = Some(time_guest(baseline)?);
        }
        let now = Instant::now();
        let attempt: Checked<_> = info_span!("trace.cut.emission").in_scope(|| {
            let mut directory = Directory::new(source.generation.id, width, &scout.cursor())?;
            directory.reserve(reserve.segments)?;
            let mut trial = Trial::new(cutter, &scout.cursor())?;
            RecordPlacement::with_selection_cache(true, || {
                trial.emit(&mut scout, &mut directory, &mut metrics)
            })?;
            directory.finish()?;
            Ok((directory, trial))
        });
        metrics.capture_wall = now.elapsed();
        metrics.guest_and_emission = metrics
            .capture_wall
            .checked_sub(metrics.boundary_time + metrics.close_time)
            .ok_or(ChunkingError::Dimension)?;
        if attempt.is_ok() {
            if let (CaptureOrder::GuestLast, Some(baseline)) = (&order, &mut guest) {
                metrics.guest_time = Some(time_guest(baseline)?);
            }
        }
        tracing::info!(name: "trace.cut.emission", elapsed_ns = metrics.emission_ns() as i64,
            inclusive_ns = metrics.guest_and_emission.as_nanos() as u64, paired = metrics.guest_time.is_some(), failed = attempt.is_err(),
            transitions = metrics.transitions, misses = metrics.placement_misses, rollbacks = metrics.rollbacks);
        let (directory, mut trial) = attempt?;
        if let Some(baseline) = guest {
            if scout.cursor() != baseline.cursor()
                || scout.terminal() != baseline.terminal()
                || scout.device().outputs != baseline.device().outputs
            {
                return Err(ChunkingError::Dimension);
            }
        }
        let terminal = scout.terminal().ok_or(ChunkingError::Stall)?;
        let replay = scout.replay_context();
        let exit = directory.cursor(directory.len())?;
        replay.validate_terminal(exit, terminal, scout.device())?;
        if terminal != TerminalEffect::Success
            || scout.panicked()
            || genesis.device.panic
            || !HaltSuccessor::ends_at(bytecode, exit.checkpoint.pc, false)
            || source
                .expected_halt_pc
                .is_some_and(|pc| pc != exit.checkpoint.pc)
        {
            return Err(ChunkingError::Stall);
        }
        let actual = scout.device();
        if actual.outputs != genesis.device.outputs
            || actual.inputs != genesis.device.inputs
            || actual.trusted_advice != genesis.device.trusted_advice
            || actual.memory_layout != genesis.device.memory_layout
            || scout.dimensions().trace_length as u64 != exit.checkpoint.row
            || trial.cursor != exit
        {
            return Err(ChunkingError::Dimension);
        }
        let data = scout.take_data();
        drop(scout);
        let closing = Instant::now();
        info_span!("trace.cut.placement", chunk = trial.cutter.index)
            .in_scope(|| trial.close(true))?;
        let elapsed = closing.elapsed();
        metrics.close_time += elapsed;
        metrics.capture_wall += elapsed;
        metrics.segments = directory.len();
        metrics.retry_scratch_bytes = split::retry_scratch_bytes(width);
        metrics.resident_bytes = directory.resident_bytes()
            + data.tape.capacity() * size_of::<u64>()
            + data.ports.capacity() * size_of::<PortRecord>()
            + data.post_words.capacity() * size_of::<u64>()
            + data.record_counts.capacity() * size_of::<u64>();
        let source = Captured {
            generation: source.generation,
            genesis,
            registration: verifier
                .registration()
                .map_err(BinaryJoltVerifierError::from)?,
            horizon: source.horizon,
            advice,
            data,
            directory,
            replay,
            terminal,
        };
        Ok(Unbound {
            source,
            trial,
            metrics,
        })
    }
}

fn flavour_delta(mut totals: [u64; 4], previous: [u64; 4]) -> Checked<[u64; 4]> {
    for (n, base) in totals.iter_mut().zip(previous) {
        *n = n.checked_sub(base).ok_or(ChunkingError::Dimension)?;
    }
    Ok(totals)
}

impl<S: BitsCommitmentProver> Trial<'_, S> {
    fn emit(
        &mut self,
        scout: &mut CheckpointScout,
        directory: &mut Directory,
        metrics: &mut Metrics,
    ) -> Checked<()> {
        let mut previous = scout.keccak_counts();
        let mut journal = Journal::new(previous);
        let mut scratch = Scratch::default();
        let mut row = self.cursor.checkpoint.row;
        while scout.terminal().is_none() {
            if self.cutter.row_count() == self.cutter.cycles {
                journal.flush(self, directory, directory.len(), previous)?;
                let start = Instant::now();
                let closed = info_span!("trace.cut.placement", chunk = self.cutter.index)
                    .in_scope(|| self.close(false));
                metrics.close_time += start.elapsed();
                closed?;
            }
            let first = directory.len();
            let (probe_first, access) = journal.begin(&self.cutter, row)?;
            let next = scout.next_transitions(probe_first, access, |step| {
                journal.observe(&self.cutter, step, metrics);
            })?;
            let Some(segment) = next else { break };
            let refusal = scout.pending_refusal();
            let exit = scout.cursor();
            let current = scout.keccak_counts();
            let flavours = flavour_delta(current, previous)?;
            let effects = Effects {
                flavours,
                touched: scout.touched(),
                minimum: scout.minimum(),
                single_words: scout.single_words(),
            };
            let added = directory.push(
                &segment,
                scout.data(),
                &exit,
                &effects,
                self.start.checkpoint.row,
                Changes {
                    dirty: journal.dirty(),
                    total: scout.record_total(),
                },
            )?;
            let committed = refusal.is_none()
                && journal.commit(&mut self.cutter, &segment.census, added, &effects);
            scout.release_checkpoints();
            if !committed {
                journal.flush(self, directory, first, previous)?;
                journal.invalidate(current);
                metrics.rollbacks += 1;
                let start = Instant::now();
                let boundary = info_span!("trace.cut.boundary").entered();
                let replay = scout.replay_context();
                let view = Replay {
                    directory,
                    data: scout.data(),
                    context: &replay,
                };
                let result = self.resolve(&view, first, &mut scratch, metrics);
                drop(boundary);
                metrics.boundary_time += start.elapsed();
                result?;
                if self.cursor != exit {
                    return Err(ChunkingError::Dimension);
                }
                if let Some(error) = refusal {
                    return Err(SegmentError::from(error).into());
                }
            }
            row = exit.checkpoint.row;
            if self
                .start
                .checkpoint
                .row
                .checked_add(self.cutter.row_count() as u64)
                != Some(row)
            {
                return Err(ChunkingError::Dimension);
            }
            previous = current;
        }
        journal.flush(self, directory, directory.len(), previous)
    }
}
