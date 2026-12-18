//! Retain the last passing nonterminal while the terminal can still grow.
use super::*;
use crate::continuation::{
    advice::AdvisedChunks,
    capacity::{CapacityPolicy, CapacityRule},
    legality::{chunk_role, EdgeContext, EdgeQuery},
    profile::{slot, RoleFailures},
    CutRefusal, CutterCounters, CutterStats, Declaration, DeclarationRule, EdgeRefusal,
    RoleExponents, RunProfile,
};
use crate::error::BinaryJoltProverError;
use binary_jolt_kernels::{source::trace::TraceBuildError, BinaryJoltKernelError};
use binary_jolt_verifier::{continuation::Role, error::BinaryJoltVerifierError};
use std::{sync::Arc, time::Instant};
mod bulk;

#[derive(Clone, Copy)]
struct Candidate {
    end: usize,
    x: u8,
    access: u64,
    ports: usize,
    snapshot: Option<u8>,
    pc_out: u64,
}

#[derive(Clone, Copy)]
struct Requirements {
    floor: u8,
    overflow: Option<usize>,
}

#[derive(Default)]
struct Open {
    prefix_rows: usize,
    seen: usize,
    overflow: Option<usize>,
    next: u64,
    terminal: u64,
    candidate: Option<Candidate>,
    shortest: Option<Requirements>,
    promoted: bool,
    last_pc: u64,
}

pub(super) struct Greedy {
    profile: RunProfile,
    rule: DeclarationRule,
    trial_rule: CapacityRule,
    advice: Option<Arc<AdvisedChunks>>,
    parameter_set: u8,
    failures: RoleFailures,
    sets: RoleExponents,
    snapshots: u64,
    snapshot_cap: u8,
    horizon: u32,
    start: usize,
    open: Open,
    counters: CutterCounters,
    stats: CutterStats,
    width: [u64; 4],
    permitted: u64,
}

impl Greedy {
    pub(super) const fn prefix_rows(&self) -> usize {
        self.open.prefix_rows
    }

    fn reset(&mut self, index: usize) {
        let (next, terminal) = if index == 0 {
            (self.sets.first, self.sets.single)
        } else {
            (self.sets.middle, self.sets.last)
        };
        self.open = Open {
            next: if index + 1 < self.horizon as usize {
                next
            } else {
                0
            },
            terminal,
            ..Default::default()
        };
    }

    fn refusal(&mut self, index: usize, terminal: bool, pin: Option<u8>) -> ChunkingError {
        let horizon = self.horizon;
        let floor = self.open.shortest.map(|need| need.floor);
        let overflow = self.open.shortest.and_then(|need| need.overflow);
        let available = self.permitted
            & (u64::MAX << floor.unwrap_or(0))
            & pin.map_or(u64::MAX, |x| 1_u64.checked_shl(x.into()).unwrap_or(0));
        let role = chunk_role(index, terminal);
        let width = self.width[slot(role)];
        let (kind, cause) = if !terminal && index + 1 >= horizon as usize {
            (0, CutRefusal::Horizon { horizon })
        } else if !terminal && floor.is_none() {
            (1, CutRefusal::Boundary)
        } else if let Some((pin, floor)) = pin.zip(floor).filter(|(x, y)| x < y) {
            (2, CutRefusal::Pin { pin, floor })
        } else if overflow.is_none() && available != 0 && available & !width == 0 {
            (3, CutRefusal::Width)
        } else if let Some(fact) = overflow {
            (
                4,
                CutRefusal::Check(EdgeRefusal::Local(Box::new(
                    CapacityError::Operation { chunk: index, fact }.into(),
                ))),
            )
        } else {
            (4, CutRefusal::Check(self.failures.take(role, available)))
        };
        self.stats.refusals[kind] += 1;
        ChunkingError::NoLegalCut {
            chunk: index,
            start: self.start,
            end: self.start + self.open.seen,
            cause,
        }
    }
}

impl<S: BitsCommitmentProver> ChunkBuilder<'_, S> {
    pub fn initial_image(&self) -> (&[(u64, u64)], u64) {
        (&self.assembly.initial_ram, self.assembly.public_words)
    }

    pub fn counters(&self) -> CutterCounters {
        self.cut
            .greedy
            .as_ref()
            .map(|g| g.counters.clone())
            .unwrap_or_default()
    }

    /// Use a caller's pinned vector on every cut, or apply the trial rule
    /// against the registered run profile without changing its cut points.
    pub fn with_capacity_policy(self, policy: CapacityPolicy) -> Result<Self, ChunkingError> {
        let (caller, rule, trial) = match policy {
            CapacityPolicy::Profile(profile) => (
                Some(profile),
                DeclarationRule::Profile,
                CapacityRule::default(),
            ),
            CapacityPolicy::Rule(rule) => (None, DeclarationRule::Trial, rule),
        };
        let row = self
            .assembly
            .registration
            .as_ref()
            .ok_or(ChunkingError::Dimension)?;
        let profile = RunProfile::resolve(row, self.cut.log_T.get(), caller)?;
        self.start_profile(profile, rule, trial)
    }

    /// Freeze the role geometry after selecting advice, caps, and an optional run-wide pin.
    pub fn with_run_profile(
        self,
        profile: RunProfile,
        rule: DeclarationRule,
    ) -> Result<Self, ChunkingError> {
        self.start_profile(profile, rule, CapacityRule::default())
    }

    fn start_profile(
        mut self,
        profile: RunProfile,
        rule: DeclarationRule,
        trial: CapacityRule,
    ) -> Result<Self, ChunkingError> {
        if !self.cut.is_fresh()
            || self.cut.has_run_profile()
            || matches!(self.cut.ram, RamPlan::Legacy(_))
        {
            return Err(ChunkingError::Dimension);
        }
        self.install_profile(profile, rule, trial, CutterCounters::default())?;
        Ok(self)
    }

    /// M1 varies the declaration at the frozen edge without changing the cut profile.
    #[cfg(feature = "test-utils")]
    pub fn with_trial_rule(mut self, rule: CapacityRule) -> Result<Self, ChunkingError> {
        if !self.cut.is_fresh() {
            return Err(ChunkingError::Dimension);
        }
        self.cut
            .greedy
            .as_mut()
            .ok_or(ChunkingError::Dimension)?
            .trial_rule = rule;
        Ok(self)
    }

    pub(in crate::continuation) fn set_memory_limit(&mut self, bytes: u64) {
        if !self.cut.is_fresh() {
            self.cut.fail();
            return;
        }
        self.cut.memory_limit = Some(bytes);
        self.assembly.memory_limit = Some(bytes);
        if let Some(g) = self.cut.greedy.take() {
            if let Err(error) = self.install_profile(g.profile, g.rule, g.trial_rule, g.counters) {
                self.cut.state = State::Refused(Box::new(error));
            }
        }
    }

    fn install_profile(
        &mut self,
        profile: RunProfile,
        rule: DeclarationRule,
        trial_rule: CapacityRule,
        counters: CutterCounters,
    ) -> Result<(), ChunkingError> {
        let started = Instant::now();
        if self.cut.caps.is_none() {
            self.cut.caps = Some(Box::new(self.capped(Default::default())?));
        }
        let caps = self.cut.caps.as_ref().ok_or(ChunkingError::Dimension)?;
        let row = self
            .assembly
            .registration
            .as_ref()
            .ok_or(ChunkingError::Dimension)?;
        let log_T = self.cut.log_T.get();
        if !profile.matches(row, log_T) {
            return Err(ChunkingError::NoRunProfile { log_T });
        }
        let shape = self
            .cut
            .budget
            .as_mut()
            .ok_or(ChunkingError::Dimension)?
            .pin_capacities(row, log_T, profile.capacities())?;
        let limits = row.fields().statement_caps;
        let horizon = if row.permits_chunk_roles() {
            self.cut
                .horizon
                .unwrap_or(limits.chunk_count_max)
                .min(limits.chunk_count_max)
        } else {
            1
        };
        let verifier = self.cut.preprocessing.verifier();
        verifier
            .check_advice_profile(self.assembly.advice.is_some())
            .map_err(BinaryJoltVerifierError::from)?;
        let mut snapshots = 0;
        if horizon > 1 {
            if row.uses_joint_continuation_budget() {
                // A caller profile cannot fill a hole in the release certificate.
                verifier.check_continuation_edge(
                    (log_T, None),
                    [None, None],
                    None,
                    horizon,
                    Some(row),
                )?;
            }
            for n in 5..=limits.snapshot_bits_max.min(31) {
                if verifier
                    .check_continuation_edge(
                        (log_T, None),
                        [None, Some(n)],
                        None,
                        horizon,
                        Some(row),
                    )
                    .is_ok()
                {
                    snapshots |= 1_u64 << n;
                }
            }
        }
        let pin = match self.cut.ram {
            RamPlan::Pinned(x) => Some(x),
            _ => None,
        };
        let mut stats = CutterStats::default();
        let mut width = [0; 4];
        let permitted = row.fields().sizes.ram_bits
            & pin.map_or(u64::MAX, |x| 1_u64.checked_shl(x.into()).unwrap_or(0));
        let excess = caps.record_excess(self.assembly.configuration(), &shape);
        let (sets, failures) =
            RoleExponents::precompute(row.fields().sizes.ram_bits, pin, horizon, |role, x| {
                stats.exponent_trials += 1;
                if role != Role::Single && snapshots == 0 {
                    return Err(EdgeRefusal::NoExponent);
                }
                if let Some(cap) = excess {
                    return Err(EdgeRefusal::Local(Box::new(
                        CapacityError::Resource(cap).into(),
                    )));
                }
                let sizing = CutRam {
                    declared: None,
                    exponent: Some(x),
                    snapshot_out: None,
                    ram_cap: caps.caps().log_K_ram,
                    family_rows: caps.caps().family_rows,
                };
                stats.predicate_calls[slot(role)] += 1;
                self.assembly
                    .check_role(role, x, &shape, &sizing)
                    .map_err(|e| match e {
                        ChunkingError::Prover(BinaryJoltProverError::Kernel(
                            BinaryJoltKernelError::Trace(TraceBuildError::PackedWidth { .. }),
                        )) => {
                            width[slot(role)] |= 1_u64 << x;
                            EdgeRefusal::Width
                        }
                        ChunkingError::Capacity(_) | ChunkingError::HostMemory => {
                            EdgeRefusal::Local(Box::new(e))
                        }
                        _ => EdgeRefusal::Verifier(Box::new(e)),
                    })
            })?;
        let mut greedy = Greedy {
            profile,
            rule,
            trial_rule,
            advice: self
                .assembly
                .advice
                .as_ref()
                .map(|a| Arc::clone(&a.execution)),
            parameter_set: S::transcript_parameter_set(self.assembly.parameters),
            failures,
            sets,
            snapshots,
            snapshot_cap: limits.snapshot_bits_max.min(31),
            horizon,
            start: 0,
            open: Open::default(),
            counters,
            stats,
            width,
            permitted,
        };
        greedy.stats.planning_ns = started.elapsed().as_nanos() as u64;
        greedy.reset(0);
        self.cut.horizon = Some(horizon);
        self.cut.joint = None;
        self.cut.greedy = Some(Box::new(greedy));
        Ok(())
    }
}

impl<S: BitsCommitmentProver> AdmissionCutter<'_, S> {
    pub fn candidate_end(&self) -> Option<usize> {
        self.cutter.candidate_end().map(|end| end as usize)
    }

    pub fn drain(&mut self) -> Result<Option<AdmittedCut>, ChunkingError> {
        self.cutter
            .drain_source()
            .map(|cut| cut.map(AdmittedCut::from_cut))
    }

    /// Drain EOF until the returned cut reports `is_terminal()`.
    pub fn finish_next(&mut self) -> Result<AdmittedCut, ChunkingError> {
        self.cutter.finish_next(None).map(AdmittedCut::from_cut)
    }
}

impl<S: BitsCommitmentProver> ChunkCutter<'_, S> {
    pub(in crate::continuation) fn has_run_profile(&self) -> bool {
        self.greedy.is_some()
    }

    pub(in crate::continuation) fn candidate_end(&self) -> Option<u64> {
        let g = self.greedy.as_ref()?;
        Some((g.start + g.open.candidate?.end) as u64)
    }

    pub(in crate::continuation) fn add_publication(&mut self, rows: usize, pages: usize) {
        if let Some(g) = &mut self.greedy {
            g.stats.replayed += rows as u64;
            g.stats.pages += pages as u64;
            g.counters.publish(g.stats);
        }
    }

    pub(super) fn push_profiled(
        &mut self,
        fact: CycleFacts,
        event: Option<&PortEvent>,
    ) -> Result<Option<CutChunk>, ChunkingError> {
        self.push_profiled_owned(fact, event.cloned())
    }

    pub(in crate::continuation) fn push_profiled_owned(
        &mut self,
        fact: CycleFacts,
        event: Option<PortEvent>,
    ) -> Result<Option<CutChunk>, ChunkingError> {
        self.append_profiled_owned(fact, event)
            .map_err(|error| self.ram.refusal(self.index, error))?;
        self.drain_source()
    }

    pub(in crate::continuation) fn append_profiled_owned(
        &mut self,
        fact: CycleFacts,
        event: Option<PortEvent>,
    ) -> Result<(), ChunkingError> {
        self.check_open()?;
        if let Some(event) = event {
            self.ports.calls.push_back(event);
        }
        self.reserve_fact()?;
        self.rows.push(fact);
        Ok(())
    }

    pub(in crate::continuation) fn drain_source(
        &mut self,
    ) -> Result<Option<CutChunk>, ChunkingError> {
        if !self.has_run_profile() {
            return Ok(None);
        }
        self.timed_drain(Self::drain_pending)
    }

    fn timed_drain(
        &mut self,
        drain: impl FnOnce(&mut Self) -> Result<Option<CutChunk>, ChunkingError>,
    ) -> Result<Option<CutChunk>, ChunkingError> {
        let index = self.index;
        let start = Instant::now();
        let result = self.check_open().and_then(|()| drain(self));
        if let Some(g) = &mut self.greedy {
            g.stats.planning_ns += start.elapsed().as_nanos() as u64;
            if !matches!(result, Ok(None)) {
                if index == 0 && result.is_ok() {
                    g.stats.first_cut_ns = g.stats.planning_ns;
                }
                g.counters.publish(g.stats);
            }
        }
        result.map_err(|error| self.ram.refusal(index, error))
    }

    fn drain_pending(&mut self) -> Result<Option<CutChunk>, ChunkingError> {
        let limit = self.row_limit();
        let pin = self.pinned_ram();
        let fixed = self.fixed_rows().is_some();
        let g = self.greedy.as_mut().ok_or(ChunkingError::Dimension)?;
        let caps = self.caps.as_mut().ok_or(ChunkingError::Dimension)?;
        let budget = self.budget.as_mut().ok_or(ChunkingError::Dimension)?;
        g.stats.peak_buffer_bytes = g
            .stats
            .peak_buffer_bytes
            .max((self.rows.capacity() * size_of::<CycleFacts>()) as u64);
        let metadata = self.preprocessing.program().metadata();
        let io = &self.statement.device.memory_layout;
        let prefix = g.open.prefix_rows;
        let total = prefix + self.rows.len();
        while g.open.seen < total {
            let pos = g.open.seen;
            let local = pos - prefix;
            if std::mem::take(&mut g.open.promoted) {
                if pos == limit {
                    let candidate = g.open.candidate.ok_or(ChunkingError::Dimension)?;
                    return self.emit_profiled(candidate, ChunkEnd::Cut).map(Some);
                }
            } else if pos > 0 {
                let prev_pc = self.rows[local - 1].next_pc;
                let aligned = (metadata.pad_index.is_some() || pos == self.cycles)
                    && (!fixed || pos == limit)
                    && Stride::FULL.is_text_pc(prev_pc);
                let n = caps.outgoing();
                if fixed && pos == limit {
                    if self.ram.length() == Some(self.index + 1) {
                        return Err(ChunkingError::FixedLength {
                            expected: limit,
                            actual: total,
                        });
                    }
                    if n > g.snapshot_cap {
                        return Err(ChunkingError::SnapshotLimit {
                            bits: n,
                            cap: g.snapshot_cap,
                        });
                    }
                }
                if aligned && g.snapshots & 1_u64.checked_shl(n.into()).unwrap_or(0) != 0 {
                    let floor = caps.minimum(metadata.profile.configuration(), caps.access())?;
                    let _ = g.open.shortest.get_or_insert(Requirements {
                        floor: floor.max(n),
                        overflow: g.open.overflow,
                    });
                    let mask = if g.open.overflow.is_some() {
                        0
                    } else {
                        (u64::MAX << floor)
                            & pin.map_or(u64::MAX, |x| 1_u64.checked_shl(x.into()).unwrap_or(0))
                    };
                    g.stats.evaluations += 1;
                    g.stats.dropped_terminal += (g.open.terminal & !mask).count_ones() as u64;
                    g.open.terminal &= mask;
                    let outgoing = mask & (u64::MAX << n);
                    g.stats.dropped_nonterminal += (g.open.next & !outgoing).count_ones() as u64;
                    g.open.next &= outgoing;
                    if g.open.next != 0 {
                        g.stats.moves += 1;
                        g.open.candidate = Some(Candidate {
                            end: pos,
                            x: g.open.next.trailing_zeros() as u8,
                            access: caps.access(),
                            ports: self.ports.accepted,
                            snapshot: Some(n),
                            pc_out: prev_pc,
                        });
                    }
                } else {
                    g.stats.skipped += 1;
                }
                if pos == limit || (g.open.next | g.open.terminal == 0 && g.open.shortest.is_some())
                {
                    let candidate = g
                        .open
                        .candidate
                        .ok_or_else(|| g.refusal(self.index, false, pin))?;
                    return self.emit_profiled(candidate, ChunkEnd::Cut).map(Some);
                }
            }
            let fact = &self.rows[local];
            let ports = self
                .ports
                .ram_at(local, fact, io, self.preprocessing.bytecode())?;
            if g.open.overflow.is_none() && !budget.accept_with_port(fact, ports) {
                g.open.overflow = Some(pos);
            }
            caps.accept(fact, fact.ram_word_index, ports);
            self.ports.accepted += usize::from(ports.has_event());
            g.open.seen += 1;
        }
        Ok(None)
    }

    pub(super) fn end_profiled(
        &mut self,
        stall: Option<CycleFacts>,
    ) -> Result<CutChunk, ChunkingError> {
        self.timed_drain(|cutter| {
            if let Some(cut) = cutter.drain_pending()? {
                return Ok(Some(cut));
            }
            cutter.finish_pending(stall).map(Some)
        })?
        .ok_or(ChunkingError::Dimension)
    }

    fn finish_pending(&mut self, stall: Option<CycleFacts>) -> Result<CutChunk, ChunkingError> {
        let total = self.row_count();
        self.check_endpoint(total, true)?;
        self.check_finish()?;
        let pin = self.pinned_ram();
        let g = self.greedy.as_mut().ok_or(ChunkingError::Dimension)?;
        let caps = self.caps.as_ref().ok_or(ChunkingError::Dimension)?;
        let floor = caps.minimum(self.preprocessing.bytecode().configuration(), caps.access())?;
        let mask = g.open.terminal
            & (u64::MAX << floor)
            & pin.map_or(u64::MAX, |x| 1_u64.checked_shl(x.into()).unwrap_or(0));
        g.stats.evaluations += 1;
        if mask != 0 && g.open.overflow.is_none() {
            let pc_out = self.rows.last().map_or_else(
                || {
                    if g.open.seen == 0 {
                        self.preprocessing.program().metadata().entry_pc
                    } else {
                        g.open.last_pc
                    }
                },
                |fact| fact.next_pc,
            );
            let candidate = Candidate {
                end: g.open.seen,
                x: mask.trailing_zeros() as u8,
                access: caps.access(),
                ports: self.ports.accepted,
                snapshot: None,
                pc_out,
            };
            return self.emit_profiled(candidate, ChunkEnd::Terminal(stall));
        }
        g.open.shortest = Some(Requirements {
            floor,
            overflow: g.open.overflow,
        });
        let candidate = g
            .open
            .candidate
            .ok_or_else(|| g.refusal(self.index, true, pin))?;
        g.stats.terminal_forced += 1;
        self.emit_profiled(candidate, ChunkEnd::Cut)
    }

    fn emit_profiled(
        &mut self,
        candidate: Candidate,
        ending: ChunkEnd,
    ) -> Result<CutChunk, ChunkingError> {
        let terminal = candidate.snapshot.is_none();
        self.check_endpoint(candidate.end, terminal)?;
        let index = self.index;
        let g = self.greedy.as_mut().ok_or(ChunkingError::Dimension)?;
        let caps = self.caps.as_mut().ok_or(ChunkingError::Dimension)?;
        let budget = self.budget.as_mut().ok_or(ChunkingError::Dimension)?;
        let prefix = g.open.prefix_rows;
        let local_end = candidate
            .end
            .checked_sub(prefix)
            .ok_or(ChunkingError::Dimension)?;
        self.ports.accepted = candidate.ports;
        for pos in candidate.end..g.open.seen {
            let local = pos - prefix;
            let fact = &self.rows[local];
            let ports = self.ports.ram_at(
                local,
                fact,
                &self.statement.device.memory_layout,
                self.preprocessing.bytecode(),
            )?;
            if g.open.overflow.is_none_or(|first| pos < first) {
                budget.undo(fact, ports);
            }
            caps.undo(fact, ports);
            self.ports.accepted += usize::from(ports.has_event());
        }
        self.ports.accepted = candidate.ports;
        let census = budget.checked_chunk_counts(&[])?;
        let role = chunk_role(index, terminal);
        let row = self
            .preprocessing
            .verifier()
            .registration()
            .map_err(BinaryJoltVerifierError::from)?
            .ok_or(ChunkingError::Dimension)?;
        let (declared, reason) = g
            .profile
            .declare(
                g.rule,
                || {
                    census.calls.declare(
                        &census.m,
                        &census.bigint,
                        &census.straddles,
                        &CapacityPolicy::Rule(g.trial_rule),
                    )
                },
                |entries| {
                    let shape = ChunkCensus::from_profile(&CapacityProfile::new(entries));
                    if caps
                        .record_excess(self.preprocessing.bytecode().configuration(), &shape)
                        .is_some()
                        || row.check_capacities(self.log_T.get(), entries).is_err()
                    {
                        return false;
                    }
                    let context = EdgeContext {
                        preprocessing: self.preprocessing,
                        statement: self.statement,
                        log_T: self.log_T,
                        registration: Some(row),
                        snapshot_in: caps.snapshot(),
                        memory_limit: self.memory_limit,
                        advice: g.advice.as_deref(),
                        parameter_set: g.parameter_set,
                    };
                    let sizing = CutRam {
                        declared: None,
                        exponent: Some(candidate.x),
                        snapshot_out: candidate.snapshot,
                        ram_cap: caps.caps().log_K_ram,
                        family_rows: caps.caps().family_rows,
                    };
                    let edge = EdgeQuery {
                        index,
                        terminal,
                        rows: candidate.end,
                        held: self.rows.len() - local_end,
                        pc_out: candidate.pc_out,
                        access: candidate.access,
                        sizing: Some(&sizing),
                        snapshot_out: candidate.snapshot,
                        census: Some(&shape),
                    };
                    g.stats.predicate_calls[slot(role)] += 1;
                    context.admit_edge(&edge, candidate.x).is_ok()
                },
            )
            .map_err(|_| ChunkingError::Dimension)?;
        match reason {
            Declaration::Profile => {}
            Declaration::Trial => g.stats.trials += 1,
            Declaration::Refused => g.stats.refused_trial += 1,
            Declaration::OutsideProfile => g.stats.outside_profile += 1,
        }
        let record_counts = if self.scouting {
            budget.emitted_counts(&[])?
        } else {
            Vec::new()
        };
        let port_events = self.ports.cut(local_end, terminal)?.collect();
        let mut rows = std::mem::take(&mut self.rows);
        if let Some(n) = candidate.snapshot {
            self.rows = rows.split_off(local_end);
            caps.advance(n);
            budget.reset();
        } else {
            self.state = State::Failed;
        }
        g.stats.by_role[slot(role)] += 1;
        g.stats.refed += (g.open.seen - candidate.end) as u64;

        g.start += candidate.end;
        self.index += 1;
        g.reset(self.index);
        Ok(CutChunk {
            prefix_rows: prefix,
            index,
            rows,
            ending,
            port_events,
            census: Some(census),
            held: if self.overlapped && !terminal {
                self.cycles
            } else {
                self.rows.len()
            },
            successor: Ok(()),
            sizing: Some(CutRam {
                declared: Some(declared),
                exponent: Some(candidate.x),
                snapshot_out: candidate.snapshot,
                ram_cap: caps.caps().log_K_ram,
                family_rows: caps.caps().family_rows,
            }),
            access_words: Some(candidate.access),
            record_counts,
        })
    }
}

#[cfg(test)]
mod tests;
