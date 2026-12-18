//! Incremental text-boundary chunks with carried RAM/registers and authenticated PAD.

use binary_jolt_arith::TraceExponent;
use binary_jolt_arith::{BitsRow, Bytecode, Configuration, CycleFacts, Layout};
use binary_jolt_isa::GfPairWords;
use binary_jolt_kernels::memory::RamPortEvents;
use binary_jolt_pcs::snapshot::Snapshot;
use binary_jolt_verifier::{
    admission::descriptor::RegistrationDescriptor,
    continuation::Continuation,
    error::BinaryJoltVerifierError,
    snapshot::SnapshotIdentity,
    statement::{code_ram_end, CheckedInputs, Statement},
    transcript::Identity,
};
use jolt_field::F128;
use rayon::prelude::{
    IndexedParallelIterator, IntoParallelRefIterator, ParallelExtend, ParallelIterator,
};
use rayon::ThreadPool;
use std::{borrow::Cow, mem, sync::Arc};
use sysinfo::System;

mod advice;
mod budget;
#[path = "family/capacity.rs"]
pub mod capacity;
mod caps;
mod certificate;
mod collect;
mod counters;
mod cut;
mod error;
mod fit;
#[cfg(feature = "test-utils")]
#[doc(hidden)]
pub mod fixture;
#[doc(hidden)]
pub mod handoff;
mod legality;
#[cfg(not(target_os = "zkvm"))]
mod port_events;
#[cfg(all(feature = "test-utils", not(target_os = "zkvm")))]
pub use port_events::port_word_events;
#[cfg(all(feature = "test-utils", not(target_os = "zkvm")))]
mod ports;
mod profile;
mod prove;
mod resources;
mod scout;
#[cfg(feature = "test-utils")]
pub(crate) use scout::expand_table_caches_empty;
mod seal;
pub mod stream;
mod validate;
use advice::ChunkAdvice;
pub use budget::RecordBudget;
use capacity::{CapacityPolicy, CapacityProfile};
pub use caps::{select_log_T, ChunkCaps, PlannedCut};
pub use certificate::{worker_authorization_digest, CertificateWorker, PendingChunk};
use collect::SuppliedRecords;
pub use collect::{chunk_execution, chunk_execution_with_ports, ChunkWitnesses};
pub use counters::{CutterCounters, CutterStats};
use cut::RamPlan;
pub use cut::{AdmissionCutter, AdmittedCut, ChunkCutter, CutChunk};
pub use error::{ChunkingError, CutRefusal};
use legality::{first_passing, EdgeQuery};
use port_events::PortEvent;
#[cfg(not(target_os = "zkvm"))]
pub(crate) use port_events::{port_events, port_families};
#[cfg(all(feature = "test-utils", not(target_os = "zkvm")))]
pub use ports::{assemble_port_fixture, port_fixture_state, StraddlePort};
pub use profile::{
    Declaration, DeclarationRule, EdgeRefusal, ProfileSource, RoleExponents, RunProfile,
};
pub use prove::{ChunkProver, OverlappedStream, ProvenChunk, StreamChunk};
pub use scout::{PlannedChunk, ScoutCutter, ScoutTimings, ScoutedExecution, SkippedChunk};
pub use seal::{
    ChunkSealer, ContinuationSnapshots, ResidentSnapshot, RetirementDropper, SnapshotSlotSide,
};
use seal::{RecycledChunkBuffers, RetirementSlot, SealSnapshot};
pub use stream::{AsyncStreamPipeline, CertificateWire, CpuStreamError};

use crate::{
    commitment::BitsCommitmentProver,
    error::BinaryJoltProverError,
    key::StaticBytecode,
    plane::{BinaryJoltWitness, CompactIngressInputs, TraceRef, WitnessTrace},
    prover::{ProverPreprocessing, WitnessAdmission},
};

/// One chunk and its outgoing snapshot, retained until its successor is sealed.
/// A builder that admits leaves the chunk's admission for its proof and its
/// witness at the admitted layout.
pub struct ChunkWitness {
    pub statement: Statement,
    pub witness: BinaryJoltWitness,
    pub snapshot_out: Option<Snapshot>,
    pub admission: Option<WitnessAdmission>,
}

struct BuiltChunk<B> {
    statement: Statement,
    witness: BinaryJoltWitness,
    snapshot_out: Option<B>,
    admission: Option<WitnessAdmission>,
}

impl From<BuiltChunk<Snapshot>> for ChunkWitness {
    fn from(chunk: BuiltChunk<Snapshot>) -> Self {
        let BuiltChunk {
            statement,
            witness,
            snapshot_out,
            admission,
        } = chunk;
        Self {
            statement,
            witness,
            snapshot_out,
            admission,
        }
    }
}

/// Owned, `Send` source of an admitted chunk's committed rows and canonical
/// compact native inputs for background ingress preparation.
#[derive(Clone, Debug)]
pub struct CompactIngressSource {
    witness: BinaryJoltWitness,
    rows: Arc<[BitsRow]>,
    has_family: bool,
}

impl CompactIngressSource {
    pub fn rows(&self) -> &Arc<[BitsRow]> {
        &self.rows
    }

    pub fn has_family(&self) -> bool {
        self.has_family
    }

    pub fn compact_inputs(&self) -> Option<CompactIngressInputs<'_>> {
        let WitnessTrace::Narrow(packed) = &self.witness.trace else {
            return None;
        };
        let trace = TraceRef::new(self.witness.view(), packed);
        let trace = if self.has_family {
            trace.with_native_prefix(&self.rows).ok()?
        } else {
            trace
        };
        trace.compact_ingress_inputs(&self.rows)
    }
}

/// An admitted chunk ready for the sealer, with the outgoing snapshot and any carried device RAM.
pub struct AssembledChunk(BuiltChunk<SealSnapshot>);

impl AssembledChunk {
    pub fn statement(&self) -> &Statement {
        &self.0.statement
    }

    pub fn witness(&self) -> &BinaryJoltWitness {
        &self.0.witness
    }

    /// Returns the admitted committed rows and canonical compact native inputs
    /// when the chunk did not require layout recoding.
    pub fn compact_ingress_source(&self) -> Option<CompactIngressSource> {
        let admission = self.0.admission.as_ref()?;
        if admission.has_relaid() {
            return None;
        }
        let (rows, has_family) = if let Some(rows) = admission.family_rows() {
            (Arc::clone(rows), true)
        } else {
            if self.0.witness.view().has_family_columns {
                return None;
            }
            (Arc::clone(self.0.witness.bits()), false)
        };
        let source = CompactIngressSource {
            witness: self.0.witness.clone(),
            rows,
            has_family,
        };
        let _ = source.compact_inputs()?;
        Some(source)
    }
}

impl From<ChunkWitness> for AssembledChunk {
    fn from(chunk: ChunkWitness) -> Self {
        Self(BuiltChunk {
            statement: chunk.statement,
            witness: chunk.witness,
            snapshot_out: chunk
                .snapshot_out
                .map(|snapshot| SealSnapshot::Host(Box::new(snapshot))),
            admission: chunk.admission,
        })
    }
}

/// Commits the final RAM of `witness`, whose nonzero words are `sparse` in
/// increasing word order.
fn commit_host(
    witness: &BinaryJoltWitness,
    sparse: &[(u64, u64)],
) -> Result<(SnapshotIdentity, Snapshot), ChunkingError> {
    let end = sparse.last().map_or(0, |&(index, _)| index as usize + 1);
    let snapshot = Snapshot::commit_extent(witness.final_ram(), end)?;
    resources::record_snapshot("outgoing_snapshot", Some(&snapshot));
    Ok((snapshot.identity(), snapshot))
}

fn placeholder_snapshot_identity(end: usize) -> Result<SnapshotIdentity, ChunkingError> {
    let exponent = Snapshot::word_exponent_for_extent(end)?;
    SnapshotIdentity::new(exponent, [0; 32], None)
        .or_else(|_| SnapshotIdentity::new(exponent, [0; 32], Some([F128::from_raw(0); 2])))
        .map_err(|_| ChunkingError::Dimension)
}

fn set_statement_snapshot_out(statement: &mut Statement, identity: SnapshotIdentity) {
    if let Some(
        Continuation::First { snapshot_out, .. } | Continuation::Middle { snapshot_out, .. },
    ) = statement.continuation.as_mut()
    {
        *snapshot_out = identity;
    }
}

#[derive(Clone, Copy)]
enum ChunkEnd {
    Cut,
    Terminal(Option<CycleFacts>),
}

/// Feed ordered facts to `push`, prove each returned witness in order,
/// then call `finish_next` until the returned chunk is terminal. Supply public I/O
/// before the first chunk; callers with unknown output first execute without
/// retaining a trace. An error invalidates the execution, including prior output.
/// The buffer holds at most `2^log_T` facts; one incoming fact identifies whether
/// a full buffer is terminal. Snapshot certificates need only adjacent receipts.
pub struct ChunkBuilder<'a, S: BitsCommitmentProver> {
    cut: ChunkCutter<'a, S>,
    assembly: ChunkAssembler<'a, S>,
}

/// The build side of [`ChunkBuilder`]: replays each cut chunk's witness from
/// the state its predecessor left, commits its outgoing snapshot and admits it.
/// A failed assembly invalidates the assembler; later calls fail with
/// [`ChunkingError::Dimension`].
pub struct ChunkAssembler<'a, S: BitsCommitmentProver> {
    preprocessing: &'a ProverPreprocessing<S>,
    statement: &'a Statement,
    ram: RamPlan<'a>,
    identity: Identity,
    parameters: &'a S::TraceParameters,
    log_T: TraceExponent,
    public_words: u64,
    initial_ram: Vec<(u64, u64)>,
    registers: Vec<u64>,
    snapshot_in: Option<SnapshotIdentity>,
    snapshots: Option<&'a dyn ContinuationSnapshots>,
    expansion_pool: Option<ThreadPool>,
    retirement: Option<Arc<RetirementSlot>>,
    entry_pc: u64,
    /// The index of the next chunk to build.
    index: usize,
    registration: Option<RegistrationDescriptor>,
    /// Host bytes a chunk's build may allocate before admission: the caller's
    /// limit, or else the host's available memory when the builder starts.
    /// `None` when the host reports none, which refuses every chunk.
    memory_limit: Option<u64>,
    admit: bool,
    admitted_cuts: Option<&'a [usize]>,
    advice: Option<ChunkAdvice>,
    supplied_records: Option<SuppliedRecords>,
    failed: bool,
}

impl<'a, S: BitsCommitmentProver> ChunkBuilder<'a, S> {
    pub fn new(
        preprocessing: &'a ProverPreprocessing<S>,
        statement: &'a Statement,
        log_T: TraceExponent,
        ram_exponents: Option<&'a [u8]>,
        parameters: &'a S::TraceParameters,
    ) -> Result<Self, ChunkingError> {
        Self::new_with_host_memory(
            preprocessing,
            statement,
            log_T,
            ram_exponents,
            parameters,
            || {
                System::new().ok().map(|mut host| {
                    host.refresh_memory();
                    host.available_memory()
                })
            },
        )
    }

    fn new_with_host_memory(
        preprocessing: &'a ProverPreprocessing<S>,
        statement: &'a Statement,
        log_T: TraceExponent,
        ram_exponents: Option<&'a [u8]>,
        parameters: &'a S::TraceParameters,
        discover_memory: impl FnOnce() -> Option<u64>,
    ) -> Result<Self, ChunkingError> {
        let program = preprocessing.verifier().program();
        let metadata = program.metadata();
        let configuration = metadata.profile.configuration();
        if statement.continuation.is_some() {
            return Err(ChunkingError::UnsupportedExecution);
        }
        if log_T.get() == 0 {
            return Err(ChunkingError::Dimension);
        }
        let image_end = metadata.image_start + (1_u64 << metadata.geometry.log_image_words());
        let memory = &statement.device.memory_layout;
        let io_end = memory
            .remapped_word_address(memory.io_end)
            .map_err(|_| ChunkingError::Dimension)?;
        let code_end = code_ram_end(metadata.lowest_address, &metadata.grid());
        let public_words = image_end
            .max(io_end)
            .max(1_u64 << configuration.min_log_ram())
            .max(code_end.unwrap_or(0));
        let row = preprocessing
            .verifier()
            .registration()
            .map_err(BinaryJoltVerifierError::from)?
            .cloned();
        // The public input image needs a checked statement. Its dimensions
        // do not pin the RAM exponent of the first chunk.
        let minimum = budget::ram_minimum(configuration, [public_words], [])?;
        let checked = first_passing(row.as_ref(), minimum, |x| {
            Ok(check_execution_header(
                preprocessing,
                statement,
                log_T,
                x,
                metadata.entry_pc,
            )?)
        })?;
        let rows = preprocessing.bytecode().rows();
        let budget = match &row {
            Some(row) => {
                Some(RecordBudget::new(rows, row, log_T.get()).map(|b| b.with_ladder(log_T)))
            }
            None if metadata.families.is_empty() => None,
            None => Some(RecordBudget::unlimited(rows, configuration.xbigint())),
        }
        .transpose()
        .map_err(BinaryJoltVerifierError::from)?;
        let horizon = None;
        let memory_limit = discover_memory().filter(|&bytes| bytes != 0);
        Ok(Self {
            cut: ChunkCutter::new(
                preprocessing,
                statement,
                ram_exponents,
                log_T,
                budget,
                horizon,
                memory_limit,
            ),
            assembly: ChunkAssembler {
                preprocessing,
                statement,
                ram: ram_exponents.map_or(RamPlan::Automatic, RamPlan::Legacy),
                identity: Identity::from_preprocessing(
                    preprocessing.verifier(),
                    S::transcript_parameter_set(parameters),
                ),
                parameters,
                log_T,
                public_words,
                initial_ram: preprocessing.initial_ram(&checked),
                registers: vec![0; configuration.register_count()],
                snapshot_in: None,
                snapshots: None,
                expansion_pool: None,
                retirement: None,
                entry_pc: metadata.entry_pc,
                index: 0,
                registration: row,
                memory_limit,
                admit: false,
                admitted_cuts: None,
                advice: None,
                supplied_records: None,
                failed: false,
            },
        })
    }

    /// Admits each chunk as it is built. The building thread selects the
    /// family plan, recodes the trace at its layout and prepares family tables.
    pub fn admitting(mut self) -> Self {
        self.assembly.admit = true;
        self
    }

    /// Refuses a chunk whose estimated build memory exceeds `bytes` host bytes,
    /// before its witness is built or its outgoing snapshot is committed. The
    /// estimate covers named buffers: the cycle facts, the dense RAM image, the
    /// bit plane, the trace columns and a nonterminal chunk's snapshot rows. It
    /// excludes the per-slice RAM maps of parallel witness replay, the
    /// snapshot's WHIR encoding and Merkle tree, the admitted family tables and
    /// the storage of retained chunks, so it does not cap the process's memory.
    /// `bytes` replaces the default budget, the host's available memory sampled
    /// once at [`Self::new`].
    /// Changing the limit before ingestion rebuilds any installed role masks.
    /// A later change invalidates the builder and the next operation fails.
    pub fn with_memory_limit(mut self, bytes: u64) -> Self {
        self.set_memory_limit(bytes);
        self
    }

    /// Prepares backend admission for the selected proof cores.
    pub fn admitting_cuts(mut self, cuts: &'a [usize]) -> Self {
        self.assembly.admitted_cuts = Some(cuts);
        self
    }

    /// Returns a nonterminal chunk only when the incoming fact proves a successor exists.
    /// A cut precedes any call that would exceed its class budget.
    /// Buffered overflow starts the next chunk.
    pub fn push(&mut self, fact: CycleFacts) -> Result<Option<ChunkWitness>, ChunkingError> {
        self.push_with(fact, ChunkAssembler::commit_host)
            .map(|chunk| chunk.map(ChunkWitness::from))
    }

    /// Builds the next chunk using the paired prover's RAM source.
    pub fn push_assembled(
        &mut self,
        fact: CycleFacts,
    ) -> Result<Option<AssembledChunk>, ChunkingError> {
        self.push_with(fact, ChunkAssembler::commit_snapshot)
            .map(|chunk| chunk.map(AssembledChunk))
    }

    /// Drains one cut using the paired prover's RAM source. Repeat with the
    /// same stall until the returned chunk is terminal.
    pub fn finish_next_assembled(
        &mut self,
        stall: Option<CycleFacts>,
    ) -> Result<AssembledChunk, ChunkingError> {
        self.build_next(stall, ChunkAssembler::commit_snapshot)
            .map(AssembledChunk)
    }

    /// Finishes a stream known to have only the terminal chunk left.
    pub fn finish_assembled(
        self,
        stall: Option<CycleFacts>,
    ) -> Result<AssembledChunk, ChunkingError> {
        self.final_chunk(stall, ChunkAssembler::commit_snapshot)
            .map(AssembledChunk)
    }

    fn push_with<B>(
        &mut self,
        fact: CycleFacts,
        commit: impl FnOnce(
            &mut ChunkAssembler<'a, S>,
            &BinaryJoltWitness,
            &[(u64, u64)],
        ) -> Result<(SnapshotIdentity, B), ChunkingError>,
    ) -> Result<Option<BuiltChunk<B>>, ChunkingError> {
        let cut = self.cut.push(fact);
        self.build_cut(cut, commit)
    }

    /// Same as calling `push` on each fact in order up to the first one that
    /// returns a chunk; returns that chunk and the facts after it, which the
    /// caller passes again.
    pub fn extend<'f>(
        &mut self,
        facts: &'f [CycleFacts],
    ) -> Result<(Option<ChunkWitness>, &'f [CycleFacts]), ChunkingError> {
        let (cut, rest) = match self.cut.extend(facts) {
            Ok((cut, rest)) => (Ok(cut), rest),
            Err(error) => (Err(error), &[][..]),
        };
        let chunk = self.build_cut(cut, ChunkAssembler::commit_host)?;
        Ok((chunk.map(ChunkWitness::from), rest))
    }

    fn build_cut<B>(
        &mut self,
        cut: Result<Option<CutChunk>, ChunkingError>,
        commit: impl FnOnce(
            &mut ChunkAssembler<'a, S>,
            &BinaryJoltWitness,
            &[(u64, u64)],
        ) -> Result<(SnapshotIdentity, B), ChunkingError>,
    ) -> Result<Option<BuiltChunk<B>>, ChunkingError> {
        let built = cut.and_then(|cut| {
            cut.map(|cut| self.assembly.build_with(cut, commit))
                .transpose()
        });
        if built.is_err() {
            self.cut.fail();
        }
        built
    }

    /// At EOF, publish each returned witness before requesting the next.
    /// Stop at Single or Last, which have no outgoing snapshot.
    pub fn finish_next(&mut self) -> Result<ChunkWitness, ChunkingError> {
        self.build_next(None, ChunkAssembler::commit_host)
            .map(ChunkWitness::from)
    }

    /// Repeat with the same stall. Only terminal padding uses it.
    pub fn finish_next_with_stall(
        &mut self,
        stall: CycleFacts,
    ) -> Result<ChunkWitness, ChunkingError> {
        self.build_next(Some(stall), ChunkAssembler::commit_host)
            .map(ChunkWitness::from)
    }

    fn build_next<B>(
        &mut self,
        stall: Option<CycleFacts>,
        commit: impl FnOnce(
            &mut ChunkAssembler<'a, S>,
            &BinaryJoltWitness,
            &[(u64, u64)],
        ) -> Result<(SnapshotIdentity, B), ChunkingError>,
    ) -> Result<BuiltChunk<B>, ChunkingError> {
        let cut = self.cut.finish_next(stall)?;
        self.assembly
            .build_with(cut, commit)
            .inspect_err(|_| self.cut.fail())
    }

    /// Emits Single or Last when no interior cuts remain. For profiled
    /// execution, use [`Self::finish_next`] to drain any predecessors.
    pub fn finish(self) -> Result<ChunkWitness, ChunkingError> {
        self.final_chunk(None, ChunkAssembler::commit_host)
            .map(ChunkWitness::from)
    }

    /// Pads the final chunk with `stall`, which must equal the stall at the
    /// chunk's final PC ([`CycleFacts::stall`]). A full final chunk ignores it.
    pub fn finish_with_stall(self, stall: CycleFacts) -> Result<ChunkWitness, ChunkingError> {
        self.final_chunk(Some(stall), ChunkAssembler::commit_host)
            .map(ChunkWitness::from)
    }

    fn final_chunk<B>(
        self,
        stall: Option<CycleFacts>,
        commit: impl FnOnce(
            &mut ChunkAssembler<'a, S>,
            &BinaryJoltWitness,
            &[(u64, u64)],
        ) -> Result<(SnapshotIdentity, B), ChunkingError>,
    ) -> Result<BuiltChunk<B>, ChunkingError> {
        let Self { cut, mut assembly } = self;
        assembly.build_with(cut.finish(stall)?, commit)
    }
}

impl<S: BitsCommitmentProver> ChunkAssembler<'_, S> {
    fn configuration(&self) -> Configuration {
        self.preprocessing
            .verifier()
            .program()
            .metadata()
            .profile
            .configuration()
    }

    /// Builds the next cut chunk of this assembler's cutter.
    pub fn build(&mut self, cut: CutChunk) -> Result<ChunkWitness, ChunkingError> {
        self.build_with(cut, Self::commit_host)
            .map(ChunkWitness::from)
    }

    fn commit_snapshot(
        &mut self,
        witness: &BinaryJoltWitness,
        sparse: &[(u64, u64)],
    ) -> Result<(SnapshotIdentity, SealSnapshot), ChunkingError> {
        if let Some(snapshots) = self.snapshots {
            let cut = u32::try_from(self.index).map_err(|_| ChunkingError::Dimension)?;
            let end = sparse.last().map_or(0, |&(index, _)| index as usize + 1);
            let snapshot = snapshots.commit_for_cut(cut, witness.final_ram(), end)?;
            return Ok((snapshot.identity(), SealSnapshot::Resident(snapshot)));
        }
        let (identity, snapshot) = self.commit_host(witness, sparse)?;
        Ok((identity, SealSnapshot::Host(Box::new(snapshot))))
    }

    #[expect(
        clippy::unused_self,
        reason = "commit callback shares the device builder's signature"
    )]
    fn commit_host(
        &mut self,
        witness: &BinaryJoltWitness,
        sparse: &[(u64, u64)],
    ) -> Result<(SnapshotIdentity, Snapshot), ChunkingError> {
        commit_host(witness, sparse)
    }

    fn build_with<B>(
        &mut self,
        cut: CutChunk,
        commit: impl FnOnce(
            &mut Self,
            &BinaryJoltWitness,
            &[(u64, u64)],
        ) -> Result<(SnapshotIdentity, B), ChunkingError>,
    ) -> Result<BuiltChunk<B>, ChunkingError> {
        if self.failed {
            return Err(ChunkingError::Dimension);
        }
        let index = cut.index;
        self.build_selected(cut, commit)
            .map_err(|error| self.ram.refusal(index, error))
            .inspect_err(|_| self.failed = true)
    }

    fn build_selected<B>(
        &mut self,
        cut: CutChunk,
        commit: impl FnOnce(
            &mut Self,
            &BinaryJoltWitness,
            &[(u64, u64)],
        ) -> Result<(SnapshotIdentity, B), ChunkingError>,
    ) -> Result<BuiltChunk<B>, ChunkingError> {
        let bytecode = self.preprocessing.bytecode();
        let ram_words = cut.accessed_ram_words();
        let snapshot_out = cut.sizing.as_ref().and_then(|sizing| sizing.snapshot_out);
        let CutChunk {
            index,
            rows,
            ending,
            port_events: ports,
            census,
            held,
            successor,
            ..
        } = cut;
        if index != self.index {
            return Err(ChunkingError::Dimension);
        }
        let terminal = matches!(ending, ChunkEnd::Terminal(_));
        let preprocessing = self.preprocessing;
        let _chunk_span = tracing::info_span!("continuation.chunk", chunk = index).entered();
        resources::record_cut_facts(index, rows.capacity() * size_of::<CycleFacts>());
        resources::record_sparse(&self.initial_ram);
        let pc_out = rows.last().map_or(self.entry_pc, |fact| fact.next_pc);
        let cycles = self.log_T.cycles();
        let padding = (rows.len() < cycles)
            .then(|| padding_fact(bytecode, ending, pc_out))
            .transpose()?;
        let real_cycles = rows.len() as u64;
        let (port_extent, port_words) = port_events(
            &self.statement.device.memory_layout,
            0,
            ports.iter().map(PortEvent::group).collect(),
        )?;
        let checked = self.preflight(EdgeQuery {
            index,
            terminal,
            rows: rows.len(),
            held,
            pc_out,
            access: ram_words.max(port_extent),
            sizing: cut.sizing.as_ref(),
            snapshot_out,
            census: census.as_ref(),
        })?;
        let layout = checked.layout().clone();
        let precompile_records = self.take_supplied_records(rows.len(), terminal)?;
        let r_in = mem::take(&mut self.registers);
        let mut rows = Cow::Owned(rows);
        let events = RamPortEvents::new(cycles, BinaryJoltWitness::ram_words(&layout)?, port_words)
            .map_err(BinaryJoltProverError::from)?;
        let mut witness = replay_chunk(
            layout,
            preprocessing.shared_bytecode().clone(),
            &mut rows,
            (cycles, padding),
            mem::take(&mut self.initial_ram),
            r_in.clone(),
            events,
            precompile_records
                .as_ref()
                .and_then(|chunk| chunk.gf_pairs.as_deref()),
        )?;
        witness.port_calls = ports.into_iter().filter_map(PortEvent::into_call).collect();
        let mut witness = match precompile_records {
            Some(chunk) => witness.with_records(chunk.records),
            None => witness.rebuild_records()?,
        };
        if real_cycles < cycles as u64 {
            resources::record_facts(rows.to_mut(), index);
        }
        if real_cycles < cycles as u64 {
            // The repeated filler holds registers, RAM and its successor PC
            // fixed. The replay has checked the filler against that state.
            witness.trace.set_constant_tail(real_cycles as usize)?;
        }
        resources::record_sparse(&self.initial_ram);
        resources::record_witness(Some(&witness));
        drop(rows);
        resources::record_cut_facts(index, 0);
        let outgoing = if terminal {
            None
        } else {
            let sparse = Self::sparse_image(&witness);
            let extent = sparse.last().map_or(0, |&(index, _)| index as usize + 1);
            let actual = Snapshot::word_exponent_for_extent(extent)?;
            if let Some(expected) = snapshot_out {
                if expected != actual {
                    return Err(ChunkingError::Dimension);
                }
            } else if let Some(row) = &self.registration {
                self.edge_context().check_boundary(
                    self.index,
                    row,
                    checked.layout().log_K_ram() as u8,
                    Some(actual),
                    true,
                )?;
            }
            let (identity, snapshot) = tracing::info_span!("continuation.snapshot.total")
                .in_scope(|| commit(self, &witness, &sparse))?;
            self.initial_ram = sparse;
            resources::record_sparse(&self.initial_ram);
            Some((real_cycles, pc_out, identity, snapshot))
        };
        let declared = cut.sizing.and_then(|s| s.declared);
        let built = self.finish_built(witness, declared, r_in, pc_out, outgoing, false)?;
        successor?;
        Ok(built)
    }

    fn finish_built<B>(
        &mut self,
        witness: BinaryJoltWitness,
        declared: Option<CapacityProfile>,
        r_in: Vec<u64>,
        pc_out: u64,
        outgoing: Option<(u64, u64, SnapshotIdentity, B)>,
        in_place: bool,
    ) -> Result<BuiltChunk<B>, ChunkingError> {
        let witness = match declared {
            Some(profile) => witness.with_capacity_policy(CapacityPolicy::Profile(profile)),
            None => witness,
        };
        let r_out = witness.final_registers().to_vec();
        let (chunk_statement, output) = self.build_boundary(r_in, &r_out, outgoing);
        let index = self.index;
        let (witness, admission) = self.admit_chunk(index, &chunk_statement, witness, in_place)?;
        if let Some(snapshot_out) = chunk_statement
            .continuation
            .as_ref()
            .and_then(Continuation::snapshot_out)
        {
            self.snapshot_in = Some(*snapshot_out);
        }
        self.registers = r_out;
        self.entry_pc = pc_out;
        self.index += 1;
        resources::record_witness(Some(&witness));
        if let Some(advice) = &mut self.advice {
            drop(advice.replay.take());
            drop(advice.source.take());
        }
        Ok(BuiltChunk {
            statement: chunk_statement,
            witness,
            snapshot_out: output,
            admission,
        })
    }

    fn sparse_image(witness: &BinaryJoltWitness) -> Vec<(u64, u64)> {
        tracing::info_span!("continuation.snapshot.sparse_image").in_scope(|| {
            let mut sparse = Vec::new();
            sparse.par_extend(
                witness
                    .final_ram()
                    .par_iter()
                    .enumerate()
                    .filter_map(|(index, &value)| (value != 0).then_some((index as u64, value))),
            );
            sparse
        })
    }

    fn build_boundary<B>(
        &self,
        r_in: Vec<u64>,
        r_out: &[u64],
        outgoing: Option<(u64, u64, SnapshotIdentity, B)>,
    ) -> (Statement, Option<B>) {
        let mut statement = self.statement.clone();
        let pc_in = self.entry_pc;
        let Some((t_c, pc_out, snapshot_out, snapshot)) = outgoing else {
            statement.continuation = self.snapshot_in.map(|snapshot_in| Continuation::Last {
                pc_in,
                c: self.index as u32,
                r_in,
                snapshot_in,
            });
            return (statement, None);
        };
        statement.continuation = Some(match self.snapshot_in {
            None => Continuation::First {
                pc_in,
                t_c,
                pc_out,
                r_out: r_out.to_vec(),
                snapshot_out,
            },
            Some(snapshot_in) => Continuation::Middle {
                pc_in,
                c: self.index as u32,
                t_c,
                pc_out,
                r_in,
                r_out: r_out.to_vec(),
                snapshot_in,
                snapshot_out,
            },
        });
        (statement, Some(snapshot))
    }

    /// Runs `work` on the private expansion pool when active so producer Rayon
    /// jobs do not queue ahead of the sealing thread on the global pool.
    pub fn run_in_expansion_pool<R: Send>(&self, work: impl FnOnce() -> R + Send) -> R {
        if let Some(pool) = &self.expansion_pool {
            let dispatch = tracing::dispatcher::get_default(Clone::clone);
            pool.install(move || tracing::dispatcher::with_default(&dispatch, work))
        } else {
            work()
        }
    }

    pub(super) fn should_admit_chunk(&self, index: usize) -> bool {
        self.admit && self.admitted_cuts.is_none_or(|cuts| cuts.contains(&index))
    }

    fn admit_chunk(
        &self,
        index: usize,
        statement: &Statement,
        witness: BinaryJoltWitness,
        in_place: bool,
    ) -> Result<(BinaryJoltWitness, Option<WitnessAdmission>), ChunkingError> {
        if !self.should_admit_chunk(index) {
            return Ok((witness, None));
        }
        let pool = self.expansion_pool.as_ref().filter(|_| index > 0);
        let (witness, admission) = match &self.advice {
            Some(advice) if index == 0 => match advice.replay.as_ref() {
                Some(replay) => WitnessAdmission::admit_genesis(
                    self.preprocessing,
                    statement,
                    witness,
                    replay,
                    advice.execution.context(),
                )?,
                None if advice.resident_genesis => WitnessAdmission::admit_resident_genesis(
                    self.preprocessing,
                    statement,
                    witness,
                    advice.execution.context(),
                )?,
                None => return Err(ChunkingError::Dimension),
            },
            Some(advice) => WitnessAdmission::admit_imported(
                self.preprocessing,
                statement,
                witness,
                advice.execution.context(),
                pool,
            )?,
            None if in_place => {
                WitnessAdmission::admit_assembled(self.preprocessing, statement, witness, pool)?
            }
            None => WitnessAdmission::admit(self.preprocessing, statement, witness, pool)?,
        };
        let witness = if let Some(snapshots) = self.snapshots.filter(|_| index > 0) {
            self.run_in_expansion_pool(|| {
                snapshots.prebuild_expansion(index, &witness);
                witness
            })
        } else {
            witness
        };
        Ok((witness, Some(admission)))
    }
}

fn check_execution_header<'a, S: BitsCommitmentProver>(
    preprocessing: &'a ProverPreprocessing<S>,
    statement: &'a Statement,
    log_T: TraceExponent,
    log_K_ram: u8,
    final_pc: u64,
) -> Result<CheckedInputs<'a, S>, BinaryJoltProverError> {
    let verifier = preprocessing.verifier();
    Ok(CheckedInputs::of_statement(
        verifier, statement, log_T, log_K_ram, final_pc,
    )?)
}

fn padding_fact(
    bytecode: &Bytecode,
    ending: ChunkEnd,
    final_pc: u64,
) -> Result<CycleFacts, ChunkingError> {
    if let ChunkEnd::Terminal(supplied) = ending {
        let stall = CycleFacts::stall(bytecode, final_pc).ok_or(ChunkingError::Stall)?;
        if supplied.is_some_and(|supplied| supplied != stall) {
            return Err(ChunkingError::Stall);
        }
        return Ok(stall);
    }
    Ok(CycleFacts {
        bytecode_index: bytecode
            .pad_index()
            .and_then(|index| u32::try_from(index).ok())
            .ok_or(ChunkingError::Dimension)?,
        next_pc: bytecode.pad_pc().ok_or(ChunkingError::Dimension)?,
        ..CycleFacts::default()
    })
}

/// Pads `rows` to `cycles` facts within exactly `cycles` slots, the count
/// [`fit::build_bytes`] prices. A carried buffer's capacity need not be a power
/// of two, and `resize` alone could double it past that price.
fn pad_supplied_rows(rows: &mut Vec<CycleFacts>, cycles: usize, filler: CycleFacts) {
    rows.reserve_exact(cycles.saturating_sub(rows.len()));
    rows.resize(cycles, filler);
}

#[expect(
    clippy::too_many_arguments,
    reason = "continuation geometry and captured state"
)]
fn replay_chunk(
    layout: Layout,
    bytecode: StaticBytecode,
    rows: &mut Cow<'_, [CycleFacts]>,
    (cycles, padding): (usize, Option<CycleFacts>),
    initial_ram: Vec<(u64, u64)>,
    registers: Vec<u64>,
    events: RamPortEvents,
    gf_pairs: Option<&[GfPairWords]>,
) -> Result<BinaryJoltWitness, ChunkingError> {
    if let Some(filler) = padding {
        pad_supplied_rows(rows.to_mut(), cycles, filler);
    }
    let _span = tracing::info_span!("continuation.witness").entered();
    Ok(BinaryJoltWitness::replay_facts_captured(
        layout,
        bytecode,
        rows,
        initial_ram,
        Some(registers),
        events,
        gf_pairs,
    )?)
}
