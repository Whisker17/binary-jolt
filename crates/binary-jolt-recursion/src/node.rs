use std::{error::Error, ops::Range, sync::Arc, time::Instant};
#[cfg(all(unix, any(target_arch = "aarch64", target_arch = "x86_64")))]
use std::{sync::OnceLock, thread::Builder as ThreadBuilder};

#[cfg(feature = "scoped-eth")]
use binary_jolt_arith::Mode;
use binary_jolt_arith::{Bytecode, TraceExponent};
#[cfg(feature = "cuda-plan")]
use binary_jolt_cuda::CudaBackend;
#[cfg(all(unix, any(target_arch = "aarch64", target_arch = "x86_64")))]
use binary_jolt_isa::DecodeMode;
#[cfg(feature = "scoped-eth")]
use binary_jolt_isa::PortCall;
use binary_jolt_isa::SourceExecutionError;
use binary_jolt_kernels::source::layout::TraceLayout;
use binary_jolt_prover::{
    backend::BinaryJoltBackend,
    continuation::handoff,
    plane::BinaryJoltWitness,
    prover::{prove_with_untrusted_advice, ProverPreprocessing},
};
use binary_jolt_trace::{adapt_with_keccak_records, Execution};
#[cfg(all(unix, any(target_arch = "aarch64", target_arch = "x86_64")))]
use binary_jolt_tracer::transpile::{NativeNodeProgram, TranspileError};
use binary_jolt_tracer::{BinaryJoltProgram, KeccakTrace, SourceTracerBackend};
#[cfg(feature = "scoped-eth")]
use binary_jolt_verifier::bitz::piop::{BigintCounts, RecordCounts};
use binary_jolt_verifier::{
    admission::{
        descriptor::{DomainContext, RegistrationDescriptor},
        Dimensions,
    },
    advice::{check_context, AdviceRegion},
    continuation::Role,
    join::{
        group::{AuthenticatedNode, NodeKind, VerifiedInterval},
        union::{decode_output, NodeContext},
    },
    program::ProgramMode,
    public::bytecode::HaltSuccessor,
    statement::{CheckedInputs, Statement},
    whir::WhirBits,
};
use common::jolt_device::{JoltDevice, MemoryConfig, MemoryLayout};
#[cfg(all(unix, any(target_arch = "aarch64", target_arch = "x86_64")))]
use common::protected_words::ProtectedWords;
use jolt_program::execution::{TraceError, TraceInputs, TraceOutput};
#[cfg(feature = "scoped-eth")]
#[path = "scoped_eth/node/profile.rs"]
mod profile;
#[cfg(feature = "scoped-eth")]
#[path = "scoped_eth/node/measure.rs"]
mod scoped;
#[cfg(feature = "scoped-eth")]
pub(crate) use profile::PcProfile;
#[cfg(feature = "scoped-eth")]
use scoped::Observation;
#[cfg(feature = "scoped-eth")]
pub(crate) use scoped::ScopedNodeGeometry;

#[cfg(feature = "scoped-eth")]
use crate::guest::fixture::ObservedCounts;
use crate::{
    guest::{GuestImage, ScopedFrameInput},
    node_guest::{Guest, InputBinding, NodeRelease},
    node_rows::{self, NodeRowsError, TRACE_CAP},
    recursion_union::{encode_child, Child},
    PipelineResult,
};

#[cfg(feature = "cuda-plan")]
pub(crate) mod gpu;

pub struct HostNode {
    program: Arc<BinaryJoltProgram>,
    preprocessing: ProverPreprocessing<WhirBits>,
    row: RegistrationDescriptor,
    is_node_guest: bool,
    kind: NodeKind,
    backend: SourceTracerBackend,
    #[cfg(all(unix, any(target_arch = "aarch64", target_arch = "x86_64")))]
    protected: ProtectedWords,
    #[cfg(all(unix, any(target_arch = "aarch64", target_arch = "x86_64")))]
    native: Arc<OnceLock<Option<NativeNodeProgram>>>,
    layout: MemoryLayout,
    memory: MemoryConfig,
    image: Vec<(u64, u64)>,
    input_binding: InputBinding,
    key: Vec<u8>,
}

/// A prepared node image and the key derived from that image.
pub struct NodeImage<P> {
    pub prepared: P,
    pub key: Vec<u8>,
    pub digest: [u8; 32],
}

/// The census wire frame and decoded receipt context produced by a node.
pub struct NodeProof {
    pub frame: Vec<u8>,
    pub interval: Range<usize>,
    pub context: Vec<u8>,
    pub expanded_rows: usize,
}

pub type NodeResult<T> = Result<T, Box<dyn Error + Send + Sync>>;

pub type LeafPreparation<I, R> = fn(&I, &[u8], &[u8]) -> NodeResult<R>;

/// Loads each image once. Host preparation and receipt verification do not
/// borrow the mutable backend that owns proof dispatch.
pub trait NodeProver {
    type Image: Sync;
    type Request: Send;
    type Proof: Send;

    fn load(
        &mut self,
        image: GuestImage,
        kind: NodeKind,
        descriptor: RegistrationDescriptor,
        key: Option<&[u8]>,
    ) -> PipelineResult<NodeImage<Self::Image>>;

    fn prepare(image: &Self::Image, public: &[u8], advice: &[u8]) -> NodeResult<Self::Request>;

    fn dispatch(&mut self, image: &Self::Image, request: Self::Request) -> NodeResult<Self::Proof>;

    fn verify(image: &Self::Image, proof: Self::Proof) -> NodeResult<NodeProof>;

    /// Optional bounded preparation for the next leaf. On failure the scheduler
    /// retries in order with the ordinary preparation budget.
    fn prepare_ahead(
        _request: &Self::Request,
    ) -> Option<LeafPreparation<Self::Image, Self::Request>> {
        None
    }

    fn route(&self) -> &'static str {
        "cpu"
    }

    #[cfg(feature = "cuda-plan")]
    fn reuse_cuda_backend(&mut self, _ordinal: usize, _backend: CudaBackend) {}

    fn expanded_rows(_request: &Self::Request) -> Option<usize> {
        None
    }

    fn proof_bytes(_proof: &Self::Proof) -> Option<usize> {
        None
    }
}

// macOS libmalloc can cache several GiB after a trace is dropped. As in
// jolt-kernel-algorithms, displace its 64 large slots with untouched 9 MiB
// reservations. Keep them live together so they cannot reuse the same slot.
#[cfg(target_os = "macos")]
pub(crate) fn release_trace_pages(log_rows: u8) {
    if log_rows < 22 {
        return;
    }
    let mut slots = [const { Vec::<u8>::new() }; 128];
    for slot in &mut slots {
        if slot.try_reserve_exact(9 << 20).is_err() {
            break;
        }
    }
    drop(std::hint::black_box(slots));
}

pub struct CpuNodeProver;

pub struct PreparedNode {
    pub statement: Statement,
    pub witness: BinaryJoltWitness,
    pub advice: Vec<u8>,
    pub expanded_rows: usize,
}

struct PreparedNodeTrace<T> {
    statement: Statement,
    advice: Vec<u8>,
    log_trace: TraceExponent,
    log_ram: u8,
    final_pc: u64,
    expanded_rows: usize,
    trace: T,
    #[cfg(feature = "scoped-eth")]
    geometry: ScopedNodeGeometry,
}

pub struct SerializedNodeProof {
    pub statement: Statement,
    pub wire: Vec<u8>,
    pub expanded_rows: usize,
}

impl NodeProver for CpuNodeProver {
    type Image = HostNode;
    type Request = PreparedNode;
    type Proof = SerializedNodeProof;

    fn load(
        &mut self,
        image: GuestImage,
        kind: NodeKind,
        row: RegistrationDescriptor,
        key: Option<&[u8]>,
    ) -> PipelineResult<NodeImage<HostNode>> {
        let loaded = HostNode::load(image, kind, row, key)?;
        #[cfg(all(unix, any(target_arch = "aarch64", target_arch = "x86_64")))]
        {
            let native = Arc::clone(&loaded.prepared.native);
            let compile = loaded.prepared.native_compiler();
            // On spawn failure, first use will compile the same image inline.
            let _ = ThreadBuilder::new()
                .name("jolt-node-prewarm".to_owned())
                .spawn(move || {
                    let _ = native.get_or_init(compile);
                });
        }
        Ok(loaded)
    }

    fn prepare(node: &HostNode, public: &[u8], advice: &[u8]) -> NodeResult<PreparedNode> {
        node.prepare(public, advice, |_, _| {})
    }

    fn dispatch(
        &mut self,
        node: &HostNode,
        request: PreparedNode,
    ) -> NodeResult<SerializedNodeProof> {
        // A full-domain proof can otherwise overlap the allocator's cached trace and facts.
        #[cfg(target_os = "macos")]
        if request.expanded_rows > TRACE_CAP / 2 {
            release_trace_pages(request.expanded_rows.ilog2() as u8);
        }
        node.dispatch(request)
    }

    fn expanded_rows(request: &PreparedNode) -> Option<usize> {
        Some(request.expanded_rows)
    }

    fn proof_bytes(proof: &SerializedNodeProof) -> Option<usize> {
        Some(proof.wire.len())
    }

    fn verify(node: &HostNode, proof: SerializedNodeProof) -> NodeResult<NodeProof> {
        node.verify(proof)
    }

    fn prepare_ahead(request: &PreparedNode) -> Option<LeafPreparation<HostNode, PreparedNode>> {
        // Never join a producer from a Rayon worker. Both leaves must fit a half domain.
        if request.expanded_rows > TRACE_CAP / 2 || rayon::current_thread_index().is_some() {
            return None;
        }
        Some(|node, public, advice| {
            let trace = node.collect_trace(
                public,
                advice,
                true,
                TRACE_CAP / 2,
                #[cfg(feature = "scoped-eth")]
                Observation::default(),
                |_, _| {},
            )?;
            let (prepared, ()) = node.build_witness(trace, |_, _| {}, |_| Ok(()))?;
            Ok(prepared.into_request())
        })
    }
}

fn ends_with_success(
    bytecode: &Bytecode,
    device: &JoltDevice,
    final_pc: u64,
    public: &[u8],
    advice: &[u8],
) -> bool {
    !device.panic
        && HaltSuccessor::ends_at(bytecode, final_pc, false)
        && device.inputs == public
        && device.untrusted_advice == advice
        && device.trusted_advice.is_empty()
}

impl HostNode {
    pub(crate) fn load(
        image: GuestImage,
        kind: NodeKind,
        row: RegistrationDescriptor,
        key: Option<&[u8]>,
    ) -> PipelineResult<NodeImage<Self>> {
        let (guest, memory, protected) =
            Guest::load_node_with_protected(&image.elf, &image.traps, kind, &row, key)?;
        #[cfg(not(all(unix, any(target_arch = "aarch64", target_arch = "x86_64"))))]
        drop(protected);
        let is_node_guest = matches!(guest.node_release, Some(NodeRelease::Node));
        let preprocessing = guest.preprocessed;
        let key = preprocessing.key().ok_or("committed node has no key")?;
        let digest = *key.digest();
        let key = key.to_bytes();
        let prepared = Self {
            key: key.clone(),
            program: Arc::new(BinaryJoltProgram::from_rv64_image_with_profile(
                image.elf,
                Vec::new(),
                guest.image,
                row.fields().configuration.source_profile(),
            )),
            image: preprocessing.image(),
            preprocessing,
            row,
            is_node_guest,
            kind,
            backend: guest.backend,
            #[cfg(all(unix, any(target_arch = "aarch64", target_arch = "x86_64")))]
            protected,
            #[cfg(all(unix, any(target_arch = "aarch64", target_arch = "x86_64")))]
            native: Arc::default(),
            layout: guest.layout,
            memory,
            input_binding: guest.input_binding,
        };
        Ok(NodeImage {
            prepared,
            key,
            digest,
        })
    }

    #[cfg(all(unix, any(target_arch = "aarch64", target_arch = "x86_64")))]
    fn native_compiler(&self) -> impl FnOnce() -> Option<NativeNodeProgram> + 'static {
        let program = Arc::clone(&self.program);
        let bytecode = self.preprocessing.shared_bytecode().clone();
        let protected = self.protected.clone();
        move || match NativeNodeProgram::compile_cached(
            program,
            bytecode.bytecode(),
            DecodeMode::DataHoles,
            Some(protected),
        ) {
            Ok(program) => Some(program),
            Err(error) => {
                tracing::warn!(%error, "native node compilation unavailable; using portable tracer");
                None
            }
        }
    }

    #[cfg(all(unix, any(target_arch = "aarch64", target_arch = "x86_64")))]
    fn native_program(&self) -> Option<&NativeNodeProgram> {
        self.native
            .get_or_init(|| self.native_compiler()())
            .as_ref()
    }

    #[cfg(feature = "scoped-eth")]
    fn prepare_trace(
        &self,
        public: &[u8],
        advice: &[u8],
        capture_witness: bool,
        observation: Observation<'_>,
        phase: impl FnMut(&'static str, f64),
    ) -> NodeResult<PreparedNodeTrace<KeccakTrace>> {
        self.collect_trace(
            public,
            advice,
            capture_witness,
            node_rows::host_row_cap(),
            observation,
            phase,
        )
    }

    fn collect_trace(
        &self,
        public: &[u8],
        advice: &[u8],
        capture_witness: bool,
        max_rows: usize,
        #[cfg(feature = "scoped-eth")] observation: Observation<'_>,
        mut phase: impl FnMut(&'static str, f64),
    ) -> NodeResult<PreparedNodeTrace<KeccakTrace>> {
        let public = self
            .input_binding
            .encode_checked(public, self.memory.max_input_size)?;
        let _ = AdviceRegion::new(&self.layout, advice.len() as u64)?;
        let max_rows = max_rows.min(node_rows::host_row_cap());
        let _trace = tracing::info_span!("recursion.node.trace").entered();
        let started = Instant::now();
        #[cfg(all(unix, any(target_arch = "aarch64", target_arch = "x86_64")))]
        {
            #[cfg(feature = "scoped-eth")]
            let needs_observer = observation.census.is_some() || observation.counts.is_some();
            #[cfg(not(feature = "scoped-eth"))]
            let needs_observer = false;
            if !needs_observer {
                if let Some(native) = self.native_program() {
                    return self.prepare_trace_native(
                        native,
                        public,
                        advice,
                        capture_witness,
                        max_rows,
                        started,
                        &mut phase,
                    );
                }
            }
        }
        self.prepare_trace_interpreted(
            public,
            advice,
            capture_witness,
            max_rows,
            started,
            #[cfg(feature = "scoped-eth")]
            observation,
            &mut phase,
        )
    }

    #[cfg(all(unix, any(target_arch = "aarch64", target_arch = "x86_64")))]
    #[expect(
        clippy::too_many_arguments,
        reason = "shared native trace entry preserves exact prepare_trace checks"
    )]
    fn prepare_trace_native(
        &self,
        native: &NativeNodeProgram,
        public: Vec<u8>,
        advice: &[u8],
        capture_witness: bool,
        max_rows: usize,
        started: Instant,
        mut phase: impl FnMut(&'static str, f64),
    ) -> NodeResult<PreparedNodeTrace<KeccakTrace>> {
        let bytecode = self.preprocessing.bytecode();
        let (execution, m_counts, final_pc) = native
            .execute_keccak_replay(
                bytecode,
                TraceInputs::new(public.clone(), advice.to_vec(), Vec::new(), self.memory),
                Some(self.protected.clone()),
                max_rows,
                capture_witness,
            )
            .map_err(|error| match error {
                TranspileError::RowLimit(cap) => NodeRowsError::AboveCap {
                    rows: cap.saturating_add(1),
                    cap,
                }
                .into(),
                error => Box::new(error) as Box<dyn Error + Send + Sync>,
            })?;
        #[cfg(not(feature = "scoped-eth"))]
        let _ = m_counts;
        if !ends_with_success(bytecode, &execution.device, final_pc, &public, advice) {
            return Err(
                "node execution failed the SUCCESS halt, public input or advice checks".into(),
            );
        }
        #[cfg(feature = "scoped-eth")]
        let counts: RecordCounts = m_counts;
        #[cfg(feature = "scoped-eth")]
        if self.is_node_guest
            && execution
                .trace
                .ports
                .iter()
                .any(|port| matches!(port.call, PortCall::Bigint(_)))
        {
            return Err("scoped node trace contains a bigint instruction".into());
        }
        phase("trace_with_preflight", started.elapsed().as_secs_f64());
        self.check_trace(
            execution,
            final_pc,
            max_rows,
            #[cfg(feature = "scoped-eth")]
            counts,
        )
    }

    #[cfg_attr(
        feature = "scoped-eth",
        expect(
            clippy::too_many_arguments,
            reason = "fallback shares exact prepare_trace parameters and observation hooks"
        )
    )]
    fn prepare_trace_interpreted(
        &self,
        public: Vec<u8>,
        advice: &[u8],
        capture_witness: bool,
        max_rows: usize,
        started: Instant,
        #[cfg(feature = "scoped-eth")] observation: Observation<'_>,
        mut phase: impl FnMut(&'static str, f64),
    ) -> NodeResult<PreparedNodeTrace<KeccakTrace>> {
        const ROW_BOUND: &str = "recursion node exceeds the CPU trace bound";
        let mut trace = KeccakTrace::default();
        let mut final_pc = self.preprocessing.verifier().program().metadata().entry_pc;
        #[cfg(feature = "scoped-eth")]
        let mut counts = RecordCounts::default();
        #[cfg(feature = "scoped-eth")]
        let mut has_bigint = false;
        #[cfg(feature = "scoped-eth")]
        let mut port_result = Ok(());
        let bytecode = self.preprocessing.bytecode();
        let execution = self
            .backend
            .try_execute_precompiles_observed_with_pairs(
                &self.program,
                TraceInputs::new(public.clone(), advice.to_vec(), Vec::new(), self.memory),
                |index, cycle, second, pair| {
                    if index >= max_rows {
                        return Err(TraceError::Backend(ROW_BOUND).into());
                    }
                    #[cfg(feature = "scoped-eth")]
                    if let Some(census) = observation.census {
                        census.borrow_mut().observe(
                            &self.layout,
                            cycle.ram_access(),
                            cycle.pc(),
                            index,
                        );
                    }
                    #[cfg(feature = "scoped-eth")]
                    if observation.track_geometry || observation.counts.is_some() {
                        if let Some(instruction) = bytecode
                            .index_of_pc(cycle.pc())
                            .and_then(|i| bytecode.rows().get(i))
                        {
                            if let Some(Mode::Mul(opcode)) = instruction.mode {
                                counts[opcode as usize] += 1;
                            }
                            if let Some(observed) = observation.counts {
                                ObservedCounts::record_node_row(
                                    observed,
                                    instruction,
                                    bytecode.configuration(),
                                    second.is_some(),
                                )?;
                            }
                        }
                    }
                    final_pc = cycle.next_pc();
                    if capture_witness {
                        trace.rows.push(cycle);
                        trace.second_words.extend(second);
                        trace.gf_pairs.extend(pair);
                    }
                    Ok(())
                },
                |port| {
                    #[cfg(feature = "scoped-eth")]
                    {
                        has_bigint |= matches!(port.call, PortCall::Bigint(_));
                        if let Some(observed) = observation.counts.filter(|_| port_result.is_ok()) {
                            port_result = observed.borrow_mut().record_port(port.call);
                        }
                    }
                    if capture_witness {
                        trace.ports.push(port);
                    }
                },
                capture_witness,
            )
            .map_err(|error| match error {
                SourceExecutionError::Trace(TraceError::Backend(ROW_BOUND)) => {
                    NodeRowsError::AboveCap {
                        rows: max_rows.saturating_add(1),
                        cap: max_rows,
                    }
                    .into()
                }
                error => Box::new(error) as Box<dyn Error + Send + Sync>,
            })?;
        if !ends_with_success(bytecode, &execution.device, final_pc, &public, advice) {
            return Err(
                "node execution failed the SUCCESS halt, public input or advice checks".into(),
            );
        }
        #[cfg(feature = "scoped-eth")]
        {
            port_result?;
            if self.is_node_guest && has_bigint {
                return Err("scoped node trace contains a bigint instruction".into());
            }
        }
        phase("trace_with_preflight", started.elapsed().as_secs_f64());
        trace.records = Some(execution.trace);
        let captured = TraceOutput::with_dimensions(
            execution.dimensions,
            trace,
            execution.device,
            execution.final_memory,
            execution.advice_tape,
        );
        self.check_trace(
            captured,
            final_pc,
            max_rows,
            #[cfg(feature = "scoped-eth")]
            counts,
        )
    }

    #[expect(non_snake_case, reason = "dimension names follow the cycle layout")]
    fn check_trace<T>(
        &self,
        captured: TraceOutput<T>,
        final_pc: u64,
        max_rows: usize,
        #[cfg(feature = "scoped-eth")] counts: RecordCounts,
    ) -> NodeResult<PreparedNodeTrace<T>> {
        let region =
            AdviceRegion::new(&self.layout, captured.device.untrusted_advice.len() as u64)?;
        let expanded_rows = captured.dimensions.trace_length;
        let receipt = decode_output(&captured.device.outputs)?;
        if receipt.kind != self.kind {
            return Err("node receipt kind disagrees with the proof mode".into());
        }
        let verifier = self.preprocessing.verifier();
        let metadata = verifier.program().metadata();
        let log_K_ram = node_rows::ram_exponent(
            &self.layout,
            metadata,
            region,
            captured
                .dimensions
                .ram_bounds
                .max()
                .map(|address| address.get()),
        )?;
        let log_T = node_rows::node_exponent(expanded_rows, max_rows)?;
        self.row.validate_context::<WhirBits>(&DomainContext {
            dimensions: Dimensions {
                trace_bits: log_T,
                ram_bits: log_K_ram,
                bytecode_bits: u8::try_from(metadata.geometry.log_K_bytecode())?,
            },
            mode: ProgramMode::Committed,
            role: Role::Single,
            parameter_set: self.row.fields().parameter_set,
            metadata,
        })?;
        let mut device = captured.device;
        drop(captured.final_memory);
        let trace = captured.trace;
        let advice = std::mem::take(&mut device.untrusted_advice);
        let statement = Statement {
            continuation: None,
            device,
        };
        let log_trace = TraceExponent::try_from(u64::from(log_T))?;
        verifier.admit_default_integer_route(&statement, log_trace)?;
        check_context(verifier, &statement, log_trace)?;
        Ok(PreparedNodeTrace {
            statement,
            advice,
            log_trace,
            log_ram: log_K_ram,
            final_pc,
            expanded_rows,
            trace,
            #[cfg(feature = "scoped-eth")]
            geometry: ScopedNodeGeometry {
                executed_rows: expanded_rows,
                padded_rows: 1 << log_T,
                actual_m: counts,
                bigint: BigintCounts::default(),
                log_ram: log_K_ram,
                final_pc,
            },
        })
    }

    pub(crate) fn prepare(
        &self,
        public: &[u8],
        advice: &[u8],
        phase: impl FnMut(&'static str, f64),
    ) -> NodeResult<PreparedNode> {
        self.prepare_witness(
            public,
            advice,
            #[cfg(feature = "scoped-eth")]
            Observation::default(),
            phase,
        )
        .map(PreparedNodeTrace::into_request)
    }

    fn prepare_witness(
        &self,
        public: &[u8],
        advice: &[u8],
        #[cfg(feature = "scoped-eth")] observation: Observation<'_>,
        phase: impl FnMut(&'static str, f64),
    ) -> NodeResult<PreparedNodeTrace<BinaryJoltWitness>> {
        self.prepare_with(
            public,
            advice,
            #[cfg(feature = "scoped-eth")]
            observation,
            phase,
            |_| Ok(()),
        )
        .map(|(prepared, ())| prepared)
    }

    fn prepare_with<T>(
        &self,
        public: &[u8],
        advice: &[u8],
        #[cfg(feature = "scoped-eth")] observation: Observation<'_>,
        mut phase: impl FnMut(&'static str, f64),
        inspect: impl FnOnce(&Execution) -> NodeResult<T>,
    ) -> NodeResult<(PreparedNodeTrace<BinaryJoltWitness>, T)> {
        let trace = self.collect_trace(
            public,
            advice,
            true,
            node_rows::host_row_cap(),
            #[cfg(feature = "scoped-eth")]
            observation,
            &mut phase,
        )?;
        self.build_witness(trace, phase, inspect)
    }

    #[expect(non_snake_case, reason = "dimension names follow the cycle layout")]
    fn build_witness<T>(
        &self,
        trace: PreparedNodeTrace<KeccakTrace>,
        mut phase: impl FnMut(&'static str, f64),
        inspect: impl FnOnce(&Execution) -> NodeResult<T>,
    ) -> NodeResult<(PreparedNodeTrace<BinaryJoltWitness>, T)> {
        let PreparedNodeTrace {
            statement,
            advice,
            log_trace,
            log_ram: log_K_ram,
            final_pc,
            expanded_rows,
            trace,
            #[cfg(feature = "scoped-eth")]
            geometry,
        } = trace;
        let verifier = self.preprocessing.verifier();
        let log_T = log_trace.get();
        let checked =
            CheckedInputs::of_statement(verifier, &statement, log_trace, log_K_ram, final_pc)?;
        if TraceLayout::new(checked.layout())
            .fields()
            .packed::<u64>()
            .is_err()
        {
            return Err("the advised node prover requires a narrow trace witness".into());
        }
        let started = Instant::now();
        let adapt = tracing::info_span!("recursion.node.adapt").entered();
        let mut execution = adapt_with_keccak_records(
            self.preprocessing.bytecode(),
            &self.image,
            &self.layout,
            checked.entry_pc(),
            trace,
        )?;
        node_rows::pad_execution(&mut execution, self.preprocessing.bytecode(), log_T)?;
        if execution.log_T() != log_T
            || execution.log_K_ram > log_K_ram
            || execution.final_pc() != final_pc
        {
            return Err("adapted node trace disagrees with execution dimensions".into());
        }
        drop(adapt);
        let metadata = inspect(&execution)?;
        let trace = tracing::info_span!("recursion.node.witness")
            .in_scope(|| self.witness_from_replay(&checked, &advice, execution))?;
        phase("witness", started.elapsed().as_secs_f64());

        Ok((
            PreparedNodeTrace {
                statement,
                advice,
                log_trace,
                log_ram: log_K_ram,
                final_pc,
                expanded_rows,
                trace,
                #[cfg(feature = "scoped-eth")]
                geometry,
            },
            metadata,
        ))
    }

    #[cfg(all(test, unix, any(target_arch = "aarch64", target_arch = "x86_64")))]
    fn prepare_witness_with_mode(
        &self,
        public: &[u8],
        advice: &[u8],
        max_rows: usize,
        use_native: bool,
    ) -> NodeResult<PreparedNodeTrace<BinaryJoltWitness>> {
        let public = self
            .input_binding
            .encode_checked(public, self.memory.max_input_size)?;
        let _ = AdviceRegion::new(&self.layout, advice.len() as u64)?;
        let started = Instant::now();
        let trace = if use_native {
            let native = self
                .native_program()
                .ok_or("native node compilation unavailable")?;
            self.prepare_trace_native(native, public, advice, true, max_rows, started, |_, _| {})?
        } else {
            self.prepare_trace_interpreted(
                public,
                advice,
                true,
                max_rows,
                started,
                #[cfg(feature = "scoped-eth")]
                Observation::default(),
                |_, _| {},
            )?
        };
        self.build_witness(trace, |_, _| {}, |_| Ok(()))
            .map(|(prepared, ())| prepared)
    }

    fn witness_from_replay(
        &self,
        checked: &CheckedInputs<'_, WhirBits>,
        advice: &[u8],
        execution: Execution,
    ) -> NodeResult<BinaryJoltWitness> {
        let region = AdviceRegion::new(&self.layout, advice.len() as u64)?;
        // Prover admission expects nonzero advice words, public inputs, then the image.
        let inputs = checked.input_words();
        let mut initial_ram =
            Vec::with_capacity(advice.len().div_ceil(8) + inputs.len() + self.image.len());
        let start_word = region.start_word();
        let (chunks, remainder) = advice.as_chunks::<8>();
        let mut tail = [0; 8];
        tail[..remainder.len()].copy_from_slice(remainder);
        let words = chunks
            .iter()
            .chain((!remainder.is_empty()).then_some(&tail));
        for (offset, chunk) in words.enumerate() {
            let word = u64::from_le_bytes(*chunk);
            if word != 0 {
                initial_ram.push((start_word + offset as u64, word));
            }
        }
        initial_ram.extend_from_slice(inputs);
        initial_ram.extend_from_slice(&self.image);
        // Pair high words let replay summarize independent chunks in parallel.
        Ok(BinaryJoltWitness::from_captured_facts(
            checked.layout().clone(),
            self.preprocessing.shared_bytecode().clone(),
            &execution.facts,
            initial_ram,
            &self.layout,
            &execution.ports,
            &execution.straddles,
            execution.precompile_records,
            Some(&execution.gf_pairs),
        )?)
    }

    fn dispatch(&self, request: PreparedNode) -> NodeResult<SerializedNodeProof> {
        let PreparedNode {
            statement,
            witness,
            advice,
            expanded_rows,
        } = request;
        let result = prove_with_untrusted_advice(
            &self.preprocessing,
            &statement,
            &witness,
            &BinaryJoltBackend::optimized(),
            &advice,
        );
        drop(witness);
        drop(advice);
        handoff::retire_cpu()?;
        #[cfg(target_os = "macos")]
        release_trace_pages(expanded_rows.max(1).ilog2() as u8);
        let wire = result?;
        Ok(SerializedNodeProof {
            statement,
            wire,
            expanded_rows,
        })
    }

    pub(crate) fn frame_proved(&self, proof: SerializedNodeProof) -> NodeResult<NodeProof> {
        let SerializedNodeProof {
            statement,
            wire,
            expanded_rows,
        } = proof;
        let receipt = decode_output(&statement.device.outputs)?;
        let frame = encode_child(&self.key, &statement, &wire)
            .map_err(|code| format!("could not encode proved child ({code})"))?;
        Ok(NodeProof {
            frame,
            interval: receipt.start as usize..receipt.end as usize,
            context: receipt.context,
            expanded_rows,
        })
    }
    fn verify(&self, proof: SerializedNodeProof) -> NodeResult<NodeProof> {
        let proof = self.frame_proved(proof)?;
        let _ = self.verify_frame_using(&proof.frame, &proof.context, None)?;
        Ok(proof)
    }

    fn verify_frame_using<'a>(
        &self,
        frame: &'a [u8],
        context: &[u8],
        replay: Option<ScopedFrameInput<'_>>,
    ) -> NodeResult<(VerifiedInterval<AuthenticatedNode>, &'a [u8])> {
        let child =
            Child::parse(frame).map_err(|code| format!("could not parse proved child ({code})"))?;
        if !self.is_node_guest {
            return Err("node ELF disagrees with its registration".into());
        }
        let context = NodeContext::from_bytes(context)?;
        let result = child.with_node_using(
            self.preprocessing.verifier().admission(),
            |pp| match replay {
                Some(replay) => replay.preprocessing(pp),
                None => pp,
            },
            |node| {
                let frame_input = replay
                    .map(|replay| {
                        replay.check(&node, self.preprocessing.key().map(|key| key.digest()))
                    })
                    .transpose();
                Ok(frame_input.and_then(|_| context.verify_child(node, || {}).map_err(Into::into)))
            },
        );
        let verified =
            result.map_err(|code| format!("could not admit proved child ({code})"))??;
        Ok((verified, child.proof()))
    }
}

impl PreparedNodeTrace<BinaryJoltWitness> {
    fn into_request(self) -> PreparedNode {
        PreparedNode {
            statement: self.statement,
            witness: self.trace,
            advice: self.advice,
            expanded_rows: self.expanded_rows,
        }
    }
}

#[cfg(test)]
mod schedule_tests;
#[cfg(test)]
#[expect(clippy::unwrap_used, reason = "an invalid descriptor fails the test")]
mod tests;
