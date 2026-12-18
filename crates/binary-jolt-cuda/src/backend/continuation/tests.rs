use std::error::Error;
use std::sync::{Arc, Mutex, Weak};

use binary_jolt_arith::{Addon, Bytecode, Configuration, CycleFacts, TraceExponent, SHEET_COLUMNS};
use binary_jolt_isa::DecodeMode;
use binary_jolt_kernels::column_pass::{column_pass, ColumnPassPlan};
use binary_jolt_pcs::snapshot::Snapshot;
use binary_jolt_prover::{
    backend::BinaryJoltBackend,
    commitment::BitsCommitmentProver,
    continuation::{
        CertificateWorker, ChunkBuilder, ChunkingError, ContinuationSnapshots, ProvenChunk,
        ResidentSnapshot,
    },
    error::BinaryJoltProverError,
    prover::{CpuBackend, ProverPreprocessing, ProvingBackend},
    test_programs::asm,
};
use binary_jolt_trace::{adapt_with_keccak_records, preprocess_with_configuration, trace_adapt};
use binary_jolt_tracer::SourceTracerBackend;
use binary_jolt_verifier::{
    admission::{
        descriptor::rows::{self, RV64IM_ZICCLSM_XKECCAK},
        descriptor::RegistrationDescriptor,
        Admission, ContinuationPolicy, DescriptorPolicy,
    },
    advice::{AdvicePolicy, AdviceRegion, CheckedAdvisedExecution},
    continuation::Continuation,
    join::{compose, ExecutionStatement, FlatDecoded, NoObserver},
    program::{MachineConfig, ProgramMode},
    proof::{
        inspect_checked,
        stream::{ProofReads, ReadSection},
    },
    snapshot::{
        verify_certificate, SnapshotCertificate, SnapshotContext, SnapshotIdentity, SnapshotRequest,
    },
    statement::Statement,
    transcript::Identity,
    verifier::{verify, Chunk, VerifyRequest},
    whir::WhirBits,
};
use common::jolt_device::{MemoryConfig, MemoryLayout};
use jolt_field::F128;
use jolt_program::execution::{JoltProgram, TraceInputs};
use tracer::emulator::elf_analyzer::test_elf::{build_elf64, StrtabOrder};

use crate::{
    continuation_plan::{continuation_fixture, AdvisedCut, AdvisedWhirPlan},
    device::ExpandCapacity,
    fits, proof_capability, CapabilityMiss, ContinuationPlanError, Shape, DEVICE_BYTES,
};

type TestResult<T> = Result<T, Box<dyn Error>>;

const RV64IM: Configuration = Configuration::RV64I.with(Addon::M);
const CHUNK_EXPONENT: TraceExponent = TraceExponent::literal::<8>();

struct Execution {
    preprocessing: ProverPreprocessing<WhirBits>,
    statement: Statement,
    log_t: TraceExponent,
    facts: Vec<CycleFacts>,
    advice: Option<Vec<u8>>,
}

struct ProvedExecution {
    outputs: Vec<ProvenChunk>,
    advised: Option<CheckedAdvisedExecution>,
}

impl Execution {
    fn counting_loop(
        configuration: Configuration,
        sampled_snapshot: bool,
        iterations: i32,
        backedge: i32,
    ) -> [u32; 8] {
        let multiply = if configuration.m() {
            0x0242_0333 // MUL x6, x4, x4.
        } else {
            asm::addi(6, 4, 0)
        };
        [
            asm::auipc(5, if sampled_snapshot { 16 } else { 0 }),
            asm::addi(5, 5, 1024),
            asm::addi(3, 0, iterations),
            multiply,
            asm::addi(4, 4, 1),
            asm::sd(5, 4, 0),
            asm::bne(4, 3, backedge),
            asm::jolt_success(),
        ]
    }

    fn new(configuration: Configuration, sampled_snapshot: bool) -> TestResult<Self> {
        let words = Self::counting_loop(configuration, sampled_snapshot, 275, -8);
        Self::from_words(configuration, sampled_snapshot, &words, CHUNK_EXPONENT)
    }

    fn populated() -> TestResult<Self> {
        let words = Self::counting_loop(RV64IM, true, 205, -12);
        Self::from_words(RV64IM, true, &words, CHUNK_EXPONENT)
    }

    fn heterogeneous() -> TestResult<Self> {
        let log_t = crate::native_suite::extent(8_u8, 7);
        let cycles = 1 << log_t;
        let words = [
            asm::auipc(5, 0),
            asm::addi(5, 5, 1024),
            asm::addi(3, 0, cycles * 5 / 12),
            0x0242_0333, // MUL x6, x4, x4.
            asm::addi(4, 4, 1),
            asm::bne(4, 3, -8),
            asm::addi(4, 0, 0),
            asm::addi(3, 0, cycles * 7 / 8),
            asm::addi(4, 4, 1),
            asm::sd(5, 4, 0),
            asm::bne(4, 3, -8),
            asm::jolt_success(),
        ];
        Self::from_words(
            RV64IM,
            false,
            &words,
            TraceExponent::try_from(u64::from(log_t))?,
        )
    }

    fn from_words(
        configuration: Configuration,
        sampled_snapshot: bool,
        words: &[u32],
        log_t: TraceExponent,
    ) -> TestResult<Self> {
        let memory = MemoryConfig {
            max_input_size: 8,
            max_output_size: 8,
            max_trusted_advice_size: 0,
            max_untrusted_advice_size: 0,
            stack_size: 256,
            heap_size: if sampled_snapshot { 1 << 17 } else { 8192 },
            program_size: None,
        };
        Self::with_memory(configuration, memory, words, log_t)
    }

    fn with_memory(
        configuration: Configuration,
        memory: MemoryConfig,
        words: &[u32],
        log_t: TraceExponent,
    ) -> TestResult<Self> {
        let elf = build_elf64(words, &[], StrtabOrder::GnuLd);
        let decode = DecodeMode::Strict;
        let mut program = preprocess_with_configuration(&elf, memory, decode, configuration)?;
        let single_advice = program.memory_config.max_untrusted_advice_size != 0;
        if configuration.ap() && !single_advice {
            program.bytecode = program.bytecode.with_continuations()?;
        }
        let traced = trace_adapt(
            &elf,
            &[],
            &program.memory_config,
            decode,
            &program.bytecode,
            &program.image,
            program.entry_pc,
        )?;
        assert!(!traced.device.panic);
        let halt = program.entry_pc + (words.len() as u64 - 1) * 4;
        let facts = Self::before_halt(traced.trace.facts, &program.bytecode, halt)?;
        let statement = Statement {
            device: traced.device,
            continuation: None,
        };
        let machine = MachineConfig {
            program: ProgramMode::Committed,
            ..Default::default()
        };
        let admission = if single_advice {
            Admission::admit(
                DescriptorPolicy::experimental(),
                &rows::advice_fixture(configuration)?.encode(),
            )?
        } else {
            let policy = DescriptorPolicy {
                continuation: ContinuationPolicy::Experimental { chunk_cap: 8 },
                ..DescriptorPolicy::experimental()
            };
            let fixture = Admission::chunk_fixture::<WhirBits>(configuration, machine.program);
            let mut fields = fixture.selected_row().fields().clone();
            fields.statement_caps.chunk_count_max = 8;
            Admission::admit(policy, &RegistrationDescriptor::new(fields)?.encode())?
        };
        let preprocessing = ProverPreprocessing::admitted(
            program.bytecode,
            program.image,
            machine,
            (),
            &admission,
            program.entry_pc,
        )?;
        Ok(Self {
            preprocessing,
            statement,
            log_t,
            facts,
            advice: None,
        })
    }

    fn cubic_loop() -> [u32; 9] {
        [
            asm::auipc(5, 16),
            asm::addi(5, 5, 1024),
            asm::addi(3, 0, 180),
            0x0242_0333, // MUL x6, x4, x4.
            asm::addi(4, 4, 1),
            // The two rows set K8 and P8 separately, so coverage needs cubic
            // rounds even though neither store straddles a word boundary.
            asm::sd(5, 4, 0),
            asm::sb(5, 4, 4),
            asm::bne(4, 3, -16),
            asm::jolt_success(),
        ]
    }

    fn advised(words: &[u32]) -> TestResult<Self> {
        let configuration = RV64IM_ZICCLSM_XKECCAK;
        let descriptor = rows::continuation_advice_benchmark(configuration)?;
        let admission = Admission::admit(DescriptorPolicy::experimental(), &descriptor.encode())?;
        let elf = build_elf64(words, &[], StrtabOrder::GnuLd);
        let advice = vec![0x37; (1 << 12) + 5];
        let memory = MemoryConfig {
            max_input_size: 0,
            max_output_size: 8,
            max_trusted_advice_size: 0,
            max_untrusted_advice_size: 1 << 13,
            stack_size: 256,
            heap_size: 1 << 17,
            program_size: None,
        };
        let (preprocessing, admitted) = ProverPreprocessing::<WhirBits>::new_advice_descriptor(
            &elf,
            memory,
            DecodeMode::Strict,
            (),
            true,
            configuration,
            &admission,
        )?;
        let config = admitted.memory_config();
        let memory = MemoryLayout::try_new(&config)?;
        let entry_pc = admitted.image().entry_address;
        let profile = configuration.source_profile();
        let mut traced = SourceTracerBackend::with_row_capacity(CHUNK_EXPONENT.cycles())
            .with_profile(profile)
            .with_misaligned_accesses(true)
            .with_protected_words(admitted.protected_words().clone())
            .trace_keccak(
                &JoltProgram::from_elf_bytes_with_profile(elf, profile.base_isa()),
                TraceInputs::new(Vec::new(), advice.clone(), Vec::new(), config),
            )?;
        assert!(!traced.device.panic);
        traced.device.untrusted_advice.clear();
        let execution = adapt_with_keccak_records(
            preprocessing.bytecode(),
            &preprocessing.image(),
            &memory,
            entry_pc,
            traced.trace,
        )?;
        assert!(execution.ports.is_empty() && execution.straddles.is_empty());
        let halt = entry_pc + (words.len() as u64 - 1) * 4;
        let facts = Self::before_halt(execution.facts, preprocessing.bytecode(), halt)?;
        Ok(Self {
            preprocessing,
            log_t: CHUNK_EXPONENT,
            statement: Statement {
                device: traced.device,
                continuation: None,
            },
            facts,
            advice: Some(advice),
        })
    }

    fn before_halt(
        mut facts: Vec<CycleFacts>,
        bytecode: &Bytecode,
        halt_pc: u64,
    ) -> TestResult<Vec<CycleFacts>> {
        let halt = bytecode.index_of_pc(halt_pc).ok_or("missing halt")?;
        let end = facts
            .iter()
            .position(|fact| fact.bytecode_index as usize == halt)
            .ok_or("execution did not reach halt")?;
        facts.truncate(end);
        Ok(facts)
    }

    fn collect(&self, proving: &impl ProvingBackend, split: bool) -> TestResult<ProvedExecution> {
        self.collect_with(proving, split, || {})
    }

    fn collect_with(
        &self,
        proving: &impl ProvingBackend,
        split: bool,
        mut sealed: impl FnMut(),
    ) -> TestResult<ProvedExecution> {
        let parameters = Default::default();
        let backend = BinaryJoltBackend::optimized();
        let mut builder = ChunkBuilder::new(
            &self.preprocessing,
            &self.statement,
            self.log_t,
            None,
            &parameters,
        )?;
        if let Some(advice) = &self.advice {
            builder = builder
                .with_untrusted_advice_with_backend(advice, 4, proving)?
                .with_validated_trace(&self.facts)?;
        }
        let mut prover = builder.into_prover_with_backend(&backend, proving)?;
        let mut outputs = Vec::new();
        let advised = if split {
            let worker = CertificateWorker::new()?;
            let (mut builder, mut sealer) = prover.into_parts();
            let mut pending = None;
            for &fact in &self.facts {
                if let Some(chunk) = builder.push_assembled(fact)? {
                    let next = sealer.prove_assembled(chunk, Some(&worker))?;
                    sealed();
                    if let Some(previous) = pending.replace(next) {
                        outputs.push(previous.finish()?);
                    }
                }
            }
            let terminal =
                sealer.prove_assembled(builder.finish_assembled(None)?, Some(&worker))?;
            sealed();
            if let Some(previous) = pending {
                outputs.push(previous.finish()?);
            }
            outputs.push(terminal.finish()?);
            sealer.advised_execution().cloned()
        } else {
            for &fact in &self.facts {
                outputs.extend(prover.push(fact)?);
            }
            let advised = prover.advised_execution().cloned();
            outputs.push(prover.finish()?);
            advised
        };
        Ok(ProvedExecution { outputs, advised })
    }

    fn cuts(&self, run: &ProvedExecution, sampled: bool) -> TestResult<Vec<AdvisedCut>> {
        let verifier = self.preprocessing.verifier();
        run.outputs
            .iter()
            .map(|output| {
                let chunk = &output.chunk;
                let checked = inspect_checked(&chunk.proof, verifier, &chunk.statement)?;
                let snapshot = chunk
                    .statement
                    .continuation
                    .as_ref()
                    .and_then(Continuation::snapshot_out)
                    .map(|snapshot| {
                        assert_eq!(snapshot.samples().is_some(), sampled);
                        snapshot.n()
                    });
                AdvisedCut::new(checked.families(), snapshot)
            })
            .collect()
    }

    fn plan(&self, cuts: &[AdvisedCut], run: &ProvedExecution) -> TestResult<Shape> {
        let verifier = self.preprocessing.verifier();
        let advice = self
            .advice
            .as_ref()
            .map(|bytes| {
                AdviceRegion::new(&self.statement.device.memory_layout, bytes.len() as u64)
            })
            .transpose()?;
        let code = self.preprocessing.bytecode();
        let shape = continuation_fixture(
            self.log_t.get(),
            verifier.program().metadata().geometry,
            verifier.hash_suite(),
            advice,
            code,
            cuts,
            ExpandCapacity::for_continuation_fixture(
                self.log_t.get().into(),
                code.configuration().zicclsm(),
                code.rows().len(),
            ),
        )?;
        assert!(shape.requires_device());
        for output in &run.outputs {
            let chunk = &output.chunk;
            let checked = inspect_checked(&chunk.proof, verifier, &chunk.statement)?;
            proof_capability(&checked, checked.chains()?)?;
            shape.check_binding(&checked)?;
        }
        assert!(fits(&shape)?.bytes() < DEVICE_BYTES);
        assert!(shape.continuation_snapshot_slots().is_some());
        Ok(shape)
    }

    fn whir_plan(&self, run: &ProvedExecution) -> TestResult<AdvisedWhirPlan> {
        let cuts = self.cuts(run, true)?;
        let advice = self.advice.as_ref().ok_or("missing advice")?;
        let region = AdviceRegion::new(&self.statement.device.memory_layout, advice.len() as u64)?;
        let plan = AdvisedWhirPlan::new(self.log_t.get(), &self.preprocessing, region, &cuts)?;
        assert!(plan.arena_bytes < DEVICE_BYTES);
        assert!(plan.snapshot_log_words.is_some());
        assert!(plan.shape().expand_layout().is_none());
        for output in &run.outputs {
            let chunk = &output.chunk;
            let checked = inspect_checked(
                &chunk.proof,
                self.preprocessing.verifier(),
                &chunk.statement,
            )?;
            plan.check_cut(&checked)?;
        }
        Ok(plan)
    }

    fn check_advised_refusal(&self, run: &ProvedExecution) -> TestResult<Vec<Option<u32>>> {
        let cuts = self.cuts(run, true)?;
        let error = self
            .plan(&cuts, run)
            .err()
            .ok_or("accepted an advised Zicclsm stream")?;
        assert!(matches!(error.downcast_ref::<ContinuationPlanError>(),
            Some(ContinuationPlanError::Capability(CapabilityMiss::ZicclsmControl {configuration}))
            if *configuration==self.preprocessing.bytecode().configuration()));
        Ok(domains(&cuts))
    }

    fn wires(&self, run: ProvedExecution) -> TestResult<Vec<Vec<u8>>> {
        let ProvedExecution { outputs, advised } = run;
        assert_eq!(outputs.len(), 4);
        assert_eq!(advised.is_some(), self.advice.is_some());
        let (chunks, certificates): (Vec<_>, Vec<_>) = outputs
            .into_iter()
            .map(|output| (output.chunk, output.certificate))
            .unzip();
        let certificates: Vec<_> = certificates.into_iter().flatten().collect();
        assert_eq!(certificates.len(), chunks.len() - 1);
        let verifier = self.preprocessing.verifier();
        let execution = ExecutionStatement {
            statement: self.statement.clone(),
            n_max: 4,
        };
        let mut request = FlatDecoded::new(verifier, &execution, &chunks, &certificates);
        if self.advice.is_some() {
            request.policy = AdvicePolicy::Require;
            for (index, chunk) in chunks.iter().enumerate() {
                let reads = ProofReads::capture(|| {
                    verify(VerifyRequest::chunk_bytes(
                        verifier,
                        &chunk.statement,
                        &chunk.proof,
                        Chunk(advised.as_ref()),
                    ))
                    .map(drop)
                })?;
                assert_eq!(
                    reads.section_start(ReadSection::AdviceOpening).is_some(),
                    index == 0
                );
            }
        }
        compose(request, NoObserver)?;
        let mut bytes = Vec::new();
        for (index, chunk) in chunks.iter().enumerate() {
            bytes.push(chunk.proof.clone());
            if let Some(certificate) = index
                .checked_sub(1)
                .and_then(|prior| certificates.get(prior))
            {
                let n = chunk
                    .statement
                    .continuation
                    .as_ref()
                    .and_then(Continuation::snapshot_in)
                    .ok_or("missing certificate input")?
                    .n();
                bytes.push(certificate.to_bytes(n)?);
            }
        }
        Ok(bytes)
    }
}

#[cfg(not(feature = "cuda"))]
mod preflight {
    use super::*;
    use crate::{device::emulation, CapabilityMiss, CudaBackend, Shape};
    use binary_jolt_arith::KeccakCall;
    use binary_jolt_verifier::advice::AdviceRegion;
    use common::constants::RAM_START_ADDRESS;

    fn refused(execution: &Execution, advice: Option<&[u8]>) -> TestResult<()> {
        let parameters = Default::default();
        let builder = ChunkBuilder::new(
            &execution.preprocessing,
            &execution.statement,
            execution.log_t,
            None,
            &parameters,
        )?;
        let mut shape = Shape::new(10, 1, Vec::new());
        if let Some(bytes) = advice {
            shape.continuation_advice(AdviceRegion::new(
                &execution.statement.device.memory_layout,
                bytes.len() as u64,
            )?)?;
        } else {
            shape.continuation_snapshots(12, 3)?;
        }
        let backend = CudaBackend::emulated(&shape)?;
        let session = backend.session(&shape)?;
        let before = emulation::calls();
        let error = match advice {
            Some(bytes) => builder
                .with_untrusted_advice_with_backend(bytes, 1, &session)
                .err(),
            None => builder
                .into_prover_with_backend(&BinaryJoltBackend::optimized(), &session)
                .err(),
        }
        .ok_or("occupied Keccak stream admitted")?;
        assert_eq!(emulation::calls(), before);
        assert_eq!(session.device_work().commits, 0);
        let cause = std::iter::successors(Some(&error as &dyn Error), |&e| e.source())
            .find_map(|e| e.downcast_ref::<CapabilityMiss>());
        assert_eq!(
            cause,
            Some(&CapabilityMiss::KeccakLink {
                short: advice.is_some(),
                sponge: advice.is_none()
            })
        );
        Ok(())
    }

    // keep: (b) a KeccakF first chunk must refuse before committing its outgoing snapshot
    #[test]
    fn keccak_refuses_before_snapshot() -> TestResult<()> {
        let config = Configuration::RV64I.with(Addon::M).with(Addon::Xkeccak);
        let mut words = vec![asm::auipc(10, 1), KeccakCall::KeccakF.word()];
        words.resize(130, asm::addi(0, 0, 0));
        words.push(asm::jolt_success());
        let execution =
            Execution::from_words(config, false, &words, TraceExponent::literal::<7>())?;
        assert!(execution.facts.len() > 128);
        refused(&execution, None)
    }

    // keep: (b) a short Keccak port must refuse before committing valid single-chunk advice
    #[test]
    fn keccak_refuses_before_advice() -> TestResult<()> {
        let config = Configuration::RV64I.with(Addon::Xkeccak);
        let memory = MemoryConfig {
            max_input_size: 0,
            max_output_size: 256,
            max_trusted_advice_size: 0,
            max_untrusted_advice_size: 256,
            stack_size: 256,
            heap_size: 8192,
            program_size: Some(4096),
        };
        let output = MemoryLayout::try_new(&memory)?.output_start;
        let words = [
            asm::auipc(12, 0),
            asm::addi(12, 12, -i32::try_from(RAM_START_ADDRESS - output)?),
            asm::auipc(10, 1),
            asm::addi(10, 10, -8),
            asm::addi(11, 10, 512),
            KeccakCall::Sha3_256_64.word(),
            asm::jolt_success(),
        ];
        let execution =
            Execution::with_memory(config, memory, &words, TraceExponent::literal::<12>())?;
        refused(&execution, Some(&[0x37; 104]))
    }
}

#[derive(Default)]
struct Model(Mutex<Vec<(SnapshotIdentity, Weak<Snapshot>)>>);

impl ProvingBackend for Model {
    type Oracle<S: BitsCommitmentProver> = S::DispatchState;
    type Resident = ();

    fn from_host_state<S: BitsCommitmentProver>(state: S::DispatchState) -> S::DispatchState {
        state
    }

    fn host_state<S: BitsCommitmentProver>(
        state: S::DispatchState,
    ) -> Result<S::DispatchState, S::DispatchState> {
        Ok(state)
    }

    fn continuation_snapshots(&self) -> Option<&dyn ContinuationSnapshots> {
        Some(self)
    }
}

struct ModelSnapshot(Arc<Snapshot>);

impl ResidentSnapshot for ModelSnapshot {
    fn identity(&self) -> SnapshotIdentity {
        self.0.identity()
    }

    fn prove_certificate(
        self: Box<Self>,
        context: &SnapshotContext,
        out: &SnapshotRequest,
        input: &SnapshotRequest,
        seals: &[[u8; 32]; 2],
    ) -> Result<SnapshotCertificate, ChunkingError> {
        Ok(Arc::try_unwrap(self.0)
            .map_err(|_| ChunkingError::Dimension)?
            .prove_certificate(context, out, input, seals)?)
    }
}

impl ContinuationSnapshots for Model {
    fn commit(
        &self,
        words: &[u64],
        extent: usize,
    ) -> Result<Box<dyn ResidentSnapshot>, ChunkingError> {
        let snapshot = Arc::new(Snapshot::commit_extent(words, extent)?);
        let mut live = self.0.lock().map_err(|_| ChunkingError::Dimension)?;
        live.push((snapshot.identity(), Arc::downgrade(&snapshot)));
        Ok(Box::new(ModelSnapshot(snapshot)))
    }

    fn columns(
        &self,
        identity: SnapshotIdentity,
        row: &[F128],
    ) -> Result<Option<Box<[F128; SHEET_COLUMNS]>>, BinaryJoltProverError> {
        let snapshots = self
            .0
            .lock()
            .map_err(|_| BinaryJoltProverError::SnapshotWitnessMismatch)?;
        let snapshot = snapshots
            .iter()
            .filter(|(actual, _)| *actual == identity)
            .find_map(|(_, snapshot)| snapshot.upgrade())
            .ok_or(BinaryJoltProverError::SnapshotWitnessMismatch)?;
        drop(snapshots);
        let plan = ColumnPassPlan::new(snapshot.rows().len(), row)
            .map_err(|_| BinaryJoltProverError::SnapshotWitnessMismatch)?;
        plan.evaluate(snapshot.rows())
            .map(|columns| Some(Box::new(columns)))
            .map_err(|_| BinaryJoltProverError::SnapshotWitnessMismatch)
    }
}

// keep: (b) sampled and heterogeneous snapshot cuts must each fit their own M directory.
#[cfg(not(feature = "cuda"))]
#[test]
fn resident_snapshot_stream_projection_fits_real_directory() -> TestResult<()> {
    use crate::device::schedule::router_cycles::bridge::ProjectionProbe;

    for (execution, sampled) in [
        (Execution::new(RV64IM, true)?, true),
        (Execution::heterogeneous()?, false),
    ] {
        let probe = ProjectionProbe::default();
        let baseline = execution.collect(&probe, false)?;
        let cuts = execution.cuts(&baseline, sampled)?;
        probe.check(&execution.plan(&cuts, &baseline)?);
    }
    Ok(())
}

// keep: (d) CPU proof and certificate bytes are preserved across worker handoffs.
#[test]
fn resident_snapshot_stream_matches_cpu() -> TestResult<()> {
    check_snapshot_certificates(&Model::default(), &[1 << 8, (1 << 8) + 5])?;
    for (configuration, sampled) in [
        (Configuration::RV64I, false),
        (RV64IM, false),
        (RV64IM.with(Addon::Xgf128), false),
        (Configuration::RV64I, true),
        (RV64IM, true),
    ] {
        let execution = Execution::new(configuration, sampled)?;
        let model = Model::default();
        let baseline = execution.collect(&CpuBackend, false)?;
        let snapshot = baseline
            .outputs
            .first()
            .and_then(|output| output.chunk.statement.continuation.as_ref())
            .and_then(Continuation::snapshot_out)
            .ok_or("missing outgoing snapshot")?;
        assert_eq!(snapshot.samples().is_some(), sampled);
        if sampled {
            assert_eq!(snapshot.n(), 14);
        }
        let cuts = execution.cuts(&baseline, sampled)?;
        if configuration.xgf128() {
            let error = execution
                .plan(&cuts, &baseline)
                .err()
                .ok_or("accepted Xgf128")?;
            assert!(matches!(error.downcast_ref::<ContinuationPlanError>(),
                Some(ContinuationPlanError::Capability(CapabilityMiss::Configuration {configuration: refused})) if *refused==configuration));
        } else {
            let _plan = execution.plan(&cuts, &baseline)?;
            if configuration.m() {
                assert!(matches!(
                    domains(&cuts).as_slice(),
                    [Some(0), None, None, None]
                ));
            } else {
                assert_eq!(domains(&cuts), [None; 4]);
            }
        }
        let expected = execution.wires(baseline)?;
        assert_eq!(execution.wires(execution.collect(&model, true)?)?, expected);
        let snapshots = model.0.lock().map_err(|_| "snapshot registry poisoned")?;
        assert_eq!(snapshots.len(), 3);
        assert!(snapshots
            .iter()
            .all(|(_, snapshot)| snapshot.strong_count() == 0));
    }
    for (execution, sampled) in [
        (Execution::populated()?, true),
        (Execution::heterogeneous()?, false),
    ] {
        let baseline = execution.collect(&CpuBackend, false)?;
        let cuts = execution.cuts(&baseline, sampled)?;
        let _plan = execution.plan(&cuts, &baseline)?;
        if sampled {
            assert_varied_record_domains(&domains(&cuts));
        } else {
            assert_heterogeneous(&domains(&cuts));
        }
        assert_eq!(
            execution.wires(execution.collect(&Model::default(), true)?)?,
            execution.wires(baseline)?
        );
    }
    let mixed = Execution::counting_loop(RV64IM_ZICCLSM_XKECCAK, true, 275, -8);
    let varied = Execution::counting_loop(RV64IM_ZICCLSM_XKECCAK, true, 205, -12);
    for words in [mixed.as_slice(), &varied, &Execution::cubic_loop()] {
        let advised = Execution::advised(words)?;
        let baseline = advised.collect(&CpuBackend, false)?;
        check_advised_domains(&advised, &baseline, words, &mixed, &varied)?;
        let _plan = advised.whir_plan(&baseline)?;
        let expected = advised.wires(baseline)?;
        assert_eq!(
            advised.wires(advised.collect(&Model::default(), true)?)?,
            expected
        );
    }
    Ok(())
}

fn check_advised_domains(
    advised: &Execution,
    baseline: &ProvedExecution,
    words: &[u32],
    mixed: &[u32],
    varied: &[u32],
) -> TestResult<()> {
    let domains = advised.check_advised_refusal(baseline)?;
    if words == varied {
        assert_varied_record_domains(&domains);
    } else if words == mixed {
        assert!(matches!(domains.as_slice(), [Some(_), None, None, None]));
    } else {
        assert!(domains.iter().all(Option::is_some));
    }
    Ok(())
}

fn domains(cuts: &[AdvisedCut]) -> Vec<Option<u32>> {
    cuts.iter().map(AdvisedCut::record_domain).collect()
}

fn assert_heterogeneous(domains: &[Option<u32>]) {
    assert!(
        matches!(domains, [Some(a), Some(b), None, None] if a > b),
        "{domains:?}"
    );
}

fn assert_varied_record_domains(domains: &[Option<u32>]) {
    assert!(domains.iter().all(Option::is_some));
    assert!(
        domains.windows(2).any(|pair| pair[0] != pair[1]),
        "{domains:?}"
    );
}

// keep: (d) device snapshot commits, columns and certificate openings preserve CPU bytes.
#[cfg(feature = "cuda")]
#[test]
#[ignore = "bounded device test: requires CUDA"]
fn device_resident_snapshot_and_certificate_sanitizer() -> TestResult<()> {
    // Exact n = 8 and n = 9 schedules. synccheck times out on Johnson's 20-bit query grinds.
    check_device_snapshot_certificates(10, &[1 << 8, (1 << 8) + 5])
}

// keep: (d) device snapshots preserve CPU bytes on both sides of the Johnson threshold.
#[cfg(feature = "cuda")]
#[test]
#[ignore = "requires a CUDA device"]
fn device_resident_snapshot_and_certificate_johnson() -> TestResult<()> {
    let mut lens: Vec<_> = (5..=13).map(|n| 1 << n).collect();
    lens.push((1 << 13) + 5);
    check_device_snapshot_certificates(14, &lens)
}

#[cfg(feature = "cuda")]
fn check_device_snapshot_certificates(max_log_words: u8, lens: &[u64]) -> TestResult<()> {
    use crate::device::whir::snapshot::tests::check_scalar_opening;
    use crate::{CudaBackend, Shape};
    use binary_jolt_arith::LOG_ROW_WORDS;
    use binary_jolt_verifier::whir::params::Schedule;

    let mut shape = Shape::new(10, 1, Vec::new());
    shape.continuation_snapshots(max_log_words, 3)?;
    let backend = CudaBackend::new(0, &shape)?;
    let session = backend.session(&shape)?;
    for &len in lens {
        let n = Snapshot::word_exponent_for_extent(len.try_into()?)?;
        let check = || check_snapshot_certificates(&session, &[len]);
        if n <= 13 {
            let schedule = Schedule::snapshot(usize::from(n) - LOG_ROW_WORDS)?;
            check_scalar_opening(&schedule, check)?;
        } else {
            check()?;
        }
    }
    Ok(())
}

/// Checks a snapshot of each extent in `lens` words against the CPU: identity,
/// both requests' columns, certificate.
fn check_snapshot_certificates(
    snapshots: &dyn ContinuationSnapshots,
    lens: &[u64],
) -> TestResult<()> {
    let context = SnapshotContext {
        identity: Identity::new(RV64IM, ProgramMode::Public, 1),
        key_digest: [7; 32],
        cut: 1,
    };
    let seals = [[11; 32], [13; 32]];
    for &len in lens {
        let words: Vec<u64> = (1..=len)
            .map(|word| word.wrapping_mul(0x9e37_79b9_7f4a_7c15))
            .collect();
        let cpu = Snapshot::commit_extent(&words, words.len())?;
        let resident = snapshots.commit(&words, words.len())?;
        let identity = cpu.identity();
        assert_eq!(resident.identity(), identity);
        let request = |chunk: u32, salt: u128| -> TestResult<SnapshotRequest> {
            let row_point: Vec<_> = (0..usize::from(identity.n()) - 2)
                .map(|index| F128::from_raw(salt + (1 << (index + 68))))
                .collect();
            let columns = snapshots
                .columns(identity, &row_point)?
                .ok_or("released snapshot")?;
            assert_eq!(*columns, column_pass(cpu.rows(), &row_point)?);
            Ok(SnapshotRequest {
                chunk,
                snapshot: identity,
                row_point,
                column_point: std::array::from_fn(|index| F128::from_raw(salt + index as u128)),
                columns,
            })
        };
        let (out, input) = (request(0, 101)?, request(1, 303)?);
        let expected = cpu.prove_certificate(&context, &out, &input, &seals)?;
        let actual = resident.prove_certificate(&context, &out, &input, &seals)?;
        assert_eq!(actual, expected);
        verify_certificate(&context, &out, &input, &seals, &actual)?;
        assert!(snapshots.columns(identity, &out.row_point).is_err());
    }
    Ok(())
}

// keep: (d) unsampled RV64I snapshots and certificate openings preserve CPU proof bytes.
#[cfg(feature = "cuda")]
#[test]
#[ignore = "requires a CUDA device"]
fn device_resident_snapshot_stream_rv64i_unsampled_matches_cpu() -> TestResult<()> {
    check_device_snapshot_stream(
        &Execution::new(Configuration::RV64I, false)?,
        false,
        |domains| assert_eq!(domains, [None; 4]),
    )
}

// keep: (d) sampled RV64I snapshots and certificate openings preserve CPU proof bytes.
#[cfg(feature = "cuda")]
#[test]
#[ignore = "requires a CUDA device"]
fn device_resident_snapshot_stream_rv64i_sampled_matches_cpu() -> TestResult<()> {
    check_device_snapshot_stream(
        &Execution::new(Configuration::RV64I, true)?,
        true,
        |domains| assert_eq!(domains, [None; 4]),
    )
}

// keep: (d) sampled RV64IM snapshots and certificate openings preserve CPU proof bytes.
#[cfg(feature = "cuda")]
#[test]
#[ignore = "requires a CUDA device"]
fn device_resident_snapshot_stream_rv64im_sampled_matches_cpu() -> TestResult<()> {
    check_device_snapshot_stream(&Execution::new(RV64IM, true)?, true, |domains| {
        assert!(matches!(domains, [Some(0), None, None, None]));
    })?;
    check_device_snapshot_stream(&Execution::populated()?, true, assert_varied_record_domains)
}

// keep: (a) the admitted CPU advice fixture requires Zicclsm control on the device.
#[cfg(feature = "cuda")]
#[test]
#[ignore = "continuation device suite"]
fn device_resident_snapshot_stream_advised_matches_cpu() -> TestResult<()> {
    use crate::{CudaBackend, Shape};

    let mixed = Execution::counting_loop(RV64IM_ZICCLSM_XKECCAK, true, 275, -8);
    let varied = Execution::counting_loop(RV64IM_ZICCLSM_XKECCAK, true, 205, -12);
    for words in [mixed.as_slice(), &varied, &Execution::cubic_loop()] {
        let execution = Execution::advised(words)?;
        let baseline = execution.collect(&CpuBackend, false)?;
        check_advised_domains(&execution, &baseline, words, &mixed, &varied)?;
        let plan = execution.whir_plan(&baseline)?;
        let expected = execution.wires(baseline)?;
        {
            let backend = CudaBackend::new(0, plan.shape())?;
            let proving = plan.session(&backend)?;
            assert!(proving
                .device_session()
                .stage_image(&execution.preprocessing));
            let actual = execution.collect(&proving, true)?;
            let work = proving.device_session().device_work();
            assert_eq!((work.ingress, work.commits, work.openings), (4, 4, 4));
            assert_eq!(execution.wires(actual)?, expected);
        }
        let shape = Shape::new(CHUNK_EXPONENT.get().into(), 1, Vec::new());
        let backend = CudaBackend::new(0, &shape)?;
        let session = backend.session(&shape)?;
        let error = execution
            .collect(&session, true)
            .err()
            .ok_or("accepted a Zicclsm stream")?;
        let cause = std::iter::successors(Some(error.as_ref()), |&err| err.source())
            .find_map(|err| err.downcast_ref::<CapabilityMiss>());
        assert_eq!(
            cause,
            Some(&CapabilityMiss::ZicclsmControl {
                configuration: RV64IM_ZICCLSM_XKECCAK,
            })
        );
        assert_eq!(session.device_work().ingress, 0);
    }
    Ok(())
}

// keep: (d) different M domains and record-free cuts reuse the arena and preserve both wires.
#[cfg(feature = "cuda")]
#[test]
#[ignore = "requires a CUDA device"]
fn device_resident_snapshot_stream_heterogeneous_rv64im() -> TestResult<()> {
    check_device_snapshot_stream(&Execution::heterogeneous()?, false, assert_heterogeneous)
}

#[cfg(feature = "cuda")]
fn check_device_snapshot_stream(
    execution: &Execution,
    sampled: bool,
    check_domains: impl FnOnce(&[Option<u32>]),
) -> TestResult<()> {
    use crate::device::telemetry::Producer;
    use crate::{CudaBackend, DeviceWork, MemoryWork};

    let baseline = execution.collect(&CpuBackend, false)?;
    let cuts = execution.cuts(&baseline, sampled)?;
    let domains = domains(&cuts);
    check_domains(&domains);
    let shape = execution.plan(&cuts, &baseline)?;
    let backend = CudaBackend::new(0, &shape)?;
    let session = backend.session(&shape)?;
    assert!(session.stage_image(&execution.preprocessing));
    let mut sealed = 0;
    let mut bitz = 0;
    let device = execution.collect_with(&session, true, || {
        let proofs = session.executions();
        let cut = &proofs[sealed];
        assert_eq!(cut.cut, Some(sealed as u32));
        assert!(cut.complete());
        assert_eq!(cut.integer, domains[sealed].is_some());
        let payload = cut
            .events
            .iter()
            .filter(|e| e.producer == Producer::WitnessPayload)
            .collect::<Vec<_>>();
        assert_eq!(payload.len(), usize::from(cut.integer));
        for event in payload {
            assert!(event.traffic.launches > 0);
            assert_eq!((event.traffic.h2d_bytes, event.traffic.d2h_bytes), (0, 0));
        }
        bitz += usize::from(domains[sealed].is_some());
        sealed += 1;
        assert_eq!(
            session.device_work(),
            DeviceWork {
                ingress: sealed,
                commits: sealed,
                openings: sealed,
                outer: sealed,
            }
        );
        assert_eq!(session.expansions(), sealed);
        assert_eq!(session.resident_outer_runs(), sealed);
        assert_eq!(session.outer_decline(), None);
        assert_eq!(session.router_slots_work(), sealed);
        assert_eq!(session.router_cycles_work(), sealed);
        assert_eq!(session.reduce_cycles_work(), sealed);
        assert_eq!(session.bitz_runs(), bitz);
        assert_eq!(session.memory_fallbacks(), MemoryWork::default());
        assert_eq!(
            session.memory_work(),
            MemoryWork {
                read: sealed,
                image: 1,
                value: sealed,
                bytecode: sealed,
            }
        );
    })?;
    assert_eq!(sealed, cuts.len());
    assert_eq!(execution.wires(device)?, execution.wires(baseline)?);
    drop(session);
    assert!(backend.session(&shape).is_ok());
    Ok(())
}
