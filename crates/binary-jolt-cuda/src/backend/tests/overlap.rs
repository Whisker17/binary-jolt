use super::*;
use crate::device::telemetry::{Outcome, MEMCPY_DEVICE_TO_HOST, MEMCPY_HOST_TO_DEVICE};
use crate::device::{ExpandCapacity, ExpandRefusal};
use binary_jolt_arith::integer::{placement::RecordPlacement, MOpcode};
use binary_jolt_arith::{Addon, Configuration, Layout};
use binary_jolt_prover::backend::BinaryJoltBackend;
use binary_jolt_prover::commitment::transparent::TransparentBits;
use binary_jolt_prover::prover::prove_owned;
use binary_jolt_prover::test_programs::{program_fixture, Program};
use binary_jolt_verifier::commitment::BitsGeometry;
use binary_jolt_verifier::hash_suite::HashSuite;
use binary_jolt_verifier::transcript::recorded_fixture;
use binary_jolt_verifier::verifier::{verify, ByteAdmission, Single, VerifyRequest};
use binary_jolt_verifier::whir::params::TraceOpening;
use jolt_field::F128;

// keep: (e) a device-capable outer with a comparison uses the full hosted CPU batch
#[test]
fn emulated_outer_declines_hosted_members() -> Result<(), Box<dyn StdError>> {
    use super::integer_fixture::Prepared;
    use binary_jolt_arith::{Addon, Configuration};
    use binary_jolt_verifier::admission::{descriptor::rows, Admission, DescriptorPolicy};
    use binary_jolt_verifier::program::ProgramMode;
    use binary_jolt_verifier::whir::WhirBits;
    use tracer::emulator::elf_analyzer::test_elf::{build_elf64, StrtabOrder};

    let configuration = Configuration::RV64I.with(Addon::M);
    let row = rows::fixture(configuration, 1)?;
    let admission = Admission::admit(DescriptorPolicy::experimental(), &row.encode())?;
    let elf = build_elf64(
        &integer_fixture::guest_words(configuration),
        &[],
        StrtabOrder::GnuLd,
    );
    let Prepared {
        statement,
        preprocessing,
        witness,
    } = integer_fixture::prepare_elf_padded_with_scheme::<WhirBits>(
        &elf,
        configuration,
        ProgramMode::Public,
        &[],
        (),
        Some(7),
        &admission,
    );
    let cycles = witness.cycle_count();
    let mut shape = Shape::new(
        cycles.ilog2(),
        (witness.bits().len() / cycles) as u32,
        Vec::new(),
    );
    shape.outer(cycles)?;
    let device = CudaBackend::emulated(&shape)?;
    let session = device.session(&shape)?;
    let kernels = BinaryJoltBackend::optimized();
    let cpu = prove_owned(
        &preprocessing,
        &statement,
        witness.clone(),
        &kernels,
        &CpuBackend,
        |_| {},
    )?;
    let proof = prove_owned(
        &preprocessing,
        &statement,
        witness,
        &kernels,
        &session,
        |_| {},
    )?;
    assert_eq!(session.outer_decline(), Some(OuterDecline::HostedMembers));
    assert_eq!(session.device_work().outer, 0);
    assert_eq!(proof, cpu);
    verify(VerifyRequest::bytes(
        preprocessing.verifier(),
        &statement,
        &proof,
        ByteAdmission::Execution,
        Single::default(),
    ))?;
    Ok(())
}

/// Where the first proof is abandoned, if at all.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Abandon {
    Never,
    InCommit,
    BeforeOuter,
    AfterTrace,
}

struct Overlapped<'a, 's> {
    session: &'a CudaSession<'s>,
    second: Arc<[BitsRow]>,
    abandon: Abandon,
    commit_before_open: bool,
}

impl Overlapped<'_, '_> {
    /// Whether the session admits an ingress of `rows`, which it releases
    /// again.
    fn admits(&self, rows: &Arc<[BitsRow]>) -> bool {
        self.session.stage_ingress(TraceRows::Host(rows)).is_ok()
    }

    fn refused<T>(result: Result<T, BinaryJoltProverError>) -> bool {
        matches!(result, Err(BinaryJoltProverError::Device(error))
            if error.downcast_ref() == Some(&FoldedWhirError::Claimed))
    }
}

impl ProvingBackend for Overlapped<'_, '_> {
    type Oracle<S: BitsCommitmentProver> = CudaOracle<S>;
    type Resident = CudaResidentRows;

    fn from_host_state<S: BitsCommitmentProver>(state: S::DispatchState) -> CudaOracle<S> {
        CudaSession::from_host_state::<S>(state)
    }

    fn host_state<S: BitsCommitmentProver>(
        oracle: CudaOracle<S>,
    ) -> Result<S::DispatchState, CudaOracle<S>> {
        CudaSession::host_state::<S>(oracle)
    }

    fn ingress<'a, S: BitsCommitmentScheme>(
        &self,
        checked: &CheckedInputs<'_, S>,
        rows: TraceRows<'a, CudaResidentRows>,
    ) -> Result<TraceRows<'a, CudaResidentRows>, BinaryJoltProverError> {
        self.session.ingress(checked, rows)
    }

    fn commit_trace<S: BitsCommitmentProver, T: PreparedTranscript>(
        &self,
        mut commit: TraceCommit<'_, S>,
        rows: TraceRows<'_, CudaResidentRows>,
        transcript: &mut T,
        execution: CommitExecution,
    ) -> Result<(S::Commitment, CudaOracle<S>), PcsDispatchError> {
        if self.abandon == Abandon::InCommit {
            // The scheme refuses rows of another geometry.
            commit.geometry = BitsGeometry {
                log_rows: commit.geometry.log_rows + 1,
            };
        }
        self.session
            .commit_trace(commit, rows, transcript, execution)
    }

    fn open_trace_stream<S: BitsCommitmentProver, T: PreparedTranscript>(
        &self,
        setup: &S::ProverSetup,
        oracle: CudaOracle<S>,
        request: TraceOpeningRequest<'_, '_, S>,
        transcript: &mut T,
        wire: &mut WireOutput,
    ) -> Result<(), PcsDispatchError> {
        if self.abandon == Abandon::AfterTrace {
            self.session
                .open_trace_stream(setup, oracle, request, transcript, wire)?;
            assert!(!self.session.executions()[0]
                .events
                .iter()
                .any(|event| event.stage == Stage::Open));
            telemetry::called("bjg_auxiliary");
            let _ = observe_batch(Stage::Commit, || {
                telemetry::called("bjg_nested");
                Ok::<(), ()>(())
            });
            return Err(scheme(FoldedWhirError::Binding));
        }
        if !self.commit_before_open {
            return self
                .session
                .open_trace_stream(setup, oracle, request, transcript, wire);
        }
        assert_eq!(self.session.expansions(), 1);
        let rows = self
            .session
            .stage_ingress(TraceRows::Host(&self.second))
            .map_err(scheme)?;
        let commit = TraceCommit::<TransparentBits> {
            setup: &(),
            suite: HashSuite::default(),
            parameters: &(),
            geometry: BitsGeometry {
                log_rows: self.second.len().ilog2() as usize,
            },
            trace_opening: TraceOpening::Public,
        };
        let (_, second_oracle) = self.session.commit_trace(
            commit,
            rows,
            &mut recorded_fixture(b"overlapping-cpu-commit"),
            CommitExecution::Cpu,
        )?;
        assert!(matches!(second_oracle, CudaOracle::Host { .. }));
        self.session
            .open_trace_stream(setup, oracle, request, transcript, wire)?;
        assert!(self.session.take_staged().is_some_and(|rows| {
            rows.holds(self.session.context.whir_workspace(), &self.second)
        }));
        Ok(())
    }

    fn outer_stream<S: BitsCommitmentScheme, T: PreparedTranscript, D: DigitWord>(
        &self,
        checked: &CheckedInputs<'_, S>,
        kernels: &mut CpuKernels<'_, D>,
        witness: BinaryWitnessView<'_>,
        transcript: &mut T,
        vectors: &mut VectorProver,
        wire: &mut WireOutput,
    ) -> Result<Output, BinaryJoltProverError> {
        // Equally sized rows, and rows the plan holds no region for.
        let short: Arc<[BitsRow]> = Arc::from(&self.second[..1]);
        for second in [&self.second, &short] {
            let overlapping = self.session.ingress(checked, TraceRows::Host(second));
            assert!(Self::refused(overlapping));
        }
        if self.abandon == Abandon::BeforeOuter {
            return Err(device(FoldedWhirError::Geometry));
        }
        let proved = self
            .session
            .outer_stream(checked, kernels, witness, transcript, vectors, wire)?;
        assert_eq!(
            self.session.with_expanded_trace(|trace| trace
                .rows()
                .is_some_and(|rows| rows.claim.belongs_to(self.session.context.whir_workspace()))),
            Some(true)
        );
        Ok(proved)
    }
}

fn proof_bytes(proving: &impl ProvingBackend) -> Result<Vec<u8>, Box<dyn StdError>> {
    let (statement, preprocessing, witness) = program_fixture(Program::CountingLoop, 7);
    let backend = BinaryJoltBackend::optimized();
    let proof = prove_owned(
        &preprocessing,
        &statement,
        witness,
        &backend,
        proving,
        |_| {},
    )?;
    verify(VerifyRequest::bytes(
        preprocessing.verifier(),
        &statement,
        &proof,
        ByteAdmission::Execution,
        Single::default(),
    ))?;
    Ok(proof)
}

fn expansion_fixture() -> Result<(Shape, Arc<[BitsRow]>), ExpandRefusal> {
    let (_, _, witness) = program_fixture(Program::CountingLoop, 7);
    let rows = witness.bits().len();
    let cycles = witness.cycle_count();
    let mut shape = Shape::new(cycles.ilog2(), (rows / cycles) as u32, Vec::new());
    shape.expand(ExpandCapacity {
        zicclsm: false,
        bytecode_rows: witness.bytecode().rows().len(),
        tape: cycles,
        patches: cycles,
    })?;
    Ok((shape, Arc::from(vec![BitsRow::default(); rows])))
}

// keep: (a) the CUDA session refuses Zicclsm at proof ingress before staging rows
#[test]
fn zicclsm_is_refused_before_device_work() -> Result<(), Box<dyn StdError>> {
    use crate::CapabilityMiss;
    use binary_jolt_arith::{Addon, Configuration};
    use binary_jolt_prover::test_programs::program_fixture_under;

    let configuration = Configuration::RV64I.with(Addon::Zicclsm);
    let (statement, preprocessing, witness) =
        program_fixture_under(Program::CountingLoop, 7, Default::default(), configuration);
    let mut shape = Shape::new(7, 1, Vec::new());
    shape.expand(ExpandCapacity::for_trace(
        7,
        true,
        witness.bytecode().rows().len(),
    ))?;
    let backend = CudaBackend::emulated(&shape)?;
    let session = backend.session(&shape)?;
    let result = prove_owned(
        &preprocessing,
        &statement,
        witness,
        &BinaryJoltBackend::optimized(),
        &session,
        |_| {},
    );
    let Err(error) = result else {
        return Err("CUDA accepted a Zicclsm proof".into());
    };
    let cause = std::iter::successors(Some(&error as &dyn StdError), |&error| error.source())
        .find_map(|error| error.downcast_ref::<CapabilityMiss>());
    assert_eq!(
        cause,
        Some(&CapabilityMiss::ZicclsmControl { configuration })
    );
    assert_eq!(session.device_work(), DeviceWork::default());
    assert_eq!(session.stage_telemetry(), StageTelemetry::default());
    Ok(())
}

// keep: (e) an ingress between a CPU commit and the outer batch is refused and the first proof still expands its own rows; completion, a failed commit and a session drop release them
#[test]
fn an_overlapping_ingress_leaves_the_pending_rows() -> Result<(), Box<dyn StdError>> {
    let (shape, second) = expansion_fixture()?;
    let backend = CudaBackend::emulated(&shape)?;

    let session = backend.session(&shape)?;
    let mut proving = Overlapped {
        session: &session,
        second: Arc::clone(&second),
        abandon: Abandon::Never,
        commit_before_open: false,
    };
    assert_eq!(proof_bytes(&proving)?, proof_bytes(&CpuBackend)?);
    assert_eq!(session.expansions(), 1);
    assert_eq!(session.device_work().ingress, 1);
    assert!(
        proving.admits(&second),
        "the finished proof released its rows"
    );

    proving.abandon = Abandon::InCommit;
    assert!(proof_bytes(&proving).is_err());
    assert!(proving.admits(&second), "a failed commit releases its rows");

    proving.abandon = Abandon::BeforeOuter;
    assert!(proof_bytes(&proving).is_err());
    assert!(!proving.admits(&second), "no hook saw the CPU proof end");
    drop(session);
    let session = backend.session(&shape)?;
    assert!(session.stage_ingress(TraceRows::Host(&second)).is_ok());
    Ok(())
}

// keep: (b) abandoning a CPU commit after outer takes its staged rows releases the record lease
#[test]
fn abandoned_cpu_oracle_releases_record_rows() -> Result<(), Box<dyn StdError>> {
    let log_t = 6;
    let layout = Layout::new_with_configuration(4, 5, 0, Configuration::RV64I.with(Addon::M))?;
    let counts = MOpcode::ALL.map(|opcode| u64::from(opcode == MOpcode::MUL));
    let placement = RecordPlacement::new(&layout, log_t, &counts, &[])?;
    let geometry = placement.geometry();
    let mut shape = Shape::new(log_t, geometry.committed_sheets() as u32, Vec::new());
    shape.expand(ExpandCapacity::for_trace(log_t, false, 16))?;
    shape.memory_bytecode(layout.log_K_bytecode())?;
    shape.records(&placement)?;
    let backend = CudaBackend::emulated(&shape)?;
    let session = backend.session(&shape)?;
    let log_rows = geometry.log_rows();
    let host = Arc::from(vec![BitsRow::default(); 1 << log_rows]);
    let staged = session.stage_ingress(TraceRows::Host(&host))?;
    let commit = TraceCommit::<TransparentBits> {
        setup: &(),
        suite: HashSuite::default(),
        parameters: &(),
        geometry: BitsGeometry { log_rows },
        trace_opening: TraceOpening::Public,
    };
    let (_, oracle) = session.commit_trace(
        commit,
        staged,
        &mut recorded_fixture(b"abandon-cpu-records"),
        CommitExecution::Cpu,
    )?;
    assert!(matches!(&oracle, CudaOracle::Host { .. }));
    let claim = session.take_staged().ok_or("missing staged rows")?.claim;
    assert!(session
        .committed_record_rows(&claim, Some(&host))?
        .is_some());
    drop(claim);
    assert!(Overlapped::refused(
        session.stage_ingress(TraceRows::Host(&host))
    ));

    drop(oracle);

    assert!(session.record_rows_lease().is_none());
    assert!(session.stage_ingress(TraceRows::Host(&host)).is_ok());
    Ok(())
}

// keep: (b) failures and submissions after trace opening belong to the same proof.
#[test]
fn failed_opening_includes_only_its_own_traffic() -> Result<(), Box<dyn StdError>> {
    let (shape, second) = expansion_fixture()?;
    let backend = CudaBackend::emulated(&shape)?;
    let session = backend.session(&shape)?;
    assert!(proof_bytes(&Overlapped {
        session: &session,
        second,
        abandon: Abandon::AfterTrace,
        commit_before_open: false,
    })
    .is_err());
    let reports = session.executions();
    let open = reports[0].events.last().ok_or("missing opening")?;
    assert_eq!(open.stage, Stage::Open);
    assert_eq!(open.traffic.launches, 1);
    assert_eq!(open.outcome, Outcome::FailedAfterSubmission);
    assert!(open.error.is_some());
    Ok(())
}

fn nested_openings(fail_advice: bool) -> Result<(), Box<dyn StdError>> {
    use binary_jolt_arith::LOG_SHEET_COLUMNS;
    use binary_jolt_prover::plane::WitnessTraceRef;
    use binary_jolt_prover::state::BinaryProofState;
    use binary_jolt_verifier::bitz::plan::{AuxRoot, BitzVersion, Levels};
    use binary_jolt_verifier::stages::reduce::cycles::columns::PARTIALS;
    use binary_jolt_verifier::transcript::BinaryJoltTranscript;
    use common::jolt_device::{MemoryConfig, MemoryLayout};

    let (statement, prep, witness) = program_fixture(Program::CountingLoop, 7);
    let checked = CheckedInputs::of_statement(
        &prep,
        &statement,
        witness.trace_exponent()?,
        u8::try_from(witness.layout().log_K_ram())?,
        witness.final_pc(),
    )?;
    let (scope, other) = match witness.trace() {
        WitnessTraceRef::Narrow(trace) => (
            BinaryProofState::for_witness(trace)?.proof_scope(),
            BinaryProofState::for_witness(trace)?.proof_scope(),
        ),
        WitnessTraceRef::Wide(trace) => (
            BinaryProofState::for_witness(trace)?.proof_scope(),
            BinaryProofState::for_witness(trace)?.proof_scope(),
        ),
    };
    let shape = Shape::new(10, 1, Vec::new());
    let backend = CudaBackend::emulated(&shape)?;
    let session = backend.session(&shape)?;
    let claim = |log_rows| {
        ColumnsClaim::new(
            vec![F128::default(); LOG_SHEET_COLUMNS],
            vec![F128::default(); log_rows],
            [F128::default(); PARTIALS],
        )
    };
    let levels = Levels::checked(11, &[8, 8], &BitzVersion::DEFAULT)?;
    let root = AuxRoot::at_rate(&levels, 5)?;
    let source = AuxSource::new(&levels, root.as_ref())?.ok_or("missing root")?;
    let mut aux = recorded_fixture(b"nested-auxiliary");
    let rows = |log_rows: usize| Arc::from(vec![[0; ROW_WORDS]; 1 << log_rows]);
    let log_rows = source.geometry().log_rows;
    let (_, committed) = auxiliary::commit(source, rows(log_rows), &mut aux)?;
    let pending = committed.into_pending(claim(log_rows));
    let region = AdviceRegion::new(
        &MemoryLayout::new(&MemoryConfig {
            max_untrusted_advice_size: 256,
            program_size: Some(32),
            ..MemoryConfig::default()
        }),
        256,
    )?;
    let mut advice: BinaryJoltTranscript = region.commit_session()?;
    let (_, state) =
        CpuBackend.commit_advice(region, &rows(region.geometry().log_rows), &mut advice)?;
    let mut trace = recorded_fixture(b"nested-trace");
    let host = rows(7);
    let staged = session.ingress(&checked, TraceRows::Host(&host))?;
    let (_, oracle) = session.commit_trace(
        TraceCommit::<TransparentBits> {
            setup: &(),
            suite: HashSuite::default(),
            parameters: &(),
            geometry: BitsGeometry { log_rows: 7 },
            trace_opening: TraceOpening::Public,
        },
        staged,
        &mut trace,
        CommitExecution::Cpu,
    )?;
    let inner = session.for_proof(&checked)?;
    inner.bind_scope(scope)?;
    assert!(inner.bind_scope(other).is_err());
    let (result, parent) = observe_batch(Stage::Outer, || {
        telemetry::called("bjg_parent");
        telemetry::copied(MEMCPY_HOST_TO_DEVICE, 8);
        let result = scope.open_all(|| {
            session
                .open_trace_stream(
                    &(),
                    oracle,
                    TraceOpeningRequest::Public(&claim(7).opening()),
                    &mut trace,
                    &mut WireOutput::default(),
                )
                .map_err(|error| BinaryJoltProverError::Scheme(Box::new(error)))?;
            telemetry::called("bjg_trace");
            telemetry::called("bjg_auxiliary");
            telemetry::copied(MEMCPY_HOST_TO_DEVICE, 64);
            let _ = auxiliary::open(pending, &mut aux).map_err(device)?;
            telemetry::called("bjg_advice");
            telemetry::called("cudaStreamSynchronize");
            telemetry::copied(MEMCPY_DEVICE_TO_HOST, 16);
            let request = claim(region.geometry().log_rows + usize::from(fail_advice));
            session.open_advice(state, &request.opening(), &mut advice)
        });
        Ok::<_, ()>(result)
    });
    let result = result.map_err(|()| "outer failed")?;
    assert_eq!(parent.len(), 1);
    assert_eq!(parent[0].outcome, Outcome::Resident);
    assert_eq!(
        parent[0].traffic,
        DeviceTelemetry {
            launches: 1,
            h2d_bytes: 8,
            ..Default::default()
        }
    );
    assert_eq!(parent[0].waits, 0);
    let reports = session.executions();
    let open = reports[0].events.last().ok_or("missing opening")?;
    assert_eq!(open.stage, Stage::Open);
    assert_eq!(
        open.traffic,
        DeviceTelemetry {
            launches: 3,
            h2d_bytes: 64,
            d2h_bytes: 16,
            graph_nodes: 0,
            ..DeviceTelemetry::default()
        }
    );
    assert_eq!(open.waits, 1);
    if fail_advice {
        let error = result.err().ok_or("malformed advice opened")?;
        assert!(matches!(error, BinaryJoltProverError::Advice(_)));
        assert_eq!(open.error, Some(format!("{error:?}")));
        assert_eq!(open.outcome, Outcome::FailedAfterSubmission);
    } else {
        let _ = result?;
        assert_eq!(open.outcome, Outcome::CpuFallback("advice.open"));
        assert!(open.error.is_none());
    }
    Ok(())
}

// keep: (b) auxiliary and advice work and the CPU decline stay inside the nested opening.
#[test]
fn nested_late_openings_exclude_parent() -> Result<(), Box<dyn StdError>> {
    nested_openings(false)
}

// keep: (b) a real advice geometry failure retains only the nested proof's traffic.
#[test]
fn failed_advice_opening_excludes_parent() -> Result<(), Box<dyn StdError>> {
    nested_openings(true)
}

// keep: (b) a CPU opening after expansion must leave the next commit's rows staged for outer
#[test]
fn late_cpu_open_preserves_the_next_proofs_rows() -> Result<(), Box<dyn StdError>> {
    let (shape, second) = expansion_fixture()?;
    let backend = CudaBackend::emulated(&shape)?;
    let session = backend.session(&shape)?;
    let proving = Overlapped {
        session: &session,
        second,
        abandon: Abandon::Never,
        commit_before_open: true,
    };
    let _ = proof_bytes(&proving)?;
    let reports = session.executions();
    assert_eq!(reports.len(), 3);
    for rejected in &reports[1..] {
        assert_eq!(rejected.events.len(), 1);
        assert_eq!(rejected.events[0].stage, Stage::Ingress);
        assert!(rejected.events[0].error.is_some());
    }
    for stage in [Stage::Commit, Stage::Open] {
        let mut events = reports[0]
            .events
            .iter()
            .filter(|event| event.stage == stage);
        assert!(matches!(
            events.next().map(|event| event.outcome),
            Some(Outcome::CpuFallback(_))
        ));
        assert!(events.next().is_none());
    }
    Ok(())
}
