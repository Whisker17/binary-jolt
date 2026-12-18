#![expect(
    clippy::unwrap_used,
    reason = "fixture setup and parity failures fail the test"
)]

use binary_jolt_transcript::schedule::Output as WireOutput;
use std::cell::{Cell, RefCell};
use std::error::Error;

use binary_jolt_arith::{
    Addon, Bytecode, Configuration, CycleFacts, FamilyKind, Layout, TraceExponent,
};
use binary_jolt_isa::DecodeMode;
use binary_jolt_pcs::backend::CheckedCommitShape;
use binary_jolt_prover::backend::BinaryJoltBackend;
use binary_jolt_prover::commitment::{BitsCommitmentProver, CommitExecution, PcsDispatchError};
use binary_jolt_prover::error::BinaryJoltProverError;
use binary_jolt_prover::optimized::source::SourcePreparation;
use binary_jolt_prover::plane::{BinaryJoltWitness, BinaryWitnessView, DigitWord};
use binary_jolt_prover::prover::{
    prove_admitted_in, CpuBackend, CpuKernels, ProverPreprocessing, ProvingBackend, TraceCommit,
    TraceRows,
};
use binary_jolt_prover::stages::hosted::device::HostedDeviceSpec;
use binary_jolt_prover::stages::router::cycles::{prepare_router_cycles, LinkWitness};
use binary_jolt_prover::state::{Host, RestoreHosted, TakeHosted};
use binary_jolt_prover::test_programs::{asm, program_words_fixture_with_facts, Program};
use binary_jolt_trace::{preprocess_with_configuration, trace_adapt};
use binary_jolt_verifier::admission::{descriptor::rows, Admission, DescriptorPolicy};
use binary_jolt_verifier::commitment::{BitsCommitmentScheme, BitsGeometry};
use binary_jolt_verifier::grinding::VectorProver;
use binary_jolt_verifier::hash_suite::HashSuite;
use binary_jolt_verifier::key::FamilyEntry;
use binary_jolt_verifier::program::{MachineConfig, ProgramMode};
use binary_jolt_verifier::proof::{inspect_checked, RouterCycleValues};
use binary_jolt_verifier::stages::router::{cycles::Output as Cycles, slots::Output as Slots};
use binary_jolt_verifier::stages::spartan::lane::Output as Outer;
use binary_jolt_verifier::statement::{CheckedInputs, FamilyDescriptor, Statement};
use binary_jolt_verifier::transcript::PreparedTranscript;
use binary_jolt_verifier::verifier::{verify, ByteAdmission, Single, VerifyRequest};
use binary_jolt_verifier::whir::params::{ParameterSet, TraceOpening};
use binary_jolt_verifier::whir::WhirBits;
use common::{constants::RAM_START_ADDRESS, jolt_device::MemoryConfig};
use tracer::emulator::elf_analyzer::test_elf::{build_elf64, StrtabOrder};

#[cfg(all(feature = "test-utils", not(feature = "cuda")))]
use super::CyclesLayout;
use crate::device::schedule::router_cycles::HostedCyclesCapacity;
use crate::device::ExpandCapacity;
use crate::{fits, CapabilityMiss, CudaBackend, CudaSession, DeviceWork, Shape, DEVICE_BYTES};

const LOG_T: u8 = 8;

struct Fixture {
    preprocessing: ProverPreprocessing<WhirBits>,
    statement: Statement,
    witness: BinaryJoltWitness,
}

impl Fixture {
    fn new(configuration: Configuration, log_t: u8) -> Self {
        if configuration == Configuration::RV64I {
            let program = Program::CountingLoop;
            let (statement, preprocessing, witness, _) = program_words_fixture_with_facts(
                program,
                log_t,
                program.words(),
                3,
                ProgramMode::Committed,
                configuration,
            );
            return Self {
                preprocessing,
                statement,
                witness,
            };
        }
        let flavours: &[u32] = match (configuration.zbc(), configuration.m()) {
            (false, _) => &[],
            (true, false) => &[2],
            (true, true) => &[1, 3, 2],
        };
        Self::with_zbc_flavours(configuration, log_t, flavours)
    }

    fn with_zbc_flavours(configuration: Configuration, log_t: u8, flavours: &[u32]) -> Self {
        Self::with_suite_and_flavours(configuration, log_t, HashSuite::Sha3_256, flavours)
    }

    fn with_suite_and_flavours(
        configuration: Configuration,
        log_t: u8,
        suite: HashSuite,
        flavours: &[u32],
    ) -> Self {
        let mut words = vec![asm::addi(2, 0, -3), asm::addi(4, 0, -5)];
        if configuration.m() {
            words.extend([
                (1 << 25) | (4 << 20) | (2 << 15) | (8 << 7) | 0x33,
                (1 << 25) | (4 << 20) | (2 << 15) | (1 << 12) | (9 << 7) | 0x33,
            ]);
        }
        for &funct in flavours {
            words.push((5 << 25) | (4 << 20) | (2 << 15) | (funct << 12) | (6 << 7) | 0x33);
        }
        if configuration.zicclsm() {
            words.extend([asm::auipc(10, 2), asm::sd(10, 2, 3), asm::ld(6, 10, 3)]);
        }
        words.push(asm::jolt_success());
        let elf = build_elf64(&words, &[], StrtabOrder::GnuLd);
        let mem = MemoryConfig {
            max_input_size: 8,
            max_output_size: 8,
            max_trusted_advice_size: 0,
            max_untrusted_advice_size: 0,
            stack_size: 65_536,
            heap_size: 0x4000,
            program_size: None,
        };
        let program =
            preprocess_with_configuration(&elf, mem, DecodeMode::Strict, configuration).unwrap();
        let row = rows::fixture_for(configuration, 2, suite).unwrap();
        let admission = Admission::admit(DescriptorPolicy::experimental(), &row.encode()).unwrap();
        let machine = MachineConfig {
            program: ProgramMode::Committed,
            ..MachineConfig::default()
        };
        let preprocessing = ProverPreprocessing::new_descriptor(
            program.bytecode,
            program.image,
            machine,
            (),
            row.digest(),
            &admission,
            program.entry_pc,
        )
        .unwrap();
        let meta = preprocessing.verifier().program().metadata();
        let image_end = meta.image_start + (1_u64 << meta.geometry.log_image_words());
        let ram_start = (RAM_START_ADDRESS - meta.lowest_address) / 8;
        let memory = MemoryConfig {
            program_size: Some(
                program
                    .memory_config
                    .program_size
                    .unwrap_or(0)
                    .max(8 * (image_end - ram_start)),
            ),
            ..program.memory_config
        };
        let mut output = trace_adapt(
            &elf,
            &[],
            &memory,
            DecodeMode::Strict,
            preprocessing.bytecode(),
            &preprocessing.image(),
            program.entry_pc,
        )
        .unwrap();
        assert!(!output.device.panic);
        let final_pc = output.trace.final_pc();
        let stall = CycleFacts::stall(preprocessing.bytecode(), final_pc).unwrap();
        assert!(output.trace.facts.len() <= 1 << log_t);
        output.trace.facts.resize(1 << log_t, stall);
        let log_k_ram = output
            .trace
            .log_K_ram
            .max((image_end - 1).bit_width() as u8);
        let statement = Statement {
            continuation: None,
            device: output.device,
        };
        let checked = CheckedInputs::of_statement(
            preprocessing.verifier(),
            &statement,
            TraceExponent::try_from(u64::from(log_t)).unwrap(),
            log_k_ram,
            final_pc,
        )
        .unwrap();
        let witness = BinaryJoltWitness::from_facts_with_port_records(
            checked.layout().clone(),
            preprocessing.statics().bytecode.clone(),
            &output.trace.facts,
            preprocessing.initial_ram(&checked),
            &statement.device.memory_layout,
            &output.trace.ports,
            &output.trace.straddles,
            output.trace.precompile_records,
        )
        .unwrap();
        Self {
            preprocessing,
            statement,
            witness,
        }
    }

    fn try_proof(&self, backend: &impl ProvingBackend) -> Result<Vec<u8>, BinaryJoltProverError> {
        prove_admitted_in(
            &self.preprocessing,
            &self.statement,
            &self.witness,
            None,
            &BinaryJoltBackend::optimized(),
            backend,
            &ParameterSet::default(),
            SourcePreparation::Cpu,
            |_| {},
        )
    }

    fn proof(&self, backend: &impl ProvingBackend) -> Vec<u8> {
        let proof = self.try_proof(backend).unwrap();
        verify(VerifyRequest::bytes(
            self.preprocessing.verifier(),
            &self.statement,
            &proof,
            ByteAdmission::Execution,
            Single::default(),
        ))
        .unwrap();
        proof
    }

    fn check_zbc_refusal(&self, cpu: &[u8], backend: &CudaBackend, session: &CudaSession<'_>) {
        let configuration = self.witness.layout().configuration();
        let error = self.try_proof(session).err().unwrap();
        let cause = std::iter::successors(Some(&error as &dyn Error), |&error| error.source())
            .find_map(|error| error.downcast_ref::<CapabilityMiss>());
        assert_eq!(
            cause,
            Some(&CapabilityMiss::Configuration { configuration })
        );
        assert_eq!(session.device_work(), DeviceWork::default());
        assert_eq!(cpu, self.proof(backend));
    }
}

#[derive(Default)]
struct Probe {
    commit: Cell<Option<(usize, BitsGeometry, TraceOpening)>>,
    slots: Cell<(usize, usize)>,
    has_zbc: Cell<bool>,
    cycles: RefCell<Vec<HostedCyclesCapacity>>,
    families: RefCell<Option<FamilyDescriptor>>,
}

impl ProvingBackend for Probe {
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

    fn commit_trace<S: BitsCommitmentProver, T: PreparedTranscript>(
        &self,
        commit: TraceCommit<'_, S>,
        rows: TraceRows<'_>,
        transcript: &mut T,
        execution: CommitExecution,
    ) -> Result<(S::Commitment, S::DispatchState), PcsDispatchError> {
        self.commit.set(Some((
            rows.host().len(),
            commit.geometry,
            commit.trace_opening,
        )));
        CpuBackend.commit_trace(commit, rows, transcript, execution)
    }

    fn router_slots_stream<S: BitsCommitmentScheme, T: PreparedTranscript, D: DigitWord>(
        &self,
        checked: &CheckedInputs<'_, S>,
        kernels: &mut CpuKernels<'_, D>,
        witness: BinaryWitnessView<'_>,
        transcript: &mut T,
        outer: &Outer,
        out: &mut WireOutput,
    ) -> Result<Slots, BinaryJoltProverError> {
        let batch = Host::Slots;
        let members = kernels.apply_state(TakeHosted(batch)).unwrap();
        let pairs = members
            .iter()
            .map(|member| match member.device_spec() {
                Some(HostedDeviceSpec::BridgeGather(spec)) => spec.pairs.len(),
                _ => 0,
            })
            .sum();
        self.slots.set((members.len(), pairs));
        kernels
            .apply_state(&mut RestoreHosted { batch, members })
            .unwrap();
        CpuBackend.router_slots_stream(checked, kernels, witness, transcript, outer, out)
    }

    fn router_cycles_stream<S: BitsCommitmentScheme, T: PreparedTranscript, D: DigitWord>(
        &self,
        checked: &CheckedInputs<'_, S>,
        kernels: &mut CpuKernels<'_, D>,
        witness: LinkWitness<'_>,
        transcript: (&mut T, &mut VectorProver, &mut WireOutput),
        outer: &Outer,
        slots: &Slots,
    ) -> Result<(RouterCycleValues, Cycles), BinaryJoltProverError> {
        let view = witness.witness;
        let (transcript, vectors, out) = transcript;
        let prepared = prepare_router_cycles(
            checked,
            kernels,
            (
                transcript,
                &mut vectors
                    .writing(|word| out.append("router.links", "nonce", &word.to_le_bytes())),
            ),
            outer,
            slots,
            Some(witness),
        )?;
        let batch = Host::Cycles;
        let members = kernels.apply_state(TakeHosted(batch)).unwrap();
        for member in &members {
            if let Some(HostedDeviceSpec::NativeCycles(spec)) = member.device_spec() {
                let terms = kernels.session().device_cycle_terms().unwrap();
                let capacity = HostedCyclesCapacity::from_member(
                    spec,
                    terms,
                    checked.log_T(),
                    view.bytecode().rows(),
                )
                .unwrap();
                self.cycles.borrow_mut().push(capacity);
            }
        }
        *self.families.borrow_mut() = Some(checked.families().clone());
        #[cfg(all(feature = "test-utils", not(feature = "cuda")))]
        CyclesLayout::check_link_lookups(
            checked,
            view,
            &self.cycles.borrow(),
            &members,
            kernels.session().device_cycle_terms(),
            &prepared,
        )
        .unwrap();
        kernels
            .apply_state(&mut RestoreHosted { batch, members })
            .unwrap();
        let result = prepared.prove_host_stream(checked, kernels, transcript, out)?;
        self.has_zbc
            .set(checked.families().binary().iter().any(|family| {
                FamilyKind::from_code(family.kind) == Some(FamilyKind::CarrylessMultiply)
            }));
        Ok(result)
    }
}

impl Probe {
    fn shape(&self, fixture: &Fixture, device_trace: bool) -> Shape {
        let log_t = fixture.witness.trace_exponent().unwrap().get();
        let (rows, geometry, opening) = self.commit.get().unwrap();
        let layout = fixture.witness.layout();
        let bytecode = fixture.preprocessing.bytecode();
        let mut shape = Shape::new(log_t.into(), (rows >> log_t) as u32, Vec::new());
        let (members, pairs) = self.slots.get();
        shape
            .router_slots(layout, bytecode, members, pairs)
            .unwrap();
        let families = self.families.borrow();
        shape
            .router_cycles(
                layout,
                bytecode,
                families.as_ref().unwrap(),
                &self.cycles.borrow(),
            )
            .unwrap();
        if device_trace {
            let commit =
                CheckedCommitShape::trace(geometry, ParameterSet::default(), opening).unwrap();
            shape.commit(&commit).unwrap();
            shape.outer(1 << log_t).unwrap();
            shape
                .expand(ExpandCapacity::for_trace(
                    log_t.into(),
                    layout.configuration().zicclsm(),
                    bytecode.rows().len(),
                ))
                .unwrap();
        }
        assert!(fits(&shape).unwrap().bytes() <= DEVICE_BYTES);
        shape
    }
}

fn cases() -> [Configuration; 4] {
    let rv64i = Configuration::RV64I;
    let rv64im = rv64i.with(Addon::M);
    [
        rv64i,
        rv64im,
        rv64i.with(Addon::Zbc),
        rv64im.with(Addon::Zbc),
    ]
}

// keep: (b) scoped_eth_block projects occupied T12 families onto the T18 budget.
#[test]
fn scoped_eth_block_router_budget() {
    let config = Configuration::ALL_ON.with(Addon::Xbigint);
    let layout = Layout::new_with_configuration(16, 25, 0, config).unwrap();
    let entries = FamilyEntry::of(config);
    let exponents = FamilyEntry::exponent_entries(&entries)
        .map(|entry| match FamilyKind::from_code(entry.kind) {
            Some(
                FamilyKind::CarrylessMultiply
                | FamilyKind::GfMultiply
                | FamilyKind::StraddleLoad
                | FamilyKind::StraddleStore,
            ) => 7,
            _ => 0,
        })
        .collect::<Vec<_>>();
    let families = FamilyDescriptor::new(&layout, 12, &entries, &exponents).unwrap();
    let bytecode = Bytecode::with_rows_for_test(Vec::new(), &layout);
    let mut shape = Shape::new(18, 1, vec![16]);
    shape
        .router_cycles(&layout, &bytecode, &families, &[])
        .unwrap();
    assert!(shape.router_layouts().covers_binary(&layout, true));
    assert!(fits(&shape).unwrap().bytes() <= DEVICE_BYTES);
}

// keep: (d) host proofs preserve epoch 4 router cells and bytes for singleton CL and occupied M with padded CL.
#[cfg(not(feature = "cuda"))]
#[test]
fn host_sessions_match_cpu_router_bytes() {
    for configuration in cases() {
        let fixture = Fixture::new(configuration, LOG_T);
        let probe = Probe::default();
        let cpu = fixture.proof(&probe);
        let shape = probe.shape(&fixture, false);
        let backend = CudaBackend::emulated(&shape).unwrap();
        let session = backend.session(&shape).unwrap();
        if configuration.zbc() {
            let missing = Shape::new(LOG_T.into(), 1, Vec::new());
            let bare = CudaBackend::emulated(&missing).unwrap();
            fixture.check_zbc_refusal(&cpu, &bare, &bare.session(&missing).unwrap());
        }
        assert_eq!(cpu, fixture.proof(&session));
        assert_eq!(session.router_slots_work(), 0);
        assert_eq!(session.router_cycles_work(), 0);
    }
}

// keep: (b) an occupied M producer must skip the lookup even when the program enables Zbc.
#[cfg(all(feature = "test-utils", not(feature = "cuda")))]
#[test]
fn occupied_m_skips_unoccupied_zbc_lookup() {
    let config = Configuration::RV64I.with(Addon::M).with(Addon::Zbc);
    let fixture = Fixture::with_zbc_flavours(config, LOG_T, &[]);
    let probe = Probe::default();
    drop(fixture.proof(&probe));
    assert!(!probe.cycles.borrow().is_empty());
    assert!(!probe.has_zbc.get());
}

// keep: (b) each router rejects another proof's expansion at admission and the
// graph borrow rechecks ownership after admission.
#[cfg(not(feature = "cuda"))]
#[test]
fn router_batches_reject_another_proofs_expansion() {
    use binary_jolt_prover::plane::WitnessTraceRef;
    use binary_jolt_prover::state::BinaryProofState;

    use crate::device::whir::FoldedWhirError;

    let fixture = Fixture::new(Configuration::RV64I, LOG_T);
    let probe = Probe::default();
    let _ = fixture.proof(&probe);
    let mut shape = probe.shape(&fixture, false);
    shape
        .expand(ExpandCapacity::for_trace(
            LOG_T.into(),
            false,
            fixture.witness.bytecode().rows().len(),
        ))
        .unwrap();
    let backend = CudaBackend::emulated(&shape).unwrap();
    let session = backend.session(&shape).unwrap();
    let proof_scope = || match fixture.witness.trace() {
        WitnessTraceRef::Narrow(trace) => {
            BinaryProofState::for_witness(trace).unwrap().proof_scope()
        }
        WitnessTraceRef::Wide(trace) => BinaryProofState::for_witness(trace).unwrap().proof_scope(),
    };
    let (first, second) = (proof_scope(), proof_scope());
    let publish = |proof| {
        let mut slot = session.expanded.lock().unwrap();
        drop(slot.take());
        let trace = shape
            .expand_layout()
            .unwrap()
            .lease(session.context())
            .unwrap();
        *slot = Some(trace.bind_proof(proof));
    };
    let binding = |error: &BinaryJoltProverError| {
        matches!(error, BinaryJoltProverError::Device(source)
            if source.downcast_ref() == Some(&FoldedWhirError::Binding))
    };
    publish(first);
    session.with_router_trace(first, |_| Ok(())).unwrap();
    publish(second);
    let attempted = Cell::new(false);
    assert!(binding(
        &session
            .with_router_trace(first, |_| {
                attempted.set(true);
                Ok(())
            })
            .unwrap_err()
    ));
    assert!(
        !attempted.get(),
        "the graph callback must not see the replacement trace"
    );
    session.with_router_trace(second, |_| Ok(())).unwrap();

    for target in ["router.slots", "router.cycles"] {
        let result = prove_admitted_in(
            &fixture.preprocessing,
            &fixture.statement,
            &fixture.witness,
            None,
            &BinaryJoltBackend::optimized(),
            &session,
            &ParameterSet::default(),
            SourcePreparation::Cpu,
            |phase| {
                if phase == "router.slots" {
                    drop(session.expanded.lock().unwrap().take());
                }
                if phase == target {
                    publish(second);
                }
            },
        );
        let error = result.err().unwrap();
        assert!(
            matches!(error, BinaryJoltProverError::Batch { batch, source }
            if batch == target && binding(&source)),
            "{target}: expected proof binding error"
        );
        drop(session.expanded.lock().unwrap().take());
    }
}

// keep: (d) device sessions preserve router bytes for native, M, CL and mixed M with CL.
#[cfg(feature = "cuda")]
#[test]
#[ignore = "requires a CUDA device"]
fn device_sessions_match_cpu_router_bytes() {
    for configuration in cases() {
        let fixture = Fixture::new(configuration, LOG_T);
        let probe = Probe::default();
        let cpu = fixture.proof(&probe);
        if configuration.m() {
            assert!(probe.slots.get().0 > 0);
            assert!(!probe.cycles.borrow().is_empty());
        }
        let shape = probe.shape(&fixture, true);
        let backend = CudaBackend::new(0, &shape).unwrap();
        let session = backend.session(&shape).unwrap();
        if configuration.zbc() {
            let missing = Shape::new(LOG_T.into(), 1, Vec::new());
            let bare = CudaBackend::new(0, &missing).unwrap();
            fixture.check_zbc_refusal(&cpu, &bare, &bare.session(&missing).unwrap());
        }
        assert_eq!(cpu, fixture.proof(&session));
        assert_eq!(session.expansions(), 1);
        assert_eq!(session.router_slots_work(), 1);
        assert_eq!(
            session.router_cycles_work(),
            usize::from(!configuration.zbc())
        );
    }
}

// keep: (d) strict empty-prefix RV64I and live-M RV64IM device proofs match CPU bytes with zero fallback.
#[cfg(feature = "cuda")]
#[test]
#[ignore = "requires a CUDA device"]
fn device_rv64i_and_rv64im_strict_prefix_parity() {
    for configuration in [Configuration::RV64I, Configuration::RV64I.with(Addon::M)] {
        let fixture =
            Fixture::with_suite_and_flavours(configuration, LOG_T, HashSuite::Sha3_256, &[]);
        let probe = Probe::default();
        let cpu = fixture.proof(&probe);
        assert_eq!(probe.slots.get().0 > 0, configuration.m());
        let checked =
            inspect_checked(&cpu, fixture.preprocessing.verifier(), &fixture.statement).unwrap();
        let families = checked.families();
        let capacity = ExpandCapacity::for_trace(
            u32::from(LOG_T),
            false,
            fixture.preprocessing.bytecode().rows().len(),
        );
        let geometry = BitsGeometry {
            log_rows: families.placement().log_rows(),
        };
        let commit =
            CheckedCommitShape::trace(geometry, ParameterSet::default(), checked.trace_opening())
                .unwrap()
                .with_hash_suite(fixture.preprocessing.hash_suite());
        let shape = if configuration.m() {
            Shape::rv64im(
                &fixture.preprocessing,
                families,
                &commit,
                capacity,
                capacity.patches,
            )
        } else {
            Shape::rv64i(
                &fixture.preprocessing,
                families,
                &commit,
                capacity,
                capacity.patches,
            )
        }
        .unwrap();
        assert!(fits(&shape).unwrap().bytes() <= DEVICE_BYTES);
        let backend = CudaBackend::new(0, &shape).unwrap();
        let session = backend.session(&shape).unwrap();
        assert!(session.stage_image(&fixture.preprocessing));
        assert_eq!(fixture.proof(&session), cpu);
        assert_eq!(session.router_slots_work(), 1);
        assert_eq!(session.router_cycles_work(), 1);
        assert!(session.executions()[0].complete());
    }
}

// keep: (d) virtual carryless operands use the host router when device projections are unavailable.
#[cfg(feature = "cuda")]
#[test]
#[ignore = "requires a CUDA device"]
fn device_carryless_host_gather_matches_cpu_router_bytes() {
    let config = Configuration::RV64I.with(Addon::M).with(Addon::Zbc);
    let fixture = Fixture::new(config, 15);
    let probe = Probe::default();
    let cpu = fixture.proof(&probe);
    assert!(!probe.cycles.borrow().is_empty());
    assert!(probe.has_zbc.get());
    // Keep WHIR and the outer proof on the CPU under compute-sanitizer.
    let mut shape = probe.shape(&fixture, false);
    shape
        .expand(ExpandCapacity::for_trace(
            shape.log_t(),
            false,
            fixture.witness.bytecode().rows().len(),
        ))
        .unwrap();
    let backend = CudaBackend::new(0, &shape).unwrap();
    let session = backend.session(&shape).unwrap();
    assert_eq!(cpu, fixture.proof(&session));
    assert_eq!(
        session.device_work(),
        DeviceWork {
            ingress: 1,
            ..DeviceWork::default()
        }
    );
    assert_eq!(session.expansions(), 1);
    assert_eq!(session.router_slots_work(), 1);
    assert_eq!(session.router_cycles_work(), 0);
}

// keep: (d) device router.slots and router.cycles match CPU for scalar straddles alone and M plus scalar without Xbigint.
#[cfg(feature = "cuda")]
#[test]
#[ignore = "requires a CUDA device"]
fn device_straddle_and_m_scalar_match_cpu_router_bytes() {
    use crate::device::{family_prefix_shares, StrictReleaseCapacities};

    for configuration in [
        Configuration::RV64I.with(Addon::Zicclsm),
        Configuration::RV64I.with(Addon::M).with(Addon::Zicclsm),
    ] {
        let fixture = Fixture::new(configuration, LOG_T);
        let cpu = fixture.proof(&CpuBackend);
        let checked =
            inspect_checked(&cpu, fixture.preprocessing.verifier(), &fixture.statement).unwrap();
        let families = checked.families();
        let cap = StrictReleaseCapacities::from_checked(&checked).unwrap();
        let log_t = u32::from(LOG_T);
        let sheets = u32::try_from(families.placement().committed_sheets()).unwrap();
        let mut shape = Shape::new(log_t, sheets, Vec::new());
        let geometry = BitsGeometry {
            log_rows: families.placement().log_rows(),
        };
        let commit =
            CheckedCommitShape::trace(geometry, ParameterSet::default(), checked.trace_opening())
                .unwrap()
                .with_hash_suite(fixture.preprocessing.hash_suite());
        shape.commit(&commit).unwrap();
        shape.outer(1 << log_t).unwrap();
        shape
            .router_slots_for_families(
                checked.layout(),
                fixture.preprocessing.bytecode(),
                families,
                cap.prefix_members,
                cap.prefix_pairs,
                family_prefix_shares(families),
            )
            .unwrap();
        shape
            .router_cycles(
                checked.layout(),
                fixture.preprocessing.bytecode(),
                families,
                &cap.hosted_cycles,
            )
            .unwrap();
        shape
            .expand(ExpandCapacity::for_trace(
                log_t,
                true,
                fixture.preprocessing.bytecode().rows().len(),
            ))
            .unwrap();
        assert!(fits(&shape).unwrap().bytes() <= DEVICE_BYTES);
        let backend = CudaBackend::new(0, &shape).unwrap();
        let session = backend.session(&shape).unwrap();
        assert_eq!(cpu, fixture.proof(&session));
        assert_eq!(session.router_slots_work(), 1);
        assert_eq!(session.router_cycles_work(), 1);
    }
}

#[cfg(feature = "cuda")]
type EventRow = (String, u64, u64, u64);

#[cfg(feature = "cuda")]
fn capture_router_timings<R>(body: impl FnOnce() -> R) -> (R, Vec<EventRow>) {
    use std::fmt::Debug;
    use std::sync::{Arc, Mutex, PoisonError};
    use tracing::field::{Field, Visit};
    use tracing::{Event, Subscriber};
    use tracing_subscriber::filter::LevelFilter;
    use tracing_subscriber::layer::{Context, SubscriberExt};
    use tracing_subscriber::Layer;

    #[derive(Default)]
    struct Row(String, u64, Option<u64>, Option<u64>);
    impl Visit for Row {
        fn record_str(&mut self, f: &Field, v: &str) {
            if f.name() == "phase" {
                self.0 = v.into();
            }
        }
        fn record_u64(&mut self, f: &Field, v: u64) {
            match f.name() {
                "index" => self.1 = v,
                "start_ns" => self.2 = Some(v),
                "end_ns" => self.3 = Some(v),
                _ => {}
            }
        }
        fn record_debug(&mut self, _: &Field, _: &dyn Debug) {}
    }
    #[derive(Clone, Default)]
    struct Sink(Arc<Mutex<Vec<EventRow>>>);
    impl<S: Subscriber> Layer<S> for Sink {
        fn on_event(&self, event: &Event<'_>, _: Context<'_, S>) {
            if event.metadata().target() == "binary_jolt_cuda::router_cycles_timing" {
                let mut r = Row::default();
                event.record(&mut r);
                self.0.lock().unwrap_or_else(PoisonError::into_inner).push((
                    r.0,
                    r.1,
                    r.2.unwrap(),
                    r.3.unwrap(),
                ));
            }
        }
    }
    let sink = Sink::default();
    let sub = tracing_subscriber::registry().with(sink.clone().with_filter(LevelFilter::INFO));
    let out = tracing::subscriber::with_default(sub, body);
    let rows = std::mem::take(&mut *sink.0.lock().unwrap_or_else(PoisonError::into_inner));
    (out, rows)
}

// keep: (a) normal and diagnostic proofs over a strict RV64I device session match CPU bytes in both suites, forbid CPU fallbacks, isolate ingress mode, and emit complete calibrated diagnostic step coverage
#[test]
#[cfg_attr(feature = "cuda", ignore = "device suite: native CUDA runner")]
fn device_normal_and_diagnostic_proofs_match_in_both_suites() {
    use crate::device::telemetry::with_diagnostic;

    let mut prior_session = 0;
    for suite in HashSuite::ALL {
        let fixture = Fixture::with_suite_and_flavours(Configuration::RV64I, LOG_T, suite, &[]);
        let probe = Probe::default();
        let cpu = fixture.proof(&probe);
        let checked =
            inspect_checked(&cpu, fixture.preprocessing.verifier(), &fixture.statement).unwrap();
        let families = checked.families();
        let capacity = ExpandCapacity::for_trace(
            u32::from(LOG_T),
            false,
            fixture.preprocessing.bytecode().rows().len(),
        );
        let geometry = BitsGeometry {
            log_rows: families.placement().log_rows(),
        };
        let commit =
            CheckedCommitShape::trace(geometry, ParameterSet::default(), checked.trace_opening())
                .unwrap()
                .with_hash_suite(fixture.preprocessing.hash_suite());
        let strict_shape = Shape::rv64i(
            &fixture.preprocessing,
            families,
            &commit,
            capacity,
            capacity.patches,
        )
        .unwrap();
        assert!(fits(&strict_shape).unwrap().bytes() <= DEVICE_BYTES);
        #[cfg(feature = "cuda")]
        let shape = strict_shape;
        #[cfg(not(feature = "cuda"))]
        let shape = probe.shape(&fixture, false);
        #[cfg(feature = "cuda")]
        let backend = CudaBackend::new(0, &shape).unwrap();
        #[cfg(not(feature = "cuda"))]
        let backend = CudaBackend::emulated(&shape).unwrap();
        let session = backend.session(&shape).unwrap();
        #[cfg(feature = "cuda")]
        assert!(session.stage_image(&fixture.preprocessing));
        assert_ne!(session.session_id(), prior_session);
        prior_session = session.session_id();

        // Outer thread-local diagnostic state must not leak into a normal session.
        session.set_diagnostic(false);
        #[cfg(feature = "cuda")]
        let (normal, normal_events) =
            capture_router_timings(|| with_diagnostic(true, || fixture.proof(&session)));
        #[cfg(not(feature = "cuda"))]
        let normal = with_diagnostic(true, || fixture.proof(&session));

        session.set_diagnostic(true);
        #[cfg(feature = "cuda")]
        let (diagnostic, diag_events) = capture_router_timings(|| fixture.proof(&session));
        #[cfg(not(feature = "cuda"))]
        let diagnostic = fixture.proof(&session);
        session.set_diagnostic(false);

        assert_eq!(cpu, normal);
        assert_eq!(normal, diagnostic);

        let reports = session.executions();
        assert_eq!(reports.len(), 2);
        assert!(!reports[0].diagnostic && reports[1].diagnostic);
        assert!(reports[0].events.iter().all(|e| e.ns.is_none()));
        assert!(reports[1].events.iter().all(|e| e.ns.is_some()));
        assert!(reports[0].same_proof_structure(&reports[1]));
        assert!(reports[0].matches_session(session.session_id(), 0));
        assert!(reports[1].matches_session(session.session_id(), 1));

        #[cfg(feature = "cuda")]
        {
            assert!(reports[0].complete() && reports[1].complete());
            assert_eq!(
                (
                    session.expansions(),
                    session.router_slots_work(),
                    session.router_cycles_work()
                ),
                (2, 2, 2)
            );
            assert_eq!(normal_events, []);
            let (phase, idx, gs, ge) = diag_events.first().unwrap();
            assert_eq!((phase.as_str(), *idx), ("graph", 0));
            assert!(*ge > *gs);
            let (mut rounds, mut interpret, mut terminal) = (Vec::new(), false, false);
            for (phase, idx, s, e) in &diag_events[1..] {
                assert!(gs <= s && s <= e && e <= ge);
                match phase.as_str() {
                    "round" => rounds.push(*idx),
                    "interpret" => interpret = true,
                    "terminal" => terminal = true,
                    other => assert_eq!(other, "grind"),
                }
            }
            assert_eq!(rounds, (0..u64::from(LOG_T)).collect::<Vec<_>>());
            assert!(interpret && terminal);
        }
    }
}

mod z3;
