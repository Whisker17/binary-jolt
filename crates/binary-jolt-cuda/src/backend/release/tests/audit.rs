use super::{
    build_mask63_occupied_elf_words, occupied, occupied_with_elf, prove_with_untrusted_advice_in,
    BinaryJoltBackend, HashSuite, SourcePreparation,
};
use crate::backend::*;
use crate::capability::RELEASE_CONFIGURATION;
use crate::continuation_plan::bridge::IntegerBridgeCapacity;
use crate::device::schedule::reduce_family::{FamilyCapacity, FamilyProgram};
use crate::device::schedule::router_cycles::bridge::check_projection;
use crate::device::whir::{self, TraceModel};
use crate::device::{placed_reduce_program, ExpandCapacity, StrictReleaseCapacities};
use binary_jolt_prover::plane::BinaryJoltWitness;
use binary_jolt_prover::stages::hosted::device::HostedDeviceSpec;
use binary_jolt_prover::stages::router::cycles::prepare_router_cycles_device;
use std::sync::{Mutex, OnceLock};

struct CaptureReduce {
    program: Mutex<Option<FamilyProgram>>,
}

impl ProvingBackend for CaptureReduce {
    type Oracle<S: BitsCommitmentProver> = S::DispatchState;
    type Resident = ();

    fn from_host_state<S: BitsCommitmentProver>(state: S::DispatchState) -> S::DispatchState {
        state
    }

    fn host_state<S: BitsCommitmentProver>(
        oracle: S::DispatchState,
    ) -> Result<S::DispatchState, S::DispatchState> {
        Ok(oracle)
    }

    fn reduce_cycles_stream<S: BitsCommitmentScheme, T: PreparedTranscript, D: DigitWord>(
        &self,
        checked: &CheckedInputs<'_, S>,
        kernels: &mut CpuKernels<'_, D>,
        channels: (&mut T, &mut WireOutput),
        inputs: ReduceCyclesInputs<'_>,
        families: impl FnOnce(&mut T) -> Result<Vec<TensorClaim>, BinaryJoltProverError>,
        host: impl FnOnce(
            Vec<TensorClaim>,
            &mut T,
            &mut CpuKernels<'_, D>,
        ) -> Result<(), BinaryJoltProverError>,
    ) -> Result<(BitsColumns, ReduceCyclesBatchOutput), BinaryJoltProverError> {
        CpuBackend.reduce_cycles_stream(
            checked,
            kernels,
            channels,
            inputs,
            families,
            |claims, transcript, kernels| {
                host(claims, transcript, kernels)?;
                let members = kernels.apply_state(TakeHosted(Host::Reduction)).unwrap();
                assert_eq!(members.len(), 1);
                let Some(HostedDeviceSpec::FamilyReduction(spec)) = members[0].device_spec() else {
                    return Err(device(ScheduleError::ForeignSchedule));
                };
                let (drawn, recipes) = spec.recipes().unwrap();
                let program = FamilyProgram::from_recipes(drawn, recipes).unwrap();
                *self.program.lock().unwrap() = Some(program);
                kernels
                    .apply_state(&mut RestoreHosted {
                        batch: Host::Reduction,
                        members,
                    })
                    .unwrap();
                Ok(())
            },
        )
    }
}

// keep: (c) derived reduce family program and capacity match the real proof-time program on mask-63 Short and Short+Sponge cuts
#[test]
fn strict_release_mask63_reduce_capacity_matches_real_program() {
    for (include_sponge, expected_keccak) in [(false, 1_usize), (true, 2)] {
        let fixture = if include_sponge {
            occupied_with_elf(HashSuite::Sha3_256, build_mask63_occupied_elf_words(true))
        } else {
            occupied(HashSuite::Sha3_256)
        };
        let checked = super::proof::inspect_checked(
            &fixture.cpu_proof,
            fixture.pre.verifier(),
            &fixture.statement,
        )
        .unwrap();
        assert_eq!(checked.families().keccak_ports().len(), expected_keccak);

        let capture = CaptureReduce {
            program: Mutex::new(None),
        };
        let proof = prove_with_untrusted_advice_in(
            &fixture.pre,
            &fixture.statement,
            &fixture.witness,
            &BinaryJoltBackend::optimized(),
            &capture,
            &[0u8; 8],
            SourcePreparation::Cpu,
        )
        .unwrap();
        assert_eq!(proof, fixture.cpu_proof);

        let real = capture.program.lock().unwrap().take().unwrap();
        let derived = placed_reduce_program(checked.families()).unwrap();
        let real_cap = FamilyCapacity::for_program(&real);
        let derived_cap = FamilyCapacity::for_program(&derived);
        let strict_cap = StrictReleaseCapacities::from_checked(&checked)
            .unwrap()
            .reduce_family
            .unwrap();

        assert_eq!(derived_cap, real_cap, "sponge={include_sponge}");
        assert_eq!(
            derived.work_fields(),
            real.work_fields(),
            "sponge={include_sponge}"
        );
        assert_eq!(
            derived.jobs().len(),
            real.jobs().len(),
            "sponge={include_sponge}"
        );
        assert_eq!(
            derived.dense_fields(),
            real.dense_fields(),
            "sponge={include_sponge}"
        );
        assert_eq!(
            derived.consts().len(),
            real.consts().len(),
            "sponge={include_sponge}"
        );
        assert!(strict_cap.work_fields >= real_cap.work_fields);
        assert!(strict_cap.job_fields >= real_cap.job_fields);
        assert!(strict_cap.const_fields >= real_cap.const_fields);
        assert!(strict_cap.const_fields >= real.dense_fields());
        assert!(strict_cap.const_fields + strict_cap.job_fields >= real.consts().len());
    }
}

// keep: (c) measured ExpandInput tape and patches on mixed Keccak/Xbigint/straddle/Zbc/GF cuts fit ExpandCapacity::for_descriptor
#[test]
fn strict_release_mask63_expand_measured_fits_for_descriptor() {
    use super::build_mask63_elf;
    use binary_jolt_arith::{CycleFacts, FamilyKind, TraceExponent};
    use binary_jolt_isa::DecodeMode;
    use binary_jolt_prover::prover::ProverPreprocessing;
    use binary_jolt_trace::trace_adapt;
    use binary_jolt_verifier::admission::{descriptor::rows, Admission, DescriptorPolicy};
    use binary_jolt_verifier::statement::Statement;
    use binary_jolt_verifier::whir::WhirBits;
    use common::jolt_device::MemoryConfig;

    // Standard occupied fixture (M, Zbc, Xgf128, straddles, Xbigint, Keccak Short).
    let base = occupied(HashSuite::Sha3_256);
    let base_checked =
        super::proof::inspect_checked(&base.cpu_proof, base.pre.verifier(), &base.statement)
            .unwrap();
    let base_measured = ExpandCapacity::of_witness(&base.witness).unwrap();
    let base_declared =
        ExpandCapacity::for_descriptor(base_checked.families(), base.pre.bytecode().rows().len());
    assert!(base_declared.holds(base_measured));

    let run = |include_gf: bool, read_gf_hi: bool| {
        let elf = build_mask63_elf(include_gf, read_gf_hi, true);
        let memory = MemoryConfig {
            max_input_size: 8,
            max_output_size: 8,
            max_trusted_advice_size: 0,
            max_untrusted_advice_size: 8,
            stack_size: 4096,
            heap_size: 0x4000,
            program_size: Some(4096),
        };
        let row = rows::scoped_eth_block_for(RELEASE_CONFIGURATION, HashSuite::Sha3_256).unwrap();
        let admission = Admission::admit(DescriptorPolicy::release(), &row.encode()).unwrap();
        let (pre, admitted) = ProverPreprocessing::<WhirBits>::new_advice_descriptor(
            &elf,
            memory,
            DecodeMode::Strict,
            (),
            true,
            RELEASE_CONFIGURATION,
            &admission,
        )
        .unwrap();
        let mut out = trace_adapt(
            &elf,
            &[],
            &admitted.memory_config(),
            DecodeMode::Strict,
            pre.bytecode(),
            &pre.image(),
            admitted.image().entry_address,
        )
        .unwrap();
        let stall = CycleFacts::stall(pre.bytecode(), out.trace.final_pc()).unwrap();
        out.trace
            .facts
            .resize(out.trace.facts.len().max(256), stall);
        let statement = Statement {
            continuation: None,
            device: out.device,
        };
        let base_checked = CheckedInputs::of_statement(
            &pre,
            &statement,
            TraceExponent::try_from(u64::from(out.trace.log_T())).unwrap(),
            out.trace.log_K_ram,
            out.trace.final_pc(),
        )
        .unwrap();
        let witness = BinaryJoltWitness::from_captured_facts(
            base_checked.layout().clone(),
            pre.statics().bytecode.clone(),
            &out.trace.facts,
            pre.initial_ram(&base_checked),
            &statement.device.memory_layout,
            &out.trace.ports,
            &out.trace.straddles,
            out.trace.precompile_records,
            include_gf.then_some(out.trace.gf_pairs.as_slice()),
        )
        .unwrap();
        let cpu_proof = prove_with_untrusted_advice_in(
            &pre,
            &statement,
            &witness,
            &BinaryJoltBackend::optimized(),
            &CpuBackend,
            &[0u8; 8],
            SourcePreparation::Cpu,
        )
        .unwrap();
        let checked =
            super::proof::inspect_checked(&cpu_proof, pre.verifier(), &statement).unwrap();
        let measured = ExpandCapacity::of_witness(&witness).unwrap();
        let declared =
            ExpandCapacity::for_descriptor(checked.families(), pre.bytecode().rows().len());
        let families = checked.families();
        let has_gf = families
            .binary()
            .iter()
            .any(|f| f.kind == FamilyKind::GfMultiply.code());
        assert_eq!(has_gf, include_gf);
        if !include_gf {
            assert_eq!(families.keccak_ports().len(), 2);
            assert!(families.has_bigint_records());
            assert!(families.has_integer_records());
            assert!(families.straddle_records().iter().all(Option::is_some));
            assert!(families
                .binary()
                .iter()
                .any(|f| f.kind == FamilyKind::CarrylessMultiply.code()));
        }
        (measured, declared)
    };

    // Mixed non-GF cut: Keccak Short + Sponge, Xbigint, straddles, Zbc, M -> zero patches.
    let (no_gf_measured, no_gf_declared) = run(false, false);
    assert_eq!(no_gf_measured.patches, 0);
    assert_eq!(no_gf_declared.patches, 1);
    assert!(no_gf_declared.holds(no_gf_measured));

    // GF cut with post-GF reads of stale rd + 1 (x9) emits real register patches that fit for_descriptor.
    let (gf_measured, gf_declared) = run(true, true);
    assert!(gf_measured.patches >= 2);
    assert!(gf_declared.holds(gf_measured));
}

// keep: (b) check the strict cut against the actual members queued by an occupied mask-63 proof.
#[test]
fn strict_release_mask63_stage_admission() {
    check_stage_admission(HashSuite::ALL, false);
}

// keep: (b) aborting after both routers must free staged tables while the promoted source lives.
#[test]
fn staged_bigint_views_release_on_memory_read_abort() {
    check_stage_admission([HashSuite::Sha3_256], true);
}

fn check_stage_admission(suites: impl IntoIterator<Item = HashSuite>, fail_read: bool) {
    for suite in suites {
        let fixture = occupied(suite);
        let backend = CudaBackend::emulated(fixture.plan.shape()).unwrap();
        let session = fixture.plan.session(&backend).unwrap();
        assert!(session.stage_image(&fixture.pre));
        let backed = CudaBackend::backed(fixture.plan.shape()).unwrap();
        let resident = fixture.plan.session(&backed).unwrap();
        let checked = super::proof::inspect_checked(
            &fixture.cpu_proof,
            fixture.pre.verifier(),
            &fixture.statement,
        )
        .unwrap();
        session.bind_whir_program(&checked).unwrap();
        let audit = Audit {
            session: &session,
            resident: &resident,
            model: TraceModel::new(session.context()),
            fail_read: fail_read.then(OnceLock::new),
        };
        for cut in 1..=2 {
            for active in [&session, &resident] {
                assert_eq!(
                    active
                        .begin_strict_release_cut(checked.families().clone())
                        .unwrap(),
                    cut
                );
            }
            let proof = prove_with_untrusted_advice_in(
                &fixture.pre,
                &fixture.statement,
                &fixture.witness,
                &BinaryJoltBackend::optimized(),
                &audit,
                &[0; 8],
                SourcePreparation::Cpu,
            );
            if let Some(held) = &audit.fail_read {
                assert!(matches!(
                    proof,
                    Err(BinaryJoltProverError::Batch { batch: "memory.read", source })
                        if matches!(*source, BinaryJoltProverError::InitialRamMismatch)
                ));
                let (state, _source) = held.get().unwrap();
                let scope = state.proof();
                assert!(resident.resident_bigint_session(scope).is_none());
                assert!(state.views().is_empty());
                let ports = resident.shape.bigint_ports_for(checked.families()).unwrap();
                for plan in ports.bytecode_plans.ports() {
                    assert!(!plan.has_bound_source_for_proof(scope));
                }
                super::advised::reserve_staged_views(resident.context(), ports);
                break;
            }
            assert_eq!(proof.unwrap(), fixture.cpu_proof);
            assert_eq!(session.reduce_cycles_work(), cut as usize);
            let snapshot = session.strict_release_completions();
            assert_eq!(snapshot.reduce_family, 1);
            assert_eq!((snapshot.whir_commit, snapshot.whir_open), (1, 1));
        }
    }
}

struct Audit<'a> {
    session: &'a CudaSession<'a>,
    resident: &'a CudaSession<'a>,
    model: TraceModel,
    fail_read: Option<OnceLock<(Arc<ResidentBigintSession>, ResidentBigintSource)>>,
}

impl ProvingBackend for Audit<'_> {
    type Oracle<S: BitsCommitmentProver> = CudaOracle<S>;
    type Resident = ();

    fn from_host_state<S: BitsCommitmentProver>(state: S::DispatchState) -> CudaOracle<S> {
        CudaSession::from_host_state::<S>(state)
    }
    fn host_state<S: BitsCommitmentProver>(
        oracle: CudaOracle<S>,
    ) -> Result<S::DispatchState, CudaOracle<S>> {
        CudaSession::host_state::<S>(oracle)
    }

    fn commit_advice<T: PreparedTranscript>(
        &self,
        region: AdviceRegion,
        rows: &Arc<[[u64; ROW_WORDS]]>,
        transcript: &mut T,
    ) -> Result<(WhirCommitment, AdviceCommitmentState), BinaryJoltProverError> {
        self.session.commit_advice(region, rows, transcript)
    }

    fn reduce_advice_stream<T: PreparedTranscript>(
        &self,
        state: &AdviceCommitmentState,
        request: AdviceReductionRequest<'_>,
        transcript: &mut T,
        wire: &mut WireOutput,
    ) -> Result<(F128, ColumnsClaim), BinaryJoltProverError> {
        self.session
            .reduce_advice_stream(state, request, transcript, wire)
    }

    fn open_advice_stream<T: PreparedTranscript>(
        &self,
        state: AdviceCommitmentState,
        opening: &BitsOpening<'_>,
        transcript: &mut T,
        wire: &mut WireOutput,
    ) -> Result<(), BinaryJoltProverError> {
        self.session
            .open_advice_stream(state, opening, transcript, wire)
    }

    fn commit_trace<S: BitsCommitmentProver, T: PreparedTranscript>(
        &self,
        commit: TraceCommit<'_, S>,
        rows: TraceRows<'_>,
        transcript: &mut T,
        _: CommitExecution,
    ) -> Result<(S::Commitment, CudaOracle<S>), PcsDispatchError> {
        let parameters = (S::whir().unwrap().parameters)(commit.parameters);
        let shape = CheckedCommitShape::trace(commit.geometry, parameters, commit.trace_opening)
            .unwrap()
            .with_hash_suite(commit.suite);
        assert!(whir::admits(&self.session.context().device().plan, &shape));
        let staged = self
            .session
            .stage_ingress(TraceRows::Host(rows.host()))
            .unwrap();
        let TraceRows::Resident { resident, .. } = staged else {
            return Err(PcsDispatchError::DeviceOracle);
        };
        *self.session.staged.lock().unwrap() = Some(StagedRows::new(&resident));
        let (commitment, oracle) = self
            .model
            .commit(
                self.session.context(),
                resident.claimed,
                rows.host(),
                shape.clone(),
                transcript,
            )
            .unwrap();
        self.session.note_whir_commit_completion();
        Ok((
            (S::whir().unwrap().commitment)(commitment),
            CudaOracle::Device(Box::new(DeviceOracle {
                binding: None,
                shape,
                oracle,
            })),
        ))
    }

    fn open_trace_stream<S: BitsCommitmentProver, T: PreparedTranscript>(
        &self,
        setup: &S::ProverSetup,
        oracle: CudaOracle<S>,
        request: TraceOpeningRequest<'_, '_, S>,
        transcript: &mut T,
        wire: &mut WireOutput,
    ) -> Result<(), PcsDispatchError> {
        let TraceOpeningRequest::Committed { trace, .. } = &request else {
            return Err(PcsDispatchError::DeviceOracle);
        };
        let shape = oracle.device_shape().unwrap();
        assert_eq!(trace.geometry, shape.plan().geometry());
        assert!(whir::admits(&self.session.context().device().plan, shape));
        self.session
            .open_rows(setup, oracle, request, transcript, wire)
    }

    fn promote_bigint_resident<S: BitsCommitmentScheme>(
        &self,
        checked: &CheckedInputs<'_, S>,
        proof: ProofScope,
        family: &FamilyWitness,
    ) -> Result<Option<ResidentBigintSource>, BinaryJoltProverError> {
        assert!(self
            .resident
            .stage_resident_replay_bigint_for_test(checked, proof, family)?);
        assert!(self
            .resident
            .promote_strict_bigint_resident(checked, proof, family)?
            .is_some());
        Ok(None)
    }

    fn release_bigint_resident(&self, proof: ProofScope) {
        self.resident.release_bigint_resident(proof);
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
        let (batch, challenges) =
            spartan_outer::draw_stream(checked, kernels, transcript, vectors, wire)?;
        let shape = self.session.shape;
        assert!(shape
            .bitz_layouts_for(checked.families())
            .unwrap()
            .is_placed());
        let products = shape.outer_products_for(checked.families()).unwrap();
        assert!(!products.accepts(&[]));
        assert!(shape
            .outer_layout()
            .unwrap()
            .holds(&batch, &challenges, witness.cycle_count())
            .unwrap());
        spartan_outer::prove_drawn_stream(&batch, &challenges, kernels, transcript, wire)
    }

    fn router_slots_stream<S: BitsCommitmentScheme, T: PreparedTranscript, D: DigitWord>(
        &self,
        checked: &CheckedInputs<'_, S>,
        kernels: &mut CpuKernels<'_, D>,
        witness: BinaryWitnessView<'_>,
        transcript: &mut T,
        outer: &Output,
        wire: &mut WireOutput,
    ) -> Result<RouterSlotsBatchOutput, BinaryJoltProverError> {
        let members = kernels.apply_state(TakeHosted(Host::Slots)).unwrap();
        let mut shares = 0;
        for member in &members {
            let Some(HostedDeviceSpec::BridgeGather(spec)) = member.device_spec() else {
                return Err(device(ScheduleError::ForeignSchedule));
            };
            shares = shares.max(spec.exit_shares.len());
        }
        let program = self
            .session
            .shape
            .router_layouts_for(checked.families())
            .slots
            .as_ref()
            .unwrap()
            .select_resident(members.len(), shares)
            .unwrap();
        let [.., cached] = program.layout().tables;
        assert!(
            self.session.context().device().plan.tables[cached.index]
                .shares
                .is_empty(),
            "router.slots caches the fold program across stages and cuts"
        );
        kernels
            .apply_state(&mut RestoreHosted {
                batch: Host::Slots,
                members,
            })
            .unwrap();
        CpuBackend.router_slots_stream(checked, kernels, witness, transcript, outer, wire)
    }

    fn router_cycles_stream<S: BitsCommitmentScheme, T: PreparedTranscript, D: DigitWord>(
        &self,
        checked: &CheckedInputs<'_, S>,
        kernels: &mut CpuKernels<'_, D>,
        witness: LinkWitness<'_>,
        (transcript, vectors, wire): (&mut T, &mut VectorProver, &mut WireOutput),
        outer: &Output,
        slots: &RouterSlotsBatchOutput,
    ) -> Result<(RouterCycleValues, RouterCyclesBatchOutput), BinaryJoltProverError> {
        let families = checked.families();
        let layouts = self.session.shape.router_layouts_for(families);
        assert!(layouts.bridge_projection.is_none());
        assert!(kernels.session().device_cycle_projection().is_none());
        let terms = kernels.session().device_cycle_terms().unwrap();
        assert!(!terms.extra_weights.is_empty());

        // Joining clears the dense M projection. Check its directory against
        // the M reservation before binary and scalar gathers are appended.
        let cap = IntegerBridgeCapacity::for_arithmetic(families)
            .unwrap()
            .projection
            .unwrap();
        let mut arithmetic = Shape::new(self.session.shape.log_t(), 1, Vec::new());
        arithmetic
            .router_bridge_projection(
                cap.gathers,
                cap.sources,
                cap.terms,
                cap.tables,
                cap.points,
                cap.live_records,
                1 << checked.log_T(),
            )
            .unwrap();
        check_projection(&arithmetic, checked, kernels);
        let view = witness.witness;
        let prepared = prepare_router_cycles_device(
            checked,
            kernels,
            (
                transcript,
                &mut vectors
                    .writing(|word| wire.append("router.links", "nonce", &word.to_le_bytes())),
            ),
            outer,
            slots,
            Some(witness),
        )?;
        let members = kernels.apply_state(TakeHosted(Host::Cycles)).unwrap();
        let layout = self
            .session
            .shape
            .router_layouts_for(checked.families())
            .cycles
            .as_ref()
            .unwrap();
        CyclesLayout::check_resident(checked, kernels, &prepared, self.resident, &members);
        layout.check_hosted(
            checked,
            kernels,
            &members,
            &prepared,
            self.session,
            view,
            outer,
            slots,
        );
        kernels
            .apply_state(&mut RestoreHosted {
                batch: Host::Cycles,
                members,
            })
            .unwrap();
        prepared.prove_host_stream(checked, kernels, transcript, wire)
    }

    fn memory_read_stream<S: BitsCommitmentProver, T: PreparedTranscript, D: DigitWord>(
        &self,
        checked: &CheckedInputs<'_, S>,
        kernels: &mut CpuKernels<'_, D>,
        channels: (&mut T, &mut VectorProver, &mut WireOutput),
        inputs: MemoryReadInputs<'_>,
    ) -> Result<MemoryReadBatchOutput, BinaryJoltProverError> {
        if let Some(held) = &self.fail_read {
            let scope = kernels.session().proof_scope();
            let state = self.resident.resident_bigint_session(scope).unwrap();
            assert!(!state.views().is_empty());
            let source = state.source().unwrap();
            held.set((state, source)).unwrap();
            return Err(BinaryJoltProverError::InitialRamMismatch);
        }
        let slots = inputs.router_slots;
        let read = self
            .session
            .check_port_admission(checked, kernels, channels, inputs)?;
        let image = self.session.shape.memory_layouts().image.as_ref().unwrap();
        assert!(image.admit(checked, slots, &read).unwrap().is_some());
        Ok(read)
    }

    fn memory_value_stream<S: BitsCommitmentProver, T: PreparedTranscript, D: DigitWord>(
        &self,
        checked: &CheckedInputs<'_, S>,
        kernels: &mut CpuKernels<'_, D>,
        channels: (&mut T, &mut WireOutput),
        inputs: MemoryValueInputs<'_>,
    ) -> Result<MemoryValueBatchOutput, BinaryJoltProverError> {
        self.session
            .check_value_admission(checked, kernels, channels, inputs)
    }

    fn has_resident_ports<S: BitsCommitmentScheme>(
        &self,
        checked: &CheckedInputs<'_, S>,
        _proof: ProofScope,
    ) -> bool {
        cfg!(feature = "test-utils")
            && self
                .session
                .shape
                .memory_layouts_for(checked.families())
                .covers_hosted_ports(checked)
    }

    fn memory_bytecode_stream<S: BitsCommitmentScheme, T: PreparedTranscript, D: DigitWord>(
        &self,
        checked: &CheckedInputs<'_, S>,
        kernels: &mut CpuKernels<'_, D>,
        channels: (&mut T, &mut WireOutput),
        inputs: MemoryBytecodeInputs<'_>,
        host: impl FnOnce(
            &mut T,
            &mut CpuKernels<'_, D>,
            &mut WireOutput,
        ) -> Result<(), BinaryJoltProverError>,
    ) -> Result<MemoryBytecodeBatchOutput, BinaryJoltProverError> {
        let layouts = self.session.shape.memory_layouts_for(checked.families());
        let upstream = MemoryBytecodeInputs { ..inputs };
        CpuBackend.memory_bytecode_stream(checked, kernels, channels, inputs, |t, k, out| {
            let before = memory::replay_verifier(t.integer_prover_transcript());
            host(t, k, out)?;
            layouts.check_record_batch(checked, k, &upstream, &before, self.session, self.resident)
        })
    }

    fn reduce_cycles_stream<S: BitsCommitmentScheme, T: PreparedTranscript, D: DigitWord>(
        &self,
        checked: &CheckedInputs<'_, S>,
        kernels: &mut CpuKernels<'_, D>,
        channels: (&mut T, &mut WireOutput),
        inputs: ReduceCyclesInputs<'_>,
        families: impl FnOnce(&mut T) -> Result<Vec<TensorClaim>, BinaryJoltProverError>,
        host: impl FnOnce(
            Vec<TensorClaim>,
            &mut T,
            &mut CpuKernels<'_, D>,
        ) -> Result<(), BinaryJoltProverError>,
    ) -> Result<(BitsColumns, ReduceCyclesBatchOutput), BinaryJoltProverError> {
        self.session
            .prove_reduce_cycles(checked, kernels, channels, inputs, families, host)
    }
}
