use binary_jolt_prover::bitz::bridge::sources::ReadColumn;
#[cfg(all(feature = "test-utils", not(feature = "cuda")))]
use binary_jolt_prover::plane::BinaryWitnessView;
use binary_jolt_prover::stages::hosted::device::CycleOutputSpec;
#[cfg(all(feature = "test-utils", not(feature = "cuda")))]
use binary_jolt_prover::stages::router::cycles::PreparedRouterCycles;
use binary_jolt_transcript::schedule::Failure;
use binary_jolt_verifier::bitz::bridge::reads::Read;
#[cfg(all(feature = "test-utils", not(feature = "cuda")))]
use binary_jolt_verifier::claims::router_cycle::ports::FlagLink;

#[cfg(all(feature = "test-utils", not(feature = "cuda")))]
use std::error::Error;

use super::*;

fn admit_dense_read(
    group_key: usize,
    len: usize,
    read_order: &[usize],
    capacity_declared: bool,
) -> Result<bool, ScheduleError> {
    let log_t = 3;
    let capacity = HostedCyclesCapacity {
        columns: 1,
        input_fields: 4096,
        wire_fields: 1,
        resident_wire_fields: 0,
    };
    let mut shape = Shape::new(log_t, 1, Vec::new());
    let arena = HostedCyclesLayout::declare(
        &mut shape,
        log_t as usize,
        ROUTER_CYCLES..=ROUTER_CYCLES,
        capacity,
        0,
    )?;
    let spec = NativeCyclesSpec {
        group_key: 1,
        first: CycleOutputSpec {
            pushed_reads: &[],
            weight_openings: &[],
            scalar_slots: &[],
            coverage: &[],
            cached_coverage_cycles: None,
        },
        joined: Vec::new(),
    };
    let read_columns = [ReadColumn {
        read: Read::Inc,
        values: vec![0; len].into(),
    }];
    let terms = CycleTermsSpec {
        group_key,
        r_bit: &[F128::zero(); 6],
        columns: &[],
        weights: &[],
        extra_weights: &[],
        read_columns: &read_columns,
        read_order,
    };
    let target = (capacity, Some(arena));
    admit_hosted_program(
        spec,
        Some(terms),
        log_t as usize,
        &[],
        capacity_declared.then_some(&target),
        None,
    )
    .map(|program| program.is_some())
}

// keep: (b) malformed cycle descriptors return a shape error before any fallback.
#[test]
fn malformed_native_descriptor_does_not_fall_back() {
    for (group, len, order, declared) in [
        (2, 8, [0], false),
        (2, 8, [0], true),
        (1, 4, [0], true),
        (1, 8, [1], true),
    ] {
        assert!(matches!(
            admit_dense_read(group, len, &order, declared),
            Err(ScheduleError::Op {
                kind: Failure::TableShape,
                ..
            })
        ));
    }
}

// keep: (b) a valid dense source lacks a device projection and falls back.
#[test]
fn valid_dense_native_descriptor_falls_back() -> Result<(), ScheduleError> {
    assert!(!admit_dense_read(1, 8, &[0], true)?);
    Ok(())
}

// keep: (b) an absent carryless link must not build a Zbc image or reserve a producer
#[cfg(all(feature = "test-utils", not(feature = "cuda")))]
#[test]
fn unoccupied_carryless_skips_image_and_arena() -> Result<(), Box<dyn Error>> {
    use crate::CudaBackend;
    use binary_jolt_arith::{Addon, Configuration};
    use binary_jolt_verifier::key::FamilyEntry;

    let base = Configuration::RV64I;
    let m = base.with(Addon::M);
    for config in [base, m, m.with(Addon::Zbc)] {
        let layout = Layout::new_with_configuration(8, 8, 0, config)?;
        let entries = FamilyEntry::of(config);
        let empty = vec![0; FamilyEntry::exponent_entries(&entries).count()];
        let families = FamilyDescriptor::new(&layout, 9, &entries, &empty)?;
        let bytecode = Bytecode::with_rows_for_test(Vec::new(), &layout);
        let mut shape = Shape::new(9, 1, Vec::new());
        shape.router_cycles(&layout, &bytecode, &families, &[])?;
        let cycles = shape
            .router_layouts()
            .cycles
            .as_ref()
            .ok_or_else(shape_error)?;
        assert!(!cycles.binary);
        assert!(cycles.hosted.is_empty());
        let backend = CudaBackend::emulated(&shape)?;
        let session = backend.session(&shape)?;
        let hosted = CyclesLayout::prepare_hosted(&session, &[], None, None)?;
        assert_eq!(hosted.capacity(), 0);
    }
    Ok(())
}

// keep: (a) GF, CL and mixed router schedules reserve only native openings.
#[cfg(all(feature = "test-utils", not(feature = "cuda")))]
#[test]
fn occupied_binary_uses_only_native_router_openings() -> Result<(), Box<dyn Error>> {
    use crate::CudaBackend;
    use binary_jolt_arith::{Addon, Configuration, FamilyKind};
    use binary_jolt_verifier::key::FamilyEntry;
    let config = Configuration::RV64I.with(Addon::Xgf128).with(Addon::Zbc);
    let layout = Layout::new_with_configuration(8, 8, 0, config)?;
    let entries = FamilyEntry::of(config);
    let bytecode = Bytecode::with_rows_for_test(vec![BytecodeRow::default()], &layout);

    for (gf_exp, cl_exp) in [(0u8, 0u8), (3, 0), (0, 3), (3, 2)] {
        let exponents: Vec<u8> = FamilyEntry::exponent_entries(&entries)
            .map(|entry| match FamilyKind::from_code(entry.kind) {
                Some(FamilyKind::GfMultiply) => gf_exp,
                Some(FamilyKind::CarrylessMultiply) => cl_exp,
                _ => 0,
            })
            .collect();
        let families = FamilyDescriptor::new(&layout, 6, &entries, &exponents)?;
        let mut shape = Shape::new(6, 1, Vec::new());
        shape.router_cycles(&layout, &bytecode, &families, &[])?;
        let cycles = shape
            .router_layouts()
            .cycles
            .as_ref()
            .ok_or_else(shape_error)?;
        assert_eq!(cycles.binary, gf_exp != 0 || cl_exp != 0);
        assert!(cycles.hosted.is_empty());
        assert!(!shape
            .router_layouts()
            .covers_binary(&layout, !cycles.binary));
        assert!(shape
            .router_layouts()
            .covers_binary(&layout, gf_exp != 0 || cl_exp != 0));

        let x = vec![F128::zero(); SHORT_VARIABLES];
        let batch = RouterCyclesBatchSumchecks::with_families(
            &layout,
            vec![F128::zero(); 6],
            x,
            &families,
        )?;
        assert_eq!(
            batch.output_claim_count(),
            cycles.terminals.openings().len()
        );
        assert_eq!(batch.variant.sends_advice(), cycles.terminals.advice);
        let backend = CudaBackend::emulated(&shape)?;
        let session = backend.session(&shape)?;
        assert_eq!(
            CyclesLayout::prepare_hosted(&session, &[], None, None)?.capacity(),
            0
        );
    }
    Ok(())
}

// keep: (a) resident bigint cycle and port-link descriptors admit on device without CPU fallback and fail closed when malformed or unbound.
#[cfg(all(feature = "test-utils", not(feature = "cuda")))]
#[test]
fn resident_bigint_cycle_and_port_link_admission() -> Result<(), Box<dyn Error>> {
    use crate::CudaBackend;
    use binary_jolt_arith::{Addon, Configuration};
    use binary_jolt_prover::bitz::front::IntegerRun;
    use binary_jolt_prover::prover::bigint::{ResidentBigintBridge, ResidentBigintRun};
    use binary_jolt_prover::stages::hosted::device::{
        ResidentBigintCycleSpec, ResidentPortLinkSpec,
    };
    use binary_jolt_prover::test_programs::{program_fixture_under, Program};
    use binary_jolt_verifier::bitz::bigint::BigintHeader;
    use binary_jolt_verifier::bitz::leaves::NormalizedLeaves;
    use binary_jolt_verifier::bitz::piop::{BigintCounts, BIGINT_CLASSES};
    use binary_jolt_verifier::program::ProgramMode;
    use binary_jolt_verifier::stages::router::cycles::ports::{ClassLink, ClassLinkDraw};
    use binary_jolt_verifier::transcript::BinaryJoltTranscript;
    use jolt_poly::UnivariatePoly;
    use jolt_sumcheck::{ProveRounds, SumcheckError};

    #[derive(Debug)]
    struct StubBridge;

    impl ResidentBigintBridge for StubBridge {
        fn counts(&self) -> BigintCounts {
            [0; BIGINT_CLASSES]
        }
        fn prove_arithmetic(
            &self,
            _: &FamilyDescriptor,
            _: &mut BinaryJoltTranscript,
            _: &mut VectorProver,
        ) -> Result<IntegerRun, BinaryJoltProverError> {
            Err(device(shape_error()))
        }
        fn register(
            &self,
            _: &FamilyDescriptor,
            _: &NormalizedLeaves,
            _: &mut BinaryJoltTranscript,
            _: &mut VectorProver,
        ) -> Result<Box<dyn ResidentBigintRun>, BinaryJoltProverError> {
            Err(device(shape_error()))
        }
        fn class_link_target(
            &self,
            _: &ClassLink,
            _: &ClassLinkDraw,
            _: &[F128],
        ) -> Result<F128, BinaryJoltProverError> {
            Ok(F128::from_raw(0x5678))
        }
    }

    enum ResidentSpec {
        Cycle(ResidentBigintCycleSpec),
        Port {
            family_id: usize,
            rounds: usize,
            r_link: Vec<F128>,
            reg_alphas: Vec<F128>,
            output_slots: usize,
        },
    }

    struct TestMember {
        spec: ResidentSpec,
        degrees: Vec<usize>,
    }

    impl ProveRounds<F128> for TestMember {
        fn num_rounds(&self) -> usize {
            self.degrees.len()
        }
        fn prove_round(
            &mut self,
            _: Option<F128>,
            _: usize,
            _: F128,
        ) -> Result<UnivariatePoly<F128>, SumcheckError<F128>> {
            Err(SumcheckError::backend(shape_error()))
        }
        fn finish_rounds(&mut self, _: F128) -> Result<(), SumcheckError<F128>> {
            Err(SumcheckError::backend(shape_error()))
        }
    }

    impl HostedProver for TestMember {
        fn device_spec(&self) -> Option<HostedDeviceSpec<'_>> {
            Some(match &self.spec {
                ResidentSpec::Cycle(spec) => HostedDeviceSpec::ResidentBigintCycle(*spec),
                ResidentSpec::Port {
                    family_id,
                    rounds,
                    r_link,
                    reg_alphas,
                    output_slots,
                } => HostedDeviceSpec::ResidentPortLink(ResidentPortLinkSpec {
                    family_id: *family_id,
                    rounds: *rounds,
                    r_link,
                    reg_alphas,
                    output_slots: *output_slots,
                }),
            })
        }
        fn degrees(&self) -> &[usize] {
            &self.degrees
        }
        fn input_claim(&self) -> F128 {
            F128::zero()
        }
        fn output_claims(&self) -> Result<Vec<F128>, SumcheckError<F128>> {
            Err(SumcheckError::backend(shape_error()))
        }
    }

    let config = Configuration::RV64I.with(Addon::Xbigint);
    let (statement, pp, witness) =
        program_fixture_under(Program::CountingLoop, 6, ProgramMode::Committed, config);
    let mut counts = [0u64; BIGINT_CLASSES];
    counts[0] = 2;
    let header = BigintHeader {
        counts,
        integer_counts: Default::default(),
    };
    let checked = CheckedInputs::of_statement(
        pp.verifier(),
        &statement,
        witness.trace_exponent()?,
        witness.layout().log_K_ram() as u8,
        witness.final_pc(),
    )?
    .with_key_bigint_counts(header)?;
    let log_t = checked.log_T();
    let families = checked.families();
    let port_links = checked.port_links();
    let class_link = &port_links.classes[0];
    let records = vec![PortLinkRecords::Resident {
        family_id: class_link.family,
        bridge: Arc::new(StubBridge),
    }];
    assert!(all_port_links_resident(port_links, &records));

    // Mixed occupied Keccak flag links alongside resident Xbigint class links must also admit.
    let mut mixed_links = port_links.clone();
    mixed_links.flags.push(FlagLink {
        family: 99,
        ports: Vec::new(),
        flavours: Vec::new(),
        record_bits: 1,
    });
    let mixed_records = vec![
        PortLinkRecords::Host(Vec::new()),
        PortLinkRecords::Resident {
            family_id: class_link.family,
            bridge: Arc::new(StubBridge),
        },
    ];
    assert!(all_port_links_resident(&mixed_links, &mixed_records));
    assert!(!all_port_links_resident(&mixed_links, &records));

    let mut shape = Shape::new(log_t as u32, 1, Vec::new());
    shape.router_cycles(
        checked.layout(),
        pp.bytecode(),
        families,
        &[
            HostedCyclesCapacity::resident(class_link.output_slots().len()),
            HostedCyclesCapacity::resident(BigintCycleValues::field_count(families)?),
        ],
    )?;
    let cycles = shape
        .router_layouts()
        .cycles
        .as_ref()
        .ok_or_else(shape_error)?;
    let members: Vec<Box<dyn HostedProver>> = vec![
        Box::new(TestMember {
            spec: ResidentSpec::Port {
                family_id: class_link.family,
                rounds: log_t,
                r_link: vec![F128::zero(); class_link.record_bits],
                reg_alphas: vec![F128::zero(); class_link.registers.len()],
                output_slots: class_link.output_slots().len(),
            },
            degrees: vec![CYCLE_DEGREE; log_t],
        }),
        Box::new(TestMember {
            spec: ResidentSpec::Cycle(ResidentBigintCycleSpec {
                log_t,
                ported_classes: 1,
                sends_scalar_cells: BigintCycleValues::sends_scalar_cells(families),
            }),
            degrees: vec![CYCLE_DEGREE; log_t],
        }),
    ];
    let admitted = cycles
        .hosted_programs(&members, None, None, log_t, None, families, port_links)?
        .ok_or_else(shape_error)?;
    assert_eq!(admitted.len(), 2);

    // Native degree 5 must be rejected for degree-2 resident members.
    let wrong_degree: Vec<Box<dyn HostedProver>> = vec![
        Box::new(TestMember {
            spec: ResidentSpec::Port {
                family_id: class_link.family,
                rounds: log_t,
                r_link: vec![F128::zero(); class_link.record_bits],
                reg_alphas: vec![F128::zero(); class_link.registers.len()],
                output_slots: class_link.output_slots().len(),
            },
            degrees: vec![DEGREE; log_t],
        }),
        Box::new(TestMember {
            spec: ResidentSpec::Cycle(ResidentBigintCycleSpec {
                log_t,
                ported_classes: 1,
                sends_scalar_cells: BigintCycleValues::sends_scalar_cells(families),
            }),
            degrees: vec![DEGREE; log_t],
        }),
    ];
    assert!(cycles
        .hosted_programs(&wrong_degree, None, None, log_t, None, families, port_links)
        .is_err());

    // Missing staged resident producer must fail closed (never CPU fallback).
    let backend = CudaBackend::emulated(&shape)?;
    let session = backend.session(&shape)?;
    assert!(CyclesLayout::prepare_hosted(&session, &admitted, None, None).is_err());

    // Malformed cycle descriptor (wrong ported_classes) fails closed.
    let bad_members: Vec<Box<dyn HostedProver>> = vec![
        Box::new(TestMember {
            spec: ResidentSpec::Port {
                family_id: class_link.family,
                rounds: log_t,
                r_link: vec![F128::zero(); class_link.record_bits],
                reg_alphas: vec![F128::zero(); class_link.registers.len()],
                output_slots: class_link.output_slots().len(),
            },
            degrees: vec![CYCLE_DEGREE; log_t],
        }),
        Box::new(TestMember {
            spec: ResidentSpec::Cycle(ResidentBigintCycleSpec {
                log_t,
                ported_classes: 2,
                sends_scalar_cells: BigintCycleValues::sends_scalar_cells(families),
            }),
            degrees: vec![CYCLE_DEGREE; log_t],
        }),
    ];
    assert!(cycles
        .hosted_programs(&bad_members, None, None, log_t, None, families, port_links)
        .is_err());
    Ok(())
}

#[cfg(all(feature = "test-utils", not(feature = "cuda")))]
impl CyclesLayout {
    pub(in crate::backend::router) fn check_link_lookups<S: BitsCommitmentScheme>(
        checked: &CheckedInputs<'_, S>,
        view: BinaryWitnessView<'_>,
        capacity: &[HostedCyclesCapacity],
        members: &[Box<dyn HostedProver>],
        terms: Option<CycleTermsSpec<'_>>,
        prepared: &PreparedRouterCycles,
    ) -> Result<(), Box<dyn Error>> {
        use crate::CudaBackend;

        let mut shape = Shape::new(checked.log_T() as u32, 1, Vec::new());
        shape.router_cycles(
            checked.layout(),
            view.bytecode(),
            checked.families(),
            capacity,
        )?;
        let layout = shape
            .router_layouts()
            .cycles
            .as_ref()
            .ok_or_else(shape_error)?;
        let programs = layout
            .hosted_programs(
                members,
                terms,
                None,
                checked.log_T(),
                None,
                checked.families(),
                checked.port_links(),
            )?
            .ok_or_else(shape_error)?;
        assert_eq!(
            !programs.is_empty(),
            checked.layout().configuration().m() || !checked.families().binary().is_empty()
        );
        let backend = CudaBackend::emulated(&shape)?;
        let session = backend.session(&shape)?;
        let hosted = CyclesLayout::prepare_hosted(&session, &programs, None, None)?;
        assert_eq!(hosted.len(), programs.len());
        assert_eq!(
            prepared.batch.output_claim_count(),
            layout.terminals.openings().len()
        );
        Ok(())
    }
}

// keep: (c) the GF image opens resident operands without relying on host replay or native binary link cells.
#[cfg(all(feature = "test-utils", not(feature = "cuda")))]
#[test]
fn resident_gf_image_computes_device_claim_without_host_replay() -> Result<(), Box<dyn Error>> {
    use std::cell::Cell;

    use crate::device::schedule::router_cycles::hosted::BinaryImageWeights;
    use crate::CudaBackend;
    use binary_jolt_arith::{Addon, Configuration, CycleFacts, TraceExponent};
    use binary_jolt_isa::DecodeMode;
    use binary_jolt_prover::backend::BinaryJoltBackend;
    use binary_jolt_prover::commitment::{BitsCommitmentProver, CommitExecution, PcsDispatchError};
    use binary_jolt_prover::optimized::source::SourcePreparation;
    use binary_jolt_prover::plane::BinaryJoltWitness;
    use binary_jolt_prover::prover::{
        prove_admitted_in, ProverPreprocessing, TraceCommit, TraceRows,
    };
    use binary_jolt_prover::state::{BinaryProofState, WithState};
    use binary_jolt_prover::test_programs::asm;
    use binary_jolt_trace::{preprocess_with_configuration, trace_adapt};
    use binary_jolt_verifier::admission::{descriptor::rows, Admission, DescriptorPolicy};
    use binary_jolt_verifier::hash_suite::HashSuite;
    use binary_jolt_verifier::points::{eq_index, WordLift};
    use binary_jolt_verifier::program::{MachineConfig, ProgramMode};
    use binary_jolt_verifier::statement::Statement;
    use binary_jolt_verifier::verifier::{verify, ByteAdmission, Single, VerifyRequest};
    use binary_jolt_verifier::whir::{params::ParameterSet, WhirBits};
    use common::{constants::RAM_START_ADDRESS, jolt_device::MemoryConfig};
    use tracer::emulator::elf_analyzer::test_elf::{build_elf64, StrtabOrder};

    let gf_word = |flavour: u8, rd: u8, rs1: u8, rs2: u8| -> u32 {
        0xc000_000b
            | (u32::from(rs2) << 20)
            | (u32::from(rs1) << 15)
            | (u32::from(flavour) << 12)
            | (u32::from(rd) << 7)
    };
    let words = vec![
        asm::addi(2, 0, 17),
        asm::addi(3, 0, 5),
        asm::addi(4, 0, 19),
        asm::addi(5, 0, 9),
        asm::addi(6, 0, -1),
        asm::addi(7, 0, 3),
        gf_word(0, 8, 2, 4),
        gf_word(1, 8, 2, 6),
        gf_word(2, 8, 4, 6),
        asm::addi(10, 9, 0),
        asm::jolt_success(),
    ];
    let config = Configuration::RV64I.with(Addon::Xgf128);
    let log_t = 6u8;
    let elf = build_elf64(&words, &[], StrtabOrder::GnuLd);
    let mem = MemoryConfig {
        max_input_size: 8,
        max_output_size: 8,
        max_trusted_advice_size: 0,
        max_untrusted_advice_size: 0,
        stack_size: 4096,
        heap_size: 0x4000,
        program_size: None,
    };
    let program = preprocess_with_configuration(&elf, mem, DecodeMode::Strict, config)?;
    let row = rows::fixture_for(config, 2, HashSuite::Sha3_256)?;
    let admission = Admission::admit(DescriptorPolicy::experimental(), &row.encode())?;
    let preprocessing = ProverPreprocessing::<WhirBits>::new_descriptor(
        program.bytecode,
        program.image,
        MachineConfig {
            program: ProgramMode::Committed,
            ..MachineConfig::default()
        },
        (),
        row.digest(),
        &admission,
        program.entry_pc,
    )?;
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
    )?;
    assert!(!output.device.panic);
    let final_pc = output.trace.final_pc();
    let stall = CycleFacts::stall(preprocessing.bytecode(), final_pc).ok_or_else(shape_error)?;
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
        TraceExponent::try_from(u64::from(log_t))?,
        log_k_ram,
        final_pc,
    )?;
    let witness = BinaryJoltWitness::from_facts_with_port_records(
        checked.layout().clone(),
        preprocessing.statics().bytecode.clone(),
        &output.trace.facts,
        preprocessing.initial_ram(&checked),
        &statement.device.memory_layout,
        &output.trace.ports,
        &output.trace.straddles,
        output.trace.precompile_records,
    )?;

    // Build resident expanded-trace words mirroring `ExpandedTrace` without touching `host_replay_trace`.
    let cycles = 1_usize << log_t;
    let mut resident_words = vec![vec![0_u64; cycles]; TraceLayout::inc_word() + 1];
    let mut resident_index = Vec::with_capacity(cycles);
    for (c, fact) in output.trace.facts.iter().enumerate() {
        resident_words[TraceLayout::rs1_value()][c] = fact.rs1_value;
        resident_words[TraceLayout::rs2_value()][c] = fact.rs2_value;
        resident_words[TraceLayout::rd_pre_value()][c] = fact.rd_pre_value;
        resident_words[TraceLayout::inc_word()][c] =
            (fact.rd_pre_value ^ fact.rd_post_value) ^ (fact.ram_pre_value ^ fact.ram_post_value);
        resident_index.push(fact.bytecode_index);
    }

    struct ResidentGfProbe<'a> {
        cpu: Cell<Option<RouterCycleValues>>,
        resident_words: &'a [Vec<u64>],
        resident_index: &'a [u32],
        verified: Cell<bool>,
    }

    impl ProvingBackend for ResidentGfProbe<'_> {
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
            CpuBackend.commit_trace(commit, rows, transcript, execution)
        }

        fn router_cycles_stream<S: BitsCommitmentScheme, T: PreparedTranscript, D: DigitWord>(
            &self,
            checked: &CheckedInputs<'_, S>,
            kernels: &mut CpuKernels<'_, D>,
            witness: LinkWitness<'_>,
            transcript: (&mut T, &mut VectorProver, &mut WireOutput),
            outer: &Outer,
            slots: &Slots,
        ) -> Result<(RouterCycleValues, Output), BinaryJoltProverError> {
            // Capture the reference values as the CPU emits the verified proof stream.
            let Some(cpu) = self.cpu.take() else {
                let result = CpuBackend
                    .router_cycles_stream(checked, kernels, witness, transcript, outer, slots)?;
                self.cpu.set(Some(result.0.clone()));
                return Ok(result);
            };
            assert!(cpu.advice.is_some());
            let view = witness.witness;
            kernels.apply_state(WithState(|state: &mut BinaryProofState<D>| {
                state.drop_host_replay_trace_for_test();
            }));
            assert!(!kernels.session().has_host_replay_trace());

            let (transcript, vectors, out) = transcript;
            let prepared = prepare_router_cycles_device(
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
            let mut shape = Shape::new(checked.log_T() as u32, 1, Vec::new());
            shape
                .router_cycles(checked.layout(), view.bytecode(), checked.families(), &[])
                .map_err(device)?;
            let layout = shape
                .router_layouts()
                .cycles
                .as_ref()
                .ok_or_else(|| device(shape_error()))?;
            let upstream = verify::from_upstream(checked, outer, slots)?;
            assert!(layout.binary);
            assert_eq!(
                upstream.batch.variant.sends_advice(),
                layout.terminals.advice
            );
            assert_eq!(
                prepared.batch.output_claim_count(),
                layout.terminals.openings().len()
            );

            let backend = CudaBackend::emulated(&shape)
                .map_err(|error| BinaryJoltProverError::Device(Box::new(error)))?;
            let session = backend
                .session(&shape)
                .map_err(|error| BinaryJoltProverError::Device(Box::new(error)))?;
            let hosted = CyclesLayout::prepare_hosted(&session, &[], None, None).map_err(device)?;
            assert!(hosted.is_empty());
            let (gf_calls, gf_pairs) = view
                .gf_calls()
                .zip(view.gf_pairs())
                .ok_or_else(|| device(shape_error()))?;
            let r_bit = slots.x.get(..6).ok_or_else(|| device(shape_error()))?;
            let weights = BinaryImageWeights {
                alpha: vec![
                    F128::one(),
                    F128::zero(),
                    F128::zero(),
                    F128::zero(),
                    F128::zero(),
                    F128::one(),
                    F128::zero(),
                    F128::zero(),
                ],
                r_link: slots.x[..2].to_vec(),
            };
            let program = HostedCyclesProgram::gf(
                checked.log_T(),
                view.bytecode().rows(),
                r_bit,
                &weights,
                gf_calls,
                gf_pairs,
            )
            .map_err(device)?;
            let computed = program
                .emulated_input_claim(self.resident_words, self.resident_index)
                .map_err(device)?;
            let lift = WordLift::new(r_bit).map_err(|_| device(shape_error()))?;
            let mut expected = F128::zero();
            for (rank, (&(cycle, flavour), pair)) in gf_calls.iter().zip(gf_pairs).enumerate() {
                let (column, hi) = if flavour == 2 {
                    (TraceLayout::rd_pre_value(), pair.rd_hi_pre)
                } else {
                    (TraceLayout::rs1_value(), pair.rs1_hi)
                };
                expected += eq_index(&weights.r_link, rank).map_err(|_| device(shape_error()))?
                    * lift.evaluate(self.resident_words[column][cycle] ^ hi);
            }
            assert_eq!(computed, expected);
            assert!(!kernels.session().has_host_replay_trace());
            self.verified.set(true);
            Err(device(shape_error()))
        }
    }

    let probe = ResidentGfProbe {
        cpu: Cell::new(None),
        resident_words: &resident_words,
        resident_index: &resident_index,
        verified: Cell::new(false),
    };
    let prove = || {
        prove_admitted_in(
            &preprocessing,
            &statement,
            &witness,
            None,
            &BinaryJoltBackend::optimized(),
            &probe,
            &ParameterSet::default(),
            SourcePreparation::Cpu,
            |_| {},
        )
    };
    let cpu_proof = prove()?;
    verify(VerifyRequest::bytes(
        preprocessing.verifier(),
        &statement,
        &cpu_proof,
        ByteAdmission::Execution,
        Single::default(),
    ))?;
    let result = prove();
    assert!(result.is_err());
    assert!(probe.verified.get());
    Ok(())
}
