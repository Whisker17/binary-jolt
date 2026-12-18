use super::CheckedInputs;
use crate::capability::{
    device_configuration_capability, strict_release_configuration_capability,
    strict_release_proof_capability, RELEASE_CONFIGURATION, STRICT_RELEASE_LADDER,
};
use crate::continuation_plan::{AdvisedCut, StrictReleaseStreamPlan};
use crate::device::schedule::router_slots::ResidentPrefixTables;
use crate::device::{ExpandCapacity, Rv64iPlanError, Shape, StrictReleaseCapacities};
use binary_jolt_arith::{
    integer::MOpcode, Addon, Configuration, CycleFacts, FamilyKind, TraceExponent,
};
use binary_jolt_isa::DecodeMode;
use binary_jolt_pcs::backend::CheckedCommitShape;
use binary_jolt_prover::backend::BinaryJoltBackend;
use binary_jolt_prover::optimized::source::SourcePreparation;
use binary_jolt_prover::plane::BinaryJoltWitness;
use binary_jolt_prover::prover::{
    admit_resident_statement, prove_with_untrusted_advice_in, CpuBackend, ProverPreprocessing,
    ResidentAdmissionSpec,
};
use binary_jolt_prover::test_programs::asm;
use binary_jolt_trace::trace_adapt;
use binary_jolt_verifier::admission::bounds::MAX_FRONTEND_MEMBERS;
use binary_jolt_verifier::admission::descriptor::rows;
use binary_jolt_verifier::admission::{Admission, DescriptorPolicy};
use binary_jolt_verifier::advice::AdviceRegion;
use binary_jolt_verifier::bitz::bigint::BigintHeader;
use binary_jolt_verifier::commitment::BitsGeometry;
use binary_jolt_verifier::grinding::RoundBatch;
use binary_jolt_verifier::proof::{self, LinkPresence};
use binary_jolt_verifier::statement::Statement;
use binary_jolt_verifier::whir::params::ParameterSet;
use binary_jolt_verifier::whir::WhirBits;
use binary_jolt_verifier::HashSuite;
use common::jolt_device::MemoryConfig;
use tracer::emulator::elf_analyzer::test_elf::{build_elf64, StrtabOrder};

fn release_mask63_fixture(
    suite: HashSuite,
    policy: DescriptorPolicy,
) -> (ProverPreprocessing<WhirBits>, Statement, u64, u8) {
    let row = rows::scoped_eth_block_for(RELEASE_CONFIGURATION, suite).unwrap();
    mask63_fixture(&Admission::admit(policy, &row.encode()).unwrap(), true)
}

fn mask63_fixture(
    admission: &Admission,
    continuations: bool,
) -> (ProverPreprocessing<WhirBits>, Statement, u64, u8) {
    let words = vec![asm::addi(10, 0, 7), asm::jolt_success()];
    let elf = build_elf64(&words, &[], StrtabOrder::GnuLd);
    let memory = MemoryConfig {
        max_input_size: 8,
        max_output_size: 8,
        max_trusted_advice_size: 0,
        max_untrusted_advice_size: 8,
        stack_size: 4096,
        heap_size: 0x4000,
        program_size: Some(4096),
    };
    let (pre, admitted) = ProverPreprocessing::<WhirBits>::new_advice_descriptor(
        &elf,
        memory,
        DecodeMode::Strict,
        (),
        continuations,
        RELEASE_CONFIGURATION,
        admission,
    )
    .unwrap();
    let entry_pc = admitted.image().entry_address;
    let out = trace_adapt(
        &elf,
        &[],
        &admitted.memory_config(),
        DecodeMode::Strict,
        pre.bytecode(),
        &pre.image(),
        entry_pc,
    )
    .unwrap();
    let statement = Statement {
        continuation: None,
        device: out.device,
    };
    (pre, statement, out.trace.final_pc(), out.trace.log_K_ram)
}

fn empty_bigint_header() -> BigintHeader {
    BigintHeader {
        integer_counts: [0; MOpcode::ALL.len()],
        counts: [0; 10],
    }
}

fn strict_shape_for(
    pre: &ProverPreprocessing<WhirBits>,
    checked: &CheckedInputs<'_, WhirBits>,
    require_release_policy: bool,
) -> Result<Shape, Rv64iPlanError> {
    let geometry = BitsGeometry {
        log_rows: checked.families().placement().log_rows(),
    };
    let commit =
        CheckedCommitShape::trace(geometry, ParameterSet::default(), checked.trace_opening())
            .unwrap()
            .with_hash_suite(pre.hash_suite());
    let capacity = ExpandCapacity::for_descriptor(checked.families(), pre.bytecode().rows().len());
    let capacities = StrictReleaseCapacities::from_checked(checked)?;
    Shape::strict_release(
        pre,
        checked,
        &commit,
        capacity,
        64,
        capacities,
        require_release_policy,
    )
}

// keep: (a) the strict release policy admits the mask ladder and rejects unsupported masks
#[test]
fn strict_release_ladder_and_policy_gates() {
    assert_eq!(STRICT_RELEASE_LADDER, [17, 19, 51, 63]);
    assert_eq!(
        RELEASE_CONFIGURATION,
        Configuration::ALL_ON.with(Addon::Xbigint)
    );
    for mask in [0_u16, 1, 4, 5, 17, 19, 51, 63] {
        let cfg = Configuration::from_mask(mask).unwrap();
        assert_eq!(strict_release_configuration_capability(cfg), Ok(()));
    }
    for unsupported in [2_u16, 8, 32] {
        let cfg = Configuration::from_mask(unsupported).unwrap();
        assert!(strict_release_configuration_capability(cfg).is_err());
    }
    assert!(device_configuration_capability(RELEASE_CONFIGURATION).is_err());

    for suite in HashSuite::ALL {
        let (pre, statement, final_pc, log_ram) =
            release_mask63_fixture(suite, DescriptorPolicy::release());
        let checked = admit_resident_statement(
            &pre,
            ResidentAdmissionSpec {
                statement: &statement,
                log_T: TraceExponent::literal::<8>(),
                log_K_ram: log_ram,
                exponents: &[0; 8],
                final_pc,
                integer_counts: None,
                bigint_header: Some(empty_bigint_header()),
                require_release_policy: true,
            },
        )
        .unwrap();
        let chains = checked.chains().unwrap();
        assert_eq!(
            strict_release_proof_capability(&checked, chains, true),
            Ok(())
        );
        let shape = strict_shape_for(&pre, &checked, true).unwrap();
        assert!(shape.is_strict_release());
        assert!(shape.requires_device());
    }

    let (pre_rel, stmt_rel, final_pc, _) =
        release_mask63_fixture(HashSuite::Sha3_256, DescriptorPolicy::release());
    for bad_ram in [27_u8, 28] {
        let refused = CheckedInputs::of_header(
            pre_rel.verifier(),
            &stmt_rel,
            TraceExponent::literal::<8>(),
            bad_ram,
            &[0; 8],
            final_pc,
        );
        assert!(refused.is_err());
    }

    let (pre_exp, stmt_exp, final_pc_exp, log_ram_exp) =
        release_mask63_fixture(HashSuite::Sha3_256, DescriptorPolicy::experimental());
    let exp_spec = ResidentAdmissionSpec {
        statement: &stmt_exp,
        log_T: TraceExponent::literal::<8>(),
        log_K_ram: log_ram_exp,
        exponents: &[0; 8],
        final_pc: final_pc_exp,
        integer_counts: None,
        bigint_header: Some(empty_bigint_header()),
        require_release_policy: true,
    };
    assert!(admit_resident_statement(&pre_exp, exp_spec).is_err());
}

// keep: (d) mask-63 five-class panels pass in both hash suites while synthetic over-limit cuts refuse with ProofDecodeError::Dimensions
#[test]
fn strict_release_mask63_panels_and_member_bounds() {
    use binary_jolt_verifier::error::{BinaryJoltVerifierError, ProofDecodeError};
    use binary_jolt_verifier::hosting::Hosting;

    let exponents = [1, 10, 10, 0, 1, 0, 1, 1];
    for suite in HashSuite::ALL {
        let (pre, statement, final_pc, log_ram) =
            release_mask63_fixture(suite, DescriptorPolicy::release());
        for (panel, expected_bytecode) in [(0..5, 73_usize), (5..10, 73), (0..10, 108)] {
            let header = BigintHeader {
                integer_counts: MOpcode::ALL.map(|op| u64::from(op == MOpcode::MUL)),
                counts: std::array::from_fn(|i| u64::from(panel.contains(&i))),
            };
            let checked = admit_resident_statement(
                &pre,
                ResidentAdmissionSpec {
                    statement: &statement,
                    log_T: TraceExponent::literal::<12>(),
                    log_K_ram: log_ram,
                    exponents: &exponents,
                    final_pc,
                    integer_counts: None,
                    bigint_header: Some(header),
                    require_release_policy: true,
                },
            )
            .unwrap();
            let hosting = checked.hosting().unwrap();
            assert_eq!(
                hosting.members(RoundBatch::Bytecode).count(),
                expected_bytecode
            );
            let members = proof::check_frontend(&checked, &hosting).unwrap();
            assert!(members <= MAX_FRONTEND_MEMBERS);
            let shape = strict_shape_for(&pre, &checked, true).unwrap();
            assert!(shape.is_strict_release() && shape.requires_device());
            if panel == (0..5) {
                let advice = AdviceRegion::new(&statement.device.memory_layout, 8).unwrap();
                let cut = AdvisedCut::new(checked.families(), None).unwrap();
                let stream_plan = StrictReleaseStreamPlan::new(12, &pre, advice, &[cut]).unwrap();
                assert!(
                    stream_plan.shape().is_strict_release()
                        && stream_plan.shape().requires_device()
                );
                assert!(stream_plan.arena_bytes > 0);
            }
            if panel == (0..10) {
                let over_cap = Hosting::from_integer_schedule(
                    &[(RoundBatch::Bytecode, &[2_usize][..]); MAX_FRONTEND_MEMBERS],
                    &[],
                );
                let over_limit = proof::check_frontend(&checked, &over_cap);
                assert!(matches!(
                    over_limit,
                    Err(BinaryJoltVerifierError::ProofDecode(
                        ProofDecodeError::Dimensions
                    ))
                ));
            }
        }
    }
}

// keep: (b) mask-63 slot schedules must match the queued M, X, Keccak and straddle gathers exactly.
#[test]
fn strict_release_mask63_resident_prefix() {
    use crate::device::family_prefix_shares;

    let (pre, statement, final_pc, log_ram) =
        release_mask63_fixture(HashSuite::Sha3_256, DescriptorPolicy::release());
    let advice = AdviceRegion::new(&statement.device.memory_layout, 8).unwrap();
    for (m, x, exponents, extra_members, shares) in [
        (true, false, [0; 8], 0, 0),
        (false, true, [0; 8], 4, 2),
        (true, true, [0; 8], 4, 2),
        (false, false, [0, 0, 0, 0, 0, 0, 1, 1], 4, 1),
        (true, false, [0, 0, 0, 0, 0, 0, 1, 1], 4, 1),
        (false, true, [0, 0, 0, 0, 0, 0, 1, 1], 8, 2),
        (true, true, [0, 0, 0, 0, 0, 0, 1, 1], 8, 2),
        (true, true, [1, 10, 10, 0, 1, 0, 1, 1], 10, 4),
    ] {
        let mut header = empty_bigint_header();
        header.integer_counts = MOpcode::ALL.map(|op| u64::from(m && op == MOpcode::MUL));
        header.counts[0] = u64::from(x);
        let checked = admit_resident_statement(
            &pre,
            ResidentAdmissionSpec {
                statement: &statement,
                log_T: TraceExponent::literal::<12>(),
                log_K_ram: log_ram,
                exponents: &exponents,
                final_pc,
                integer_counts: None,
                bigint_header: Some(header),
                require_release_policy: true,
            },
        )
        .unwrap();
        let families = checked.families();
        assert_eq!(family_prefix_shares(families), shares);
        let cut = AdvisedCut::new(families, None).unwrap();
        let plan = StrictReleaseStreamPlan::new(12, &pre, advice, &[cut]).unwrap();
        let products = plan.shape().outer_products_for(families);
        assert_eq!(products.is_some(), !families.binary().is_empty());
        if let Some(products) = products {
            assert!(!products.accepts(&[]));
        }
        let slots = plan
            .shape()
            .router_layouts_for(families)
            .slots
            .as_ref()
            .unwrap();
        let binary: usize = families
            .binary()
            .iter()
            .map(|entry| {
                let family = FamilyKind::from_code(entry.kind).unwrap();
                binary_jolt_verifier::bitz::bridge::gf::sources(family).len()
            })
            .sum();
        let members =
            checked.prepared_integer().unwrap().record_draws() - 1 + extra_members + binary;
        let job = slots.select_resident(members, shares).unwrap();
        assert_eq!(job.schedule().batch_claim().unwrap().coefficients.len, 2);
        assert!(job.accepts_resident_prefix(members, shares));
        assert!(!job.accepts_resident_prefix(members + 1, shares));
        assert!(!job.accepts_resident_prefix(members, shares + 1));
        let capacity = StrictReleaseCapacities::from_checked(&checked).unwrap();
        assert!(capacity.reduce_family.is_some());
        let has_straddles = exponents[6] != 0 || exponents[7] != 0;
        if x {
            let ports = plan.shape().bigint_ports_for(families).unwrap();
            assert_eq!(
                ports.prefix_fields_cap,
                ResidentPrefixTables::gather_fields(members, shares, capacity.prefix_pairs)
                    .unwrap()
            );
            let links = checked.port_links();
            let gather_index = links.flags.len() + links.classes.len();
            let gather = capacity.hosted_cycles[gather_index];
            assert!(gather.resident_wire_fields > 0);
            assert_eq!(gather.wire_fields > 0, m || binary != 0 || has_straddles);
        } else if has_straddles {
            let gather = capacity.hosted_cycles[0];
            assert_eq!(gather.resident_wire_fields, 0);
            assert!(gather.wire_fields >= 2);
        }
    }
}

// keep: (e) strict release front enforces shared ticks, positive device completions, generation poisoning, and zero CPU fallback
#[cfg(not(feature = "cuda"))]
#[test]
fn strict_release_resident_front_close_and_fail_closed() {
    use super::{
        BinaryJoltProverError, ComposeHandoff, FoldedWhirError, MainOpenReceipt, OutcomeViews,
        ResidentTraceLease, StrictReleaseClose,
    };
    use crate::backend::bitz::{BridgeExit, RegistrationReceipt};
    use crate::backend::front::setup::{
        ByteRange, EventId, GatherSlot, NativeAndTicks, PortGeometrySlot, ProviderSlot, RawLease,
        ReceiptId, RegisteredRam, RegisteredX, TensorSlot, ZHistoryExpectation,
    };
    use crate::device::whir::ClaimedRows;
    use crate::{CapabilityMiss, CudaBackend};
    use binary_jolt_prover::prover::ProvingBackend;
    use jolt_field::F128;
    use std::marker::PhantomData;

    const BINARY_EXPONENTS: [u8; 8] = [1, 10, 10, 0, 1, 0, 1, 1];
    const PROVABLE_EXPONENTS: [u8; 8] = [0, 10, 10, 0, 0, 0, 1, 1];

    let (pre, statement, final_pc, log_ram) =
        release_mask63_fixture(HashSuite::Sha3_256, DescriptorPolicy::release());
    // Five-class panel with M + Short/Sponge Keccak exercises shared ticks and reduce_family.
    let header = BigintHeader {
        integer_counts: MOpcode::ALL.map(|op| u64::from(op == MOpcode::MUL)),
        counts: std::array::from_fn(|i| u64::from(i < 5)),
    };
    let admit = |exponents: &'static [u8; 8]| {
        admit_resident_statement(
            &pre,
            ResidentAdmissionSpec {
                statement: &statement,
                log_T: TraceExponent::literal::<12>(),
                log_K_ram: log_ram,
                exponents,
                final_pc,
                integer_counts: None,
                bigint_header: Some(header),
                require_release_policy: true,
            },
        )
        .unwrap()
    };

    let binary = admit(&BINARY_EXPONENTS);
    assert_ne!(binary.families().binary(), []);
    let binary_shape = strict_shape_for(&pre, &binary, true).unwrap();
    let binary_backend = CudaBackend::emulated(&binary_shape).unwrap();
    let binary_session = binary_backend.session(&binary_shape).unwrap();
    let mut staged = false;
    let refused = binary_session.register_resident_ingress(&binary, 1, 7, || {
        staged = true;
        Ok(())
    });
    let expected_refusal = CapabilityMiss::Configuration {
        configuration: RELEASE_CONFIGURATION,
    };
    assert!(matches!(
        refused,
        Err(BinaryJoltProverError::Device(err))
            if err.downcast_ref::<CapabilityMiss>() == Some(&expected_refusal)
    ));
    assert!(!staged);

    let checked = admit(&PROVABLE_EXPONENTS);
    assert_eq!(checked.families().binary(), []);
    assert!(checked
        .families()
        .straddle_records()
        .iter()
        .all(Option::is_some));
    assert!(checked.chains().unwrap().has_shared_ticks());
    let shape = strict_shape_for(&pre, &checked, true).unwrap();
    let backend = CudaBackend::emulated(&shape).unwrap();
    let session = backend.session(&shape).unwrap();

    assert!(backend.check_configuration(RELEASE_CONFIGURATION).is_err());
    assert!(session.check_configuration(RELEASE_CONFIGURATION).is_ok());
    assert!(session.check_configuration(Configuration::RV64I).is_err());
    assert!(session.check_program(pre.bytecode()).is_ok());

    assert!(session.allow_host("spartan.outer").is_err());
    assert!(session.allow_host("reduce.cycles").is_err());

    let rows = 1_usize << checked.families().placement().log_rows();
    let plan = checked.bigint_plan().unwrap();

    let noop = session.register_resident_ingress(&checked, 1, 7, || Ok(()));
    let expected_noop = CapabilityMiss::Stage { stage: "ingress" };
    assert!(matches!(
        noop,
        Err(BinaryJoltProverError::Device(err))
            if err.downcast_ref::<CapabilityMiss>() == Some(&expected_noop)
    ));

    // Generation 1: missing completions fail closed and poison the generation.
    let enrolled1 = session
        .register_resident_ingress(&checked, 1, 7, || {
            crate::device::telemetry::copied(1, rows * 32);
            Ok(())
        })
        .unwrap();
    let claimed1 = ClaimedRows::claim(session.context().whir_workspace(), rows).unwrap();
    let lease1 = ResidentTraceLease::new(
        session.context(),
        &enrolled1,
        claimed1,
        1,
        7,
        enrolled1.owner_id,
        Vec::new(),
    )
    .unwrap();
    let handle1 = lease1.into_handle();
    let run1 = session
        .prove_strict_release_front(&checked, &handle1)
        .unwrap();
    assert!(run1
        .validate_front_with_chains(Some(plan), None, true)
        .is_ok());
    assert!(run1
        .validate_front_with_chains(Some(plan), None, false)
        .is_err());
    assert_eq!(
        session.verify_strict_release_completions(),
        Err(CapabilityMiss::Stage {
            stage: "release.completions",
        })
    );
    let poisoned = session.prove_strict_release_front(&checked, &handle1);
    assert!(matches!(
        poisoned,
        Err(BinaryJoltProverError::Device(err))
            if err.downcast_ref::<FoldedWhirError>() == Some(&FoldedWhirError::Binding)
    ));
    let poisoned_ingress = session.register_resident_ingress(&checked, 1, 7, || Ok(()));
    assert!(matches!(
        poisoned_ingress,
        Err(BinaryJoltProverError::Device(err))
            if err.downcast_ref::<FoldedWhirError>() == Some(&FoldedWhirError::Binding)
    ));
    drop(handle1);

    // Generation 2: full positive device completions pass strict close and mark published.
    let enrolled2 = session
        .register_resident_ingress(&checked, 2, 11, || {
            crate::device::telemetry::copied(1, rows * 32);
            Ok(())
        })
        .unwrap();
    let claimed2 = ClaimedRows::claim(session.context().whir_workspace(), rows).unwrap();
    let lease2 = ResidentTraceLease::new(
        session.context(),
        &enrolled2,
        claimed2,
        2,
        11,
        enrolled2.owner_id,
        Vec::new(),
    )
    .unwrap();
    let handle2 = lease2.into_handle();
    let run2 = session
        .prove_strict_release_front(&checked, &handle2)
        .unwrap();
    // A front ticket alone does not prove that the device ran the front or shared ticks.
    let before_work = session.strict_release_completions();
    assert_eq!(before_work.front, 0);
    assert_eq!(before_work.shared_ticks, 0);
    assert_eq!(before_work.whir_open, 0);
    assert!(session.has_active_strict_release_joint_plan());
    // The main and auxiliary WHIR openings require separate receipts.
    session.note_whir_aux_open_completion();
    let after_aux = session.strict_release_completions();
    assert_eq!(after_aux.whir_aux_open, 1);
    assert_eq!(after_aux.whir_open, 0);
    let ticket2 = run2.into_resident_ticket().ok().unwrap();
    let key2 = ticket2.key();
    let ready2 = EventId(11);
    let mk_bridge_lease = |region: &'static str, slot: u64| RawLease {
        region,
        offset: slot * 256,
        len: 256,
        ready: ready2,
        last_reader: ready2,
    };
    let reg2 = RegistrationReceipt::new(2);
    let keccak2 = NativeAndTicks {
        key: key2,
        native_range: ByteRange {
            offset: 192,
            len: 64,
        },
        ticks_range: ByteRange {
            offset: 256,
            len: 64,
        },
        pending_split_consumed: true,
        providers: Vec::new(),
        completion: ReceiptId {
            id: 1,
            generation: 2,
        },
        _arena: PhantomData,
    };
    let bridge2 = RegisteredX {
        key: key2,
        placement: key2.placement,
        gathers: mk_bridge_lease("x.gathers", 9)
            .bind::<GatherSlot>(key2, &session.release_arena)
            .unwrap(),
        coefficients: mk_bridge_lease("x.coeffs", 10)
            .bind::<F128>(key2, &session.release_arena)
            .unwrap(),
        tensors: mk_bridge_lease("x.tensors", 11)
            .bind::<TensorSlot>(key2, &session.release_arena)
            .unwrap(),
        completion: ReceiptId {
            id: 2,
            generation: 2,
        },
    };
    let ram2 = RegisteredRam {
        key: key2,
        gathers: [
            mk_bridge_lease("k.ram.g0", 12)
                .bind::<GatherSlot>(key2, &session.release_arena)
                .unwrap(),
            mk_bridge_lease("k.ram.g1", 13)
                .bind::<GatherSlot>(key2, &session.release_arena)
                .unwrap(),
        ],
        geometry: mk_bridge_lease("k.ram.geom", 14)
            .bind::<PortGeometrySlot>(key2, &session.release_arena)
            .unwrap(),
        providers: mk_bridge_lease("k.ram.prov", 15)
            .bind::<ProviderSlot>(key2, &session.release_arena)
            .unwrap(),
        bigint_ported: 5,
        trace: 1_u64 << checked.log_T(),
        claims: mk_bridge_lease("k.ram.claims", 16)
            .bind::<TensorSlot>(key2, &session.release_arena)
            .unwrap(),
        receipt: ReceiptId {
            id: 3,
            generation: 2,
        },
    };
    session.note_front_completion();
    session
        .release_completions
        .lock()
        .unwrap()
        .record_shared_ticks(2, 12);
    session.note_bridge_registered();
    session.note_whir_commit_completion();
    session.note_reduce_family_completion();
    session.note_whir_main_open_completion();
    let ranges = session
        .close_strict_release(StrictReleaseClose {
            ticket: ticket2,
            plan: Some(plan),
            aux_source: None,
            handoff: ComposeHandoff {
                bridge: Some((bridge2, reg2)),
                keccak: Some(keccak2),
                ram: Some((ram2, BridgeExit::Registered(reg2))),
                z_history: Some(ZHistoryExpectation {
                    trace_len: 1_u64 << checked.log_T(),
                    providers: Vec::new(),
                }),
                vector_delta: 0,
                shared_ticks: true,
                registration_scheduled: true,
            },
            outcomes: OutcomeViews {
                prologue_members: 0,
                sparse: Vec::new(),
                auxiliary: Vec::new(),
                outer_receipt: ReceiptId {
                    id: 4,
                    generation: 2,
                },
                decoder_consumed: true,
                records_consumed: true,
            },
            main_open: MainOpenReceipt {
                key: key2,
                receipt: ReceiptId {
                    id: 5,
                    generation: 2,
                },
                auxiliary_opening: None,
                auxiliary_proof_ranges: None,
                required_batches: vec!["front.resolved", "front.validated", "outer.finished"],
            },
        })
        .unwrap();
    assert!(ranges.is_some());
    let snap = session.strict_release_completions();
    assert_eq!(snap.generation, 2);
    assert_eq!(snap.front, 1);
    assert_eq!(snap.shared_ticks, 1);
    assert_eq!(snap.reduce_family, 1);
    assert_eq!(snap.whir_commit, 1);
    assert_eq!(snap.whir_open, 1);
    assert!(snap.published);
}

// keep: (a) strict streams must bind each occupied or empty cut independently
#[cfg(not(feature = "cuda"))]
#[test]
fn strict_release_multicut_differing_descriptors_both_suites() {
    use crate::{CapabilityMiss, CudaBackend};
    use binary_jolt_verifier::error::{BinaryJoltVerifierError, ProofDecodeError};
    use binary_jolt_verifier::hosting::Hosting;
    use std::ops::Range;

    const OCCUPIED_EXPONENTS: [u8; 8] = [1, 10, 10, 0, 1, 0, 1, 1];
    const EMPTY_EXPONENTS: [u8; 8] = [0; 8];
    for suite in HashSuite::ALL {
        let (pre, statement, final_pc, log_ram) =
            release_mask63_fixture(suite, DescriptorPolicy::release());
        let admit_panel = |panel: Range<usize>, with_m: bool, exponents: &'static [u8; 8]| {
            let header = BigintHeader {
                integer_counts: MOpcode::ALL.map(|op| u64::from(with_m && op == MOpcode::MUL)),
                counts: std::array::from_fn(|i| u64::from(panel.contains(&i))),
            };
            admit_resident_statement(
                &pre,
                ResidentAdmissionSpec {
                    statement: &statement,
                    log_T: TraceExponent::literal::<12>(),
                    log_K_ram: log_ram,
                    exponents,
                    final_pc,
                    integer_counts: None,
                    bigint_header: Some(header),
                    require_release_policy: true,
                },
            )
            .unwrap()
        };

        let c0 = admit_panel(0..5, true, &OCCUPIED_EXPONENTS);
        let c1 = admit_panel(5..10, true, &OCCUPIED_EXPONENTS);
        let c2 = admit_panel(0..0, false, &EMPTY_EXPONENTS);
        let undeclared = admit_panel(2..7, true, &OCCUPIED_EXPONENTS);
        assert_ne!(c0.families(), c1.families());
        assert_ne!(c0.families(), c2.families());
        assert!(c0.chains().unwrap().has_shared_ticks());
        assert!(c1.chains().unwrap().has_shared_ticks());
        assert!(!c2.chains().unwrap().has_shared_ticks());

        let advice = AdviceRegion::new(&statement.device.memory_layout, 8).unwrap();
        let cuts = [
            AdvisedCut::new(c0.families(), Some(5)).unwrap(),
            AdvisedCut::new(c1.families(), Some(5)).unwrap(),
            AdvisedCut::new(c2.families(), None).unwrap(),
        ];
        let plan = StrictReleaseStreamPlan::new(12, &pre, advice, &cuts).unwrap();
        let shape = plan.shape();
        assert!(shape.is_strict_release() && shape.requires_device());

        assert_eq!(shape.check_strict_release_binding(&c0), Ok(()));
        assert_eq!(shape.check_strict_release_binding(&c1), Ok(()));
        assert_eq!(shape.check_strict_release_binding(&c2), Ok(()));
        assert_eq!(
            shape.check_strict_release_binding(&undeclared),
            Err(CapabilityMiss::Continuation)
        );
        let e0 = shape
            .strict_release_expectations_for(Some(c0.families()))
            .unwrap();
        let e1 = shape
            .strict_release_expectations_for(Some(c1.families()))
            .unwrap();
        let e2 = shape
            .strict_release_expectations_for(Some(c2.families()))
            .unwrap();
        assert!(e0.has_arithmetic && e0.has_shared_ticks && e0.has_reduce_family);
        assert!(e1.has_arithmetic && e1.has_shared_ticks && e1.has_reduce_family);
        assert!(!e2.has_arithmetic && !e2.has_shared_ticks && !e2.has_reduce_family);

        let b0 = shape.bitz_layouts_for(c0.families()).unwrap();
        let b1 = shape.bitz_layouts_for(c1.families()).unwrap();
        assert!(b0.is_placed() && b0.fault_slot().is_some());
        assert!(b1.is_placed() && b1.fault_slot().is_some());
        assert!(shape.bitz_layouts_for(c2.families()).is_none());

        assert!(shape.router_layouts_for(c0.families()).cycles.is_some());
        assert!(shape.router_layouts_for(c1.families()).cycles.is_some());
        assert!(shape
            .memory_layouts_for(c0.families())
            .covers_hosted_ports(&c0));
        assert!(shape
            .memory_layouts_for(c1.families())
            .covers_hosted_ports(&c1));

        let backend = CudaBackend::emulated(shape).unwrap();
        let session = plan.session(&backend).unwrap();
        assert!(session.allow_host("memory.bytecode").is_err());
        let generation = session
            .begin_strict_release_cut(c2.families().clone())
            .unwrap();
        assert_eq!(generation, 1);
        // Even an empty cut requires the main WHIR opening.
        session.note_whir_commit_completion();
        session.note_whir_aux_open_completion();
        assert_eq!(session.strict_release_completions().whir_open, 0);
        session.note_whir_main_open_completion();
        let published = session.verify_strict_release_completions().unwrap();
        assert!(published.published && published.whir_commit == 1 && published.whir_open == 1);

        let over_cap = Hosting::from_integer_schedule(
            &[(RoundBatch::Bytecode, &[2_usize][..]); MAX_FRONTEND_MEMBERS],
            &[],
        );
        assert!(matches!(
            proof::check_frontend(&c0, &over_cap),
            Err(BinaryJoltVerifierError::ProofDecode(
                ProofDecodeError::Dimensions
            ))
        ));
    }
}

fn build_mask63_elf(include_gf: bool, read_gf_hi: bool, include_sponge: bool) -> Vec<u8> {
    use binary_jolt_isa::{BigintFlavour, KeccakCall};

    let mut words = vec![asm::auipc(10, 2), asm::addi(5, 0, 7), asm::addi(6, 0, 11)];
    for lane in 0..8 {
        words.push(asm::sd(10, 5, lane * 8));
    }
    // Integer M (`MUL x7, x5, x6`) and Zbc (`CLMUL x8, x5, x6`).
    words.push(0x0262_83b3);
    words.push(0x0a62_9433);
    // Unaligned straddle store + load at offset +3 (scratch buffer x10 + 192).
    words.push(asm::addi(9, 10, 192));
    words.push(asm::sd(9, 7, 3));
    words.push(asm::ld(13, 9, 3));
    if include_gf {
        // Xgf128 reads x2:x3 and x4:x5 and overwrites x8:x9 after the crossing.
        words.extend([
            asm::addi(2, 0, 7),
            asm::addi(3, 0, 11),
            asm::addi(4, 0, 11),
            (0x60 << 25) | (4 << 20) | (2 << 15) | (8 << 7) | 0x0b,
        ]);
        if read_gf_hi {
            words.push(asm::addi(14, 9, 1));
            words.push(asm::addi(15, 9, 2));
        }
    }
    // Xbigint 256-bit MULMOD uses x10 and x11 as inputs and x12 as output.
    words.push(asm::addi(11, 10, 64));
    words.push(asm::addi(12, 10, 128));
    for lane in 0..4 {
        words.push(asm::sd(11, 6, lane * 8));
    }
    words.push(BigintFlavour::from_slot(0, false).unwrap().word());
    words.push(KeccakCall::Sha3_256_64.word());
    if include_sponge {
        words.push(KeccakCall::KeccakF.word());
    }
    words.push(asm::jolt_success());
    build_elf64(&words, &[], StrtabOrder::GnuLd)
}

fn build_mask63_occupied_elf_words(include_sponge: bool) -> Vec<u8> {
    build_mask63_elf(true, false, include_sponge)
}

fn build_mask63_occupied_elf() -> Vec<u8> {
    build_mask63_occupied_elf_words(false)
}

#[cfg(feature = "cuda")]
fn crossings(words: &mut Vec<u32>) {
    // Interleaved classes, five ranks and nonzero deltas in both words.
    for offset in [199, 195, 199, 195, 199] {
        words.push(asm::addi(7, 7, -17));
        words.push(asm::sd(10, 7, offset));
        words.push(asm::ld(13, 10, offset));
    }
}

#[cfg(feature = "cuda")]
fn build_mask63_multi_provider_elf(with_crossings: bool, mul_blocks: i32) -> Vec<u8> {
    use binary_jolt_isa::{BigintFlavour, KeccakCall};

    let mut words = vec![asm::auipc(10, 2), asm::addi(5, 0, 7), asm::addi(6, 0, 11)];
    for lane in 0..8 {
        words.push(asm::sd(10, 5, lane * 8));
    }
    if mul_blocks > 0 {
        const UNROLL: i32 = 32;
        words.push(asm::addi(13, 0, mul_blocks));
        words.extend(std::iter::repeat_n(0x0262_83b3, UNROLL as usize));
        words.push(asm::addi(13, 13, -1));
        words.push(asm::bne(13, 0, -4 * (UNROLL + 1)));
    } else {
        words.push(0x0262_83b3); // MUL x7, x5, x6
    }
    if with_crossings {
        crossings(&mut words);
    }
    words.push(asm::addi(11, 10, 64));
    words.push(asm::addi(12, 10, 128));
    for lane in 0..4 {
        words.push(asm::sd(11, 6, lane * 8));
    }
    words.push(BigintFlavour::from_slot(0, false).unwrap().word());
    words.push(KeccakCall::Sha3_256_64.word());
    words.push(asm::jolt_success());
    build_elf64(&words, &[], StrtabOrder::GnuLd)
}

#[cfg(not(feature = "cuda"))]
mod advice;
#[cfg(not(feature = "cuda"))]
mod advised;
#[cfg(not(feature = "cuda"))]
mod audit;

struct Occupied {
    pre: ProverPreprocessing<WhirBits>,
    statement: Statement,
    witness: BinaryJoltWitness,
    #[cfg(not(feature = "cuda"))]
    facts: Vec<CycleFacts>,
    cpu_proof: Vec<u8>,
    plan: StrictReleaseStreamPlan,
}

enum Occupancy {
    Binary,
    #[cfg(feature = "cuda")]
    Providers,
    #[cfg(feature = "cuda")]
    Crossings,
    #[cfg(feature = "cuda")]
    Mixed,
}

fn occupied(suite: HashSuite) -> Occupied {
    occupied_with_elf(suite, build_mask63_occupied_elf())
}

fn occupied_with_elf(suite: HashSuite, elf: Vec<u8>) -> Occupied {
    occupied_from_elf(elf, suite, Occupancy::Binary)
}

fn occupied_from_elf(elf: Vec<u8>, suite: HashSuite, occupancy: Occupancy) -> Occupied {
    let (binary, straddles, providers) = match occupancy {
        Occupancy::Binary => (true, true, true),
        #[cfg(feature = "cuda")]
        Occupancy::Providers => (false, false, true),
        #[cfg(feature = "cuda")]
        Occupancy::Crossings => (false, true, false),
        #[cfg(feature = "cuda")]
        Occupancy::Mixed => (false, true, true),
    };
    let advice_bytes = [0u8; 8];
    let memory = MemoryConfig {
        max_input_size: 8,
        max_output_size: 8,
        max_trusted_advice_size: 0,
        max_untrusted_advice_size: 8,
        stack_size: 4096,
        heap_size: 0x4000,
        program_size: Some(4096),
    };
    let row = rows::scoped_eth_block_for(RELEASE_CONFIGURATION, suite).unwrap();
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
    let entry_pc = admitted.image().entry_address;
    let mut out = trace_adapt(
        &elf,
        &[],
        &admitted.memory_config(),
        DecodeMode::Strict,
        pre.bytecode(),
        &pre.image(),
        entry_pc,
    )
    .unwrap();
    if binary {
        let records = out.trace.precompile_records.as_ref().unwrap();
        assert_eq!(records.gf.len(), 1);
        assert_eq!(records.carryless.len(), 1);
        assert_eq!(out.trace.gf_pairs.len(), 1);
        let pair = out.trace.gf_pairs[0];
        assert_eq!((pair.rs1_hi, pair.rs2_hi), (11, 7));
        assert_ne!(pair.rd_hi_pre, pair.rd_hi_post);
        assert!(out
            .trace
            .straddles
            .iter()
            .map(|s| s.words.xor_deltas.is_some())
            .eq([true, false]));
    }
    let stall = CycleFacts::stall(pre.bytecode(), out.trace.final_pc()).unwrap();
    out.trace
        .facts
        .resize(out.trace.facts.len().max(256), stall);
    let statement = Statement {
        continuation: None,
        device: out.device,
    };
    let log_t = out.trace.log_T();
    let base_checked = CheckedInputs::of_statement(
        &pre,
        &statement,
        TraceExponent::try_from(u64::from(log_t)).unwrap(),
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
        binary.then_some(out.trace.gf_pairs.as_slice()),
    )
    .unwrap();
    let cpu_proof = prove_with_untrusted_advice_in(
        &pre,
        &statement,
        &witness,
        &BinaryJoltBackend::optimized(),
        &CpuBackend,
        &advice_bytes,
        SourcePreparation::Cpu,
    )
    .unwrap();
    let checked = proof::inspect_checked(&cpu_proof, pre.verifier(), &statement).unwrap();
    if binary {
        assert!(LinkPresence::of_families(checked.families()).gf);
        for kind in [FamilyKind::GfMultiply, FamilyKind::CarrylessMultiply] {
            assert!(checked
                .families()
                .binary()
                .iter()
                .any(|record| record.kind == kind.code()));
        }
    } else {
        assert_eq!(checked.families().binary(), []);
        assert_eq!(out.trace.straddles.len(), if straddles { 10 } else { 0 });
    }
    for family in checked.families().straddle_records() {
        assert_eq!(family.is_some(), straddles);
    }
    assert_eq!(checked.families().has_bigint_records(), providers);
    assert_eq!(!checked.families().keccak_ports().is_empty(), providers);
    assert_eq!(checked.families().has_integer_records(), providers);
    if providers {
        assert!(checked.chains().unwrap().has_shared_ticks());
    }
    let advice = AdviceRegion::new(&statement.device.memory_layout, 8).unwrap();
    let cut = AdvisedCut::new(checked.families(), None).unwrap();
    let plan = StrictReleaseStreamPlan::new(log_t, &pre, advice, &[cut]).unwrap();
    let memory = plan.shape().memory_layouts_for(checked.families());
    assert_eq!(memory.has_pair_reads(), binary);
    assert_eq!(memory.has_pair_writes(), binary);
    assert!(memory.covers_hosted_ports(&checked));
    Occupied {
        pre,
        statement,
        witness,
        #[cfg(not(feature = "cuda"))]
        facts: out.trace.facts,
        cpu_proof,
        plan,
    }
}

// keep: (a) the advised mask-63 front must match CPU proof bytes and the transcript in both suites
#[cfg(not(feature = "cuda"))]
#[test]
fn strict_release_mask63_advised_end_to_end_both_suites() {
    for suite in HashSuite::ALL {
        advised::check(suite);
    }
}

// keep: (b) releasing resident bigint views after memory.bytecode frees staged_views leases even while the prover's promoted ResidentBigintSource stays alive through reduce.cycles
#[cfg(not(feature = "cuda"))]
#[test]
fn staged_bigint_views_release_while_promoted_source_is_held() {
    advised::check_staged_views_release_while_promoted_is_held();
}

// keep: (d) native CUDA mask-63 strict release matches CPU proof bytes across both Sha3_256 and Keccak256
#[cfg(feature = "cuda")]
#[test]
#[ignore = "requires CUDA"]
fn strict_release_mask63_cuda_matches_cpu_both_suites() {
    use crate::backend::MemoryWork;
    use crate::CudaBackend;
    use binary_jolt_verifier::verifier::{verify, VerifyRequest};

    let advice_bytes = [0u8; 8];
    for suite in HashSuite::ALL {
        let Occupied {
            pre,
            statement,
            witness,
            cpu_proof,
            plan,
        } = occupied(suite);
        let backend = CudaBackend::new(0, plan.shape()).unwrap();
        let session = plan.session(&backend).unwrap();
        assert!(session.stage_image(&pre));

        // Reuse the session to exercise port-view leases across cuts.
        for cuts in 1..=2 {
            let gpu_proof = prove_with_untrusted_advice_in(
                &pre,
                &statement,
                &witness,
                &BinaryJoltBackend::optimized(),
                &session,
                &advice_bytes,
                SourcePreparation::Cpu,
            )
            .unwrap();
            let snap = session.strict_release_completions();
            assert_eq!(snap.keccak_layers, 12);
            assert!(
                snap.published
                    && snap.front >= 1
                    && snap.shared_ticks >= 1
                    && snap.whir_commit >= 1
                    && snap.whir_open >= 1
            );
            assert_eq!(session.memory_fallbacks(), MemoryWork::default());
            assert_eq!(session.device_work().outer, cuts);
            assert_eq!(session.router_slots_work(), cuts);
            assert_eq!(session.router_cycles_work(), cuts);
            assert_eq!(
                session.memory_work(),
                MemoryWork {
                    read: cuts,
                    image: cuts,
                    value: cuts,
                    bytecode: cuts,
                }
            );
            assert_eq!(gpu_proof, cpu_proof);
            let _ = verify(VerifyRequest::required_bytes(
                pre.verifier(),
                &statement,
                &gpu_proof,
            ))
            .unwrap();
        }
    }
}

// keep: (d) multi-provider M + Xbigint + Keccak prefix matches CPU bytes and verifies on CUDA in both suites.
#[cfg(feature = "cuda")]
#[test]
#[ignore = "requires CUDA"]
fn strict_release_multi_provider_prefix_matches_cpu() {
    for suite in HashSuite::ALL {
        check_binary_empty(occupied_from_elf(
            build_mask63_multi_provider_elf(false, 0),
            suite,
            Occupancy::Providers,
        ));
    }
}

// keep: (b) placed M with no sparse members and an auxiliary oracle proves byte-equal on CUDA.
#[cfg(feature = "cuda")]
#[test]
#[ignore = "requires CUDA"]
fn strict_release_mul_only_auxiliary_matches_cpu() {
    for suite in HashSuite::ALL {
        // 256 * 32 = 8,192 MUL (2^21 bits) + 1 Secp256k1MulMod (1,281 bits) gives log_N = 22,
        // the smallest exponent where BitzVersion::XBIGINT requires an auxiliary WHIR oracle.
        let case = occupied_from_elf(
            build_mask63_multi_provider_elf(false, 256),
            suite,
            Occupancy::Providers,
        );
        let bitz = case
            .plan
            .shape()
            .bitz_layouts_for(&case.plan.cuts()[0])
            .unwrap();
        assert!(bitz.is_placed());
        assert!(bitz.sparse.is_empty());
        assert!(bitz.auxiliary_whir().is_some());
        check_binary_empty(case);
    }
}

// keep: (d) scalar-only and mixed strict cuts match CPU bytes on both suites across lease reuse.
#[cfg(feature = "cuda")]
#[test]
#[ignore = "requires CUDA"]
fn strict_release_straddle_ports_both_suites() {
    for suite in HashSuite::ALL {
        let mut words = vec![asm::auipc(10, 2), asm::addi(7, 0, 7)];
        crossings(&mut words);
        words.push(asm::jolt_success());
        check_binary_empty(occupied_from_elf(
            build_elf64(&words, &[], StrtabOrder::GnuLd),
            suite,
            Occupancy::Crossings,
        ));
        check_binary_empty(occupied_from_elf(
            build_mask63_multi_provider_elf(true, 0),
            suite,
            Occupancy::Mixed,
        ));
    }
}

#[cfg(feature = "cuda")]
fn check_binary_empty(case: Occupied) {
    use crate::backend::MemoryWork;
    use crate::CudaBackend;
    use binary_jolt_verifier::verifier::{verify, VerifyRequest};

    let Occupied {
        pre,
        statement,
        witness,
        cpu_proof,
        plan,
    } = case;
    let backend = CudaBackend::new(0, plan.shape()).unwrap();
    let session = plan.session(&backend).unwrap();
    assert!(session.stage_image(&pre));
    for cuts in 1..=2 {
        let gpu_proof = prove_with_untrusted_advice_in(
            &pre,
            &statement,
            &witness,
            &BinaryJoltBackend::optimized(),
            &session,
            &[0u8; 8],
            SourcePreparation::Cpu,
        )
        .unwrap();
        assert_eq!(session.router_slots_work(), cuts);
        assert_eq!(session.router_cycles_work(), cuts);
        assert_eq!(session.memory_fallbacks(), MemoryWork::default());
        assert_eq!(
            session.memory_work(),
            MemoryWork {
                read: cuts,
                image: cuts,
                value: cuts,
                bytecode: cuts,
            }
        );
        assert_eq!(gpu_proof, cpu_proof);
        let _ = verify(VerifyRequest::required_bytes(
            pre.verifier(),
            &statement,
            &gpu_proof,
        ))
        .unwrap();
    }
}

// keep: (b) both dispatches run Keccak from the one planned node allocation.
#[cfg(not(feature = "cuda"))]
#[test]
fn node_gkr_reuses_arena() {
    use crate::backend::bitz::shared::Kernels;
    use crate::device::HOST_ARENA_ALLOCATIONS;
    use crate::keccak_gkr::KeccakGkrBackend;
    use crate::{fits, CudaBackend};
    use binary_jolt_arith::{
        family::capacity::{RecordEntries, RecordEntry, RecordType},
        keccak::KeccakPartition,
    };
    use jolt_field::F128;
    let admission =
        Admission::admit(DescriptorPolicy::release(), &rows::node().unwrap().encode()).unwrap();
    let (pre, statement, final_pc, ram) = mask63_fixture(&admission, false);
    let records = RecordEntries::new([
        RecordEntry::new(RecordType::Keccak(KeccakPartition::Sponge), 1, None).unwrap(),
        RecordEntry::new(RecordType::M(MOpcode::MUL), 1, Some(1)).unwrap(),
    ])
    .unwrap();
    let advice = AdviceRegion::new(&statement.device.memory_layout, 8).unwrap();
    let checked = CheckedInputs::of_record_header(
        &pre,
        &statement,
        TraceExponent::literal::<10>(),
        ram,
        records,
        final_pc,
        true,
    )
    .unwrap();
    let gkr = checked.chains().unwrap().keccak_shape().unwrap();
    let expansion = ExpandCapacity::for_descriptor(checked.families(), pre.bytecode().rows().len());
    let plan = Shape::strict_node(&pre, &checked, advice, expansion).unwrap();
    let (id, bytes) = plan.keccak.unwrap();
    assert_eq!(
        bytes,
        KeccakGkrBackend::arena_bytes(gkr, None, Some(1)).unwrap()
    );
    let layout = fits(&plan).unwrap();
    let placement = &layout.tables[id.index];
    assert!(placement.offset + bytes as u64 <= layout.bytes());
    assert_eq!(placement.len, bytes);
    assert_ne!(placement.shares, [] as [usize; 0]);
    let point = vec![F128::default(); gkr.n_log()];
    let before = HOST_ARENA_ALLOCATIONS.get();
    let backend = CudaBackend::backed(&plan).unwrap();
    for _ in 0..2 {
        let session = backend.session(&plan).unwrap();
        let mut receipt = None;
        let (_kernels, _) =
            Kernels::seed(&session, gkr, &[&[[1; 25]]], &point, &mut receipt).unwrap();
        assert!(session.context.reserve(id, bytes).is_err());
    }
    assert_eq!(HOST_ARENA_ALLOCATIONS.get() - before, 1);
}

// keep: (b) stage_host_bigint_replay_tables packs nonzero flavour indices into call headers and preserves z_link parity across cuts
#[cfg(all(not(feature = "cuda"), feature = "test-utils"))]
#[test]
fn strict_release_nonzero_flavour_multicut_headers_and_z_link() {
    use crate::CudaBackend;
    use binary_jolt_isa::{BigintFlavour, KeccakCall, PortCall};
    use binary_jolt_prover::prover::bigint::admit_advised_for_test;
    use binary_jolt_prover::state::ProofScope;
    use binary_jolt_verifier::points::{eq_index, equality_table};
    use binary_jolt_verifier::stages::router::cycles::ports::ClassLinkDraw;
    use jolt_field::{One, Zero, F128};

    let mut words = vec![asm::auipc(10, 2), asm::addi(5, 0, 7), asm::addi(6, 0, 11)];
    for lane in 0..8 {
        words.push(asm::sd(10, 5, lane * 8));
    }
    words.push(asm::addi(11, 10, 64));
    words.push(asm::addi(12, 10, 128));
    for lane in 0..4 {
        words.push(asm::sd(11, 6, lane * 8));
    }
    // Index 0 (MulMod slot 0, 3 ports) followed by nonzero index 1 (InvMod slot 0, 2 ports).
    let mul0 = BigintFlavour::from_slot(0, false).unwrap();
    let inv0 = BigintFlavour::from_slot(0, true).unwrap();
    assert_eq!(mul0.index(), 0);
    assert_eq!(inv0.index(), 1);
    words.push(mul0.word());
    words.push(asm::addi(11, 10, 256));
    words.push(inv0.word());
    words.push(KeccakCall::Sha3_256_64.word());
    words.push(asm::jolt_success());
    let elf = build_elf64(&words, &[], StrtabOrder::GnuLd);

    let advice_bytes = [0u8; 8];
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
    let entry_pc = admitted.image().entry_address;
    let mut out = trace_adapt(
        &elf,
        &[],
        &admitted.memory_config(),
        DecodeMode::Strict,
        pre.bytecode(),
        &pre.image(),
        entry_pc,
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
    let log_t = out.trace.log_T();
    let base_checked = CheckedInputs::of_statement(
        &pre,
        &statement,
        TraceExponent::try_from(u64::from(log_t)).unwrap(),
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
        Some(&out.trace.gf_pairs),
    )
    .unwrap();
    let (checked, witness_admission) =
        admit_advised_for_test(&pre, &statement, &witness, &advice_bytes).unwrap();
    let (family_witness, _) = witness_admission.family_for_test().unwrap();
    assert_eq!(
        checked
            .families()
            .bigint_placement()
            .unwrap()
            .ported()
            .count(),
        2
    );

    let advice = AdviceRegion::new(&statement.device.memory_layout, 8).unwrap();
    let cut = AdvisedCut::new(checked.families(), None).unwrap();
    let plan = StrictReleaseStreamPlan::new(log_t, &pre, advice, &[cut]).unwrap();
    let backend = CudaBackend::backed(plan.shape()).unwrap();
    let session = plan.session(&backend).unwrap();

    let r_bit: [F128; 6] = std::array::from_fn(|i| F128::from_raw(0x101 + i as u128 * 17));
    let bit_weights: [F128; 64] = equality_table(&r_bit).unwrap().try_into().unwrap();
    let lift = |word: u64| {
        bit_weights
            .iter()
            .enumerate()
            .fold(F128::zero(), |acc, (b, &w)| {
                if ((word >> b) & 1) != 0 {
                    acc + w
                } else {
                    acc
                }
            })
    };

    let mut previous = None;
    for cut_idx in 1..=2 {
        assert_eq!(
            session
                .begin_strict_release_cut(checked.families().clone())
                .unwrap(),
            cut_idx
        );
        let proof_scope = ProofScope::fixture().unwrap();
        assert!(session
            .stage_resident_replay_bigint_for_test(&checked, proof_scope, family_witness)
            .unwrap());
        let promoted = session
            .promote_strict_bigint_resident(&checked, proof_scope, family_witness)
            .unwrap()
            .unwrap();
        let state = session.resident_bigint_session(proof_scope).unwrap();
        drop(previous.replace(state.clone()));
        let ports = plan.shape().bigint_ports_for(checked.families()).unwrap();
        assert_eq!(ports.bytecode_plans.ports().len(), 2);
        for port in ports.bytecode_plans.ports() {
            port.check_bound_proof(proof_scope).unwrap();
        }
        let views = state.views();
        assert_eq!(views.len(), 2);
        let mut saw_nonzero_flavour = false;
        for view in &views {
            let hdr = view.headers().to_host().unwrap();
            assert_eq!(hdr.len(), view.live() * 4);
            let fl = view.flavour().index();
            if fl > 0 {
                saw_nonzero_flavour = true;
            }
            for g in 0..view.live() {
                assert_eq!(hdr[g * 4] >> 26, u32::from(fl));
                assert!((hdr[g * 4] & 0x03ff_ffff) < (1u32 << checked.log_T()));
            }
        }
        assert!(saw_nonzero_flavour);
        assert_eq!(checked.port_links().classes.len(), 2);

        for (idx, link) in checked.port_links().classes.iter().enumerate() {
            let draw = ClassLinkDraw {
                registers: (0..link.registers.len())
                    .map(|p| F128::from_raw(0x201 + (idx * 7 + p) as u128))
                    .collect(),
                inc: F128::from_raw(0x301 + idx as u128),
                r_link: (0..link.record_bits)
                    .map(|b| F128::from_raw(0x401 + (idx * 13 + b) as u128))
                    .collect(),
            };
            let gpu_z = promoted
                .bridge()
                .class_link_target(link, &draw, &r_bit)
                .unwrap();
            let view = views.iter().find(|v| v.family_id() == link.family).unwrap();
            let calls: Vec<_> = witness
                .port_calls()
                .iter()
                .filter(|c| c.call == PortCall::Bigint(view.flavour()))
                .collect();
            assert_eq!(calls.len(), view.live());
            let mut cpu_z = F128::zero();
            for (g, call) in calls.iter().enumerate() {
                let e_link = if draw.r_link.is_empty() {
                    F128::one()
                } else {
                    eq_index(&draw.r_link, g).unwrap()
                };
                let mut sum = F128::zero();
                for (port, &alpha) in call.ports.iter().zip(&draw.registers) {
                    sum += alpha * lift(port.first_address);
                }
                cpu_z += e_link * sum;
            }
            assert_eq!(gpu_z, cpu_z, "z_link mismatch on cut {cut_idx} class {idx}");
        }
        drop(promoted);
    }
}

// keep: (a) T26 Xbigint cycle+link budgets stay under 1.21 GB with resident-only class-link slots across sampled cut count vectors
#[test]
fn strict_release_t26_xbigint_cut_count_budgets() {
    use crate::continuation_plan::bridge::IntegerBridgeCapacity;
    use binary_jolt_verifier::bitz::bridge::bigint::BigintCycleValues;

    let (pre, statement, final_pc, log_ram) =
        release_mask63_fixture(HashSuite::Sha3_256, DescriptorPolicy::release());
    let m_only_counts = MOpcode::ALL.map(|op| u64::from(op == MOpcode::MUL));

    // Sampled per-class Xbigint count vectors from blocks 1000000, 26437503, and 26472628,
    // injected into `release_mask63_fixture` (bytecode/RAM sizes remain fixture-sized).
    let cuts: &[(&str, [u64; 10])] = &[
        ("1000000/0", [2395, 439, 16, 2, 0, 0, 0, 0, 0, 0]),
        (
            "26437503/0",
            [630_822, 115_656, 4208, 526, 0, 0, 0, 0, 0, 0],
        ),
        (
            "26437503/1",
            [74776, 13601, 504, 63, 0, 0, 0, 0, 108_652, 545],
        ),
        ("26437503/2", [50371, 9233, 336, 42, 0, 0, 0, 0, 0, 0]),
        ("26437503/3", [23972, 4396, 160, 20, 0, 0, 0, 0, 0, 0]),
        ("26472628/0", [656_764, 269, 2152, 269, 0, 0, 0, 0, 0, 0]),
        ("26472628/1", [15001, 6, 56, 7, 0, 0, 0, 0, 0, 0]),
        ("26472628/2", [233_680, 96, 760, 95, 0, 0, 0, 0, 0, 0]),
        ("26472628/3", [51342, 21, 168, 21, 0, 0, 0, 0, 0, 0]),
        (
            "26472628/4",
            [68026, 28, 224, 28, 4260, 2, 2, 1, 124_177, 11],
        ),
        ("26472628/5", [0; 10]),
    ];

    for &(name, counts) in cuts {
        let header = BigintHeader {
            integer_counts: m_only_counts,
            counts,
        };
        let checked = admit_resident_statement(
            &pre,
            ResidentAdmissionSpec {
                statement: &statement,
                log_T: TraceExponent::literal::<26>(),
                log_K_ram: log_ram,
                exponents: &[0; 8],
                final_pc,
                integer_counts: None,
                bigint_header: Some(header),
                require_release_policy: true,
            },
        )
        .unwrap();
        let families = checked.families();
        let capacities = StrictReleaseCapacities::from_checked(&checked).unwrap();
        let bridge = IntegerBridgeCapacity::for_families(families).unwrap();
        let port_links = checked.port_links();
        let flags = port_links.flags.len();
        for (i, link) in port_links.classes.iter().enumerate() {
            let cap = capacities.hosted_cycles[flags + i];
            assert!(cap.is_resident_only(), "{name} class link {i} not resident");
            assert_eq!(cap.resident_wire_fields, link.output_slots().len());
        }
        let gather_cap = capacities.hosted_cycles[flags + port_links.classes.len()];
        let m_cap = bridge.hosted_cycles[0];
        assert_eq!(gather_cap.columns, m_cap.columns, "{name} gather columns");
        assert_eq!(
            gather_cap.input_fields, m_cap.input_fields,
            "{name} gather input_fields"
        );
        assert_eq!(
            gather_cap.wire_fields, m_cap.wire_fields,
            "{name} gather wire_fields"
        );
        let shape = strict_shape_for(&pre, &checked, true).unwrap();
        if counts.iter().any(|&c| c > 0) {
            assert_eq!(
                gather_cap.resident_wire_fields,
                BigintCycleValues::field_count(families).unwrap(),
                "{name} gather resident_wire_fields"
            );
            let ports = shape.bigint_ports_for(families).unwrap();
            let cycles = ports.cycles.as_ref().unwrap();
            let x_bytes = cycles.total_bytes() + ports.link_scratch.total_bytes();
            assert!(
                x_bytes <= 1_210_000_000,
                "{name}: X cycle+link bytes {x_bytes} exceeds 1.21 GB"
            );
        } else {
            assert_eq!(gather_cap.resident_wire_fields, 0);
            assert!(shape.bigint_ports_for(families).is_none());
        }
    }
}
