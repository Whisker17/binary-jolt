use std::collections::BTreeMap;
use std::sync::Arc;

use binary_jolt_arith::keccak::KeccakPartition;
use binary_jolt_arith::{Addon, Configuration, TraceExponent};
use binary_jolt_isa::{BigintFlavour, PortCall};
use binary_jolt_prover::bitz::bridge::{memory_words, PortedProvider};
use binary_jolt_prover::commitment::transparent::TransparentBits;
use binary_jolt_prover::error::BinaryJoltProverError;
use binary_jolt_prover::family::{FamilyWitness, ResidentBigintSource};
use binary_jolt_prover::plane::BinaryJoltWitness;
use binary_jolt_prover::prover::bigint::{ResidentBigintBridge, ResidentBigintRun};
use binary_jolt_prover::prover::ProverPreprocessing;
use binary_jolt_prover::stages::hosted::device::{
    BridgeGatherSpec, HostedDeviceSpec, PortCarrierSpec, PortSendSpec, PortTableSpec,
    SymbolicPortFamily,
};
use binary_jolt_prover::stages::hosted::HostedProver;
use binary_jolt_prover::stages::link::ports::{Lanes, PortRecord, PortWitness};
use binary_jolt_prover::state::ProofScope;
use binary_jolt_prover::test_programs::{program_fixture_under, Program};
use binary_jolt_transcript::schedule::EndState;
use binary_jolt_verifier::admission::descriptor::rows;
use binary_jolt_verifier::admission::{Admission, DescriptorPolicy};
use binary_jolt_verifier::bitz::bigint::{BigintHeader, BigintPlacement};
use binary_jolt_verifier::bitz::bridge::bigint::{
    log_class_records, record_phase, registration_phase, BigintCycleValues, RegisteredBigint,
};
use binary_jolt_verifier::bitz::bridge::bigint_record::BigintRecordReduction;
use binary_jolt_verifier::bitz::bridge::claims::{PendingCycleClaim, SourceId};
use binary_jolt_verifier::bitz::bridge::ports::prefix::PortExit;
use binary_jolt_verifier::bitz::bridge::ports::{
    OffsetGather, PortGeometry, PortPrefix, PortProvider, PortView,
};
use binary_jolt_verifier::bitz::bridge::weights::active::port_lane;
use binary_jolt_verifier::bitz::bridge::weights::{Omega, OmegaTensor, TableBits};
use binary_jolt_verifier::bitz::leaves::{BigintNativeEndpoint, NormalizedLeaves};
use binary_jolt_verifier::bitz::piop::BIGINT_CLASSES;
use binary_jolt_verifier::claims::router_cycle::ports::PortCells;
use binary_jolt_verifier::grinding::{PhaseTable, VectorProver};
use binary_jolt_verifier::points::{eq_index, WordLift};
use binary_jolt_verifier::program::ProgramMode;
use binary_jolt_verifier::proof::RouterCycleValues;
use binary_jolt_verifier::stages::hosted::HostedMember;
use binary_jolt_verifier::stages::link::pointer::MirrorCoefficients;
use binary_jolt_verifier::stages::link::record::RecordRelation;
use binary_jolt_verifier::stages::memory::read::ports::RamPortFields;
use binary_jolt_verifier::stages::reduce::ports::{
    family_members, FamilyDraws, Functional, PortFamily, PortGeometry as ReducePortGeometry,
    PortPoints, PortReads, PushedWeight, WordSource,
};
use binary_jolt_verifier::stages::router::cycles::ports::{
    ClassLink, ClassLinkDraw, PortLinkValues,
};
use binary_jolt_verifier::statement::{CheckedInputs, Statement};
use binary_jolt_verifier::transcript::BinaryJoltTranscript;
use binary_jolt_verifier::HashSuite;
use common::constants::RAM_START_ADDRESS;
use jolt_field::{Field, One, Zero, F128};
use jolt_poly::UnivariatePoly;
use jolt_sumcheck::{ProveRounds, RoundGroupKey, SumcheckError};
use jolt_transcript::{FieldTranscript, Transcript};

use super::bridge::{
    assemble_port_exit, build_prefix_packet, eval_class_prefix, eval_class_ram_claims,
    verify_advice_coverage, verify_class_link_outputs, ClassLinkScratchLayout, ResidentArithmetic,
    ResidentBridge, ResidentBridgeRun,
};
use super::bytecode::{
    close_bigint_claims, eval_committed_indicators, expected_bigint_port_relations,
    BigintRecordProjectionPlan,
};
use super::cycles::eval_class_link_target;
use super::registration::{
    KeccakCursorAdvance, KeccakSplitReceipt, RegistrationGate, RegistrationPhase, RegistrationRoute,
};
use super::view::{PortScheduleHandlesInput, ResidentBigintPortView};
use super::{
    dispatch_kernel, launch_project_indicator, BigintPortLayout, BigintProjectIndicatorArgs,
    BigintScheduleError, MixedSlotMember, PREFIX_BIT_SUMS_LEN,
};
use crate::device::schedule::bytecode::projection::{Family, Group, ResidentProjection};
use crate::device::schedule::hosted_records::ports::{
    expected_port_relations, CompactPortFamilyImage, PortProjectionPlan, PortSourceBinding,
};
use crate::device::schedule::ram::ports::history::HistoryIdentity;
use crate::device::schedule::ram::ports::indexed::FamilyHistory;
use crate::device::schedule::ram::ports::Prefix;
#[cfg(feature = "cuda")]
use crate::device::Device;
use crate::device::{DeviceTable, DeviceTelemetry, GpuError, OpError, ProofContext, Shape};
use crate::CudaBackend;

fn f(x: u128) -> F128 {
    F128::from_raw(x)
}

pub(super) fn test_context(shape: &Shape) -> ProofContext {
    #[cfg(not(feature = "cuda"))]
    {
        ProofContext::backed(shape).expect("backed ctx")
    }
    #[cfg(feature = "cuda")]
    {
        Device::new(0, shape).expect("device").begin().expect("ctx")
    }
}

fn fresh_transcript(seed: u8) -> BinaryJoltTranscript {
    BinaryJoltTranscript::new_with_seed(&[seed; 32].into(), &0u64, [0; 32])
}

fn reg_vectors(placement: &BigintPlacement) -> VectorProver {
    let phases = PhaseTable::for_phases([registration_phase(placement)]).expect("phases");
    VectorProver::for_statement(phases.planned_phases())
}

fn identity(log_t: u32, address_bits: u32) -> HistoryIdentity {
    HistoryIdentity {
        proof: ProofScope::fixture().expect("scope"),
        cut: 1,
        generation: 7,
        statement: [1; 32],
        program: [2; 32],
        descriptor: [3; 32],
        suite: HashSuite::Sha3_256,
        incoming: [4; 32],
        lowest_address: RAM_START_ADDRESS,
        address_bits,
        log_t,
    }
}

fn ported_checked(
    classes: &[(BigintFlavour, u64)],
) -> (
    Statement,
    ProverPreprocessing<TransparentBits>,
    BinaryJoltWitness,
    BigintHeader,
) {
    let config = Configuration::RV64I.with(Addon::Xbigint);
    let (statement, pp, witness) =
        program_fixture_under(Program::CountingLoop, 6, ProgramMode::Committed, config);
    let mut counts = [0u64; BIGINT_CLASSES];
    for &(flavour, live) in classes {
        counts[usize::from(flavour.index())] = live;
    }
    let header = BigintHeader {
        counts,
        integer_counts: Default::default(),
    };
    (statement, pp, witness, header)
}

fn build_checked<'a>(
    statement: &'a Statement,
    pp: &'a ProverPreprocessing<TransparentBits>,
    witness: &BinaryJoltWitness,
    header: BigintHeader,
) -> CheckedInputs<'a, TransparentBits> {
    CheckedInputs::of_statement(
        pp.verifier(),
        statement,
        witness.trace_exponent().expect("trace exponent"),
        witness.layout().log_K_ram() as u8,
        witness.final_pc(),
    )
    .expect("checked statement")
    .with_key_bigint_counts(header)
    .expect("with key bigint counts")
}

fn sample_native_endpoints(placement: &BigintPlacement) -> Vec<BigintNativeEndpoint> {
    let mut endpoints = Vec::new();
    for class in placement.classes() {
        let log_rec = log_class_records(class);
        let omega = Omega::tensors(vec![
            OmegaTensor::scalar_window(0, vec![f(3); log_rec]).expect("tensor")
        ])
        .expect("omega");
        endpoints.push(BigintNativeEndpoint {
            ordinal: class.ordinal(),
            source: SourceId::RamPre,
            weights: vec![(0, omega.clone())],
            value: f(11 + class.ordinal() as u128),
        });
        let post_offset = if class.ports().is_some_and(|t| t.bases().len() == 3) {
            8
        } else {
            4
        };
        endpoints.push(BigintNativeEndpoint {
            ordinal: class.ordinal(),
            source: SourceId::RamPost,
            weights: vec![(post_offset, omega)],
            value: f(29 + class.ordinal() as u128),
        });
    }
    endpoints
}

// keep: (a) certified production block profiles admit under DescriptorPolicy::release() for both suites
#[test]
fn certified_xbigint_block_profiles_admit_under_release_policy() {
    for suite in HashSuite::ALL {
        let row = rows::scoped_eth_block_for(Configuration::ALL_ON.with(Addon::Xbigint), suite)
            .expect("certified block row");
        let admission = Admission::admit(DescriptorPolicy::release(), &row.encode())
            .expect("release policy must admit certified block row");
        assert_eq!(admission.resolve_row(&row.digest()), Ok(&row));
    }
}

// keep: (a) registration absorbs K6 split values, advances K cursors, binds route/endpoints, and matches verifier across all paths
#[test]
fn registration_handoffs_match_verifier_across_all_paths() {
    let mul = BigintFlavour::from_index(0).expect("mul");
    let inv = BigintFlavour::from_index(1).expect("inv");
    let (statement, pp, witness, header) = ported_checked(&[(mul, 2), (inv, 1)]);
    let checked = build_checked(&statement, &pp, &witness, header);
    let placement = checked.families().bigint_placement().expect("placement");
    let endpoints = sample_native_endpoints(placement);
    let scope = ProofScope::fixture().expect("scope");

    // Shared ticks: K6 (absorbing split values) -> X -> K7 (advancing cursors) -> Outer.
    let mut t_gpu = fresh_transcript(1);
    let mut t_ref = fresh_transcript(1);
    let mut v_gpu = reg_vectors(placement);
    let mut v_ref = reg_vectors(placement);
    let split_values = [f(101), f(202), f(303), f(404)];

    let mut gate = RegistrationGate::new(
        scope,
        1,
        1,
        RegistrationRoute::SharedKeccak { has_bigint: true },
        Some(placement),
        &endpoints,
    )
    .expect("shared gate");
    let tok = gate
        .issue_after_normalize(&t_gpu, 0, 0, None)
        .expect("issue");
    let split = KeccakSplitReceipt {
        proof: scope,
        cut: 1,
        generation: 1,
        split_digest: [9u8; 32],
        proof_range: 0..4,
        vector_draws: 2,
        poisoned: false,
    };
    let tok = gate
        .accept_keccak_split(tok, split.clone(), &split_values, &mut t_gpu)
        .expect("k6");
    assert_eq!(tok.proof_offset(), 4);
    assert_eq!(tok.vector_cursor(), 2);
    for value in &split_values {
        t_ref.append(value);
    }

    let (tok, receipt) = gate
        .register_bigint(tok, placement, &endpoints, &mut t_gpu, &mut v_gpu)
        .expect("x reg");
    let expected = RegisteredBigint::register(placement, &endpoints, (&mut t_ref, &mut v_ref))
        .expect("ref reg");
    assert_eq!(
        EndState::capture(&t_gpu).expect("gpu"),
        EndState::capture(&t_ref).expect("ref")
    );
    assert_eq!(receipt.registered.gathers().len(), expected.gathers().len());
    // MULMOD (live=2 -> len 1) then singleton INVMOD (live=1 -> len 0).
    assert_eq!(receipt.draw_ranges.len(), 2);
    assert_eq!(receipt.draw_ranges[0].range(), 2..3);
    assert_eq!(receipt.draw_ranges[1].range(), 3..3);

    let (tok, k7_draw) = gate
        .hand_off_to_keccak_ram(tok, &split, &mut t_gpu, |t| {
            let c = FieldTranscript::<F128>::challenge_vector(t, 1).expect("draw")[0];
            Ok((
                c,
                KeccakCursorAdvance {
                    vector_draws: 5,
                    proof_fields: 3,
                },
            ))
        })
        .expect("k7");
    let ref_k7 = FieldTranscript::<F128>::challenge_vector(&mut t_ref, 1).expect("draw")[0];
    assert_eq!(k7_draw, ref_k7);
    assert_eq!(tok.vector_cursor(), 8);
    assert_eq!(tok.proof_offset(), 11);
    let tok = gate.enter_outer(tok, &t_gpu).expect("outer");
    assert_eq!(tok.phase(), RegistrationPhase::ReadyForOuter);

    // Configured-empty X on SharedKeccak: K6 -> skip_empty_bigint -> K7.
    let mut t_empty = fresh_transcript(2);
    let mut empty_gate = RegistrationGate::new(
        scope,
        2,
        1,
        RegistrationRoute::SharedKeccak { has_bigint: false },
        None,
        &[],
    )
    .expect("empty gate");
    let tok = empty_gate
        .issue_after_normalize(&t_empty, 3, 5, None)
        .expect("issue");
    let empty_split = KeccakSplitReceipt {
        proof: scope,
        cut: 2,
        generation: 1,
        split_digest: [7u8; 32],
        proof_range: 5..8,
        vector_draws: 1,
        poisoned: false,
    };
    let tok = empty_gate
        .accept_keccak_split(tok, empty_split.clone(), &[f(1), f(2), f(3)], &mut t_empty)
        .expect("k6");
    let after_k6 = EndState::capture(&t_empty).expect("after k6");
    let tok = empty_gate
        .skip_empty_bigint(tok, None, &t_empty)
        .expect("skip empty");
    assert!(tok.skipped_empty());
    assert_eq!(tok.vector_cursor(), 4);
    assert_eq!(tok.proof_offset(), 8);
    assert_eq!(EndState::capture(&t_empty).expect("after"), after_k6);
    let (tok, ()) = empty_gate
        .hand_off_to_keccak_ram(tok, &empty_split, &mut t_empty, |_| {
            Ok(((), KeccakCursorAdvance::default()))
        })
        .expect("k7 after empty");
    assert_eq!(
        empty_gate
            .enter_outer(tok, &t_empty)
            .expect("outer")
            .phase(),
        RegistrationPhase::ReadyForOuter
    );

    // Standalone X-only and standalone X -> K paths.
    let mut t_only = fresh_transcript(3);
    let mut v_only = reg_vectors(placement);
    let mut only_gate = RegistrationGate::new(
        scope,
        3,
        1,
        RegistrationRoute::BigintOnly { has_bigint: true },
        Some(placement),
        &endpoints,
    )
    .expect("only gate");
    let tok = only_gate
        .issue_after_normalize(&t_only, 0, 0, None)
        .expect("issue");
    let (tok, _) = only_gate
        .register_bigint(tok, placement, &endpoints, &mut t_only, &mut v_only)
        .expect("standalone x");
    let tok = only_gate.enter_outer(tok, &t_only).expect("x-only outer");
    assert_eq!(tok.phase(), RegistrationPhase::ReadyForOuter);

    let mut t_sk = fresh_transcript(4);
    let mut v_sk = reg_vectors(placement);
    let mut sk_gate = RegistrationGate::new(
        scope,
        4,
        1,
        RegistrationRoute::StandaloneKeccak { has_bigint: true },
        Some(placement),
        &endpoints,
    )
    .expect("sk gate");
    let tok = sk_gate
        .issue_after_normalize(&t_sk, 0, 0, None)
        .expect("issue");
    let (tok, _) = sk_gate
        .register_bigint(tok, placement, &endpoints, &mut t_sk, &mut v_sk)
        .expect("standalone x");
    let (tok, ()) = sk_gate
        .run_standalone_keccak(tok, &mut t_sk, |t| {
            let _ = FieldTranscript::<F128>::challenge_vector(t, 1).expect("draw");
            Ok((
                (),
                KeccakCursorAdvance {
                    vector_draws: 1,
                    proof_fields: 2,
                },
            ))
        })
        .expect("standalone k");
    assert_eq!(tok.proof_offset(), 6);
    assert_eq!(
        sk_gate.enter_outer(tok, &t_sk).expect("outer").phase(),
        RegistrationPhase::ReadyForOuter
    );
}

// keep: (e) registration rejects omitted K6, gaps in proof_range, empty endpoints, stale cursor, duplicate token, poisoned endpoints, and wrong generation
#[test]
fn registration_gate_fails_closed_on_protocol_violations() {
    let mul = BigintFlavour::from_index(0).expect("mul");
    let (statement, pp, witness, header) = ported_checked(&[(mul, 2)]);
    let checked = build_checked(&statement, &pp, &witness, header);
    let placement = checked.families().bigint_placement().expect("placement");
    let endpoints = sample_native_endpoints(placement);
    let scope = ProofScope::fixture().expect("scope");

    // 0. Pre-bound empty endpoints or mismatched route rejected before issuing any token.
    assert!(matches!(
        RegistrationGate::new(
            scope,
            1,
            1,
            RegistrationRoute::BigintOnly { has_bigint: true },
            Some(placement),
            &[],
        ),
        Err(BigintScheduleError::PoisonedEndpoint { .. })
    ));

    // 1. Omitted K6 on SharedKeccak and non-contiguous proof_range gap rejected.
    let mut t = fresh_transcript(9);
    let mut v = reg_vectors(placement);
    let mut shared_gate = RegistrationGate::new(
        scope,
        1,
        1,
        RegistrationRoute::SharedKeccak { has_bigint: true },
        Some(placement),
        &endpoints,
    )
    .expect("shared gate");
    let tok = shared_gate
        .issue_after_normalize(&t, 0, 0, None)
        .expect("issue");
    let dup = tok.duplicate_for_negative_test();
    assert!(matches!(
        shared_gate.register_bigint(dup, placement, &endpoints, &mut t, &mut v),
        Err(BigintScheduleError::InvalidTransition { .. })
    ));
    let gap_split = KeccakSplitReceipt {
        proof: scope,
        cut: 1,
        generation: 1,
        split_digest: [1; 32],
        proof_range: 2..4,
        vector_draws: 0,
        poisoned: false,
    };
    assert!(matches!(
        shared_gate.accept_keccak_split(tok, gap_split, &[f(1), f(2)], &mut t),
        Err(BigintScheduleError::Shape(_))
    ));

    // 2. Stale cursor rejected.
    let mut t = fresh_transcript(10);
    let mut v = reg_vectors(placement);
    let mut gate = RegistrationGate::new(
        scope,
        1,
        1,
        RegistrationRoute::BigintOnly { has_bigint: true },
        Some(placement),
        &endpoints,
    )
    .expect("gate");
    let tok = gate.issue_after_normalize(&t, 0, 0, None).expect("issue");
    t.append(&f(99));
    assert!(matches!(
        gate.register_bigint(tok, placement, &endpoints, &mut t, &mut v),
        Err(BigintScheduleError::StaleCursor { .. })
    ));

    // 3. Duplicate token and wrong generation rejected.
    let mut t = fresh_transcript(11);
    let mut v = reg_vectors(placement);
    let mut gate = RegistrationGate::new(
        scope,
        1,
        1,
        RegistrationRoute::BigintOnly { has_bigint: true },
        Some(placement),
        &endpoints,
    )
    .expect("gate");
    let tok = gate.issue_after_normalize(&t, 0, 0, None).expect("issue");
    let dup = tok.duplicate_for_negative_test();
    let _ = gate
        .register_bigint(tok, placement, &endpoints, &mut t, &mut v)
        .expect("first ok");
    assert!(matches!(
        gate.register_bigint(dup, placement, &endpoints, &mut t, &mut v),
        Err(BigintScheduleError::DuplicateToken { .. })
    ));

    // 4. StandaloneKeccak cannot skip K by entering outer early.
    let mut t = fresh_transcript(12);
    let mut v = reg_vectors(placement);
    let mut sk_gate = RegistrationGate::new(
        scope,
        1,
        1,
        RegistrationRoute::StandaloneKeccak { has_bigint: true },
        Some(placement),
        &endpoints,
    )
    .expect("sk gate");
    let tok = sk_gate
        .issue_after_normalize(&t, 0, 0, None)
        .expect("issue");
    let (tok, _) = sk_gate
        .register_bigint(tok, placement, &endpoints, &mut t, &mut v)
        .expect("reg");
    assert!(matches!(
        sk_gate.enter_outer(tok, &t),
        Err(BigintScheduleError::InvalidTransition { .. })
    ));

    // 5. Poisoned endpoint ordinal, tampered Omega weight (same offset!), non-empty skip, and wrong generation rejected.
    let mut bad_ep = endpoints.clone();
    bad_ep[0].ordinal = 99;
    let mut bad_omega_ep = endpoints.clone();
    let alt_omega = Omega::tensors(vec![
        OmegaTensor::scalar_window(0, vec![f(777); 1]).expect("alt tensor")
    ])
    .expect("alt omega");
    bad_omega_ep[0].weights[0].1 = alt_omega;
    let mut t = fresh_transcript(13);
    let mut v = reg_vectors(placement);
    let mut gate = RegistrationGate::new(
        scope,
        1,
        1,
        RegistrationRoute::BigintOnly { has_bigint: true },
        Some(placement),
        &endpoints,
    )
    .expect("gate");
    let tok = gate.issue_after_normalize(&t, 0, 0, None).expect("issue");
    let dup1 = tok.duplicate_for_negative_test();
    let dup_omega = tok.duplicate_for_negative_test();
    let dup2 = tok.duplicate_for_negative_test();
    assert!(matches!(
        gate.register_bigint(dup1, placement, &bad_ep, &mut t, &mut v),
        Err(BigintScheduleError::PoisonedEndpoint { .. })
    ));
    assert!(matches!(
        gate.register_bigint(dup_omega, placement, &bad_omega_ep, &mut t, &mut v),
        Err(BigintScheduleError::PoisonedEndpoint { .. })
    ));
    assert!(matches!(
        gate.skip_empty_bigint(dup2, Some(placement), &t),
        Err(BigintScheduleError::NonEmptyPlacementSkip)
    ));
    let mut foreign_gate = RegistrationGate::new(
        scope,
        1,
        2,
        RegistrationRoute::BigintOnly { has_bigint: true },
        Some(placement),
        &endpoints,
    )
    .expect("foreign gate");
    assert!(matches!(
        foreign_gate.register_bigint(tok, placement, &endpoints, &mut t, &mut v),
        Err(BigintScheduleError::GenerationMismatch)
    ));
}

struct SyntheticPortSend {
    family: PortFamily,
    points: PortPoints,
    mirror: Vec<Vec<MirrorCoefficients>>,
    opened: BTreeMap<Functional, usize>,
    tables: Vec<PortTableSpec>,
}

struct SymbolicPortCarrier {
    relation: RecordRelation,
    family: Arc<SymbolicPortFamily>,
    member: usize,
    input: F128,
    send: Option<SyntheticPortSend>,
}

impl ProveRounds<F128> for SymbolicPortCarrier {
    fn num_rounds(&self) -> usize {
        self.family.members()[self.member].degrees.len()
    }
    fn prove_round(
        &mut self,
        _bind: Option<F128>,
        _round: usize,
        _previous_claim: F128,
    ) -> Result<UnivariatePoly<F128>, SumcheckError<F128>> {
        Err(SumcheckError::backend(BigintScheduleError::Shape(
            "symbolic carrier requires device execution",
        )))
    }
    fn finish_rounds(&mut self, _bind: F128) -> Result<(), SumcheckError<F128>> {
        Err(SumcheckError::backend(BigintScheduleError::Shape(
            "symbolic carrier requires device execution",
        )))
    }
}

impl HostedProver for SymbolicPortCarrier {
    fn device_spec(&self) -> Option<HostedDeviceSpec<'_>> {
        Some(HostedDeviceSpec::PortCarrier(PortCarrierSpec {
            relation: self.relation,
            kernel: None,
            symbolic: self.family.member_spec(self.member),
            send: self.send.as_ref().map(|send| PortSendSpec {
                family: &send.family,
                points: &send.points,
                mirror: &send.mirror,
                opened: &send.opened,
                tables: &send.tables,
                replay: None,
            }),
        }))
    }
    fn degrees(&self) -> &[usize] {
        &self.family.members()[self.member].degrees
    }
    fn serial_group(&self) -> Option<&RoundGroupKey> {
        Some(self.family.identity())
    }
    fn input_claim(&self) -> F128 {
        self.input
    }
    fn output_claims(&self) -> Result<Vec<F128>, SumcheckError<F128>> {
        Ok(Vec::new())
    }
}

#[cfg(not(feature = "cuda"))]
fn check_bigint_attach_retry(empty: bool) {
    let mul = BigintFlavour::from_index(0).expect("mul");
    let inv = BigintFlavour::from_index(1).expect("inv");
    let (statement, pp, witness, header) = ported_checked(&[(mul, 2), (inv, 1)]);
    let checked = build_checked(&statement, &pp, &witness, header);
    let families = checked.families();
    let placement = families.bigint_placement().expect("placement");
    let id = identity(6, 8);
    let mut shape = Shape::new(id.log_t, 16, Vec::new());
    shape
        .memory_bytecode(checked.log_K_bytecode())
        .expect("bytecode");
    let plans = shape.declare_bigint_bytecode(&checked).expect("plans");
    shape
        .declare_bigint_ports_for_descriptor(families, checked.port_links(), plans, 16, 256)
        .expect("ports");
    let layout = shape.bigint_ports_for(families).expect("layout");
    let backend = CudaBackend::backed(&shape).expect("backend");
    let session = backend.session(&shape).expect("session");
    let ctx = session.context();
    let headers: [&[u32]; 2] = [&[5, 0, 4, 8, 6, 0, 4, 8], &[7 | (1 << 26), 0, 4, 0]];
    let mut views = Vec::new();
    for ((class, slot), header) in placement.ported().zip(&layout.staged_views).zip(headers) {
        let tiles = class.ports().expect("tiles");
        let words = class.live() as usize * tiles.words();
        let old = vec![0; words * tiles.bases().len()];
        let history = FamilyHistory::Bigint {
            headers: DeviceTable::from_host(ctx, slot.headers, header).expect("headers"),
            old: DeviceTable::from_host(ctx, slot.old, &old).expect("old"),
            deltas: DeviceTable::from_host(ctx, slot.deltas, &vec![0; words]).expect("deltas"),
        };
        let fault = DeviceTable::from_host(ctx, slot.fault, &[0, 0]).expect("fault");
        let view =
            ResidentBigintPortView::from_history(id, 1, class, history, fault).expect("view");
        views.push(view);
    }
    let attach = |views| session.attach_resident_bigint(id.proof, &checked, views, id, 1, None);
    let _source = attach(views.clone()).expect("first attachment");
    let retry = attach(if empty { Vec::new() } else { views });
    assert_eq!(layout.bytecode_plans.ports().len(), 2);
    for port in layout.bytecode_plans.ports() {
        port.check_bound_proof(id.proof).expect("original binding");
    }
    assert!(matches!(retry, Err(BigintScheduleError::Shape(_))));
}

// keep: (b) an empty retry must not clear either live bigint port on failure
#[cfg(not(feature = "cuda"))]
#[test]
fn bigint_attach_retry_with_empty_views_preserves_ports() {
    check_bigint_attach_retry(true);
}

// keep: (b) a second valid attachment must not replace the owner and lose its bindings
#[cfg(not(feature = "cuda"))]
#[test]
fn bigint_attach_retry_with_cloned_views_preserves_ports() {
    check_bigint_attach_retry(false);
}

mod projections;

// keep: (e) malformed exits, missing Keccak prefix, foreign view identity/invocation, and device faults fail closed
#[test]
#[cfg_attr(feature = "cuda", ignore = "device suite: requires CUDA GPU")]
fn malformed_exits_keccak_prefix_join_binding_and_device_faults() {
    let mul = BigintFlavour::from_index(0).expect("mul");
    let (statement, pp, witness, header) = ported_checked(&[(mul, 1)]);
    let checked = build_checked(&statement, &pp, &witness, header);
    let placement = checked.families().bigint_placement().expect("placement");
    let plan = checked.port_plan();

    // Malformed exit (wrong delta count) rejected.
    assert!(assemble_port_exit(placement, f(1), &[], &[]).is_err());
    let mut t = fresh_transcript(14);
    let mut v = reg_vectors(placement);
    let reg = RegisteredBigint::register(
        placement,
        &sample_native_endpoints(placement),
        (&mut t, &mut v),
    )
    .expect("reg");
    let pending = PendingCycleClaim {
        r_bit: vec![f(1); 6],
        alphas: vec![f(1); reg.gathers().len()],
        residual: f(0),
    };
    let bad_exit = PortExit {
        memory: Some(f(1)),
        deltas: vec![f(1), f(2)],
    };
    assert!(build_prefix_packet(plan, placement, &reg, &pending, &bad_exit, None, 0).is_err());

    // Omitting Keccak PortPrefix when `keccak_ported > 0` fails closed; supplying it joins cleanly.
    let ok_exit_with_k = PortExit {
        memory: Some(f(1)),
        deltas: vec![f(2), f(3)],
    };
    assert!(
        build_prefix_packet(plan, placement, &reg, &pending, &ok_exit_with_k, None, 1).is_err()
    );
    let mut k_gather = OffsetGather::new(SourceId::RamPre);
    let k_r_bit: [F128; 6] = [f(1); 6];
    let k_omega = Omega::tensors(vec![
        OmegaTensor::word_window(0, vec![], &k_r_bit).expect("w")
    ])
    .expect("o");
    let k_prov = PortProvider::Keccak(KeccakPartition::Short);
    k_gather
        .add_port_weight(k_prov, 0, f(5), &k_omega)
        .expect("k weight");
    let k_prefix = PortPrefix::new(
        [PortGeometry {
            provider: k_prov,
            ports: 1,
            words: 1,
            lane_bits: 0,
            records: 0,
        }]
        .into_iter(),
        [(&k_gather, f(7))],
        &pending.r_bit,
        &[f(3)],
    )
    .expect("k pref");
    // Joining X + Keccak through verifier's PortPrefix::join succeeds cleanly when both are supplied.
    assert!(build_prefix_packet(
        plan,
        placement,
        &reg,
        &pending,
        &ok_exit_with_k,
        k_prefix,
        1
    )
    .expect("joined prefix")
    .is_some());

    // Foreign identity, wrong invocation, and out-of-range header base fail closed with mandatory fault latch.
    let mut shape = Shape::new(6, 12, Vec::new());
    let id_h = shape.table::<u32>(4, 0..=10).expect("h");
    let id_o = shape.table::<u64>(12, 0..=10).expect("o");
    let id_d = shape.table::<u64>(4, 0..=10).expect("d");
    let id_f = shape.table::<u32>(2, 0..=10).expect("f");
    let id_rb = shape.table::<F128>(6, 0..=10).expect("rb");
    let id_a = shape.table::<F128>(3, 0..=10).expect("a");
    let id_eq = shape.table::<F128>(2, 0..=10).expect("eq");
    let id_part = shape.table::<F128>(2, 0..=10).expect("part");
    let id_out = shape.table::<F128>(1, 0..=10).expect("out");
    let ctx = test_context(&shape);

    let bad_headers = [5u32, 255, 0, 0]; // base 255 + 4 > 2^8!
    let fault = DeviceTable::from_host(&ctx, id_f, &[0u32, 0]).expect("fault");
    let active_id = identity(6, 8);
    let view = ResidentBigintPortView::from_history(
        active_id,
        1,
        &placement.classes()[0],
        FamilyHistory::Bigint {
            headers: DeviceTable::from_host(&ctx, id_h, &bad_headers).expect("h"),
            old: DeviceTable::from_host(&ctx, id_o, &[0u64; 12]).expect("o"),
            deltas: DeviceTable::from_host(&ctx, id_d, &[0u64; 4]).expect("d"),
        },
        fault.clone(),
    )
    .expect("view");
    let rb = DeviceTable::from_host(&ctx, id_rb, &[f(2); 6]).expect("rb");
    let a = DeviceTable::from_host(&ctx, id_a, &[f(3); 3]).expect("a");

    // Foreign identity or invocation fails closed BEFORE launching.
    let mut foreign_id = active_id;
    foreign_id.generation = 99;
    assert!(matches!(
        eval_class_link_target(&ctx, foreign_id, 1, &view, &rb, None, &a, id_eq, id_part, id_out),
        Err(BigintScheduleError::GenerationMismatch)
    ));
    assert!(matches!(
        eval_class_link_target(&ctx, active_id, 2, &view, &rb, None, &a, id_eq, id_part, id_out),
        Err(BigintScheduleError::GenerationMismatch)
    ));
    assert_eq!(fault.to_host().expect("fault")[0], 0);

    // Matching identity launches and latches device fault on out-of-range base.
    assert!(matches!(
        eval_class_link_target(&ctx, active_id, 1, &view, &rb, None, &a, id_eq, id_part, id_out),
        Err(BigintScheduleError::DeviceFault)
    ));
    assert_ne!(fault.to_host().expect("fault")[0], 0);
}

// keep: (b) project_indicator grid-stride covers records past the 1,048,576-thread grid cap without truncating trailing outputs.
#[test]
#[cfg_attr(feature = "cuda", ignore = "device suite: requires CUDA GPU")]
fn project_indicator_covers_records_past_grid_cap() {
    const GRID_CAP: usize = 4096 * 256;
    const RECORDS: usize = GRID_CAP + 5;
    let committed_rows = RECORDS.div_ceil(256);
    let mut shape = Shape::new(8, 1, Vec::new());
    let id_comm = shape
        .table::<F128>(committed_rows * 2, 0..=2)
        .expect("comm");
    let id_blks = shape.table::<F128>(2, 0..=2).expect("blks");
    let id_cols = shape.table::<F128>(1, 0..=2).expect("cols");
    let id_wts = shape.table::<F128>(1, 0..=2).expect("wts");
    let id_dst = shape.table::<F128>(RECORDS, 0..=2).expect("dst");
    let ctx = test_context(&shape);

    // One single-column block covering all `RECORDS` bits starting at bit 0.
    // Set bits at record 0, `GRID_CAP - 1`, `GRID_CAP`, and `RECORDS - 1`.
    let mut committed = vec![F128::zero(); committed_rows * 2];
    for &rec in &[0usize, GRID_CAP - 1, GRID_CAP, RECORDS - 1] {
        let word_idx = rec / 64;
        let bit = rec % 64;
        let f_idx = word_idx / 2;
        let shift = (word_idx % 2) * 64 + bit;
        committed[f_idx] = F128::from_raw(committed[f_idx].to_raw() | (1u128 << shift));
    }
    let comm_tbl = DeviceTable::from_host(&ctx, id_comm, &committed).expect("comm tbl");
    // BigintBlockDesc layout: [rect_row, (rect_col=0, rect_log_cols=8), (first_indicator=0, log_width=0), (first_rank=0, rank_end=RECORDS)]
    let blk_fields = [
        F128::from_raw(8u128 << 96),
        F128::from_raw((RECORDS as u128) << 96),
    ];
    let blks_tbl = DeviceTable::from_host(&ctx, id_blks, &blk_fields).expect("blks tbl");
    let cols_tbl = DeviceTable::from_host(&ctx, id_cols, &[F128::from_raw(0)]).expect("cols tbl");
    let constant = f(17);
    let weight = f(29);
    let wts_tbl = DeviceTable::from_host(&ctx, id_wts, &[weight]).expect("wts tbl");
    let dst_tbl = ctx.reserve(id_dst, RECORDS).expect("dst tbl");

    let args = BigintProjectIndicatorArgs {
        committed_words: comm_tbl.device().cast(),
        blocks: blks_tbl.device().cast(),
        read_cols: cols_tbl.device().cast(),
        read_weights: wts_tbl.device().cast(),
        dest: dst_tbl.device_mut().cast(),
        committed_rows: committed_rows as u64,
        constant: [constant.to_raw() as u64, (constant.to_raw() >> 64) as u64],
        block_count: 1,
        read_len: 1,
        records: RECORDS as u32,
        reserved: 0,
    };
    dispatch_kernel(
        &ctx,
        "bjg_bigint_project_indicator",
        [&comm_tbl, &blks_tbl, &cols_tbl, &wts_tbl, &dst_tbl].into_iter(),
        |stream| {
            // SAFETY: all tables are live device tables belonging to `ctx` with validated lengths.
            unsafe { launch_project_indicator(&args, stream) }
        },
    )
    .expect("project indicator");
    let out = dst_tbl.to_host().expect("readback");
    assert_eq!(out[0], constant + weight);
    assert_eq!(out[1], constant);
    assert_eq!(out[GRID_CAP - 1], constant + weight);
    assert_eq!(out[GRID_CAP], constant + weight);
    assert_eq!(out[GRID_CAP + 1], constant);
    assert_eq!(out[RECORDS - 1], constant + weight);
}

// keep: (c) grouped staging preserves pair order and values across families and a short last block
#[test]
#[cfg_attr(feature = "cuda", ignore = "device suite: requires CUDA GPU")]
fn stage_slots_mixed_multi_family_short_last_block_matches_unstaged_order() {
    let (mul, inv) = (
        BigintFlavour::from_index(0).expect("mul"),
        BigintFlavour::from_index(1).expect("inv"),
    );
    let (mul_live, inv_live, log_t, addr_bits) = (261usize, 259usize, 11u32, 8u32);
    let (statement, pp, witness, header) =
        ported_checked(&[(mul, mul_live as u64), (inv, inv_live as u64)]);
    let checked = CheckedInputs::of_statement(
        pp.verifier(),
        &statement,
        TraceExponent::try_from(u64::from(log_t)).expect("exp"),
        witness.layout().log_K_ram() as u8,
        witness.final_pc(),
    )
    .expect("checked")
    .with_key_bigint_counts(header)
    .expect("with key bigint counts");
    let placement = checked.families().bigint_placement().expect("placement");
    let (mul_class, inv_class) = (&placement.classes()[0], &placement.classes()[1]);
    let pat = |seed: u64, n: usize| -> Vec<u64> {
        (0..n)
            .map(|i| {
                (i as u64)
                    .wrapping_add(seed)
                    .wrapping_mul(0x9e37_79b9_7f4a_7c15)
                    ^ (1u64 << (i % 64))
            })
            .collect()
    };
    let mul_headers: Vec<u32> = (0..mul_live as u32).flat_map(|g| [g, 0, 4, 8]).collect();
    let inv_headers: Vec<u32> = (0..inv_live as u32)
        .flat_map(|g| [(1u32 << 26) | g, 0, 4, 0])
        .collect();
    let (mul_old, mul_deltas) = (pat(1, mul_live * 12), pat(2, mul_live * 4));
    let (inv_old, inv_deltas) = (pat(3, inv_live * 8), pat(4, inv_live * 4));

    let mut shape = Shape::new(log_t, 16, Vec::new());
    let id_mh = shape.table::<u32>(mul_live * 4, 0..=15).expect("mh");
    let id_mo = shape.table::<u64>(mul_live * 12, 0..=15).expect("mo");
    let id_md = shape.table::<u64>(mul_live * 4, 0..=15).expect("md");
    let id_ih = shape.table::<u32>(inv_live * 4, 0..=15).expect("ih");
    let id_io = shape.table::<u64>(inv_live * 8, 0..=15).expect("io");
    let id_id = shape.table::<u64>(inv_live * 4, 0..=15).expect("id");
    let id_f = shape.table::<u32>(2, 0..=15).expect("fault");
    let short = shape
        .table::<F128>(PREFIX_BIT_SUMS_LEN - 1, 0..=15)
        .expect("short output");
    shape.memory_bytecode(checked.log_K_bytecode()).expect("bc");
    shape.declare_bigint_ports(&checked, 256).expect("ports");
    let layout = shape.bigint_ports_for(checked.families()).expect("layout");
    #[cfg(not(feature = "cuda"))]
    let backend = CudaBackend::backed(&shape).expect("backed");
    #[cfg(feature = "cuda")]
    let backend = CudaBackend::new(0, &shape).expect("device backend");
    let session = backend.session(&shape).expect("session");
    let ctx = session.context();
    let id = identity(log_t, addr_bits);
    let fault = DeviceTable::from_host(ctx, id_f, &[0u32, 0]).expect("fault");
    let views = vec![
        ResidentBigintPortView::from_history(
            id,
            1,
            mul_class,
            FamilyHistory::Bigint {
                headers: DeviceTable::from_host(ctx, id_mh, &mul_headers).expect("mh"),
                old: DeviceTable::from_host(ctx, id_mo, &mul_old).expect("mo"),
                deltas: DeviceTable::from_host(ctx, id_md, &mul_deltas).expect("md"),
            },
            fault.clone(),
        )
        .expect("mul view"),
        ResidentBigintPortView::from_history(
            id,
            1,
            inv_class,
            FamilyHistory::Bigint {
                headers: DeviceTable::from_host(ctx, id_ih, &inv_headers).expect("ih"),
                old: DeviceTable::from_host(ctx, id_io, &inv_old).expect("io"),
                deltas: DeviceTable::from_host(ctx, id_id, &inv_deltas).expect("id"),
            },
            fault.clone(),
        )
        .expect("inv view"),
    ];
    let source = session
        .attach_resident_bigint(id.proof, &checked, views, id, 1, None)
        .expect("attach");

    let wide = |seed: u64, i: u64| {
        let lo = (seed + i * 3 + 1).wrapping_mul(0x9e37_79b9_7f4a_7c15);
        let hi = (seed + i * 5 + 7).wrapping_mul(0xd1b5_4a32_d192_ed03);
        f(u128::from(lo) | (u128::from(hi) << 64))
    };
    let r_bit = [3, 5, 7, 11, 13, 17].map(|s| wide(s, s));
    let table_128: Vec<F128> = (0..128u64).map(|i| wide(101, i)).collect();
    let make_omega = |seed: u64| {
        let p_lo: Vec<F128> = (0..8u64).map(|i| wide(seed, i)).collect();
        let p_hi: Vec<F128> = (0..8u64).map(|i| wide(seed + 41, i)).collect();
        Omega::tensors(vec![
            OmegaTensor::new(0, p_lo, TableBits::Word, table_128.clone()).expect("t0"),
            OmegaTensor::word_window(256, p_hi, &r_bit).expect("t1"),
        ])
        .expect("omega")
    };
    let (omega_mul, omega_inv) = (make_omega(19), make_omega(73));
    let ep = |ordinal, source, offsets: &[usize], omega: &Omega, value| BigintNativeEndpoint {
        ordinal,
        source,
        weights: offsets.iter().map(|&o| (o, omega.clone())).collect(),
        value,
    };
    let leaves = NormalizedLeaves {
        native: Vec::new(),
        advice: Vec::new(),
        auxiliary: Vec::new(),
        bigint_native: vec![
            ep(0, SourceId::RamPre, &[0, 1, 4, 7], &omega_mul, f(11)),
            ep(0, SourceId::RamPost, &[8, 11], &omega_mul, f(29)),
            ep(1, SourceId::RamPre, &[0, 3], &omega_inv, f(13)),
            ep(1, SourceId::RamPost, &[4, 6], &omega_inv, f(31)),
        ],
    };
    let (mut t, mut v) = (fresh_transcript(41), reg_vectors(placement));
    let run = source
        .bridge()
        .register(checked.families(), &leaves, &mut t, &mut v)
        .expect("register");
    let gathers = run.registered().gathers();
    let expected_shares = 3;
    session
        .resident_bigint_session(id.proof)
        .expect("resident session")
        .stage_slots(&session, layout, gathers.len(), expected_shares)
        .expect("stage_slots");
    let staged = session
        .take_resident_slots_prefix(id.proof)
        .expect("staged")
        .fields_table()
        .to_host()
        .expect("staged fields");

    let host_views = [
        (
            0usize,
            mul,
            mul_live,
            3usize,
            mul_class.ports().expect("p").writer(),
            &mul_old,
            &mul_deltas,
        ),
        (
            1usize,
            inv,
            inv_live,
            2usize,
            inv_class.ports().expect("p").writer(),
            &inv_old,
            &inv_deltas,
        ),
    ];
    fn for_each_eq(
        tensor: &OmegaTensor,
        live: usize,
        low_row: usize,
        mut cb: impl FnMut(usize, F128),
    ) {
        let low_mask = (1usize << tensor.low_log()) - 1;
        for g in tensor.start()..live {
            let rel = g - tensor.start();
            if (rel & low_mask) == low_row {
                let high = rel >> tensor.low_log();
                if high < (1usize << tensor.point().len()) {
                    cb(g, eq_index(tensor.point(), high).expect("eq"));
                }
            }
        }
    }
    type Pair = (F128, [F128; 64], [F128; 64]);
    let mut all_pairs: Vec<(usize, Pair)> = Vec::new();
    let (mut member_ranges, mut member_shares) = (Vec::new(), Vec::new());
    let (mut tail_old_hi, mut tail_del_hi) = (false, false);
    for (member_idx, gather) in gathers.iter().enumerate() {
        let start = all_pairs.len();
        let post = gather.source == SourceId::RamPost;
        for weight in &gather.weights {
            let ord = weight.provider.bigint_ordinal().expect("ord");
            let &(_, flavour, live, _, _, _, _) =
                host_views.iter().find(|v| v.0 == ord).expect("view");
            for tensor in weight.omega.table_tensors() {
                if gather.source == SourceId::Advice {
                    let mut scalar_sum = F128::zero();
                    for (r, row) in tensor.word_rows().enumerate() {
                        let mut mass = F128::zero();
                        for_each_eq(tensor, live, r, |_, w| mass += w);
                        scalar_sum += mass * row[0];
                    }
                    let mut bit_zero = [F128::zero(); 64];
                    bit_zero[0] = F128::one();
                    all_pairs.push((member_idx, (tensor.coefficient, bit_zero, [scalar_sum; 64])));
                } else {
                    let code = u64::from(PortCall::Bigint(flavour).advice_code());
                    for (r, bit_row) in tensor.word_rows().enumerate() {
                        let mut mass = F128::zero();
                        for_each_eq(tensor, live, r, |_, w| mass += w);
                        let mut word_sums = [F128::zero(); 64];
                        for (b, slot) in word_sums.iter_mut().enumerate() {
                            if (code >> b) & 1 != 0 {
                                *slot = mass;
                            }
                        }
                        all_pairs.push((member_idx, (tensor.coefficient, word_sums, bit_row)));
                    }
                }
            }
        }
        let port_start = all_pairs.len();
        let mut delta_pairs: Vec<Vec<Pair>> = vec![Vec::new(); host_views.len()];
        for (provider, offset, omega) in gather.port_weights() {
            let ord = provider.bigint_ordinal().expect("ord");
            let (view_idx, &(_, _, live, ports, writer, old, deltas)) = host_views
                .iter()
                .enumerate()
                .find(|(_, v)| v.0 == ord)
                .expect("view");
            let (port, lane) = port_lane(offset, 4).expect("lane");
            for tensor in omega.table_tensors() {
                for (r, bit_row) in tensor.word_rows().enumerate() {
                    let (mut old_sums, mut del_sums) = ([F128::zero(); 64], [F128::zero(); 64]);
                    for_each_eq(tensor, live, r, |g, w| {
                        let ow = old[g * ports * 4 + port * 4 + lane];
                        let dw = deltas[g * 4 + lane];
                        for (b, (o, d)) in old_sums.iter_mut().zip(&mut del_sums).enumerate() {
                            if (ow >> b) & 1 != 0 {
                                *o += w;
                            }
                            if (dw >> b) & 1 != 0 {
                                *d += w;
                            }
                        }
                    });
                    if tensor.start() == 256 {
                        tail_old_hi |= old_sums.iter().any(|v| (v.to_raw() >> 64) != 0);
                        if post && port == writer {
                            tail_del_hi |= del_sums.iter().any(|v| (v.to_raw() >> 64) != 0);
                        }
                    }
                    all_pairs.push((member_idx, (tensor.coefficient, old_sums, bit_row)));
                    if post && port == writer {
                        delta_pairs[view_idx].push((tensor.coefficient, del_sums, bit_row));
                    }
                }
            }
        }
        let mut shares = vec![(port_start, all_pairs.len())];
        if post {
            for pairs in delta_pairs {
                let s = all_pairs.len();
                all_pairs.extend(pairs.into_iter().map(|p| (member_idx, p)));
                shares.push((s, all_pairs.len()));
            }
        }
        member_ranges.push((start, all_pairs.len()));
        member_shares.push(shares);
    }
    let enc = |s: usize, e: usize| F128::from_raw((s as u128) | ((e as u128) << 64));
    let mut expected = Vec::new();
    for (m, &(start, end)) in member_ranges.iter().enumerate() {
        expected.push(enc(start, end));
        for share in 0..expected_shares {
            let (s, e) = member_shares[m]
                .get(share)
                .copied()
                .unwrap_or((start, start));
            expected.push(enc(s, e));
        }
    }
    for (member_idx, (coeff, left, right)) in &all_pairs {
        expected.push(*coeff);
        expected.push(F128::from_raw(*member_idx as u128));
        expected.extend_from_slice(left);
        expected.extend_from_slice(right);
    }
    assert!(tail_old_hi && tail_del_hi);
    assert_eq!(staged, expected);

    // keep: (b) short output and foreign tables must fail before reading a set latch.
    let resident = session
        .resident_bigint_session(id.proof)
        .expect("resident session");
    ctx.write_host(&fault, &[1u32, 0]).expect("latch");
    let before = DeviceTelemetry::local();
    let mut bad = BigintPortLayout {
        bytecode_plans: layout.bytecode_plans.clone(),
        staged_views: layout.staged_views.clone(),
        prefix_bit_sums: short,
        ..*layout
    };
    let stage = |ports: &BigintPortLayout| {
        resident.stage_slots(&session, ports, gathers.len(), expected_shares)
    };
    assert!(matches!(
        stage(&bad),
        Err(BigintScheduleError::Gpu(GpuError::Op(OpError::Capacity {
            needed: PREFIX_BIT_SUMS_LEN,
            capacity,
        }))) if capacity == PREFIX_BIT_SUMS_LEN - 1
    ));
    assert_eq!(DeviceTelemetry::local(), before);
    bad.prefix_bit_sums = layout.prefix_bit_sums;
    bad.prefix_record_weights = short;
    assert!(matches!(
        stage(&bad),
        Err(BigintScheduleError::Gpu(GpuError::Op(
            OpError::Capacity { .. }
        )))
    ));
    bad.prefix_record_weights = layout.prefix_record_weights;
    bad.prefix_fields = Shape::new(log_t, 16, Vec::new())
        .table::<F128>(layout.prefix_fields_cap, 0..=15)
        .expect("foreign");
    assert!(matches!(
        stage(&bad),
        Err(BigintScheduleError::Gpu(GpuError::Op(
            OpError::ForeignTable
        )))
    ));
    assert!(matches!(
        resident.stage_slots(&session, layout, gathers.len(), 2),
        Err(BigintScheduleError::Shape(_))
    ));
    let mut members: Vec<_> = (0..gathers.len())
        .map(|gather_index| MixedSlotMember::ResidentBigint { gather_index })
        .collect();
    members[1] = MixedSlotMember::ResidentBigint { gather_index: 0 };
    assert!(matches!(
        resident.stage_slots_mixed(&session, layout, &members, expected_shares),
        Err(BigintScheduleError::Shape(_))
    ));
    members[1] = MixedSlotMember::ResidentBigint { gather_index: 1 };
    let ranges = [0..0, 0..usize::MAX];
    members.push(MixedSlotMember::HostGather(BridgeGatherSpec {
        pairs: &[],
        coefficients: &[],
        outputs: &[],
        exit_shares: &ranges,
    }));
    assert!(matches!(
        resident.stage_slots_mixed(&session, layout, &members, expected_shares),
        Err(BigintScheduleError::Schedule(_))
    ));
    members.truncate(gathers.len());
    assert!(matches!(
        resident.stage_slots(&session, layout, gathers.len(), 1_000_000),
        Err(BigintScheduleError::Shape(_))
    ));
    let after = DeviceTelemetry::local();
    assert_eq!(after.launches, before.launches);
    assert_eq!(after.h2d_bytes, before.h2d_bytes);
    assert_eq!(after.d2h_bytes, before.d2h_bytes);
    assert!(matches!(
        resident.stage_slots(&session, layout, gathers.len(), expected_shares),
        Err(BigintScheduleError::DeviceFault)
    ));
    assert!(matches!(
        session.resident_slot_tables(id.proof, checked.families(), &members, expected_shares),
        Err(BinaryJoltProverError::Device(error))
            if matches!(error.downcast_ref(), Some(BigintScheduleError::DeviceFault))
    ));
    assert_eq!(DeviceTelemetry::local().launches, before.launches);
    assert!(session.take_resident_slots_prefix(id.proof).is_none());
}
