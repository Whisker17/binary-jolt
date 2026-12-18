use std::error::Error;
use std::sync::Arc;
use std::thread;

use binary_jolt_arith::family::segments::Rect;
use binary_jolt_arith::integer::MOpcode;
use binary_jolt_arith::{Addon, BitsRow, Configuration, CycleFacts, TraceExponent};
use binary_jolt_isa::DecodeMode;
use binary_jolt_pcs::backend::CheckedCommitShape;
use binary_jolt_prover::bitz::auxiliary::{self, AuxProverCommitted};
use binary_jolt_prover::bitz::front::PlacedGeometry;
use binary_jolt_prover::bitz::piop::{logical_words, BigintRows};
use binary_jolt_prover::bitz::sparse::prologue;
use binary_jolt_prover::family::ResidentBigintSource;
use binary_jolt_prover::plane::BinaryJoltWitness;
use binary_jolt_prover::prover::backend::{BitzInput, ProvingBackend};
use binary_jolt_prover::prover::bigint::{
    prepare_bigint_for_test, BigintRegistrationProvenance, ResidentBigintBridge,
    ResidentBigintFinished, ResidentBigintRun,
};
use binary_jolt_prover::prover::{ProverPreprocessing, WitnessAdmission};
use binary_jolt_prover::stages::hosted::device::HostedDeviceSpec;
use binary_jolt_prover::stages::hosted::{prove_standalone, HostedProver};
use binary_jolt_prover::stages::reduce::cycles::family::{evaluate, FamilyProver};
use binary_jolt_prover::state::ProofScope;
use binary_jolt_prover::test_programs::{asm, Program};
use binary_jolt_trace::{preprocess_with_configuration, trace_adapt};
use binary_jolt_transcript::schedule::EndState;
use binary_jolt_verifier::admission::{descriptor::rows, Admission, DescriptorPolicy};
use binary_jolt_verifier::bitz::bigint::reads::advice_claims as bigint_advice_claims;
use binary_jolt_verifier::bitz::bigint::{BigintHeader, BigintPlacement};
use binary_jolt_verifier::bitz::bridge::bigint::{
    registration_phase, BigintCycleValues, RegisteredBigint,
};
use binary_jolt_verifier::bitz::bridge::claims::SourceId;
use binary_jolt_verifier::bitz::bridge::weights::{Omega, OmegaTensor, TableBits};
use binary_jolt_verifier::bitz::leaves::{
    AdviceEndpoint, AdviceKind, BigintNativeEndpoint, NormalizedLeaves, PieceClass,
};
use binary_jolt_verifier::bitz::piop::{BigintCounts, BIGINT_CLASSES};
use binary_jolt_verifier::bitz::plan::IntegerClass;
use binary_jolt_verifier::bitz::prepared::PinnedArithmetic;
use binary_jolt_verifier::claims::router_cycle::ports::{ClassLink, ClassLinkDraw};
use binary_jolt_verifier::commitment::BitsGeometry;
use binary_jolt_verifier::grinding::{PhaseTable, VectorProver};
use binary_jolt_verifier::program::{MachineConfig, ProgramMode};
use binary_jolt_verifier::stages::hosted::HostSchedule;
#[cfg(not(target_os = "zkvm"))]
use binary_jolt_verifier::stages::memory::read::ports::RamMemoryRead;
use binary_jolt_verifier::stages::reduce::cycles::columns::ColumnsClaim;
use binary_jolt_verifier::stages::reduce::cycles::family::{
    FamilyMember, TensorClaim, TensorRead, Window,
};
use binary_jolt_verifier::statement::{CheckedInputs, Statement};
use binary_jolt_verifier::transcript::BinaryJoltTranscript;
use binary_jolt_verifier::whir::{params::ParameterSet, WhirBits};
use binary_jolt_verifier::HashSuite;
use common::jolt_device::MemoryConfig;
use jolt_field::F128;
use jolt_sumcheck::ProveRounds;
use tracer::emulator::elf_analyzer::test_elf::{build_elf64, StrtabOrder};

use super::*;
use crate::backend::bitz::native::oracle;
use crate::backend::bitz::{BitzLayouts, ResidentFault};
use crate::backend::history::finish_proof_execution;
use crate::backend::memory::replay_verifier;
use crate::backend::ProofBinding;
use crate::bitz::compact::folded::tests::SOURCE;
use crate::bitz::compact::{BigintPayloadLayout, CompactClassInput, PayloadLayout};
use crate::capability::proof_capability;
use crate::device::schedule::bigint::{
    KeccakSplitReceipt, RegistrationGate, RegistrationRoute, ResidentBigintPortView,
};
use crate::device::schedule::ram::ports::history::HistoryIdentity;
use crate::device::schedule::ram::ports::FamilyHistory;
use crate::device::schedule::reduce_family::program::EQ_LO_BITS;
use crate::device::schedule::reduce_family::{
    model::{self, Launch, Tables},
    FamilyDeclaration, FamilyProgram, KERNELS,
};
use crate::device::telemetry::{
    self, DeviceTelemetry, Execution, Outcome, Phase, Producer, ProofExecution, Route, Stage,
    MEMCPY_HOST_TO_DEVICE,
};
use crate::device::{ExpandedTrace, ProofContext, BITZ_FRONT, OUTER};
use crate::error::CapabilityMiss;
use crate::CudaBackend;
use common::constants::RAM_START_ADDRESS;

fn capture(t: &BinaryJoltTranscript) -> Result<EndState, BitzError> {
    EndState::capture(t).map_err(|_| BitzError::ScheduleReceipt)
}

struct TestResidentBridge {
    counts: BigintCounts,
    provenance: Option<(ProofScope, u64, usize)>,
    skip_phase: bool,
}

impl Debug for TestResidentBridge {
    fn fmt(&self, f: &mut Formatter<'_>) -> FmtResult {
        f.debug_struct("TestResidentBridge")
            .field("counts", &self.counts)
            .field("provenance", &self.provenance)
            .field("skip_phase", &self.skip_phase)
            .finish_non_exhaustive()
    }
}

impl TestResidentBridge {
    fn new(counts: BigintCounts, provenance: Option<(ProofScope, u64, usize)>) -> Self {
        Self {
            counts,
            provenance,
            skip_phase: false,
        }
    }
}

struct TestResidentRun {
    registered: RegisteredBigint,
    provenance: Option<BigintRegistrationProvenance>,
}

impl ResidentBigintRun for TestResidentRun {
    fn registered(&self) -> &RegisteredBigint {
        &self.registered
    }

    fn registration_provenance(&self) -> Option<BigintRegistrationProvenance> {
        self.provenance
    }

    fn prefix_members(&mut self) -> Result<Vec<Box<dyn HostedProver>>, BinaryJoltProverError> {
        Err(device(BitzError::Shape))
    }

    fn finish_prefix(
        &mut self,
        _r_bit: &[F128],
        _alphas: &[F128],
        _exit: F128,
        _exit_fields: Vec<F128>,
        _residual: F128,
    ) -> Result<(), BinaryJoltProverError> {
        Err(device(BitzError::Shape))
    }

    fn cycle_member(
        &mut self,
        _families: &FamilyDescriptor,
    ) -> Result<Box<dyn HostedProver>, BinaryJoltProverError> {
        Err(device(BitzError::Shape))
    }

    #[cfg(not(target_os = "zkvm"))]
    fn memory(&self) -> Result<Option<RamMemoryRead<F128>>, BinaryJoltProverError> {
        Ok(None)
    }

    fn prepare_records(
        self: Box<Self>,
        _families: &FamilyDescriptor,
        _cycle: BigintCycleValues,
        _r_3: &[F128],
        _transcript: &mut BinaryJoltTranscript,
        _vectors: &mut VectorProver,
    ) -> Result<ResidentBigintFinished, BinaryJoltProverError> {
        Err(device(BitzError::Shape))
    }
}

impl ResidentBigintBridge for TestResidentBridge {
    fn counts(&self) -> BigintCounts {
        self.counts
    }

    fn prove_arithmetic(
        &self,
        _families: &FamilyDescriptor,
        _transcript: &mut BinaryJoltTranscript,
        _vectors: &mut VectorProver,
    ) -> Result<IntegerRun, BinaryJoltProverError> {
        // Strict resident mode must dispatch through placed device BitZ, never this fallback.
        Err(device(BitzError::Shape))
    }

    fn class_link_target(
        &self,
        _link: &ClassLink,
        _draw: &ClassLinkDraw,
        _r_bit: &[F128],
    ) -> Result<F128, BinaryJoltProverError> {
        Err(device(BitzError::Shape))
    }

    fn register(
        &self,
        families: &FamilyDescriptor,
        leaves: &NormalizedLeaves,
        transcript: &mut BinaryJoltTranscript,
        vectors: &mut VectorProver,
    ) -> Result<Box<dyn ResidentBigintRun>, BinaryJoltProverError> {
        let placement = families
            .bigint_placement()
            .ok_or_else(|| device(BitzError::Shape))?;
        if self.skip_phase {
            // Dishonest bridge: skips `vectors` registration phase draw on a throwaway vector.
            let mut fake_vecs = VectorProver::for_statement(
                PhaseTable::for_phases([registration_phase(placement)])
                    .map_err(|_| device(BitzError::Shape))?
                    .planned_phases(),
            );
            let registered = RegisteredBigint::register(
                placement,
                &leaves.bigint_native,
                (transcript, &mut fake_vecs),
            )?;
            return Ok(Box::new(TestResidentRun {
                registered,
                provenance: None,
            }));
        }
        let Some((proof, generation, proof_start)) = self.provenance else {
            let registered = RegisteredBigint::register(
                placement,
                &leaves.bigint_native,
                (transcript, vectors),
            )?;
            return Ok(Box::new(TestResidentRun {
                registered,
                provenance: None,
            }));
        };
        let mut gate = RegistrationGate::new(
            proof,
            1,
            generation,
            RegistrationRoute::BigintOnly { has_bigint: true },
            Some(placement),
            &leaves.bigint_native,
        )
        .map_err(device)?;
        let token = gate
            .issue_after_normalize(transcript, vectors.drawn_elements(), proof_start, None)
            .map_err(device)?;
        let (_next, receipt) = gate
            .register_bigint(token, placement, &leaves.bigint_native, transcript, vectors)
            .map_err(device)?;
        Ok(Box::new(TestResidentRun {
            registered: receipt.registered,
            provenance: Some(BigintRegistrationProvenance {
                proof: receipt.proof,
                generation: receipt.generation,
                vector_start: receipt.vector_start,
                proof_start: receipt.proof_range.start,
                proof_end: receipt.proof_range.end,
            }),
        }))
    }
}

type XbigintFixture = (
    Statement,
    ProverPreprocessing<WhirBits>,
    BinaryJoltWitness,
    BigintHeader,
);

fn build_xbigint_checked_words(
    config: Configuration,
    mode: ProgramMode,
    suite: HashSuite,
    counts: [u64; BIGINT_CLASSES],
    log_t: u8,
    mut words: Vec<u32>,
) -> Result<XbigintFixture, Box<dyn Error>> {
    words.push(asm::jolt_success());
    let elf = build_elf64(&words, &[], StrtabOrder::GnuLd);
    let mode_id = match mode {
        ProgramMode::Public => 1,
        ProgramMode::Committed => 2,
    };
    let row = rows::fixture_for(config, mode_id, suite)?;
    let admission = Admission::admit(DescriptorPolicy::experimental(), &row.encode())?;
    let memory = MemoryConfig {
        max_input_size: 8,
        max_output_size: 8,
        max_trusted_advice_size: 0,
        max_untrusted_advice_size: 0,
        stack_size: 4096,
        heap_size: 0x4000,
        program_size: None,
    };
    let program = preprocess_with_configuration(&elf, memory, DecodeMode::Strict, config)?;
    let prep = ProverPreprocessing::<WhirBits>::new_descriptor(
        program.bytecode,
        program.image,
        MachineConfig {
            program: mode,
            ..Default::default()
        },
        (),
        row.digest(),
        &admission,
        program.entry_pc,
    )?;
    let mut output = trace_adapt(
        &elf,
        &[],
        &program.memory_config,
        DecodeMode::Strict,
        prep.bytecode(),
        &prep.image(),
        program.entry_pc,
    )?;
    let target_len = 1usize << log_t.max(output.trace.log_T());
    if output.trace.facts.len() < target_len {
        let stall =
            CycleFacts::stall(prep.bytecode(), output.trace.final_pc()).ok_or(BitzError::Shape)?;
        output.trace.facts.resize(target_len, stall);
    }
    let statement = Statement {
        continuation: None,
        device: output.device,
    };
    let checked = CheckedInputs::of_statement(
        prep.verifier(),
        &statement,
        TraceExponent::try_from(u64::from(log_t.max(output.trace.log_T())))?,
        output.trace.log_K_ram,
        output.trace.final_pc(),
    )?;
    let witness = BinaryJoltWitness::from_facts(
        checked.layout().clone(),
        prep.statics().bytecode.clone(),
        &output.trace.facts,
        prep.initial_ram(&checked),
    )?;
    let header = BigintHeader {
        counts,
        integer_counts: Default::default(),
    };
    Ok((statement, prep, witness, header))
}

fn build_xbigint_checked(
    config: Configuration,
    mode: ProgramMode,
    suite: HashSuite,
    counts: [u64; BIGINT_CLASSES],
    log_t: u8,
) -> Result<XbigintFixture, Box<dyn Error>> {
    build_xbigint_checked_words(
        config,
        mode,
        suite,
        counts,
        log_t,
        Program::CountingLoop.words(),
    )
}

fn commit_shape(
    checked: &CheckedInputs<'_, WhirBits>,
) -> Result<CheckedCommitShape, Box<dyn Error>> {
    let geometry = BitsGeometry {
        log_rows: checked.families().placement().log_rows(),
    };
    Ok(
        CheckedCommitShape::trace(geometry, ParameterSet::default(), checked.trace_opening())?
            .with_hash_suite(checked.preprocessing().hash_suite()),
    )
}

fn endpoints_for_placement(
    placement: &BigintPlacement,
) -> Result<Vec<BigintNativeEndpoint>, Box<dyn Error>> {
    let mut out = Vec::new();
    for class in placement.classes() {
        let log_rec = class.live().next_power_of_two().ilog2() as usize;
        let omega = Omega::tensors(vec![OmegaTensor::scalar_window(
            0,
            vec![F128::from_raw(3); log_rec],
        )?])?;
        out.push(BigintNativeEndpoint {
            ordinal: class.ordinal(),
            source: SourceId::RamPre,
            weights: vec![(0, omega.clone())],
            value: F128::from_raw(11 + class.ordinal() as u128),
        });
        let post = if class.ports().is_some_and(|t| t.bases().len() == 3) {
            8
        } else {
            4
        };
        out.push(BigintNativeEndpoint {
            ordinal: class.ordinal(),
            source: SourceId::RamPost,
            weights: vec![(post, omega)],
            value: F128::from_raw(29 + class.ordinal() as u128),
        });
    }
    Ok(out)
}

fn check_auxiliary_parity(
    reference: IntegerRun,
    actual: IntegerRun,
    cpu: &mut BinaryJoltTranscript,
    resident: &mut BinaryJoltTranscript,
) -> Result<(), Box<dyn Error>> {
    use binary_jolt_arith::LOG_SHEET_COLUMNS;
    let expected = reference.fixture_auxiliary(cpu)?;
    let observed = actual.fixture_auxiliary(resident)?;
    assert_eq!(expected.commitment, observed.commitment);
    let committed = expected
        .state
        .downcast::<AuxProverCommitted>()
        .map_err(|_| BitzError::Shape)?;
    let schedule = HostSchedule::standalone(&[expected.member.degrees()])?;
    let (a, mut a_out) = prove_standalone(vec![expected.member], schedule.into_schedule(), cpu)?;
    let schedule = HostSchedule::standalone(&[observed.member.degrees()])?;
    let (b, mut b_out) =
        prove_standalone(vec![observed.member], schedule.into_schedule(), resident)?;
    assert_eq!(a.proof, b.proof);
    let a = a_out.pop().ok_or(BitzError::Shape)?;
    let b = b_out.pop().ok_or(BitzError::Shape)?;
    assert_eq!((&a.point, &a.output_claims), (&b.point, &b.output_claims));
    let (col, row) = a.point.split_at(LOG_SHEET_COLUMNS);
    let claim = ColumnsClaim::new(
        col.to_vec(),
        row.to_vec(),
        a.output_claims.try_into().map_err(|_| BitzError::Shape)?,
    );
    let cpu_open = auxiliary::open(committed.into_pending(claim.clone()), cpu)?;
    let state = observed
        .state
        .downcast::<AuxProverCommitted>()
        .map_err(|_| BitzError::Shape)?;
    let gpu_open = auxiliary::open(state.into_pending(claim), resident)?;
    assert_eq!(cpu_open, gpu_open);
    assert_eq!(capture(cpu)?, capture(resident)?);
    Ok(())
}

fn build_normalized(
    checked: &CheckedInputs<'_, WhirBits>,
    admitted: &AdmittedArithmetic<'_>,
) -> Result<NormalizedLeaves, Box<dyn Error>> {
    let placement = checked
        .families()
        .bigint_placement()
        .ok_or(BitzError::Shape)?;
    let mut normalized = NormalizedLeaves::default();
    for piece in &admitted
        .shape()
        .ok_or(BitzError::Shape)?
        .leaves
        .combined_classes
    {
        let PieceClass::BigintAdvice {
            ordinal,
            first_bit,
            bits,
        } = *piece
        else {
            continue;
        };
        let class = placement
            .classes()
            .iter()
            .find(|class| class.ordinal() == ordinal)
            .ok_or(BitzError::Shape)?;
        let log_rec = class.live().next_power_of_two().ilog2() as usize;
        let point = vec![F128::from_raw(5); log_rec];
        let tensor = match bits {
            TableBits::Scalar => OmegaTensor::scalar_window(0, point)?,
            TableBits::Word => OmegaTensor::word_window(
                0,
                point,
                &std::array::from_fn(|b| F128::from_raw(17 + b as u128)),
            )?,
        };
        normalized.advice.push(AdviceEndpoint {
            kind: AdviceKind::Bigint {
                ordinal,
                first_bit,
                bits,
            },
            omega: Omega::tensors(vec![tensor])?,
            value: F128::from_raw(7),
        });
    }
    Ok(normalized)
}

fn declare_live_reduce_cycles(
    shape: &mut Shape,
    checked: &CheckedInputs<'_, WhirBits>,
    admitted: &AdmittedArithmetic<'_>,
    suite: HashSuite,
) -> Result<(), Box<dyn Error>> {
    let layout = admitted.layout().ok_or(BitzError::Shape)?;
    let normalized = build_normalized(checked, admitted)?;
    let mut cap_t =
        BinaryJoltTranscript::new_with_seed(&[suite.id() as u8; 32].into(), &0_u64, [0; 32]);
    let cap = bigint_family_capacity(
        checked.families(),
        layout,
        &normalized,
        Vec::new(),
        &mut cap_t,
    )?;
    shape.reduce_cycles(checked.layout(), Some(cap))?;
    Ok(())
}

// keep: (d) Strict private Xbigint binding matches CPU arithmetic, auxiliary WHIR, and X3 registration in both hash suites.
#[test]
fn strict_xbigint_private_binding_parity_both_suites() -> Result<(), Box<dyn Error>> {
    let config = Configuration::RV64I.with(Addon::Xbigint);
    for suite in HashSuite::ALL {
        for levels in [1usize, 2] {
            let case = oracle::case(1, false, false, levels)?;
            let mut counts = [0u64; BIGINT_CLASSES];
            counts[0] = 1;
            let (statement, prep, witness, header) =
                build_xbigint_checked(config, ProgramMode::Public, suite, counts, 7)?;
            let checked = CheckedInputs::of_statement(
                prep.verifier(),
                &statement,
                witness.trace_exponent()?,
                witness.layout().log_K_ram() as u8,
                witness.final_pc(),
            )?
            .with_key_bigint_counts(header)?;
            assert_eq!(
                proof_capability(&checked, checked.chains()?),
                Err(CapabilityMiss::Configuration {
                    configuration: config
                })
            );
            let admitted = AdmittedArithmetic::from_checked(&checked)?;
            assert!(admitted.is_bigint_route() && admitted.has_live_arithmetic());
            let commit = commit_shape(&checked)?;
            let mut shape = Shape::new(16, 1, Vec::new());
            let geometry = PlacedGeometry {
                layout: &case.layout,
                plan: &case.plan,
                sparse: &admitted.shape().ok_or(BitzError::Shape)?.sparse,
                auxiliary: case.source.as_ref(),
            };
            let pinned = PinnedArithmetic::from_layout(case.layout.clone(), case.plan.clone())?;
            let layouts = BitzLayouts::declare_placed_arithmetic(
                &mut shape,
                &geometry,
                &pinned.leaves.combined_classes,
                0,
                true,
            )?;
            assert_eq!(shape.auxiliary_slots().is_some(), levels == 2);

            let ctx = ProofContext::backed(&shape)?;
            let (_, mut scatter) = case.scatter(&layouts, &ctx, SOURCE)?;
            let mut transcript = replay_verifier(&case.seed);
            let run = layouts.submit_placed_host(
                &ctx,
                SOURCE,
                None,
                &mut transcript,
                scatter.as_mut(),
                None,
                None,
                &mut Output::default(),
            )?;
            assert_eq!(
                run.fixture_arithmetic()?.piop.to_bytes()?,
                case.run.fixture_arithmetic()?.piop.to_bytes()?
            );
            assert_eq!(capture(&transcript)?, capture(&case.final_state)?);
            if levels == 2 {
                let mut cpu = replay_verifier(&case.final_state);
                check_auxiliary_parity(case.run, run, &mut cpu, &mut transcript)?;
            }

            let mut session_shape = Shape::new(
                checked.log_T() as u32,
                1 << checked.families().placement().log_committed_sheets(),
                Vec::new(),
            );
            session_shape.commit(&commit)?;
            let shape_arith = admitted.shape().ok_or(BitzError::Shape)?;
            let placed_geo = admitted.placed_geometry().ok_or(BitzError::Shape)?;
            session_shape.declare_bigint_bitz(
                &placed_geo,
                &shape_arith.leaves.combined_classes,
                0,
                true,
            )?;
            let wrong_suite = if suite == HashSuite::Sha3_256 {
                HashSuite::Keccak256
            } else {
                HashSuite::Sha3_256
            };
            let wrong_commit = commit.clone().with_hash_suite(wrong_suite);
            let proof = ProofScope::fixture()?;
            let seed = BinaryJoltTranscript::new_with_seed(
                &[suite.id() as u8; 32].into(),
                &0_u64,
                [0; 32],
            );
            let source = CompactSource {
                trace_rows: 1u64 << checked.log_T(),
                ..SOURCE
            };
            // Live binding refuses a shape missing the packed family-reduction layout.
            {
                let no_reduce = CudaBackend::emulated(&session_shape)?;
                let session = no_reduce.session(&session_shape)?;
                let binding = StrictBigintBinding::from_checked(
                    &checked,
                    proof,
                    source,
                    commit.clone(),
                    capture(&seed)?,
                    None,
                    None,
                )?;
                assert!(session.install_strict_bigint(&checked, binding).is_err());
            }

            declare_live_reduce_cycles(&mut session_shape, &checked, &admitted, suite)?;
            check_whir_close(&checked, &admitted, &commit, &session_shape)?;
            assert!(check_whir_close(&checked, &admitted, &wrong_commit, &session_shape).is_err());
            let backend = CudaBackend::emulated(&session_shape)?;
            let session = backend.session(&session_shape)?;
            // Production install rejects mismatched WHIR commit suite directly.
            let bad_commit = StrictBigintBinding::from_checked(
                &checked,
                proof,
                source,
                wrong_commit.clone(),
                capture(&seed)?,
                None,
                None,
            )?;
            assert!(session.install_strict_bigint(&checked, bad_commit).is_err());
            let binding = StrictBigintBinding::from_checked(
                &checked,
                proof,
                source,
                commit.clone(),
                capture(&seed)?,
                None,
                None,
            )?;
            session.install_strict_bigint(&checked, binding)?;

            let placement = checked
                .families()
                .bigint_placement()
                .ok_or(BitzError::Shape)?;
            let mut reg_t = replay_verifier(&seed);
            let mut vectors = VectorProver::for_statement(
                PhaseTable::for_phases([registration_phase(placement)])?.planned_phases(),
            );
            let endpoints = endpoints_for_placement(placement)?;
            let mut gate = RegistrationGate::new(
                proof,
                1,
                source.epoch,
                RegistrationRoute::BigintOnly { has_bigint: true },
                Some(placement),
                &endpoints,
            )?;
            let token = gate.issue_after_normalize(&reg_t, 0, 0, None)?;
            let (token, mut receipt) =
                gate.register_bigint(token, placement, &endpoints, &mut reg_t, &mut vectors)?;
            let _token = gate.enter_outer(token, &reg_t)?;
            session.record_strict_bigint_registration(proof, &receipt)?;
            // Duplicate registration fails closed on the active binding.
            assert!(session
                .record_strict_bigint_registration(proof, &receipt)
                .is_err());
            drop(session);

            // Each registration provenance/range and WHIR rejection uses a fresh valid binding.
            let fresh_binding = || -> Result<CudaSession<'_>, Box<dyn Error>> {
                let s = backend.session(&session_shape)?;
                let b = StrictBigintBinding::from_checked(
                    &checked,
                    proof,
                    source,
                    commit.clone(),
                    capture(&seed)?,
                    None,
                    None,
                )?;
                s.install_strict_bigint(&checked, b)?;
                Ok(s)
            };
            {
                let s = fresh_binding()?;
                let mut bad_gen = BigintRegistrationReceipt {
                    generation: source.epoch + 1,
                    ..receipt
                };
                assert!(s
                    .record_strict_bigint_registration(proof, &bad_gen)
                    .is_err());
                bad_gen.generation = source.epoch;
                receipt = bad_gen;
            }
            {
                let s = fresh_binding()?;
                let mut bad_proof = BigintRegistrationReceipt {
                    proof: ProofScope::fixture()?,
                    ..receipt
                };
                assert!(s
                    .record_strict_bigint_registration(proof, &bad_proof)
                    .is_err());
                bad_proof.proof = proof;
                receipt = bad_proof;
            }
            {
                let s = fresh_binding()?;
                receipt.vector_start = 1;
                receipt.draw_ranges[0].start = 1;
                assert!(s
                    .record_strict_bigint_registration(proof, &receipt)
                    .is_err());
                receipt.vector_start = 0;
                receipt.draw_ranges[0].start = 0;
            }
            {
                let s = fresh_binding()?;
                let orig = receipt.proof_range.clone();
                receipt.proof_range = (orig.start + 1)..(orig.end + 1);
                assert!(s
                    .record_strict_bigint_registration(proof, &receipt)
                    .is_err());
                receipt.proof_range = orig;
            }
            for (oracle_commit, oracle_scope) in [
                (Some(&commit), None),
                (None, Some(proof)),
                (Some(&wrong_commit), Some(proof)),
                (Some(&commit), Some(ProofScope::fixture()?)),
            ] {
                let s = fresh_binding()?;
                assert!(s
                    .check_strict_bigint_whir_close(oracle_commit, oracle_scope)
                    .is_err());
            }
        }
    }
    Ok(())
}

// keep: (e) Missing, stale, replayed, faulted, mixed-native, and empty-X strict bindings fail closed before CPU dispatch.
#[test]
fn strict_xbigint_rejects_missing_stale_and_empty_bindings() -> Result<(), Box<dyn Error>> {
    let config = Configuration::RV64I.with(Addon::Xbigint);
    let mut live_counts = [0u64; BIGINT_CLASSES];
    live_counts[0] = 2;
    let (statement, prep, witness, header) = build_xbigint_checked(
        config,
        ProgramMode::Public,
        HashSuite::Sha3_256,
        live_counts,
        7,
    )?;
    let checked = CheckedInputs::of_statement(
        prep.verifier(),
        &statement,
        witness.trace_exponent()?,
        witness.layout().log_K_ram() as u8,
        witness.final_pc(),
    )?
    .with_key_bigint_counts(header)?;
    let admitted = AdmittedArithmetic::from_checked(&checked)?;
    let commit = commit_shape(&checked)?;
    let mut shape = Shape::new(
        checked.log_T() as u32,
        1 << checked.families().placement().log_committed_sheets(),
        Vec::new(),
    );
    shape.commit(&commit)?;
    let shape_arith = admitted.shape().ok_or(BitzError::Shape)?;
    let placed_geo = admitted.placed_geometry().ok_or(BitzError::Shape)?;
    shape.declare_bigint_bitz(&placed_geo, &shape_arith.leaves.combined_classes, 0, true)?;
    declare_live_reduce_cycles(&mut shape, &checked, &admitted, HashSuite::Sha3_256)?;
    let backend = CudaBackend::emulated(&shape)?;
    let session = backend.session(&shape)?;
    let empty_rows: [BigintRows; BIGINT_CLASSES] = BigintRows::fixture_classes();
    let mut transcript = BinaryJoltTranscript::new_with_seed(&[9; 32].into(), &0_u64, [0; 32]);
    let before = capture(&transcript)?;
    let err = session.prove_bitz(
        &checked,
        BitzInput::Bigint {
            rows: &empty_rows,
            witness: &witness,
        },
        &mut transcript,
    );
    assert!(matches!(err, Err(BinaryJoltProverError::Device(e)) if e.is::<MissingPlacement>()));
    assert_eq!(session.bitz_runs(), 0);
    assert_eq!(capture(&transcript)?, before);

    // Stale/mismatched duplex token invalidates binding without touching transcript.
    let proof = ProofScope::fixture()?;
    let wrong_seed = BinaryJoltTranscript::new_with_seed(&[77; 32].into(), &0_u64, [0; 32]);
    let source = CompactSource {
        trace_rows: 1u64 << checked.log_T(),
        ..SOURCE
    };
    let binding = StrictBigintBinding::from_checked(
        &checked,
        proof,
        source,
        commit.clone(),
        capture(&wrong_seed)?,
        None,
        Some(Box::new(|_, _| {
            Err(BitzError::Resident(ResidentFault::InvalidCycle))
        })),
    )?;
    session.install_strict_bigint(&checked, binding)?;
    // Active strict binding forbids CPU fallback even on non-requires_device shapes.
    assert!(session.allow_host("reduce.cycles").is_err());
    assert!(session.finish_strict_bigint(proof).is_err());

    let stale_binding = StrictBigintBinding::from_checked(
        &checked,
        proof,
        source,
        commit.clone(),
        capture(&wrong_seed)?,
        None,
        Some(Box::new(|_, _| {
            Err(BitzError::Resident(ResidentFault::InvalidCycle))
        })),
    )?;
    session.install_strict_bigint(&checked, stale_binding)?;
    assert!(session
        .prove_bitz(
            &checked,
            BitzInput::Bigint {
                rows: &empty_rows,
                witness: &witness,
            },
            &mut transcript,
        )
        .is_err());
    assert_eq!(capture(&transcript)?, before);
    assert!(session.finish_strict_bigint(proof).is_err());

    // Scatter fault latch fails closed, invalidates binding, and leaves transcript untouched.
    let fault_binding = StrictBigintBinding::from_checked(
        &checked,
        proof,
        source,
        commit.clone(),
        before.clone(),
        None,
        Some(Box::new(|_, _| {
            Err(BitzError::Resident(ResidentFault::InvalidCycle))
        })),
    )?;
    session.install_strict_bigint(&checked, fault_binding)?;
    assert!(session
        .prove_bitz(
            &checked,
            BitzInput::Bigint {
                rows: &empty_rows,
                witness: &witness,
            },
            &mut transcript,
        )
        .is_err());
    assert_eq!(capture(&transcript)?, before);
    assert!(session.finish_strict_bigint(proof).is_err());

    // Mixed M+X requires StrictNativeBinding and fails closed without resident expansion.
    let mixed_cfg = Configuration::RV64I.with(Addon::M).with(Addon::Xbigint);
    let (m_stmt, m_prep, m_wit, mut m_hdr) = build_xbigint_checked(
        mixed_cfg,
        ProgramMode::Public,
        HashSuite::Sha3_256,
        live_counts,
        7,
    )?;
    m_hdr.integer_counts[0] = 1;
    let m_checked = CheckedInputs::of_statement(
        m_prep.verifier(),
        &m_stmt,
        m_wit.trace_exponent()?,
        m_wit.layout().log_K_ram() as u8,
        m_wit.final_pc(),
    )?
    .with_key_bigint_counts(m_hdr)?;
    let m_admitted = AdmittedArithmetic::from_checked(&m_checked)?;
    let m_commit = commit_shape(&m_checked)?;
    let mut m_shape = Shape::new(
        m_checked.log_T() as u32,
        1 << m_checked.families().placement().log_committed_sheets(),
        Vec::new(),
    );
    m_shape.commit(&m_commit)?;
    let m_arith = m_admitted.shape().ok_or(BitzError::Shape)?;
    let m_geo = m_admitted.placed_geometry().ok_or(BitzError::Shape)?;
    m_shape.declare_bigint_bitz(&m_geo, &m_arith.leaves.combined_classes, 0, true)?;
    declare_live_reduce_cycles(&mut m_shape, &m_checked, &m_admitted, HashSuite::Sha3_256)?;
    let fault_slot = m_shape.table(1, BITZ_FRONT..=BITZ_FRONT)?;
    let m_backend = CudaBackend::emulated(&m_shape)?;
    let m_session = m_backend.session(&m_shape)?;
    let m_source = CompactSource {
        trace_rows: 1u64 << m_checked.log_T(),
        ..SOURCE
    };
    assert!(StrictBigintBinding::from_checked(
        &m_checked,
        proof,
        m_source,
        m_commit.clone(),
        before.clone(),
        None,
        None,
    )
    .is_err());
    let fault_table = m_session.context().reserve(fault_slot, 1)?;
    let m_binding = StrictBigintBinding::from_checked(
        &m_checked,
        proof,
        m_source,
        m_commit,
        before.clone(),
        Some(StrictNativeBinding {
            active: m_wit.cycle_count(),
            fault: fault_table,
        }),
        Some(Box::new(|_, _| {
            Err(BitzError::Resident(ResidentFault::InvalidCycle))
        })),
    )?;
    m_session.install_strict_bigint(&m_checked, m_binding)?;
    assert!(m_session
        .prove_bitz(
            &m_checked,
            BitzInput::Bigint {
                rows: &empty_rows,
                witness: &m_wit,
            },
            &mut transcript,
        )
        .is_err());
    assert_eq!(capture(&transcript)?, before);
    assert!(m_session.finish_strict_bigint(proof).is_err());

    let (e_stmt, e_prep, e_wit, e_hdr) = build_xbigint_checked(
        config,
        ProgramMode::Public,
        HashSuite::Keccak256,
        [0u64; BIGINT_CLASSES],
        7,
    )?;
    let e_checked = CheckedInputs::of_statement(
        e_prep.verifier(),
        &e_stmt,
        e_wit.trace_exponent()?,
        e_wit.layout().log_K_ram() as u8,
        e_wit.final_pc(),
    )?
    .with_key_bigint_counts(e_hdr)?;
    let e_admitted = AdmittedArithmetic::from_checked(&e_checked)?;
    assert!(e_admitted.is_bigint_route() && !e_admitted.has_live_arithmetic());
    let e_commit = commit_shape(&e_checked)?;
    let mut e_shape = Shape::new(
        e_checked.log_T() as u32,
        1 << e_checked.families().placement().log_committed_sheets(),
        Vec::new(),
    );
    e_shape.commit(&e_commit)?;
    check_whir_close(&e_checked, &e_admitted, &e_commit, &e_shape)?;
    let e_backend = CudaBackend::emulated(&e_shape)?;
    let e_session = e_backend.session(&e_shape)?;
    let e_proof = ProofScope::fixture()?;
    let mut e_transcript = BinaryJoltTranscript::new_with_seed(&[3; 32].into(), &0_u64, [0; 32]);
    let e_binding = StrictBigintBinding::from_checked(
        &e_checked,
        e_proof,
        CompactSource {
            trace_rows: 1u64 << e_checked.log_T(),
            ..SOURCE
        },
        e_commit.clone(),
        capture(&e_transcript)?,
        None,
        None,
    )?;
    e_session.install_strict_bigint(&e_checked, e_binding)?;
    let empty_run = e_session.prove_bitz(
        &e_checked,
        BitzInput::Bigint {
            rows: &empty_rows,
            witness: &e_wit,
        },
        &mut e_transcript,
    )?;
    empty_run.validate_front(None, None)?;
    assert_eq!(e_session.bitz_runs(), 0);
    // Native-only empty-X expects zero family reductions and proof-bound WHIR close.
    e_session.check_strict_bigint_whir_close(Some(&e_commit), Some(e_proof))?;
    e_session.record_strict_bigint_whir_close(Some(e_proof))?;
    let counts = e_session.finish_strict_bigint(e_proof)?;
    assert_eq!(
        counts,
        StrictCompletionCounts {
            whir_close: 1,
            ..StrictCompletionCounts::default()
        }
    );
    Ok(())
}

// keep: (d) Mixed M+X with signed DIV and two live X records runs through production resident admission, prepare_bigint_resident, placed BitZ with write_from_device, independent receipt provenance, and unmodified ProofExecution telemetry.
#[test]
fn mixed_signed_div_with_two_x_defers_sparse_prologue() -> Result<(), Box<dyn Error>> {
    let config = Configuration::RV64I.with(Addon::M).with(Addon::Xbigint);
    let mut counts = [0u64; BIGINT_CLASSES];
    counts[0] = 2;
    // Genuine RV64M program: addi x1,x0,123; addi x2,x0,-7; div x3,x1,x2; rem x4,x1,x2
    let mixed_words = vec![0x07b0_0093, 0xff90_0113, 0x0220_c1b3, 0x0220_e233];
    let (stmt, prep, wit, _) = build_xbigint_checked_words(
        config,
        ProgramMode::Public,
        HashSuite::Sha3_256,
        counts,
        7,
        mixed_words,
    )?;
    let proof = ProofScope::fixture()?;
    let cycles = 1usize << wit.trace_exponent()?.get();
    let source = CompactSource {
        trace_rows: cycles as u64,
        ..SOURCE
    };
    let good_bridge = Arc::new(TestResidentBridge::new(
        counts,
        Some((proof, source.epoch, 0)),
    ));
    // Production resident admission: builds BigintRecordSource::Resident without host BigintRecords.
    let (checked, admission) = WitnessAdmission::new_with_resident_bigint(
        &prep,
        &stmt,
        &wit,
        ResidentBigintSource::new(counts, good_bridge),
    )?;
    let (family, admitted_rows) = admission.family_for_test().ok_or(BitzError::Shape)?;
    let admitted = AdmittedArithmetic::from_checked(&checked)?;
    let geometry = admitted.placed_geometry().ok_or(BitzError::Shape)?;
    assert!(geometry.layout.is_bigint() && geometry.layout.has_m_blocks());
    assert_eq!(geometry.sparse.members().len(), 2);
    let placement = checked
        .families()
        .bigint_placement()
        .ok_or(BitzError::Shape)?;

    // Pack real M (DIV + REM) and 2 live X (mulmod) payloads for device-resident staging.
    let m_records = wit.integer_records().ok_or(BitzError::Shape)?;
    let div_rec = MOpcode::DIV.encode(123, (-7i64) as u64);
    let rem_rec = MOpcode::REM.encode(123, (-7i64) as u64);
    let m_entries: Vec<(MOpcode, Vec<u8>, Vec<u32>, _)> =
        [(MOpcode::DIV, div_rec), (MOpcode::REM, rem_rec)]
            .into_iter()
            .map(|(op, rec)| {
                let class = op.class();
                let bytes = logical_words(class, &rec)
                    .into_iter()
                    .flat_map(u64::to_le_bytes)
                    .take(class.logical_bits().div_ceil(8) as usize)
                    .collect::<Vec<_>>();
                (op, bytes, m_records.cycles(op).to_vec(), rec)
            })
            .collect();
    let m_slab_layout =
        PayloadLayout::from_counts(geometry.layout.m_blocks().map(|(op, b)| (op, b.records)))?;
    let m_inputs: Vec<_> = m_entries
        .iter()
        .map(|(op, bytes, cyc, _)| CompactClassInput {
            opcode: *op,
            logical: bytes,
            cycles: cyc,
        })
        .collect();
    let m_bytes = m_slab_layout.pack(cycles as u64, &m_inputs)?;
    let m_words: Vec<u64> = m_bytes
        .as_chunks::<8>()
        .0
        .iter()
        .copied()
        .map(u64::from_le_bytes)
        .collect();

    let mut mixed_rows = BigintRows::fixture_classes();
    let class0 = IntegerClass::bigint_arithmetic(0).ok_or(BitzError::Shape)?;
    for i in 0..2u64 {
        let row = class0.encode_mulmod_words(&[u64::MAX - i, 7, 0, 0], &[9 + i, 3, 0, 0])?;
        mixed_rows[0].push(row.logical_words())?;
    }
    let wide_layout = BigintPayloadLayout::new(&counts)?;
    let mut x_bytes = Vec::new();
    let cols: Vec<Vec<u64>> = (0..mixed_rows[0].stride())
        .map(|j| mixed_rows[0].iter().map(|r| r[j]).collect())
        .collect();
    let _ = wide_layout.append_class(0, &cols, &[4u32, 5u32], &mut x_bytes)?;
    let x_words: Vec<u64> = x_bytes
        .as_chunks::<8>()
        .0
        .iter()
        .copied()
        .map(u64::from_le_bytes)
        .collect();

    let commit = commit_shape(&checked)?;
    let sheets = 1u32 << checked.families().placement().log_committed_sheets();
    let mut shape = Shape::new(checked.log_T() as u32, sheets, Vec::new());
    shape.commit(&commit)?;
    let arith = admitted.shape().ok_or(BitzError::Shape)?;
    shape.declare_bigint_bitz(&geometry, &arith.leaves.combined_classes, 0, true)?;
    declare_live_reduce_cycles(&mut shape, &checked, &admitted, HashSuite::Sha3_256)?;
    let (advice_bytes, primary_fields, secondary_fields) = shape
        .bitz_layouts()
        .ok_or(BitzError::Shape)?
        .placed_payload_capacities(source.trace_rows)?;
    let secondary_fields = secondary_fields.ok_or(BitzError::Shape)?;
    let mut m_words = m_words;
    m_words.resize(advice_bytes / 8, 0);
    m_words.extend(m_entries.iter().map(|(_, _, _, rec)| rec.advice));
    let primary_slot = shape.table(primary_fields, BITZ_FRONT..=BITZ_FRONT)?;
    let secondary_slot = shape.table(secondary_fields, BITZ_FRONT..=BITZ_FRONT)?;
    let fault_slot = shape.table(1, BITZ_FRONT..=OUTER)?;
    let mul_h_slot = shape.table::<u32>(8, BITZ_FRONT..=OUTER)?;
    let mul_old_slot = shape.table::<u64>(24, BITZ_FRONT..=OUTER)?;
    let mul_del_slot = shape.table::<u64>(8, BITZ_FRONT..=OUTER)?;
    let view_fault_slot = shape.table::<u32>(2, BITZ_FRONT..=OUTER)?;
    let word_slots: Vec<_> = (0..6)
        .map(|_| shape.table::<u64>(cycles, BITZ_FRONT..=OUTER))
        .collect::<Result<_, _>>()?;
    let index_slot = shape.table::<u32>(cycles, BITZ_FRONT..=OUTER)?;
    let backend = CudaBackend::backed(&shape)?;
    assert!(!shape.requires_device());

    let seed = BinaryJoltTranscript::new_with_seed(&[11; 32].into(), &0_u64, [0; 32]);
    let prepare_session = |stage_payloads: bool| -> Result<CudaSession<'_>, Box<dyn Error>> {
        let mut s = backend.session(&shape)?;
        let binding = Arc::new(ProofBinding {
            ram_ports: Default::default(),
            compact_ports: Default::default(),
            proof: 0,
            diagnostic: s.diagnostic(),
            admission: Arc::downgrade(checked.shared_io()),
            rows: Some(Arc::downgrade(admitted_rows)),
            thread: thread::current().id(),
            program: *checked.preprocessing().program().binding_digest(),
            resident_generation: None,
            resident_ready_event: None,
            history: Arc::downgrade(&s.proofs),
        });
        {
            let mut history = s.proofs.lock().unwrap_or_else(PoisonError::into_inner);
            history.proofs.push(ProofExecution {
                session: s.session_id(),
                proof: 0,
                cut: None,
                scope: None,
                integer: true,
                image: false,
                diagnostic: binding.diagnostic,
                events: Vec::new(),
            });
            history.bindings.push(Arc::downgrade(&binding));
        }
        s.binding = Some(binding);
        let ctx = s.context();
        let offset =
            whir::rows_offset(&ctx.device().plan, admitted_rows.len()).ok_or(BitzError::Shape)?;
        let claim = whir::stage_rows(
            ctx,
            offset,
            admitted_rows.len(),
            admitted_rows.as_flattened(),
        )?;
        let mut reg_cols = vec![vec![0u64; cycles]; 6];
        for (_, _, cycs, rec) in &m_entries {
            for &c in cycs {
                let c = c as usize;
                reg_cols[0][c] = rec.rs1;
                reg_cols[1][c] = rec.rs2;
                reg_cols[5][c] = rec.rd;
            }
        }
        let word_tables = word_slots
            .iter()
            .zip(&reg_cols)
            .map(|(&slot, col)| DeviceTable::from_host(ctx, slot, col))
            .collect::<Result<Vec<_>, _>>()?;
        let index_tbl = DeviceTable::from_host(ctx, index_slot, &vec![0u32; cycles])?;
        let expanded = ExpandedTrace::from_tables(word_tables, index_tbl)
            .with_fixture_rows(checked.layout(), cycles, claim.share())
            .bind_proof(proof);
        *s.expanded.lock().unwrap_or_else(PoisonError::into_inner) = Some(expanded);
        if stage_payloads {
            let primary_tbl = DeviceTable::from_host(
                ctx,
                primary_slot,
                &oracle::packed(&m_words, primary_fields),
            )?;
            let secondary_tbl = DeviceTable::from_host(
                ctx,
                secondary_slot,
                &oracle::packed(&x_words, secondary_fields),
            )?;
            let fault = DeviceTable::from_host(ctx, fault_slot, &[F128::from_raw(0)])?;
            s.stage_resident_bigint(ResidentBigintPayloads {
                source,
                commit: commit.clone(),
                primary: primary_tbl,
                secondary: Some(secondary_tbl),
                fault: Some(fault),
            })?;
        }
        Ok(s)
    };

    // 1. Production mixed M+X dispatcher (`prepare_bigint_resident` -> `prove_bigint_resident`
    // -> `register_bigint_resident` -> `bind_placed_outer`) runs placed BitZ with zero
    // CPU-proved arithmetic, emits unmodified Stage::Bitz telemetry (Batch, WitnessMetadata,
    // WitnessPayload), and draws `0..1` before the sparse prologue.
    let (after_arith, arith_t) = {
        let s = prepare_session(true)?;
        let mut t = replay_verifier(&seed);
        let mut vecs = VectorProver::for_statement(
            PhaseTable::for_phases([registration_phase(placement)])?.planned_phases(),
        );
        let run = prepare_bigint_for_test(
            &checked,
            proof,
            wit.cycle_count(),
            family,
            &s,
            &mut t,
            &mut vecs,
        )?
        .ok_or(BitzError::Shape)?;
        assert!(s.is_strict());
        assert_eq!(s.bitz_runs(), 1);
        assert_eq!(vecs.drawn_elements(), 1);
        assert!(run.placed_outer().is_none());

        // Inspect unmodified ProofExecution.events recorded by Stage::Bitz tracking.
        let execs = s.executions();
        assert_eq!(execs.len(), 1);
        let bitz_batch: Vec<_> = execs[0]
            .events
            .iter()
            .filter(|e| e.stage == Stage::Bitz && e.producer == Producer::Batch)
            .collect();
        let meta: Vec<_> = execs[0]
            .events
            .iter()
            .filter(|e| e.producer == Producer::WitnessMetadata)
            .collect();
        let payload: Vec<_> = execs[0]
            .events
            .iter()
            .filter(|e| e.producer == Producer::WitnessPayload)
            .collect();
        assert_eq!(bitz_batch.len(), 1);
        assert_eq!(bitz_batch[0].outcome, Outcome::Resident);
        assert!(bitz_batch[0].traffic.launches > 0);
        assert_eq!(meta.len(), 1);
        assert_eq!(meta[0].stage, Stage::Bitz);
        assert_eq!(meta[0].outcome, Outcome::Resident);
        assert!(meta[0].traffic.h2d_bytes > 0 && meta[0].traffic.d2h_bytes == 0);
        assert_eq!(payload.len(), 1);
        assert_eq!(payload[0].stage, Stage::Bitz);
        assert_eq!(payload[0].outcome, Outcome::Resident);
        assert!(
            payload[0].traffic.launches > 0
                && payload[0].traffic.h2d_bytes == 0
                && payload[0].traffic.d2h_bytes == 0
        );

        let after_reg_state = capture(&t)?;
        let (_, after_reg) = prologue(
            geometry.layout,
            geometry.sparse,
            run.placed_decoder(),
            &mut t,
        )?;
        assert_eq!(after_reg.members().len(), 2);

        let batch_event = |stage: Stage| Execution {
            stage,
            producer: Producer::Batch,
            phase: Phase::Submission,
            attempted: Route::Device,
            outcome: Outcome::Resident,
            traffic: DeviceTelemetry {
                launches: u64::from(stage != Stage::Ingress),
                h2d_bytes: if stage == Stage::Ingress { 64 } else { 0 },
                ..DeviceTelemetry::default()
            },
            waits: 0,
            error: None,
            ns: None,
        };
        let fill_non_bitz_stages = |session: &CudaSession<'_>| {
            let mut h = session
                .proofs
                .lock()
                .unwrap_or_else(PoisonError::into_inner);
            for stage in [
                Stage::Ingress,
                Stage::Commit,
                Stage::Expand,
                Stage::Outer,
                Stage::Slots,
                Stage::Cycles,
                Stage::Read,
                Stage::Value,
                Stage::Bytecode,
                Stage::Reduce,
            ] {
                h.proofs[0].events.push(batch_event(stage));
            }
        };

        // Production opening audit (`finish_proof_execution` inside `ProofScope::open_all`):
        // completes with real unmodified Stage::Bitz telemetry and retires strict_bigint.
        if let Some(aux) = admitted.auxiliary() {
            s.check_strict_bigint_auxiliary_open(aux)?;
            s.record_strict_bigint_auxiliary_open(aux)?;
        }
        s.record_strict_bigint_family_reduction(proof)?;
        s.check_strict_bigint_whir_close(Some(&commit), Some(proof))?;
        s.record_strict_bigint_whir_close(Some(proof))?;
        fill_non_bitz_stages(&s);
        let history_ref = Arc::clone(&s.proofs);
        let strict_ref = Arc::clone(&s.strict_bigint);
        proof.open_all(|| {
            proof
                .finish_after_openings(move |_| {
                    finish_proof_execution(
                        &history_ref,
                        0,
                        true,
                        &strict_ref,
                        Some(proof),
                        vec![batch_event(Stage::Open)],
                        false,
                    )
                })
                .map_err(device)
        })?;
        assert!(!s.has_strict_bigint());
        drop(s);

        // Incomplete ProofExecution fails closed in finish_proof_execution and invalidates strict_bigint.
        {
            let s_incomplete = prepare_session(true)?;
            let mut t_inc = replay_verifier(&seed);
            let mut vecs_inc = VectorProver::for_statement(
                PhaseTable::for_phases([registration_phase(placement)])?.planned_phases(),
            );
            let _ = prepare_bigint_for_test(
                &checked,
                proof,
                wit.cycle_count(),
                family,
                &s_incomplete,
                &mut t_inc,
                &mut vecs_inc,
            )?;
            assert!(finish_proof_execution(
                &s_incomplete.proofs,
                0,
                true,
                &s_incomplete.strict_bigint,
                Some(proof),
                vec![batch_event(Stage::Open)],
                false,
            )
            .is_err());
            assert!(s_incomplete.finish_strict_bigint(proof).is_err());
        }

        // Complete ProofExecution with missing strict family_reduction fails closed in finish_proof_execution.
        {
            let s_missing = prepare_session(true)?;
            let mut t_mis = replay_verifier(&seed);
            let mut vecs_mis = VectorProver::for_statement(
                PhaseTable::for_phases([registration_phase(placement)])?.planned_phases(),
            );
            let _ = prepare_bigint_for_test(
                &checked,
                proof,
                wit.cycle_count(),
                family,
                &s_missing,
                &mut t_mis,
                &mut vecs_mis,
            )?;
            if let Some(aux) = admitted.auxiliary() {
                s_missing.record_strict_bigint_auxiliary_open(aux)?;
            }
            s_missing.record_strict_bigint_whir_close(Some(proof))?;
            fill_non_bitz_stages(&s_missing);
            assert!(finish_proof_execution(
                &s_missing.proofs,
                0,
                true,
                &s_missing.strict_bigint,
                Some(proof),
                vec![batch_event(Stage::Open)],
                false,
            )
            .is_err());
        }

        // Production `CudaSession::build_resident_bridge` wires `ResidentBridge::with_registration`
        // so the real resident bridge emits independent provenance verified by `register_bigint_resident`.
        {
            let s_real = prepare_session(true)?;
            let mut t_real = replay_verifier(&seed);
            let mut vecs_real = VectorProver::for_statement(
                PhaseTable::for_phases([registration_phase(placement)])?.planned_phases(),
            );
            s_real.prepare_bigint_resident(
                &checked,
                proof,
                wit.cycle_count(),
                Some(family),
                &mut t_real,
            )?;
            let _ = s_real.prove_bigint_resident(
                &checked,
                &TestResidentBridge::new(counts, Some((proof, source.epoch, 0))),
                &mut t_real,
                &mut vecs_real,
                None,
                &mut Output::default(),
            )?;
            let real_endpoints = endpoints_for_placement(placement)?;
            let mut real_gate = RegistrationGate::new(
                proof,
                1,
                source.epoch,
                RegistrationRoute::BigintOnly { has_bigint: true },
                Some(placement),
                &real_endpoints,
            )?;
            let real_token = real_gate.issue_after_normalize(&t_real, 0, 0, None)?;
            let mul_view = ResidentBigintPortView::from_history(
                HistoryIdentity {
                    proof,
                    cut: 1,
                    generation: source.epoch,
                    statement: [1; 32],
                    program: *checked.preprocessing().program().binding_digest(),
                    descriptor: [3; 32],
                    suite: HashSuite::Sha3_256,
                    incoming: [4; 32],
                    lowest_address: RAM_START_ADDRESS,
                    address_bits: checked.layout().log_K_ram() as u32,
                    log_t: checked.log_T() as u32,
                },
                1,
                &placement.classes()[0],
                FamilyHistory::Bigint {
                    headers: DeviceTable::from_host(
                        s_real.context(),
                        mul_h_slot,
                        &[5u32, 0, 16, 0, 19, 32, 40, 48],
                    )?,
                    old: DeviceTable::from_host(s_real.context(), mul_old_slot, &[0u64; 24])?,
                    deltas: DeviceTable::from_host(s_real.context(), mul_del_slot, &[0u64; 8])?,
                },
                DeviceTable::from_host(s_real.context(), view_fault_slot, &[0u32; 2])?,
            )?;
            let real_bridge =
                s_real.build_resident_bridge(&checked, vec![mul_view], real_gate, real_token)?;
            let real_leaves = NormalizedLeaves {
                bigint_native: real_endpoints,
                ..NormalizedLeaves::default()
            };
            let real_run = s_real.register_bigint_resident(
                &checked,
                &real_bridge,
                &real_leaves,
                &mut t_real,
                &mut vecs_real,
            )?;
            let real_prov = real_run
                .registration_provenance()
                .ok_or(BitzError::ScheduleReceipt)?;
            assert_eq!(real_prov.proof, proof);
            assert_eq!(real_prov.generation, source.epoch);
            assert_eq!(real_prov.vector_start, 0);
            assert_eq!(real_prov.proof_start, 0);
            assert!(real_prov.proof_end > 0);
        }
        (after_reg_state, t)
    };

    // 2. Independent registration provenance rejections through the real dispatcher:
    // missing provenance, wrong ProofScope, wrong generation, shifted proof_start,
    // and skipping the PhaseSite::BigintRegistration draw all fail closed.
    let other_proof = ProofScope::fixture()?;
    let bad_bridges = [
        TestResidentBridge::new(counts, None),
        TestResidentBridge::new(counts, Some((other_proof, source.epoch, 0))),
        TestResidentBridge::new(counts, Some((proof, source.epoch + 1, 0))),
        TestResidentBridge::new(counts, Some((proof, source.epoch, 1))),
        TestResidentBridge {
            counts,
            provenance: Some((proof, source.epoch, 0)),
            skip_phase: true,
        },
    ];
    for (idx, bad_bridge) in bad_bridges.into_iter().enumerate() {
        let s = prepare_session(true)?;
        let (_, bad_adm) = WitnessAdmission::new_with_resident_bigint(
            &prep,
            &stmt,
            &wit,
            ResidentBigintSource::new(counts, Arc::new(bad_bridge)),
        )?;
        let (bad_family, _) = bad_adm.family_for_test().ok_or(BitzError::Shape)?;
        let mut t = replay_verifier(&seed);
        let mut vecs = VectorProver::for_statement(
            PhaseTable::for_phases([registration_phase(placement)])?.planned_phases(),
        );
        assert!(
            prepare_bigint_for_test(
                &checked,
                proof,
                wit.cycle_count(),
                bad_family,
                &s,
                &mut t,
                &mut vecs,
            )
            .is_err(),
            "bad provenance case {idx} unexpectedly succeeded"
        );
    }

    // 3. Strict mode refuses pre-registration bind_placed_outer, host registration,
    // host outer split, and pre-arithmetic registration.
    let install_staged = |token: EndState| -> Result<CudaSession<'_>, Box<dyn Error>> {
        let s = prepare_session(false)?;
        let fault = DeviceTable::from_host(s.context(), fault_slot, &[F128::from_raw(0)])?;
        let binding = StrictBigintBinding::from_checked(
            &checked,
            proof,
            source,
            commit.clone(),
            token,
            Some(StrictNativeBinding {
                active: wit.cycle_count(),
                fault,
            }),
            None,
        )?;
        s.install_strict_bigint(&checked, binding)?;
        Ok(s)
    };
    {
        let s = install_staged(after_arith.clone())?;
        let mut t = replay_verifier(&arith_t);
        let before = capture(&t)?;
        assert!(s
            .bind_placed_outer(&checked, IntegerRun::empty(), &mut t)
            .is_err());
        assert_eq!(capture(&t)?, before);
    }
    {
        let s = install_staged(after_arith.clone())?;
        assert!(s.check_host_bigint_registration(&checked).is_err());
    }
    {
        let s = install_staged(after_arith.clone())?;
        assert!(s.allow_host("cuda.outer.split").is_err());
    }
    {
        let s = install_staged(after_arith.clone())?;
        let mut t = replay_verifier(&arith_t);
        let before = capture(&t)?;
        let mut vecs = VectorProver::for_statement(
            PhaseTable::for_phases([registration_phase(placement)])?.planned_phases(),
        );
        let leaves = NormalizedLeaves {
            bigint_native: endpoints_for_placement(placement)?,
            ..NormalizedLeaves::default()
        };
        assert!(s
            .register_bigint_resident(
                &checked,
                &TestResidentBridge::new(counts, Some((proof, source.epoch, 0))),
                &leaves,
                &mut t,
                &mut vecs,
            )
            .is_err());
        assert_eq!(capture(&t)?, before);
    }

    // 4. PayloadWriter::write_resident fails closed on zero-launch and H2D leaks.
    let x_case = oracle::case(2, false, false, 1)?;
    let mut x_shape = Shape::new(16, 1, Vec::new());
    let x_layouts = BitzLayouts::arithmetic(
        &mut x_shape,
        &x_case.layout,
        &x_case.plan,
        x_case.source.as_ref(),
        Vec::new(),
        true,
    )?;
    let x_backend = CudaBackend::backed(&x_shape)?;
    let x_session = x_backend.session(&x_shape)?;
    let x_ctx = x_session.context().clone();
    {
        let mut t = replay_verifier(&x_case.seed);
        let ctx_ref = x_ctx.clone();
        let mut cb = |primary: PayloadWriter<'_>, _: Option<PayloadWriter<'_>>| {
            primary
                .write_resident(
                    &ctx_ref,
                    SOURCE,
                    "bitz_zero_launch",
                    std::iter::empty(),
                    |_, _, _| 0,
                )
                .map_err(BitzError::from)
        };
        assert!(x_layouts
            .submit_placed_host(
                &x_ctx,
                SOURCE,
                None,
                &mut t,
                &mut cb,
                None,
                None,
                &mut Output::default()
            )
            .is_err());
    }
    {
        let mut t = replay_verifier(&x_case.seed);
        let ctx_ref = x_ctx.clone();
        let mut cb = |primary: PayloadWriter<'_>, _: Option<PayloadWriter<'_>>| {
            primary
                .write_resident(
                    &ctx_ref,
                    SOURCE,
                    "bitz_h2d_leak",
                    std::iter::empty(),
                    |_, _, _| {
                        telemetry::copied(MEMCPY_HOST_TO_DEVICE, 16);
                        0
                    },
                )
                .map_err(BitzError::from)
        };
        assert!(x_layouts
            .submit_placed_host(
                &x_ctx,
                SOURCE,
                None,
                &mut t,
                &mut cb,
                None,
                None,
                &mut Output::default()
            )
            .is_err());
    }

    // 5. Pre-mutation checked overflow checks in RegistrationGate (both X proof_offset
    // and K6 vector_cursor) leave transcript state completely untouched.
    let endpoints = endpoints_for_placement(placement)?;
    let before_ovf = capture(&arith_t)?;
    {
        let mut ovf_t = replay_verifier(&arith_t);
        let mut ovf_vecs = VectorProver::for_statement(
            PhaseTable::for_phases([registration_phase(placement)])?.planned_phases(),
        );
        let mut ovf_gate = RegistrationGate::new(
            proof,
            1,
            source.epoch,
            RegistrationRoute::BigintOnly { has_bigint: true },
            Some(placement),
            &endpoints,
        )?;
        let ovf_token = ovf_gate.issue_after_normalize(&ovf_t, 0, usize::MAX, None)?;
        assert!(ovf_gate
            .register_bigint(ovf_token, placement, &endpoints, &mut ovf_t, &mut ovf_vecs)
            .is_err());
        assert_eq!(capture(&ovf_t)?, before_ovf);
    }
    {
        let mut k6_ovf_t = replay_verifier(&arith_t);
        let mut k6_ovf_gate = RegistrationGate::new(
            proof,
            1,
            source.epoch,
            RegistrationRoute::SharedKeccak { has_bigint: true },
            Some(placement),
            &endpoints,
        )?;
        let k6_ovf_tok = k6_ovf_gate.issue_after_normalize(&k6_ovf_t, usize::MAX, 0, None)?;
        let bad_split = KeccakSplitReceipt {
            proof,
            cut: 1,
            generation: source.epoch,
            split_digest: [0x5a; 32],
            proof_range: 0..2,
            vector_draws: 1,
            poisoned: false,
        };
        assert!(k6_ovf_gate
            .accept_keccak_split(
                k6_ovf_tok,
                bad_split,
                &[F128::from_raw(1); 2],
                &mut k6_ovf_t
            )
            .is_err());
        assert_eq!(capture(&k6_ovf_t)?, before_ovf);
    }

    // Production SharedKeccak hook (`ProvingBackend::record_shared_keccak_split`):
    // rejects missing K6 split, derives (3, 5) from K6, and refuses shifted starts.
    let shared_session = backend.session(&shape)?;
    *shared_session
        .strict_bigint
        .lock()
        .unwrap_or_else(PoisonError::into_inner) = Some(StrictBigintState {
        proof,
        source,
        suite: HashSuite::Sha3_256,
        families: checked.families().clone(),
        route: RegistrationRoute::SharedKeccak { has_bigint: true },
        prior_cursor: None,
        commit: commit.clone(),
        auxiliary: admitted.auxiliary().cloned(),
        expected: admitted.expected_counts(checked.families()),
        observed: StrictCompletionCounts::default(),
        duplex_token: None,
        native: None,
        scatter: None,
        invalidated: false,
    });
    shared_session.record_shared_keccak_split(&checked, 3, 5)?;
    let split = KeccakSplitReceipt {
        proof,
        cut: 1,
        generation: source.epoch,
        split_digest: [0x5a; 32],
        proof_range: 0..5,
        vector_draws: 3,
        poisoned: false,
    };
    let mut k6_t = replay_verifier(&arith_t);
    let mut k6_vecs = VectorProver::for_statement(
        PhaseTable::for_phases([registration_phase(placement)])?.planned_phases(),
    );
    let mut k6_gate = RegistrationGate::new(
        proof,
        1,
        source.epoch,
        RegistrationRoute::SharedKeccak { has_bigint: true },
        Some(placement),
        &endpoints,
    )?;
    let k6_tok = k6_gate.issue_after_normalize(&k6_t, 0, 0, None)?;
    let k6_tok = k6_gate.accept_keccak_split(k6_tok, split, &[F128::from_raw(1); 5], &mut k6_t)?;
    let (_, mut k6_receipt) =
        k6_gate.register_bigint(k6_tok, placement, &endpoints, &mut k6_t, &mut k6_vecs)?;
    assert_eq!(k6_receipt.vector_start, 3);
    assert_eq!(k6_receipt.proof_range.start, 5);
    assert_eq!(k6_receipt.draw_ranges[0].range(), 3..4);
    shared_session.record_strict_bigint_registration(proof, &k6_receipt)?;
    // Shifted start on SharedKeccak fails closed even when K6 is present.
    *shared_session
        .strict_bigint
        .lock()
        .unwrap_or_else(PoisonError::into_inner) = Some(StrictBigintState {
        proof,
        source,
        suite: HashSuite::Sha3_256,
        families: checked.families().clone(),
        route: RegistrationRoute::SharedKeccak { has_bigint: true },
        prior_cursor: Some(KeccakCursorAdvance {
            vector_draws: 3,
            proof_fields: 5,
        }),
        commit,
        auxiliary: admitted.auxiliary().cloned(),
        expected: admitted.expected_counts(checked.families()),
        observed: StrictCompletionCounts::default(),
        duplex_token: None,
        native: None,
        scatter: None,
        invalidated: false,
    });
    k6_receipt.vector_start = 4;
    k6_receipt.draw_ranges[0].start = 4;
    assert!(shared_session
        .record_strict_bigint_registration(proof, &k6_receipt)
        .is_err());
    Ok(())
}

// keep: (d) Xbigint advice, repeated, and cancelled claims size from packed recipes and match CPU FamilyProver in both hash suites.
#[test]
fn xbigint_family_reduction_matches_cpu_both_suites() -> Result<(), Box<dyn Error>> {
    let config = Configuration::RV64I.with(Addon::Xbigint);
    let mut counts = [0u64; BIGINT_CLASSES];
    counts[0] = 2;
    for suite in HashSuite::ALL {
        let (statement, prep, witness, header) =
            build_xbigint_checked(config, ProgramMode::Committed, suite, counts, 6)?;
        let checked = CheckedInputs::of_statement(
            prep.verifier(),
            &statement,
            witness.trace_exponent()?,
            witness.layout().log_K_ram() as u8,
            witness.final_pc(),
        )?
        .with_key_bigint_counts(header)?;
        let admitted = AdmittedArithmetic::from_checked(&checked)?;
        let layout = admitted.layout().ok_or(BitzError::Shape)?;
        let placement = checked
            .families()
            .bigint_placement()
            .ok_or(BitzError::Shape)?;
        let normalized = build_normalized(&checked, &admitted)?;
        let log_t = checked.log_T();
        let sheets = checked.families().placement().log_committed_sheets();
        let rows: Arc<[BitsRow]> = (0..(1usize << (log_t + sheets)))
            .map(|i| {
                let x = (i as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15);
                [x, x.rotate_left(17), x ^ 0xa5a5_5a5a, !x]
            })
            .collect::<Vec<_>>()
            .into();
        let singleton = |seed: u128, row: u64| TensorRead {
            rect: Rect {
                row,
                column: 0,
                log_columns: 6,
                log_rows: 0,
            },
            omitted: Vec::new(),
            windows: vec![Window::Table(
                (0..64).map(|j| F128::from_raw(seed * 97 + j + 1)).collect(),
            )],
        };
        let mut extra_reads: Vec<_> = (1..=5).map(|s| singleton(s, 0)).collect();
        let cancelled = singleton(6, 1);
        extra_reads.extend([cancelled.clone(), cancelled]);
        let extra = vec![TensorClaim {
            reads: extra_reads,
            value: F128::from_raw(0),
        }];
        let mut claims = bigint_advice_claims(layout, &normalized, placement)?;
        claims.extend(extra.clone());
        for claim in &mut claims {
            claim.value = evaluate(claim, &rows);
        }
        let mut cap_t =
            BinaryJoltTranscript::new_with_seed(&[suite.id() as u8; 32].into(), &0_u64, [0; 32]);
        let cap =
            bigint_family_capacity(checked.families(), layout, &normalized, extra, &mut cap_t)?;
        let mut shape = Shape::new(log_t as u32, 1 << sheets, Vec::new());
        let decl = FamilyDeclaration::new(&mut shape, cap, 0..=0)?;
        let mut draw_t =
            BinaryJoltTranscript::new_with_seed(&[suite.id() as u8; 32].into(), &0_u64, [0; 32]);
        let member = FamilyMember::draw(claims, log_t, sheets, sheets, &mut draw_t)?;
        let mut prover = FamilyProver::new_shared(&member, Arc::clone(&rows), false)?;
        let spec = match prover.device_spec().ok_or(BitzError::Shape)? {
            HostedDeviceSpec::FamilyReduction(s) => s,
            _ => return Err(BitzError::Shape.into()),
        };
        let (drawn, recipes) = spec.recipes().ok_or(BitzError::Shape)?;
        let program: FamilyProgram = decl
            .program(
                drawn,
                recipes,
                size_of_val(rows.as_ref()) / size_of::<F128>(),
            )
            .ok_or(BitzError::Shape)?;
        let mut work = vec![F128::from_raw(0); program.work_fields()];
        let consts: Vec<F128> = if let Some(dense_at) = program.generated_at() {
            model::prepare(
                program.consts(),
                program.banks().len(),
                &mut work[dense_at..],
            );
            work[dense_at..].to_vec()
        } else {
            program.consts().to_vec()
        };
        let mut tables = Tables {
            rows: rows.as_flattened(),
            jobs: program.jobs(),
            consts: &consts,
            work: &mut work,
        };
        let mut prev = None;
        let mut claim = prover.input_claim();
        let coeff = F128::from_raw(1);
        let eq_hi = 1 << program.log_t().min(EQ_LO_BITS);
        for round in 0..log_t {
            let poly = prover.prove_round(prev, round, claim)?;
            let ranges = program.round(round).ok_or(BitzError::Shape)?;
            let mut msg = None;
            for (&kernel, range) in KERNELS.iter().zip(ranges) {
                if !FamilyProgram::launches(kernel, range) {
                    continue;
                }
                let out = model::run(
                    Launch {
                        kernel,
                        first: range.first as usize,
                        end: range.end as usize,
                        eq_hi,
                        challenge: prev.unwrap_or_default(),
                        coefficient: coeff,
                    },
                    &mut tables,
                );
                if out.is_some() {
                    msg = out;
                }
            }
            let [c0, c2, c1] = msg.ok_or(BitzError::Shape)?;
            assert_eq!(poly.coefficients(), &[c0, c1, c2]);
            let r = F128::from_raw(13 + round as u128);
            claim = poly.evaluate(r);
            prev = Some(r);
        }
    }
    Ok(())
}
