//! Real proofs with folded native bytecode or a replayed heterogeneous batch.

use std::sync::Arc;

use super::hosted::{RecordSchedule, Source};
use super::projection::{
    Family, Group, PortChecks, PortReplay, ProjectionPlan, ResidentProjection, Sources,
};
use super::*;
use crate::device::fits;
use crate::stage_audit_fixture::prepare_elf;
use binary_jolt_arith::{Addon, Bytecode};
use binary_jolt_kernels::source::CycleSource;
use binary_jolt_prover::backend::BinaryJoltBackend;
use binary_jolt_prover::commitment::BitsCommitmentProver;
use binary_jolt_prover::error::BinaryJoltProverError;
use binary_jolt_prover::optimized::source::SourcePreparation;
use binary_jolt_prover::plane::{BinaryJoltWitness, DigitWord};
use binary_jolt_prover::prover::backend::{
    LinkWitness, MemoryBytecodeInputs, RouterCyclesBatchOutput, RouterSlotsBatchOutput,
    SpartanOuterBatchOutput,
};
use binary_jolt_prover::prover::{
    prove_admitted_in, wire_log, CpuBackend, CpuKernels, ProverPreprocessing, ProvingBackend,
};
use binary_jolt_prover::stages::hosted::device::HostedDeviceSpec;
use binary_jolt_prover::stages::hosted::HostedProver;
use binary_jolt_prover::state::{BinaryProofState, Host, PublishHosted, TakeHosted, WithState};
use binary_jolt_prover::test_programs::{asm, program_words_fixture_with_facts, Program};
use binary_jolt_transcript::schedule::{
    replay_filtered, run_host_stream, EndState, Output as Wire,
};
use binary_jolt_verifier::admission::{descriptor::rows, Admission, DescriptorPolicy};
use binary_jolt_verifier::bitz::bridge::ports::OwnedPortPrefix;
use binary_jolt_verifier::commitment::{BitsCommitmentScheme, Face};
use binary_jolt_verifier::error::BinaryJoltVerifierError;
use binary_jolt_verifier::grinding::{
    GroupKind, PhaseNonces, PhaseSite, PhaseTable, VectorChallenges, VectorProver, VectorVerifier,
};
use binary_jolt_verifier::hash_suite::HashSuite;
use binary_jolt_verifier::program::{Isa, MachineConfig, ProgramMode};
use binary_jolt_verifier::proof::RouterCycleValues;
use binary_jolt_verifier::stages::hosted::HostedMember;
use binary_jolt_verifier::stages::memory::bytecode::verify::{self, Inputs, Output};
use binary_jolt_verifier::stages::reduce::ports::LateInputs;
use binary_jolt_verifier::statement::{CheckedInputs, Statement};
use binary_jolt_verifier::transcript::{static_columns, PreparedTranscript};
use binary_jolt_verifier::verifier::{
    verify as verify_proof, ByteAdmission, Single, VerifyRequest,
};
use binary_jolt_verifier::whir::params::ParameterSet;
use binary_jolt_verifier::whir::WhirBits;

use tracer::emulator::elf_analyzer::test_elf::{build_elf64, StrtabOrder};

const BATCH: Host = Host::Bytecode;

type Proved = (
    BatchProof<BytecodeAddressValues>,
    MemoryBytecodeBatchOutputClaims<F128>,
    MemoryBytecodeBatchOutputPoints<F128>,
);

enum Probe {
    Folded(Arc<Bytecode>),
    Hosted(Box<Reference>),
}

struct Reference {
    router: RefCell<Option<RouterCycleValues>>,
    rounds: CompressedSumcheckProof<F128>,
    outputs: Vec<F128>,
    ports: Vec<u64>,
}

#[derive(Debug)]
struct Scratch(usize);

impl ProjectionPlan for Scratch {
    fn scratch_fields(&self) -> usize {
        self.0
    }

    fn prepare<'a>(
        &'a self,
        _: Sources<'a>,
        _: &'a [Box<dyn HostedProver>],
    ) -> Result<Box<dyn ResidentProjection + 'a>, BinaryJoltProverError> {
        Err(BinaryJoltProverError::Device("planning only".into()))
    }
}

fn planned_bytes<S: BitsCommitmentScheme>(
    checked: &CheckedInputs<'_, S>,
    members: &[Box<dyn HostedProver>],
    all: bool,
) -> u64 {
    let mut shape = Shape::new(checked.log_T() as u32, 1, vec![]);
    shape.memory_bytecode(checked.log_K_bytecode()).unwrap();
    shape
        .hosted_bytecode(checked, |_, group, _| {
            let scratch = all || matches!(group.family, Family::Binary { .. });
            Ok(Box::new(Scratch(if scratch { 1 << 24 } else { 0 })))
        })
        .unwrap();
    shape.validate_hosted_bytecode(checked, members).unwrap();
    fits(&shape).unwrap().bytes()
}

struct CpuMessages<'a> {
    rounds: &'a [CompressedPoly<F128>],
    batch: BatchClaim,
    outputs: Vec<F128>,
}

impl OpSink for CpuMessages<'_> {
    fn round_message(
        &mut self,
        round: u32,
        inputs: ProducerInputs<'_>,
    ) -> Result<RoundMessage, Failure> {
        let claims = inputs.values.read(self.batch.inputs)?;
        let (coeffs, point) = inputs.recorded.squeezed.split_at(claims.len());
        let initial = claims
            .iter()
            .zip(coeffs)
            .map(|(&x, &c)| x * c)
            .sum::<F128>();
        let claim = self
            .rounds
            .iter()
            .zip(point)
            .fold(initial, |claim, (p, &r)| p.decompress(claim).evaluate(r));
        let poly = &self.rounds[round as usize];
        Ok(RoundMessage {
            compressed: poly.coeffs_except_linear_term().to_vec(),
            omitted: poly
                .decompress(claim)
                .coefficients()
                .get(1)
                .copied()
                .unwrap_or_default(),
        })
    }

    fn computed_field(&mut self, _: u32, inputs: ProducerInputs<'_>) -> Result<F128, Failure> {
        self.outputs
            .get(inputs.recorded.computed.len())
            .copied()
            .ok_or(Failure::Sink)
    }
}

impl Probe {
    fn fold<S: BitsCommitmentScheme, D: DigitWord>(
        bytecode: &Bytecode,
        checked: &CheckedInputs<'_, S>,
        kernels: &mut CpuKernels<'_, D>,
        (transcript, out): (&mut ProverState<LaneKeccak>, &mut Wire),
        batch: &MemoryBytecodeBatchSumchecks<F128>,
        claims: &MemoryBytecodeBatchInputClaims<F128>,
        challenges: &MemoryBytecodeBatchChallenges<F128>,
    ) -> Proved {
        let cycles = 1 << checked.log_T();
        let indices: Vec<u32> =
            kernels.apply_state(WithState(|state: &mut BinaryProofState<D>| {
                let trace = state.prepare_source().unwrap();
                let index = |cycle| u32::try_from(trace.source().bytecode_index(cycle)).unwrap();
                (0..cycles).map(index).collect()
            }));
        let job = BytecodeJob::new(batch, claims, challenges, bytecode, &indices)
            .unwrap()
            .for_program(checked.preprocessing().key().is_some())
            .unwrap();
        let plan = job.plan();
        let mut canonical = tape();
        canonical.duplex_sponge_state = transcript.duplex_sponge_state.clone();
        let (run, launches) = folded(&job, plan.lowered(), transcript).unwrap();
        assert_eq!(launches, super::launches(plan));
        // From the same sponge, the coalesced run replays on the recorder's
        // one-claim-per-absorb schedule to the run's end state.
        let wire: Vec<_> = (run.records.rounds.iter())
            .flat_map(|m| m.compressed.clone())
            .collect();
        let outputs = &run.records.computed;
        let committed = checked.preprocessing().key().is_some();
        let replayed = replay_filtered(
            plan.canonical(),
            &mut canonical,
            &mut job.values(),
            &run,
            &wire,
            |slot, _| output_at(plan, outputs, slot).ok_or(Failure::UnsetValue),
            (out, |source, slot| {
                source==FieldSource::Computed && (committed||plan.steps().iter().any(|(_,step)|matches!(step,BytecodeStep::Output{slot:start} if *start==slot)))
            }),
        );
        let reduced = replayed.unwrap().unwrap();
        assert_eq!(EndState::capture(&canonical), EndState::capture(transcript));
        receipt(&run, &reduced.point, committed).unwrap()
    }

    fn hosted<S: BitsCommitmentScheme, D: DigitWord>(
        checked: &CheckedInputs<'_, S>,
        kernels: &mut CpuKernels<'_, D>,
        (transcript, out): (&mut ProverState<LaneKeccak>, &mut Wire),
        (upstream, inputs): (&MemoryBytecodeInputs<'_>, &Inputs),
        (reference, mut prelude): (&Reference, ProverState<LaneKeccak>),
        challenges: &MemoryBytecodeBatchChallenges<F128>,
    ) -> Proved {
        let mut cpu = tape();
        cpu.duplex_sponge_state = transcript.duplex_sponge_state.clone();
        let members = kernels.apply_state(TakeHosted(BATCH)).unwrap();
        // Simultaneous requests by the three projections reserve one scratch table.
        assert_eq!(
            planned_bytes(checked, &members, true),
            planned_bytes(checked, &members, false)
        );
        let groups = Group::for_statement(checked).unwrap();
        assert!(checked.families().has_integer_records());
        assert_eq!(checked.families().binary().len(), 1);
        assert_eq!(checked.port_families().families().len(), 2);
        let widths = groups.iter().flat_map(Group::widths).collect::<Vec<_>>();
        let schedule = RecordSchedule::from_hosting(
            checked.log_K_bytecode(),
            &checked.hosting().unwrap(),
            &widths,
        )
        .unwrap();
        let native = BytecodeSchedule::new(&inputs.batch, &inputs.claims, challenges).unwrap();
        let records = members.iter().map(|m| m.input_claim()).collect::<Vec<_>>();
        let mut values = schedule.values(native.input_claim, &records).unwrap();
        let router_values = reference.router.take().unwrap();
        let mut messages = CpuMessages {
            rounds: &reference.rounds.round_polynomials,
            batch: schedule.schedule().batch_claim().unwrap(),
            outputs: reference.outputs.clone(),
        };
        let mut run = run_host_stream(
            schedule.schedule(),
            transcript,
            &mut values,
            &mut messages,
            out,
        )
        .unwrap();
        let integer = schedule
            .outputs(Source::Record(0), &values)
            .unwrap()
            .to_vec();
        let binary_spec = members[1]
            .device_spec()
            .and_then(|spec| match spec {
                HostedDeviceSpec::BinaryRecord(spec) => Some(spec),
                _ => None,
            })
            .unwrap();
        let binary = binary_spec
            .reduction
            .member(
                schedule
                    .outputs(Source::Record(1), &values)
                    .unwrap()
                    .to_vec(),
            )
            .unwrap();
        let (coefficients, point) = run.records.squeezed.split_at(members.len() + 1);
        let spec = members
            .first()
            .and_then(|member| match member.device_spec() {
                Some(HostedDeviceSpec::RecordCheck(spec)) => Some(spec),
                _ => None,
            })
            .unwrap();
        let integer = spec.reduction.member(integer).unwrap();
        let router = upstream.router_cycles;
        let late = LateInputs {
            draws: &router.ports,
            values: &router_values.ports,
            r_3: router.r_3(),
            keccak_addresses: &[],
        };
        let table = PhaseTable::hosted(
            checked.log_T(),
            checked.layout(),
            checked.program_shape().log_image_words(),
            &checked.hosting().unwrap(),
        )
        .unwrap();
        let nonces = reference.ports.clone();
        let plan = table
            .planned_phases()
            .into_iter()
            .filter(|p| matches!(p.site(), PhaseSite::BinaryRecords | PhaseSite::Ports))
            .collect::<Vec<_>>();
        let [mix, rounds, mirror]: [usize; 3] = plan[0]
            .groups()
            .iter()
            .copied()
            .map(GroupKind::len)
            .collect::<Vec<_>>()
            .try_into()
            .unwrap();
        let mut vectors = VectorVerifier::planned(PhaseNonces(nonces), plan);
        let tau = vectors
            .phase(&mut prelude, PhaseSite::BinaryRecords, |draws| {
                let _ = draws.linear_scalars(mix)?;
                let tau = draws.point_scalars(rounds)?;
                let _ = draws.linear_scalars(mirror)?;
                Ok::<_, BinaryJoltVerifierError>(tau)
            })
            .unwrap();
        assert_eq!(binary_spec.reduction.tau(), tau);
        let prefix = kernels
            .session()
            .port_replay()
            .and_then(|state| state.prefix.as_ref())
            .map(OwnedPortPrefix::as_prefix);
        let replay = PortReplay {
            prefix: prefix.as_ref(),
            r_bit: &upstream.router_slots.x[..6],
            late,
            transcript: &mut prelude,
            vectors: &mut vectors,
        };
        let post_host = EndState::capture(&cpu).unwrap();
        let mut cursor = 2;
        let wires = groups
            .iter()
            .filter(|g| matches!(g.family, Family::Port { .. }))
            .map(|g| {
                let range = schedule
                    .outputs(Source::Record(cursor + g.sender), &values)
                    .unwrap();
                cursor += g.degrees.len();
                range
            })
            .collect::<Vec<_>>();
        let native = schedule.outputs(Source::Native, &values).unwrap();
        let (_, claims) = receipt_values(native, true).unwrap();
        let mut terminals = None;
        checked
            .verify_ports(upstream, replay, &wires, &mut |ports| {
                let mut checks = vec![&integer as &dyn HostedMember];
                checks.push(&binary);
                checks.extend_from_slice(ports);
                let (_, endpoints) = inputs.batch.verify_hosted(
                    &inputs.claims,
                    &inputs.points,
                    challenges,
                    &claims,
                    &reference.rounds,
                    &checks,
                    &mut cpu,
                    native,
                )?;
                terminals = Some(schedule.terminals(&members, &checks, endpoints, point, &values)?);
                Ok(())
            })
            .unwrap();
        vectors.finish().unwrap();
        assert_eq!(EndState::capture(&prelude).unwrap(), post_host);
        assert_eq!(run.end_state, EndState::capture(&cpu).unwrap());
        let terminals = terminals.unwrap();
        assert!(terminals
            .iter()
            .map(|t| t.coefficient)
            .eq(coefficients[1..].iter().copied()));
        kernels
            .apply_state(
                PublishHosted::from_device(BATCH, members, point, terminals, None).unwrap(),
            )
            .unwrap();
        run.records.computed.truncate(OUTPUTS);
        let native_point = &point[point.len() - checked.log_K_bytecode()..];
        receipt(&run, native_point, checked.preprocessing().key().is_some()).unwrap()
    }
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

    fn router_cycles_stream<S: BitsCommitmentScheme, T: PreparedTranscript, D: DigitWord>(
        &self,
        checked: &CheckedInputs<'_, S>,
        kernels: &mut CpuKernels<'_, D>,
        witness: LinkWitness<'_>,
        channels: (&mut T, &mut VectorProver, &mut Wire),
        outer: &SpartanOuterBatchOutput,
        slots: &RouterSlotsBatchOutput,
    ) -> Result<(RouterCycleValues, RouterCyclesBatchOutput), BinaryJoltProverError> {
        let (values, output) =
            CpuBackend.router_cycles_stream(checked, kernels, witness, channels, outer, slots)?;
        if let Self::Hosted(reference) = self {
            assert!(reference.router.replace(Some(values.clone())).is_none());
        }
        Ok((values, output))
    }

    fn memory_bytecode_stream<S: BitsCommitmentScheme, T: PreparedTranscript, D: DigitWord>(
        &self,
        checked: &CheckedInputs<'_, S>,
        kernels: &mut CpuKernels<'_, D>,
        (transcript, wire): (&mut T, &mut Wire),
        inputs: MemoryBytecodeInputs<'_>,
        host: impl FnOnce(
            &mut T,
            &mut CpuKernels<'_, D>,
            &mut Wire,
        ) -> Result<(), BinaryJoltProverError>,
    ) -> Result<Output, BinaryJoltProverError> {
        let admitted = verify::from_upstream(
            checked,
            inputs.router_slots,
            inputs.router_cycles,
            inputs.memory_read,
            inputs.memory_value,
            inputs.bigint_lanes,
        )?;
        let batch = &admitted.batch;
        verify::check_public_halt(checked, batch)?;
        let challenges = batch
            .draw_challenges(transcript)
            .map_err(BinaryJoltVerifierError::from)?;
        let mut prelude = tape();
        prelude.duplex_sponge_state = transcript
            .integer_prover_transcript()
            .duplex_sponge_state
            .clone();
        host(transcript, kernels, wire)?;
        let tape = transcript.integer_prover_transcript();
        let (_, claims, points) = match self {
            Self::Folded(bytecode) => {
                let members = kernels.apply_state(TakeHosted(BATCH)).unwrap();
                assert!(
                    members.is_empty(),
                    "the folded core proves no hosted member"
                );
                Self::fold(
                    bytecode,
                    checked,
                    kernels,
                    (tape, wire),
                    batch,
                    &admitted.claims,
                    &challenges,
                )
            }
            Self::Hosted(reference) => Self::hosted(
                checked,
                kernels,
                (tape, wire),
                (&inputs, &admitted),
                (reference, prelude),
                &challenges,
            ),
        };
        let committed = checked.preprocessing().key().is_some();
        let column_point = committed
            .then(|| static_columns(transcript, Face::Bytecode))
            .transpose()
            .map_err(BinaryJoltVerifierError::from)?;
        let output = verify::finish(checked, batch, claims, points, &challenges, column_point)?;
        Ok(output)
    }
}

/// Proves and verifies `statement`, returning the proof's bytes.
fn prove(
    preprocessing: &ProverPreprocessing<WhirBits>,
    statement: &Statement,
    witness: &BinaryJoltWitness,
    proving: &impl ProvingBackend,
) -> Vec<u8> {
    let proof = prove_admitted_in(
        preprocessing,
        statement,
        witness,
        None,
        &BinaryJoltBackend::optimized(),
        proving,
        &ParameterSet::default(),
        SourcePreparation::Cpu,
        |_| {},
    )
    .unwrap();
    let verifier = preprocessing.verifier();
    verify_proof(VerifyRequest::bytes(
        verifier,
        statement,
        &proof,
        ByteAdmission::Execution,
        Single::default(),
    ))
    .unwrap();
    proof
}

fn assert_cpu_bytes(
    preprocessing: &ProverPreprocessing<WhirBits>,
    statement: &Statement,
    witness: &BinaryJoltWitness,
) {
    let probe = Probe::Folded(Arc::clone(witness.bytecode()));
    let folded = prove(preprocessing, statement, witness, &probe);
    let cpu = prove(preprocessing, statement, witness, &CpuBackend);
    assert!(folded == cpu, "proof bytes differ");
}

// keep: (a) a proof whose memory.bytecode batch runs the coalesced schedule folded on the fake driver replays on the recorder's schedule and has the CPU's bytes: committed and public for RV64I, RV64IM and mask 63 under SHA3-256, and committed for mask 63 under Keccak-256
#[test]
fn folded_memory_bytecode_proofs_match_cpu_bytes() {
    let (rv64i, mask) = (Configuration::RV64I, Configuration::from_mask(63).unwrap());
    let program = Program::CountingLoop;
    for configuration in [rv64i, rv64i.with(Addon::M), mask] {
        for mode in [ProgramMode::Committed, ProgramMode::Public] {
            let (statement, preprocessing, witness, _) = program_words_fixture_with_facts(
                program,
                6,
                program.words(),
                3,
                mode,
                configuration,
            );
            assert_cpu_bytes(&preprocessing, &statement, &witness);
            if mode == ProgramMode::Committed && configuration == mask {
                let rows = rows::fixture_for(configuration, 2, HashSuite::Keccak256).unwrap();
                let machine = MachineConfig {
                    program: mode,
                    isa: Isa::default(),
                };
                let descriptor = ProverPreprocessing::new_descriptor(
                    preprocessing.bytecode().clone(),
                    preprocessing.image(),
                    machine,
                    (),
                    rows.digest(),
                    &Admission::admit(DescriptorPolicy::experimental(), &rows.encode()).unwrap(),
                    preprocessing.program().metadata().entry_pc,
                )
                .unwrap();
                assert_cpu_bytes(&descriptor, &statement, &witness);
            }
        }
    }
}

// keep: (d) Occupied M, Zbc and both straddle families share one committed Bytecode transcript.
#[test]
fn hosted_memory_bytecode_proof_matches_cpu_bytes() {
    let configuration = Configuration::RV64I
        .with(Addon::M)
        .with(Addon::Zbc)
        .with(Addon::Zicclsm);
    let words = [
        asm::auipc(20, 0),
        asm::addi(20, 20, -8),
        asm::addi(2, 0, 3),
        asm::addi(4, 0, 5),
        0x0241_0433, // MUL
        0x0a41_1633, // CLMUL
        0x0a41_36b3, // CLMULH
        0x0a41_2733, // CLMULR
        asm::auipc(18, 1),
        asm::addi(19, 0, 7),
        asm::sd(18, 19, 7),
        asm::ld(19, 18, 7),
        asm::jolt_success(),
    ];
    let elf = build_elf64(&words, &[], StrtabOrder::GnuLd);
    let (f, _) = prepare_elf(&elf, configuration, 8).unwrap();
    let (cpu, mut logs) =
        wire_log::capture(|| prove(&f.preprocessing, &f.statement, &f.witness, &CpuBackend));
    let log = logs.pop().unwrap();
    let mut reference = Reference {
        router: RefCell::new(None),
        rounds: CompressedSumcheckProof {
            round_polynomials: Vec::new(),
            pow_nonces: Vec::new(),
        },
        outputs: Vec::new(),
        ports: Vec::new(),
    };
    for item in log {
        let bytes = &cpu[item.range];
        let fields = || {
            bytes
                .as_chunks::<16>()
                .0
                .iter()
                .map(|raw| F128::from_raw(u128::from_le_bytes(*raw)))
        };
        let nonce = || u64::from_le_bytes(bytes.try_into().unwrap());
        match (item.label, item.kind) {
            ("memory.bytecode", "fields") => reference
                .rounds
                .round_polynomials
                .push(CompressedPoly::new(fields().collect())),
            ("memory.bytecode", "nonce") => reference.rounds.pow_nonces.push(nonce()),
            ("memory.bytecode", "output") => reference.outputs.extend(fields()),
            ("memory.bytecode.ports" | "binary.records", "nonce") => reference.ports.push(nonce()),
            _ => {}
        }
    }
    let replay = prove(
        &f.preprocessing,
        &f.statement,
        &f.witness,
        &Probe::Hosted(Box::new(reference)),
    );
    assert!(replay == cpu, "hosted proof bytes differ");
}
