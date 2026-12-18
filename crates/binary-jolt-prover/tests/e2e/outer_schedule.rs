//! Batch `spartan.outer` against its production schedule and backend.

use crate::wire;

#[path = "outer_schedule/hosted.rs"]
mod hosted;
#[path = "outer_schedule/rounds.rs"]
mod rounds;

use binary_jolt_prover::{
    backend::BinaryJoltBackend,
    commitment::BitsCommitmentProver,
    error::BinaryJoltProverError,
    optimized::source::SourcePreparation,
    plane::{BinaryJoltPlane, BinaryWitnessView, DigitWord},
    prover::{prove_admitted_in, prove_with_transcript, CpuBackend, CpuKernels, ProvingBackend},
    recorder::ClaimRecorder,
    stages::hosted::HostedRecorder,
    state::BinaryProofState,
    test_programs::{program_fixture, Program},
};
use binary_jolt_transcript::{
    inspect_prover_lane, prepare_public_grind,
    schedule::{
        extract, run_host, Channel, ClaimChannels, EndState, Failure, Op, OpSink, Output as Wire,
        ProducerInputs as Inputs, RoundMessage, Values,
    },
};
use binary_jolt_verifier::grinding::PhaseTable;
use binary_jolt_verifier::stages::spartan::lane::{verify::LaneValues, Output, SpartanOuter};
use binary_jolt_verifier::verifier::ByteAdmission;
use binary_jolt_verifier::verifier::Single;
use binary_jolt_verifier::{
    commitment::BitsCommitmentScheme,
    grinding::VectorProver,
    stages::spartan::lane::{verify, SpartanLaneBatchInputClaims, SpartanLaneBatchSumchecks},
    statement::CheckedInputs,
    transcript::{PreparedTranscript, RecordedTranscript},
    verifier::{verify as verify_proof, VerifyRequest},
};
use jolt_field::{One, Zero, F128};
use jolt_kernels::{KernelError, PrepareKernelWithPlane, ProverInputs, SumcheckKernel};
use jolt_poly::CompressedPoly;
use jolt_prover::ProverError;
use jolt_transcript::TranscriptEvent;
use std::{cell::Cell, error::Error, vec::IntoIter};

struct Messages {
    rounds: Vec<RoundMessage>,
    outputs: IntoIter<F128>,
}

impl OpSink for Messages {
    fn round_message(&mut self, round: u32, _: Inputs<'_>) -> Result<RoundMessage, Failure> {
        let message = self.rounds.get(round as usize);
        message.cloned().ok_or(Failure::Sink)
    }

    fn computed_field(&mut self, _: u32, _: Inputs<'_>) -> Result<F128, Failure> {
        self.outputs.next().ok_or(Failure::Sink)
    }
}

// keep: (d) the extracted schedule preserves the production outer batch transcript.
#[test]
#[rustfmt::skip]
fn spartan_outer_schedule_matches_production() {
    let log_t = 6;
    let (statement, preprocessing, witness) = program_fixture(Program::CountingLoop, log_t);
    let backend = BinaryJoltBackend::optimized();
    let ((proof, cpu), items) = wire::capture(|| prove_with_transcript::<_, RecordedTranscript>(
        &preprocessing, &statement, &witness, &backend,
    )
    .unwrap());
    verify_proof(VerifyRequest::bytes(preprocessing.verifier(), &statement, &proof, ByteAdmission::Execution, Single::default())).unwrap();

    let base = cpu.grinds().first().unwrap().event;
    // Last outer nonce, PoW check, round challenge and the three lane values.
    let end = cpu.grinds()[usize::from(log_t) + 6].event + 6;
    let mut scheduled = RecordedTranscript::scripted_by(cpu.inner_at(base), cpu.script().clone());
    let batch = verify::from_log_T(log_t.into(), &mut scheduled, &mut VectorProver::for_statement(PhaseTable::for_outer(log_t.into()).unwrap().planned_phases())).unwrap();
    let challenges = batch.draw_challenges(&mut scheduled).unwrap();
    let start = base + scheduled.events().len();
    assert_eq!(scheduled.events(), &cpu.events()[base..start], "host prelude");

    let inputs = SpartanLaneBatchInputClaims { spartan_outer: Default::default() };
    let recorder = || HostedRecorder::new(ClaimRecorder::default(), Vec::new());
    let [az,bz,cz] = wire::outputs(&proof,&items,"spartan.outer").try_into().unwrap();
    let outputs = batch.opening_values(&verify::expand(&LaneValues{az,bz,cz}));
    let channels = ClaimChannels { inputs: Channel::Private, outputs: Channel::Public };
    let degrees = batch.degree_schedule().unwrap();
    let extract_for = |batch: &SpartanLaneBatchSumchecks<F128>, placeholder| {
        let placeholders = vec![placeholder; outputs.len()];
        extract(recorder(), channels, &degrees, &placeholders, |rec, tape| {
            batch.begin_batch(&inputs, &challenges, rec, tape).map(|(head, _)| head)
        })
        .unwrap()
    };
    let schedule = extract_for(&batch, F128::one());
    let geometry = SpartanLaneBatchSumchecks::for_geometry(log_t.into()).unwrap();
    let alternate = extract_for(&geometry, F128::zero());
    for (i, (primary, alternate)) in schedule.ops().iter().zip(alternate.ops()).enumerate() {
        assert_eq!(primary, alternate, "placeholder change at op {i}");
    }
    assert_eq!(schedule, alternate, "placeholder change in count or metadata");

    let mut live = HostedRecorder::new(ClaimRecorder::derived_inputs(), Vec::new());
    let (head, _) = batch.begin_batch(
        &inputs, &challenges, &mut live, &mut cpu.inner_at(start),
    ).unwrap();

    let mut cpu_draws = cpu.events()[start..end].iter().filter_map(|event| match event {
        TranscriptEvent::Challenges(values) => Some(values[0]),
        _ => None,
    });
    let mut claim = head.claimed_sum;
    assert_eq!(cpu_draws.next(), Some(head.members[0].coefficient), "op 1");
    let mut rounds = Vec::new();
    for range in wire::ranges(&items,"spartan.outer","fields") {
        let compressed = CompressedPoly::new(wire::values(&proof,range));
        let polynomial = compressed.decompress(claim);
        let omitted = polynomial.coefficients().get(1).copied().unwrap_or_default();
        claim = polynomial.evaluate(cpu_draws.next().unwrap());
        let compressed = compressed.coeffs_except_linear_term().to_vec();
        rounds.push(RoundMessage { compressed, omitted });
    }
    let mut fields = vec![None; schedule.slot_counts().0 as usize];
    let input_slots = schedule.batch_claim().unwrap().inputs;
    fields[input_slots.start as usize] = Some(head.members[0].input_claim);
    let mut messages = Messages { rounds, outputs: outputs.into_iter() };
    let mut values = Values::new(fields, Vec::new());
    values.mark_derived(input_slots).unwrap();
    let run = run_host(&schedule, &mut scheduled, &mut values, &mut messages).unwrap();

    let mut pos = start;
    let mut nonces=wire::ranges(&items,"spartan.outer","nonce").map(|range| {
        u64::from_le_bytes(proof[range].try_into().unwrap())
    });
    for (i, op) in schedule.ops().iter().enumerate() {
        let width = match op {
            Op::Absorb { values, .. } if *values == input_slots => 0,
            Op::Grind { bits, nonce } => {
                let expected = (*bits != 0).then(|| nonces.next().unwrap());
                assert_eq!(run.records.nonces.get(*nonce as usize), Some(&expected), "op {i}");
                2 * usize::from(expected.is_some())
            }
            _ => 1,
        };
        let next = pos + width;
        let expected = cpu.events().get(pos..next).unwrap();
        let actual = scheduled.events().get(pos - base..next - base);
        assert_eq!(actual, Some(expected), "op {i} {op:?}");
        pos = next;
    }
    let count = schedule.ops().len();
    assert_eq!(pos, end, "outer end at op {count}");
    assert_eq!(nonces.next(), None, "extra proof nonce at op {count}");
    assert_eq!(base + scheduled.events().len(), end, "extra events at op {count}");
    let cpu_end = cpu.inner_at(end);
    let expected = inspect_prover_lane(&cpu_end);
    assert_eq!(inspect_prover_lane(scheduled.inner()), expected, "live state at op {count}");
    let end_state = EndState {
        lanes: *prepare_public_grind(&cpu_end).unwrap().lanes(),
        absorb_pos: expected.absorb_pos,
        squeeze_pos: expected.squeeze_pos,
    };
    assert_eq!(run.end_state, end_state, "receipt state at op {count}");
    assert_eq!((count, end - start), (41, 52), "spartan.outer ops and events");
}

#[derive(Debug, thiserror::Error)]
#[error("outer fault {0}")]
struct OuterFault(u32);

struct FailingOuterPrepare;

impl PrepareKernelWithPlane<F128, SpartanOuter<F128>, BinaryJoltPlane, BinaryProofState>
    for FailingOuterPrepare
{
    fn prepare_with_plane(
        &self,
        _: &mut BinaryProofState,
        _: BinaryWitnessView<'_>,
        _: ProverInputs<'_, F128, SpartanOuter<F128>>,
    ) -> Result<
        Box<dyn SumcheckKernel<F128, BinaryProofState, Relation = SpartanOuter<F128>>>,
        KernelError<F128>,
    > {
        Err(KernelError::backend(OuterFault(41)))
    }
}

enum TrackingBackend {
    Refuse,
    Cpu(Cell<bool>),
}

impl ProvingBackend for TrackingBackend {
    type Oracle<P: BitsCommitmentProver> = P::DispatchState;
    type Resident = ();

    fn from_host_state<P: BitsCommitmentProver>(state: P::DispatchState) -> P::DispatchState {
        state
    }

    fn host_state<P: BitsCommitmentProver>(
        state: P::DispatchState,
    ) -> Result<P::DispatchState, P::DispatchState> {
        Ok(state)
    }

    fn outer_stream<S: BitsCommitmentScheme, T: PreparedTranscript, D: DigitWord>(
        &self,
        checked: &CheckedInputs<'_, S>,
        kernels: &mut CpuKernels<'_, D>,
        witness: BinaryWitnessView<'_>,
        transcript: &mut T,
        vectors: &mut VectorProver,
        wire: &mut Wire,
    ) -> Result<Output, BinaryJoltProverError> {
        match self {
            Self::Refuse => return Err(BinaryJoltProverError::Register { register: 0xEE }),
            Self::Cpu(ran_outer) => ran_outer.set(true),
        }
        CpuBackend.outer_stream(checked, kernels, witness, transcript, vectors, wire)
    }
}

// keep: (d) the public entry runs spartan.outer through the caller's backend and keeps its error source
#[test]
#[rustfmt::skip]
fn explicit_backend_proves_spartan_outer() {
    let (statement, preprocessing, witness) = program_fixture(Program::CountingLoop, 6);
    let mut kernels = BinaryJoltBackend::optimized();
    let run = |backend: &TrackingBackend, kernels: &BinaryJoltBackend| {
        prove_admitted_in(
            &preprocessing, &statement, &witness, None, kernels,
            backend, &Default::default(), SourcePreparation::Cpu, |_| {},
        ).unwrap_err()
    };
    let error = run(&TrackingBackend::Refuse, &kernels);
    assert!(
        matches!(&error, BinaryJoltProverError::Batch { batch: "spartan.outer", source }
            if matches!(**source, BinaryJoltProverError::Register { register: 0xEE })),
        "{error:?}"
    );

    kernels.spartan_outer.spartan_outer = Box::new(FailingOuterPrepare);
    let backend = TrackingBackend::Cpu(Cell::new(false));
    check_outer_fault(run(&backend, &kernels));
    assert!(matches!(backend, TrackingBackend::Cpu(ran_outer) if ran_outer.get()));
    let error = prove_with_transcript::<_, RecordedTranscript>(
        &preprocessing, &statement, &witness, &kernels,
    ).err().unwrap();
    check_outer_fault(error);
}

fn check_outer_fault(error: BinaryJoltProverError) {
    let BinaryJoltProverError::Batch {
        batch: "spartan.outer",
        source,
    } = &error
    else {
        panic!("{error:?}");
    };
    let BinaryJoltProverError::Prover(ProverError::Kernel(KernelError::Backend { source })) =
        source.as_ref()
    else {
        panic!("{error:?}");
    };
    assert_eq!(source.downcast_ref::<OuterFault>().unwrap().0, 41);
    let mut sources = std::iter::successors(Some(&error as &dyn Error), |&error| error.source());
    let fault = sources.find_map(|error| error.downcast_ref::<OuterFault>());
    assert_eq!(fault.map(|fault| fault.0), Some(41), "{error:?}");
}
