#![expect(clippy::unwrap_used, reason = "fixture failures fail the test")]

use std::array::IntoIter;
use std::cell::{Cell, RefCell};
use std::error::Error as StdError;
#[cfg(feature = "cuda")]
use std::iter;
use std::sync::Arc;

use super::*;
#[cfg(feature = "cuda")]
use crate::backend::CudaResidentRows;
use crate::continuation_plan::{continuation_fixture, AdvisedCut};
use crate::device::bytes_of;
use crate::device::schedule::outer::ROW_PATCH_FIELDS;
#[cfg(feature = "cuda")]
use crate::device::whir::FoldedWhirError;
use crate::device::ExpandCapacity;
use crate::device::{fits, whir, PlanError};
use crate::{
    CapabilityMiss, CudaBackend, CudaSession, DeviceWork, MemoryWork, Rv64iPlanError, DEVICE_BYTES,
};
use binary_jolt_arith::{Addon, BitsRow, Configuration, CycleFacts, TraceExponent};
use binary_jolt_pcs::backend::CheckedCommitShape;
use binary_jolt_prover::backend::BinaryJoltBackend;
use binary_jolt_prover::commitment::{BitsCommitmentProver, CommitExecution, PcsDispatchError};
use binary_jolt_prover::continuation::chunk_execution;
use binary_jolt_prover::continuation::ChunkWitness;
#[cfg(feature = "cuda")]
use binary_jolt_prover::continuation::ResidentSnapshot;
use binary_jolt_prover::error::BinaryJoltProverError;
use binary_jolt_prover::optimized::source::SourcePreparation;
use binary_jolt_prover::plane::{BinaryJoltWitness, BinaryWitnessView, DigitWord};
use binary_jolt_prover::prover::{
    prove_admitted_in, prove_with_transcript, CpuBackend, CpuKernels, ProverPreprocessing,
    ProvingBackend, TraceCommit, TraceRows,
};
use binary_jolt_prover::stages::spartan::lane as spartan_outer;
use binary_jolt_prover::test_programs::{program_words_fixture_with_facts, Program};
use binary_jolt_transcript::inspect_prover_lane;
use binary_jolt_transcript::schedule::{run_host, OpSink, ProducerInputs, RoundMessage};
use binary_jolt_verifier::commitment::{BitsCommitmentScheme, BitsGeometry};
use binary_jolt_verifier::continuation::Continuation;
use binary_jolt_verifier::grinding::PhaseTable;
use binary_jolt_verifier::grinding::VectorProver;
#[cfg(feature = "cuda")]
use binary_jolt_verifier::hash_suite::HashSuite;
use binary_jolt_verifier::program::ProgramMode;
use binary_jolt_verifier::proof::{
    inspect_checked,
    stream::{ProofReads, Stream},
};
#[cfg(all(feature = "test-utils", not(feature = "cuda")))]
use binary_jolt_verifier::stages::router::slots::Output as Slots;
use binary_jolt_verifier::stages::spartan::lane::verify;
use binary_jolt_verifier::statement::{CheckedInputs, Statement};
#[cfg(feature = "cuda")]
use binary_jolt_verifier::transcript::recorded_fixture;
use binary_jolt_verifier::transcript::{PreparedTranscript, RecordedTranscript};
use binary_jolt_verifier::verifier::{
    verify as verify_proof, ByteAdmission, Chunk, Single, VerifyRequest,
};
use binary_jolt_verifier::whir::params::{ParameterSet, TraceOpening};
use binary_jolt_verifier::whir::WhirBits;
use jolt_transcript::TranscriptEvent;

type Fixture = (
    Statement,
    ProverPreprocessing<WhirBits>,
    BinaryJoltWitness,
    Vec<CycleFacts>,
);

/// The smallest `log T` whose trace commit has the folded WHIR kernel's 32
/// lanes; a smaller trace commits on the CPU.
const SESSION_LOG_T: u8 = 7;

fn fixture(configuration: Configuration, log_t: u8) -> Fixture {
    let program = Program::CountingLoop;
    let mode = ProgramMode::Committed;
    program_words_fixture_with_facts(program, log_t, program.words(), 3, mode, configuration)
}

/// Answers each round with the CPU proof's message and each output with its claim.
struct Cpu(Vec<RoundMessage>, IntoIter<F128, OUTPUTS>);

impl OpSink for Cpu {
    fn round_message(
        &mut self,
        round: u32,
        _: ProducerInputs<'_>,
    ) -> Result<RoundMessage, Failure> {
        self.0.get(round as usize).cloned().ok_or(Failure::Sink)
    }

    fn computed_field(&mut self, _: u32, _: ProducerInputs<'_>) -> Result<F128, Failure> {
        self.1.next().ok_or(Failure::Sink)
    }
}

// keep: (d) the CPU's rounds, run through the device schedule, replay into the CPU batch's wire, point and end state
#[test]
fn cpu_rounds_replay_into_the_cpu_batch() {
    let log_t = 6;
    let (statement, preprocessing, witness, _) = fixture(Configuration::RV64I, log_t);
    let backend = BinaryJoltBackend::optimized();
    let (proof, cpu) = prove_with_transcript::<_, RecordedTranscript>(
        &preprocessing,
        &statement,
        &witness,
        &backend,
    )
    .unwrap();
    // RV64I has no extension phases before the protected outer point.
    let base = cpu.grinds().first().unwrap().event;
    let mut drawn = RecordedTranscript::scripted_by(cpu.inner_at(base), cpu.script().clone());
    let vectors = &mut VectorProver::for_statement(
        PhaseTable::for_outer(log_t.into())
            .unwrap()
            .planned_phases(),
    );
    let batch = verify::from_log_T(log_t.into(), &mut drawn, vectors).unwrap();
    let challenges = batch.draw_challenges(&mut drawn).unwrap();
    let start = base + drawn.events().len();
    let mut shape = Shape::new(log_t.into(), 1, Vec::new());
    shape.outer(0).unwrap();
    let plan = fits(&shape).unwrap();
    let estimate = plan
        .regions()
        .iter()
        .find(|(r, _)| r.name == "spartan.outer");
    assert_eq!(
        estimate.unwrap().0.bytes,
        0,
        "exact tables replace the estimate"
    );
    let layout = shape.outer_layout().unwrap();
    assert_eq!(schedule(&batch, &challenges).unwrap(), layout.schedule);

    let reads = ProofReads::capture(|| {
        verify_proof(VerifyRequest::bytes(
            preprocessing.verifier(),
            &statement,
            &proof,
            ByteAdmission::Execution,
            Single::default(),
        ))
    })
    .unwrap();
    let first = reads.round_offsets().next().unwrap();
    let mut rounds_at = reads.round_offsets();
    let mut last = first;
    let mut draws = cpu.events()[start..]
        .iter()
        .filter_map(|event| match event {
            TranscriptEvent::Challenges(values) => Some(values[0]),
            _ => None,
        });
    let (mut claim, _coefficient) = (F128::zero(), draws.next());
    let rounds = (0..batch.spartan_outer.tau().len())
        .map(|_| {
            last = rounds_at.next().unwrap();
            let compressed =
                CompressedPoly::new(Stream::new(&proof[last..], last).vector(3).unwrap());
            let polynomial = compressed.decompress(claim);
            let omitted = polynomial
                .coefficients()
                .get(1)
                .copied()
                .unwrap_or_default();
            claim = polynomial.evaluate(draws.next().unwrap());
            let compressed = compressed.coeffs_except_linear_term().to_vec();
            RoundMessage {
                compressed,
                omitted,
            }
        })
        .collect();
    let terminal = reads
        .field_spans()
        .find(|span| span.start > last)
        .unwrap()
        .start;
    let claims = Stream::new(&proof[terminal..], terminal)
        .values::<OUTPUTS>()
        .unwrap();
    let mut out = WireOutput::default();
    let values = layout.values().unwrap();
    let mut sink = Cpu(rounds, claims.into_iter());
    let mut host = cpu.inner_at(start);
    let run = run_host(&layout.schedule, &mut host, &mut values.clone(), &mut sink).unwrap();
    let mut transcript = cpu.inner_at(start);
    let tau = batch.spartan_outer.tau();
    let (device, output) =
        finish_and_replay(layout, &values, &run, tau, &mut transcript, &mut out).unwrap();
    assert_eq!(
        out.into_bytes(),
        proof[first..terminal + 16 * OUTPUTS],
        "batch wire"
    );
    let checked = inspect_checked(&proof, preprocessing.verifier(), &statement).unwrap();
    let mut verifier = RecordedTranscript::scripted_by(cpu.inner_at(base), cpu.script().clone());
    let fresh = &mut VectorProver::for_statement(checked.phase_plan().unwrap());
    let expected = verify::verify(&checked, &device, &mut verifier, fresh).unwrap();
    assert_eq!(
        output.points.spartan_outer.az,
        expected.points.spartan_outer.az
    );
    let end = base + verifier.events().len();
    assert_eq!(verifier.events(), &cpu.events()[base..end]);
    let lane = inspect_prover_lane(&cpu.inner_at(end));
    assert_eq!(inspect_prover_lane(&transcript), lane, "end state");
}

/// The CPU backend, recording the committed rows, commit geometry and `log T`.
#[derive(Default)]
struct Probe(
    Cell<Option<(usize, BitsGeometry, TraceOpening)>>,
    Cell<usize>,
    RefCell<Option<Arc<[BitsRow]>>>,
    #[cfg(feature = "test-utils")] Cell<Option<usize>>,
);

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
        let geometry = (rows.host().len(), commit.geometry, commit.trace_opening);
        self.0.set(Some(geometry));
        let _ = self.2.replace(Some(Arc::clone(rows.host())));
        CpuBackend.commit_trace(commit, rows, transcript, execution)
    }

    fn outer_stream<S: BitsCommitmentScheme, T: PreparedTranscript, D: DigitWord>(
        &self,
        checked: &CheckedInputs<'_, S>,
        kernels: &mut CpuKernels<'_, D>,
        _: BinaryWitnessView<'_>,
        transcript: &mut T,
        vectors: &mut VectorProver,
        out: &mut WireOutput,
    ) -> Result<Output, BinaryJoltProverError> {
        self.1.set(checked.log_T());
        #[cfg(feature = "test-utils")]
        if self.3.get().is_some() {
            use binary_jolt_prover::state::{Host, RestoreHosted, TakeHosted};
            let batch = Host::Outer;
            let mut members = kernels.apply_state(TakeHosted(batch)).unwrap();
            self.3.set(Some(sparse::model(&mut members).unwrap()));
            kernels
                .apply_state(&mut RestoreHosted { batch, members })
                .unwrap();
        }
        spartan_outer::prove_stream(checked, kernels, transcript, vectors, out)
    }

    #[cfg(all(feature = "test-utils", not(feature = "cuda")))]
    fn router_slots_stream<S: BitsCommitmentScheme, T: PreparedTranscript, D: DigitWord>(
        &self,
        checked: &CheckedInputs<'_, S>,
        kernels: &mut CpuKernels<'_, D>,
        witness: BinaryWitnessView<'_>,
        transcript: &mut T,
        outer: &Output,
        out: &mut WireOutput,
    ) -> Result<Slots, BinaryJoltProverError> {
        use binary_jolt_prover::stages::hosted::device::HostedDeviceSpec;
        use binary_jolt_prover::state::{Host, RestoreHosted, TakeHosted};

        if let Some(count) = self.3.get() {
            assert!(count > 0);
            let batch = Host::Slots;
            let members = kernels.apply_state(TakeHosted(batch)).unwrap();
            assert!(!members.is_empty());
            // CUDA sums both endpoints. The CPU pair prover derives the linear term from the claim.
            for (i, member) in members.iter().enumerate() {
                let Some(HostedDeviceSpec::BridgeGather(gather)) = member.device_spec() else {
                    unreachable!("expected a bridge gather");
                };
                let sum = gather
                    .pairs
                    .iter()
                    .zip(gather.coefficients)
                    .map(|([a, b], &c)| c * a.iter().zip(b).map(|(&x, &y)| x * y).sum::<F128>())
                    .sum::<F128>();
                assert_eq!(sum, member.input_claim(), "router.slots gather {i}");
            }
            kernels
                .apply_state(&mut RestoreHosted { batch, members })
                .unwrap();
        }
        CpuBackend.router_slots_stream(checked, kernels, witness, transcript, outer, out)
    }
}

#[cfg(all(feature = "test-utils", not(feature = "cuda")))]
pub(in crate::backend) fn sparse_probe() -> impl ProvingBackend {
    let probe = Probe::default();
    probe.3.set(Some(0));
    probe
}

/// Proves and verifies `statement`, returning the proof's bytes.
fn prove(
    preprocessing: &ProverPreprocessing<WhirBits>,
    statement: &Statement,
    witness: &BinaryJoltWitness,
    proving: &impl ProvingBackend,
) -> Vec<u8> {
    prove_observed(preprocessing, statement, witness, proving, |_| {})
}

/// [`prove`], calling `observe` with each step's name as the proof reaches it.
fn prove_observed(
    preprocessing: &ProverPreprocessing<WhirBits>,
    statement: &Statement,
    witness: &BinaryJoltWitness,
    proving: &impl ProvingBackend,
    observe: impl FnMut(&'static str),
) -> Vec<u8> {
    let backend = BinaryJoltBackend::optimized();
    let parameters = ParameterSet::default();
    let proof = prove_admitted_in(
        preprocessing,
        statement,
        witness,
        None,
        &backend,
        proving,
        &parameters,
        SourcePreparation::Cpu,
        observe,
    )
    .unwrap();
    let verifier = preprocessing.verifier();
    if statement.continuation.is_some() {
        verify_proof(VerifyRequest::chunk_bytes(
            verifier,
            statement,
            &proof,
            Chunk::default(),
        ))
        .map(drop)
    } else {
        verify_proof(VerifyRequest::bytes(
            verifier,
            statement,
            &proof,
            ByteAdmission::Execution,
            Single::default(),
        ))
    }
    .unwrap();
    proof
}

/// The committed rows, commit geometry, opening and `log T` of the CPU proof
/// of `statement`.
type Committed = ((usize, BitsGeometry, TraceOpening), usize);

fn committed(
    preprocessing: &ProverPreprocessing<WhirBits>,
    statement: &Statement,
    witness: &BinaryJoltWitness,
) -> Committed {
    let probe = Probe::default();
    let _ = prove(preprocessing, statement, witness, &probe);
    (probe.0.get().unwrap(), probe.1.get())
}

/// The host rows that the CPU proof of `statement` commits.
fn committed_rows(
    preprocessing: &ProverPreprocessing<WhirBits>,
    statement: &Statement,
    witness: &BinaryJoltWitness,
) -> Arc<[BitsRow]> {
    let probe = Probe::default();
    let _ = prove(preprocessing, statement, witness, &probe);
    probe.2.take().unwrap()
}

/// The device shape of the proof of `statement`: its rows, folded WHIR commit
/// and outer tables with a patch for every cycle.
fn session_shape(
    preprocessing: &ProverPreprocessing<WhirBits>,
    statement: &Statement,
    witness: &BinaryJoltWitness,
) -> Shape {
    let ((rows, geometry, opening), log_t) = committed(preprocessing, statement, witness);
    let mut shape = Shape::new(log_t as u32, (rows >> log_t) as u32, Vec::new());
    let commit = CheckedCommitShape::trace(geometry, ParameterSet::default(), opening).unwrap();
    shape.commit(&commit).unwrap();
    shape.outer(1 << log_t).unwrap();
    let plan = fits(&shape).unwrap();
    assert!(whir::rows_offset(&plan, rows).is_some(), "rows region");
    assert!(whir::admits(&plan, &commit), "folded WHIR commit");
    shape
}

/// Requires `left` and `right` to plan the same arena bytes and table placements.
fn same_plan(left: &Shape, right: &Shape) {
    let (left, right) = (fits(left).unwrap(), fits(right).unwrap());
    assert_eq!(left.bytes(), right.bytes(), "arena bytes");
    assert_eq!(left.tables.len(), right.tables.len(), "tables");
    assert_eq!(left.tables, right.tables, "placements");
}

fn bare_shape() -> Shape {
    Shape::new(SESSION_LOG_T.into(), 1, Vec::new())
}

fn outer_shape(patches: usize) -> Shape {
    let mut shape = bare_shape();
    shape.outer(patches).unwrap();
    shape
}

// keep: (e) the staged lane-word bytes are the memory of the fields the old host repack uploaded: word `2k` in the low half of field `k`
#[test]
fn staged_word_bytes_are_the_packed_fields() {
    let words: Vec<[u64; 3]> = (0..6_u64)
        .map(|c| [3 * c + 1, c.wrapping_mul(0x9E37_79B9_7F4A_7C15), !c])
        .collect();
    let flat = words.as_flattened();
    let packed: Vec<F128> = flat
        .chunks(2)
        .map(|pair| F128::from_raw(u128::from(pair[1]) << 64 | u128::from(pair[0])))
        .collect();
    assert_eq!(bytes_of(flat), bytes_of(&packed));
}

// keep: (e) a shape declares spartan.outer once; a second declaration is refused and leaves the layout and plan unchanged
#[test]
fn repeated_outer_declaration_is_refused() {
    let mut shape = outer_shape(4);
    let layout = format!("{:?}", shape.outer_layout().unwrap());
    assert!(matches!(shape.outer(8), Err(ScheduleError::OuterDeclared)));
    assert_eq!(format!("{:?}", shape.outer_layout().unwrap()), layout);
    same_plan(&shape, &outer_shape(4));
}

// keep: (e) a declaration that fails after declaring tables withdraws them, so the shape plans as if it never ran and can declare again
#[test]
fn failed_outer_declaration_withdraws_its_tables() {
    // The patch table's fields fit a usize but its bytes overflow, so the
    // declaration fails after the six banks and the inputs before it.
    let patches = usize::MAX / 16 / ROW_PATCH_FIELDS + 1;
    assert!(row_fields(SESSION_LOG_T.into(), patches).is_some());
    let mut shape = bare_shape();
    assert!(matches!(
        shape.outer(patches),
        Err(ScheduleError::Plan(PlanError::Bytes { .. }))
    ));
    assert!(shape.outer_layout().is_none());
    same_plan(&shape, &bare_shape());
    shape.outer(4).unwrap();
    same_plan(&shape, &outer_shape(4));
}

fn configurations() -> [Configuration; 7] {
    let (rv64i, m) = (Configuration::RV64I, Configuration::RV64I.with(Addon::M));
    [
        rv64i,
        m,
        m.with(Addon::Zicclsm),
        rv64i.with(Addon::Xgf128),
        rv64i.with(Addon::Xkeccak),
        m.with(Addon::Xbigint),
        Configuration::from_mask(63).unwrap(),
    ]
}

// keep: (a) every admitted configuration's proof has a session shape that holds its rows, folded commit and outer tables
#[test]
fn every_configuration_has_a_session_shape() {
    for configuration in configurations() {
        let (statement, preprocessing, witness, _) = fixture(configuration, SESSION_LOG_T);
        let _ = session_shape(&preprocessing, &statement, &witness);
    }
}

/// A multi-chunk RV64I continuation at `log T = 7`, admitted under the experimental
/// policy.
fn continuation() -> (ProverPreprocessing<WhirBits>, Vec<ChunkWitness>) {
    use binary_jolt_verifier::{admission::Admission, program::MachineConfig};
    let (statement, base, _, facts) = fixture(Configuration::RV64I, SESSION_LOG_T + 1);
    let preprocessing = ProverPreprocessing::<WhirBits>::admitted(
        base.bytecode().clone(),
        base.image(),
        MachineConfig {
            program: ProgramMode::Committed,
            ..MachineConfig::default()
        },
        (),
        &Admission::chunk_fixture::<WhirBits>(Configuration::RV64I, ProgramMode::Committed),
        base.program().metadata().entry_pc,
    )
    .unwrap();
    let parameters = ParameterSet::default();
    let chunks = chunk_execution(
        &preprocessing,
        &statement,
        TraceExponent::literal::<{ SESSION_LOG_T }>(),
        &facts,
        None,
        &parameters,
    )
    .unwrap();
    assert!(chunks.chunks.len() > 1, "multi-chunk");
    (preprocessing, chunks.chunks)
}

fn continuation_shape(
    preprocessing: &ProverPreprocessing<WhirBits>,
    chunks: &[ChunkWitness],
) -> Result<Shape, Box<dyn StdError>> {
    let verifier = preprocessing.verifier();
    let cuts = chunks
        .iter()
        .map(|chunk| {
            let witness = &chunk.witness;
            let checked = CheckedInputs::of_record_header(
                verifier,
                &chunk.statement,
                witness.trace_exponent()?,
                u8::try_from(witness.layout().log_K_ram())?,
                Default::default(),
                witness.final_pc(),
                false,
            )?;
            let snapshot = chunk
                .statement
                .continuation
                .as_ref()
                .and_then(Continuation::snapshot_out)
                .map(|snapshot| snapshot.n());
            AdvisedCut::new(checked.families(), snapshot)
        })
        .collect::<Result<Vec<_>, _>>()?;
    let code = preprocessing.bytecode();
    continuation_fixture(
        SESSION_LOG_T,
        verifier.program().metadata().geometry,
        verifier.hash_suite(),
        None,
        code,
        &cuts,
        ExpandCapacity {
            patches: 1 << SESSION_LOG_T,
            ..ExpandCapacity::for_continuation_fixture(
                SESSION_LOG_T.into(),
                false,
                code.rows().len(),
            )
        },
    )
}

// keep: (a) every chunk of the continuation proves on the CPU with chunk 0's commit, so one session shape holds them all
#[test]
fn continuation_chunks_share_one_session_shape() {
    let (preprocessing, chunks) = continuation();
    let session = session_shape(&preprocessing, &chunks[0].statement, &chunks[0].witness);
    let rows =
        |chunk: &ChunkWitness| committed_rows(&preprocessing, &chunk.statement, &chunk.witness);
    assert_ne!(rows(&chunks[0]), rows(&chunks[1]));
    let plan = fits(&session).unwrap();
    let shape = continuation_shape(&preprocessing, &chunks).unwrap();
    let single = continuation_shape(&preprocessing, &chunks[chunks.len() - 1..]).unwrap();
    for chunk in &chunks {
        let cpu = prove(
            &preprocessing,
            &chunk.statement,
            &chunk.witness,
            &CpuBackend,
        );
        let checked = inspect_checked(&cpu, preprocessing.verifier(), &chunk.statement).unwrap();
        shape.check_binding(&checked).unwrap();
        assert_eq!(
            single.check_binding(&checked),
            Err(CapabilityMiss::Continuation)
        );
    }
    let first = format!(
        "{:?}",
        committed(&preprocessing, &chunks[0].statement, &chunks[0].witness)
    );
    for chunk in &chunks[1..] {
        let committed = committed(&preprocessing, &chunk.statement, &chunk.witness);
        assert_eq!(format!("{committed:?}"), first);
        let ((_, geometry, opening), _) = committed;
        let commit = CheckedCommitShape::trace(geometry, ParameterSet::default(), opening).unwrap();
        assert!(whir::admits(&plan, &commit));
    }
}

pub(in crate::backend) fn rv64i_shape(
    prep: &ProverPreprocessing<WhirBits>,
    checked: &CheckedInputs<'_, WhirBits>,
) -> Shape {
    try_single_shape(prep, checked).unwrap()
}

fn try_single_shape(
    prep: &ProverPreprocessing<WhirBits>,
    checked: &CheckedInputs<'_, WhirBits>,
) -> Result<Shape, Rv64iPlanError> {
    let families = checked.families();
    let capacity =
        ExpandCapacity::for_trace(checked.log_T() as u32, false, prep.bytecode().rows().len());
    let geometry = BitsGeometry {
        log_rows: families.placement().log_rows(),
    };
    let commit =
        CheckedCommitShape::trace(geometry, ParameterSet::default(), checked.trace_opening())
            .unwrap()
            .with_hash_suite(prep.hash_suite());
    let plan = if checked.layout().configuration().m() {
        Shape::rv64im
    } else {
        Shape::rv64i
    };
    let shape = plan(prep, families, &commit, capacity, capacity.patches)?;
    assert!(whir::admits(&fits(&shape).unwrap(), &commit));
    Ok(shape)
}

// keep: (a) the strict T26 counting loop must fit the 31 GiB device arena.
#[test]
fn rv64i_t26_arena_budget() {
    use binary_jolt_verifier::admission::{descriptor::rows, Admission, DescriptorPolicy};
    use binary_jolt_verifier::program::MachineConfig;
    use std::io::{self, Write};

    // Padding changes the trace exponent but leaves the halted program and final PC intact.
    let (statement, base, witness, _) = fixture(Configuration::RV64I, SESSION_LOG_T);
    let row = rows::benchmark(Configuration::RV64I, 2).unwrap();
    let prep = ProverPreprocessing::<WhirBits>::admitted(
        base.bytecode().clone(),
        base.image(),
        MachineConfig {
            program: ProgramMode::Committed,
            ..MachineConfig::default()
        },
        (),
        &Admission::admit(DescriptorPolicy::experimental(), &row.encode()).unwrap(),
        base.program().metadata().entry_pc,
    )
    .unwrap();
    let checked = CheckedInputs::of_statement(
        &prep,
        &statement,
        TraceExponent::literal::<26>(),
        witness.layout().log_K_ram() as u8,
        witness.final_pc(),
    )
    .unwrap();
    let shape = rv64i_shape(&prep, &checked);
    assert_eq!(shape.log_t(), 26);
    assert!(shape.memory_image_bytes().is_some());
    let bytes = fits(&shape).unwrap().bytes();
    writeln!(io::stdout().lock(), "Shape::rv64i T26 arena: {bytes} bytes").unwrap();
    assert!(bytes <= DEVICE_BYTES && bytes <= 31 << 30);
}

// keep: (d) the session preserves verified RV64I proof bytes and runs every planned device batch
#[test]
#[cfg_attr(feature = "cuda", ignore = "device suite: requires CUDA device 0")]
fn rv64i_session_matches_cpu_bytes() -> Result<(), Box<dyn StdError>> {
    for (program, mode) in [
        (Program::CountingLoop, ProgramMode::Committed),
        (Program::ByteCopy, ProgramMode::Committed),
        (Program::CountingLoop, ProgramMode::Public),
    ] {
        let (st, prep, wit, _) = program_words_fixture_with_facts(
            program,
            8,
            program.words(),
            3,
            mode,
            Configuration::RV64I,
        );
        let cpu = prove(&prep, &st, &wit, &CpuBackend);
        let checked = inspect_checked(&cpu, prep.verifier(), &st)?;
        if mode == ProgramMode::Committed {
            let cut = AdvisedCut::new(checked.families(), None)?;
            let shape = continuation_fixture(
                8,
                checked
                    .static_geometry()
                    .ok_or("missing committed geometry")?,
                prep.hash_suite(),
                None,
                prep.bytecode(),
                &[cut],
                ExpandCapacity::for_trace(8, false, prep.bytecode().rows().len()),
            )?;
            shape.check_binding(&checked)?;
        }
        let shape = rv64i_shape(&prep, &checked);
        #[cfg(feature = "cuda")]
        let backend = CudaBackend::new(0, &shape)?;
        #[cfg(not(feature = "cuda"))]
        let (backend, shape) = {
            let backend = CudaBackend::emulated(&shape)?;
            let strict = backend.session(&shape)?;
            assert!(matches!(
                strict.ingress(&checked, TraceRows::Host(&Arc::default())),
                Err(BinaryJoltProverError::Device(error))
                    if error.downcast_ref() == Some(&CapabilityMiss::Stage { stage: "ingress" })
            ));
            assert_eq!(strict.device_work(), DeviceWork::default());

            // Emulated launches move no data. Expansion and modeled reduction need no readback.
            let log_t = shape.log_t();
            let capacity = ExpandCapacity::for_trace(log_t, false, prep.bytecode().rows().len());
            let mut partial = Shape::new(
                log_t,
                u32::try_from(checked.families().placement().committed_sheets())?,
                Vec::new(),
            );
            partial.expand(capacity)?;
            partial.reduce_cycles(checked.layout(), None)?;
            (CudaBackend::emulated(&partial)?, partial)
        };
        let session = backend.session(&shape)?;
        let committed = mode == ProgramMode::Committed;
        assert_eq!(session.stage_image(&prep), committed);
        assert_eq!(
            prove(&prep, &st, &wit, &session),
            cpu,
            "{program:?} {mode:?}"
        );
        let gpu = usize::from(cfg!(feature = "cuda"));
        assert_eq!(
            session.device_work(),
            DeviceWork {
                ingress: 1,
                commits: gpu,
                openings: gpu,
                outer: gpu
            }
        );
        assert_eq!(session.expansions(), 1);
        assert_eq!(session.resident_outer_runs(), gpu);
        assert_eq!(session.outer_decline(), None);
        assert_eq!(session.router_slots_work(), gpu);
        assert_eq!(session.router_cycles_work(), gpu);
        assert_eq!(session.reduce_cycles_work(), 1);
        let memory = |count| MemoryWork {
            read: count,
            image: count * usize::from(committed),
            value: count,
            bytecode: count,
        };
        assert_eq!(session.memory_work(), memory(gpu));
        assert_eq!(session.memory_fallbacks(), memory(1 - gpu));
    }
    Ok(())
}

// keep: (b) a Single can carry advice even though it has no continuation header.
#[cfg(not(feature = "cuda"))]
#[test]
fn strict_rv64i_refuses_single_advice() -> Result<(), Box<dyn StdError>> {
    session::check_single_advice(Configuration::RV64I)
}

// keep: (b) RV64IM must refuse advice even when the trace has no M records.
#[cfg(not(feature = "cuda"))]
#[test]
fn strict_rv64im_refuses_single_advice() -> Result<(), Box<dyn StdError>> {
    session::check_single_advice(Configuration::RV64I.with(Addon::M))
}

// keep: (d) the resident outer path preserves CPU proof bytes on supported RV64I/RV64IM routes and refuses mask-63 explicitly
#[cfg(feature = "cuda")]
#[test]
#[ignore = "device suite: cargo nextest run --run-ignored only -p binary-jolt-cuda (5090 rental)"]
fn resident_outer_matches_cpu_bytes() {
    session::check_resident_patches::<{ 1 << 15 }>();
    session::check_resident_patches::<{ 1 << 18 }>();
    for (configuration, program, log_t) in [
        (Configuration::RV64I, Program::CountingLoop, SESSION_LOG_T),
        (Configuration::RV64I.with(Addon::M), Program::ByteCopy, 10),
    ] {
        let (statement, preprocessing, witness, _) = program_words_fixture_with_facts(
            program,
            log_t,
            program.words(),
            3,
            ProgramMode::Committed,
            configuration,
        );
        let mut shape = session_shape(&preprocessing, &statement, &witness);
        shape
            .expand(ExpandCapacity::for_trace(
                log_t.into(),
                configuration.zicclsm(),
                witness.bytecode().rows().len(),
            ))
            .unwrap();
        let cpu = prove(&preprocessing, &statement, &witness, &CpuBackend);
        let backend = CudaBackend::new(0, &shape).unwrap();
        let session = backend.session(&shape).unwrap();
        let device = prove(&preprocessing, &statement, &witness, &session);
        assert_eq!(device, cpu, "{configuration:?}");
        assert_eq!(session.expansions(), 1, "{configuration:?}");
        assert_eq!(session.resident_outer_runs(), 1, "{configuration:?}");
    }

    let configuration = Configuration::from_mask(63).unwrap();
    let (statement, preprocessing, witness, _) = program_words_fixture_with_facts(
        Program::ByteCopy,
        10,
        Program::ByteCopy.words(),
        3,
        ProgramMode::Committed,
        configuration,
    );
    let mut shape = session_shape(&preprocessing, &statement, &witness);
    shape
        .expand(ExpandCapacity::for_trace(
            10,
            configuration.zicclsm(),
            witness.bytecode().rows().len(),
        ))
        .unwrap();
    assert_eq!(
        prove(&preprocessing, &statement, &witness, &Probe::default()),
        prove(&preprocessing, &statement, &witness, &CpuBackend)
    );
    assert_session_refused(
        &preprocessing,
        &statement,
        &witness,
        &shape,
        CapabilityMiss::Configuration { configuration },
    );
}

#[cfg(feature = "cuda")]
fn assert_session_refused(
    preprocessing: &ProverPreprocessing<WhirBits>,
    statement: &Statement,
    witness: &BinaryJoltWitness,
    shape: &Shape,
    expected: CapabilityMiss,
) {
    let backend = CudaBackend::new(0, shape).unwrap();
    let session = backend.session(shape).unwrap();
    crate::capability::tests::assert_ingress_refused(
        &session,
        preprocessing,
        statement,
        witness,
        expected,
    );
}

mod session;
