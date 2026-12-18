//! Interpreted program fixtures and transcript records for the complete RV64I protocol.
#![expect(
    non_snake_case,
    reason = "protocol dimensions follow mathematical notation"
)]
#![expect(
    clippy::unwrap_used,
    reason = "fixture failures fail the enclosing test"
)]

use binary_jolt_prover::prover::ProverPreprocessing;
use binary_jolt_prover::state::BinaryProofState;
use binary_jolt_transcript::LaneInspection;
use binary_jolt_verifier::grinding::VectorProver;
use binary_jolt_verifier::hash_suite::HashSuite;
use binary_jolt_verifier::public::ram_init;
use jolt_transcript::TranscriptEvent;
use std::ops::Deref;
use std::sync::Arc;

use binary_jolt_arith::{Configuration, CycleFacts};
use binary_jolt_prover::plane::BinaryJoltPlane;
use binary_jolt_prover::{
    backend::BinaryJoltBackend,
    commitment::{transparent::TransparentBits, BitsCommitmentProver},
    plane::{BinaryJoltWitness, TraceRef, WitnessTraceRef},
    stages as prover_stages,
};
use binary_jolt_verifier::{
    commitment::{BitsGeometry, BitsOpening, StaticOpening},
    program::ProgramMode,
    proof::{
        BatchProof, BitsColumns, BytecodeAddressValues, ReadCheckingValues, RouterCycleValues,
        RouterFoldValues, ValEvaluationValues,
    },
    stages::memory::bytecode::{
        verify::Inputs as MemoryBytecodeBatchInputs, Output as MemoryBytecodeBatchOutput,
    },
    stages::memory::image::Output as MemoryImageBatchOutput,
    stages::memory::read::{
        verify::Inputs as MemoryReadBatchInputs, Output as MemoryReadBatchOutput,
    },
    stages::memory::value::{
        verify::Inputs as MemoryValueBatchInputs, Output as MemoryValueBatchOutput,
    },
    stages::reduce::cycles::{
        verify::Inputs as ReduceCyclesBatchInputs, Output as ReduceCyclesBatchOutput,
    },
    stages::router::cycles::{
        verify::Inputs as RouterCyclesBatchInputs, Output as RouterCyclesBatchOutput,
    },
    stages::router::slots::{
        verify::Inputs as RouterSlotsBatchInputs, Output as RouterSlotsBatchOutput,
    },
    stages::spartan::lane::{
        verify::LaneValues, Output as SpartanOuterBatchOutput, SpartanLaneBatchInputClaims,
        SpartanLaneBatchInputPoints, SpartanLaneBatchSumchecks,
    },
    stages::{
        memory::bytecode as memory_bytecode, memory::read as memory_read,
        memory::value as memory_value, reduce::cycles as reduce_cycles,
        router::cycles as router_cycles, router::slots as router_slots,
        spartan::lane as spartan_outer,
    },
    statement::{CheckedInputs, Statement},
    transcript::{preamble, BinaryJoltTranscript},
};
use jolt_field::F128;
use jolt_kernels::KernelContext;
use jolt_transcript::FieldTranscript;
pub trait NativeTranscriptExt {
    fn state(&self) -> LaneInspection;
}
impl NativeTranscriptExt for BinaryJoltTranscript {
    fn state(&self) -> LaneInspection {
        binary_jolt_transcript::inspect_prover_lane(self)
    }
}
use binary_jolt_verifier::whir::params::TraceOpening;

pub use binary_jolt_prover::test_programs::*;

#[derive(Clone, Copy, Debug)]
pub enum ProvingFailure {
    WrongOutput,
    WrongEntry,
}
pub const PROVING_FAILURES: [ProvingFailure; 2] =
    [ProvingFailure::WrongOutput, ProvingFailure::WrongEntry];
pub fn wrong_entry(
    source: &ProverPreprocessing<TransparentBits>,
) -> ProverPreprocessing<TransparentBits> {
    ProverPreprocessing::new(
        Arc::clone(source.shared_bytecode().bytecode()),
        source.image(),
        source.config(),
        (),
        source.program().metadata().entry_pc + 4,
    )
    .unwrap()
}
pub struct ProvingFailureFixture {
    pub changed_verifier: Option<ProverPreprocessing<TransparentBits>>,
    pub statement: Statement,
    pub changed: Statement,
    pub verifier: ProverPreprocessing<TransparentBits>,
    pub witness: BinaryJoltWitness,
    pub expected_batch: &'static str,
}
pub fn proving_failure_fixture(case: ProvingFailure) -> ProvingFailureFixture {
    let program = match case {
        ProvingFailure::WrongOutput => Program::ByteCopy,
        ProvingFailure::WrongEntry => Program::CountingLoop,
    };
    let (statement, verifier, witness) = program_fixture(program, 6);
    let mut changed = statement.clone();
    let mut changed_verifier = None;
    let expected_batch = match case {
        ProvingFailure::WrongOutput => {
            changed.device.outputs[0] ^= 1;
            "memory.read"
        }
        ProvingFailure::WrongEntry => {
            changed_verifier = Some(wrong_entry(&verifier));
            "memory.bytecode"
        }
    };
    ProvingFailureFixture {
        changed_verifier,
        statement,
        changed,
        verifier,
        witness,
        expected_batch,
    }
}

pub fn counting_loop() -> (
    Statement,
    ProverPreprocessing<TransparentBits>,
    BinaryJoltWitness,
) {
    counting_loop_at(6)
}
pub fn counting_loop_at(
    log_T: u8,
) -> (
    Statement,
    ProverPreprocessing<TransparentBits>,
    BinaryJoltWitness,
) {
    program_fixture(Program::CountingLoop, log_T)
}
pub fn counting_loop_facts() -> Vec<CycleFacts> {
    program_fixture_with_facts(Program::CountingLoop, 6).3
}
pub fn separating_fixture() -> (
    Statement,
    ProverPreprocessing<TransparentBits>,
    BinaryJoltWitness,
) {
    program_fixture(Program::Separating, 6)
}
fn program_fixture_with_facts(
    program_kind: Program,
    log_T: u8,
) -> (
    Statement,
    ProverPreprocessing<TransparentBits>,
    BinaryJoltWitness,
    Vec<CycleFacts>,
) {
    program_facts_under(
        program_kind,
        log_T,
        ProgramMode::Committed,
        Configuration::RV64I,
    )
}

pub use binary_jolt_verifier::transcript::RecordedTranscript;
pub type Event = TranscriptEvent<F128>;

pub trait RecordedTranscriptExt {
    fn challenge_count(&self) -> usize;
    fn label_count(&self, label: &[u8]) -> usize;
    fn opening_claim_count(&self) -> usize;
    fn batch_event_ends(&self) -> Vec<usize>;
    fn batch_states(&self) -> Vec<LaneInspection>;
}

fn is_label(bytes: &[u8], label: &[u8]) -> bool {
    bytes.len() == 32
        && bytes.starts_with(label)
        && bytes
            .get(label.len()..)
            .is_some_and(|padding| padding.iter().all(|byte| *byte == 0))
}

// Only committed programs send the image and bytecode columns.
fn batch_widths(public_program: bool) -> &'static [usize] {
    if public_program {
        &[3, 5, 18, 7, 4, 1, 256]
    } else {
        &[3, 5, 18, 7, 256, 4, 257, 256]
    }
}

impl RecordedTranscriptExt for RecordedTranscript {
    fn challenge_count(&self) -> usize {
        self.events()
            .iter()
            .map(|event| match event {
                Event::Challenges(values) => values.len(),
                Event::Absorb(_) | Event::Squeeze(_) => 0,
            })
            .sum()
    }
    fn label_count(&self, label: &[u8]) -> usize {
        self.events()
            .iter()
            .filter(|event| matches!(event, Event::Absorb(bytes) if is_label(bytes,label)))
            .count()
    }
    fn opening_claim_count(&self) -> usize {
        let widths = batch_widths(self.script().public_program);
        self.batch_event_ends()
            .iter()
            .zip(widths)
            .map(|(&end, &width)| {
                self.events()[end - width..end]
                    .iter()
                    .filter(|event| matches!(event,Event::Absorb(bytes) if bytes.len()==16))
                    .count()
            })
            .sum()
    }
    fn batch_event_ends(&self) -> Vec<usize> {
        let widths = batch_widths(self.script().public_program);
        let mut ends = Vec::new();
        let mut index = 0;
        let mut after_round = false;
        while index < self.events().len() && ends.len() < widths.len() {
            if let Some(Event::Absorb(coefficients)) = self.events().get(index) {
                let width = coefficients.len() / 16;
                if (2..=8).contains(&width) && coefficients.len().is_multiple_of(16) {
                    let mut next = index + 1;
                    if matches!(self.events().get(next),Some(Event::Absorb(nonce)) if nonce.len()==8)
                        && matches!(self.events().get(next + 1), Some(Event::Squeeze(8)))
                    {
                        next += 2;
                    }
                    if matches!(self.events().get(next),Some(Event::Challenges(values)) if values.len()==1)
                    {
                        index = next + 1;
                        after_round = true;
                        continue;
                    }
                }
            }
            if after_round
                && matches!(self.events().get(index),Some(Event::Absorb(bytes)) if bytes.len()==16)
            {
                let end = index + widths[ends.len()];
                assert!(self.events()[index..end]
                    .iter()
                    .all(|event| matches!(event,Event::Absorb(bytes) if bytes.len()==16)));
                ends.push(end);
                index = end;
                after_round = false;
            } else {
                after_round = false;
                index += 1;
            }
        }
        ends
    }
    fn batch_states(&self) -> Vec<LaneInspection> {
        self.batch_event_ends()
            .into_iter()
            .map(|end| binary_jolt_transcript::inspect_prover_lane(&self.inner_at(end)))
            .collect()
    }
}

/// Batch-local protocol inputs and the transcript immediately before its stage driver,
/// retained alongside the proof and typed output from its single reference run.
pub struct BatchRecord<I, V, O> {
    pub inputs: I,
    pub transcript: RecordedTranscript,
    pub vectors: VectorProver,
    pub proof: BatchProof<V>,
    pub output: O,
}

pub struct SpartanOuterBatchInputs {
    pub batch: SpartanLaneBatchSumchecks<F128>,
    pub claims: SpartanLaneBatchInputClaims<F128>,
    pub points: SpartanLaneBatchInputPoints<F128>,
}

/// The batches before `reduce.cycles`, with the committed program's image batch.
pub struct UpstreamBatches {
    pub spartan_outer: BatchRecord<SpartanOuterBatchInputs, LaneValues, SpartanOuterBatchOutput>,
    pub router_slots: BatchRecord<RouterSlotsBatchInputs, RouterFoldValues, RouterSlotsBatchOutput>,
    pub router_cycles:
        BatchRecord<RouterCyclesBatchInputs, RouterCycleValues, RouterCyclesBatchOutput>,
    pub memory_read: BatchRecord<MemoryReadBatchInputs, ReadCheckingValues, MemoryReadBatchOutput>,
    pub memory_image: MemoryImageBatchOutput,
    pub memory_value:
        BatchRecord<MemoryValueBatchInputs, ValEvaluationValues, MemoryValueBatchOutput>,
    pub memory_bytecode:
        BatchRecord<MemoryBytecodeBatchInputs, BytecodeAddressValues, MemoryBytecodeBatchOutput>,
}

/// Each reference kernel runs once; later adapter tests replay an individual batch
/// from its saved transcript without proving the upstream batches again.
pub struct ReferenceBatches {
    pub upstream: UpstreamBatches,
    pub reduce_cycles: BatchRecord<ReduceCyclesBatchInputs, BitsColumns, ReduceCyclesBatchOutput>,
    pub transcript: RecordedTranscript,
}

impl Deref for ReferenceBatches {
    type Target = UpstreamBatches;

    fn deref(&self) -> &UpstreamBatches {
        &self.upstream
    }
}

/// Runs `$prove` and keeps its batch with the transcript and vectors before it.
macro_rules! keep {
    ($transcript:expr, $vectors:expr, $inputs:expr, $prove:expr) => {{
        let before = $transcript.fork();
        let vector_before = $vectors.clone();
        let inputs = $inputs;
        let (proof, output) = $prove.unwrap();
        BatchRecord {
            inputs,
            transcript: before,
            vectors: vector_before,
            proof,
            output,
        }
    }};
}

/// Proves every batch before `reduce.cycles` once.
pub fn upstream_batches(
    checked: &CheckedInputs<'_, TransparentBits>,
    context: &mut KernelContext<'_, F128, BinaryJoltBackend, BinaryJoltPlane, BinaryProofState>,
    transcript: &mut RecordedTranscript,
    vectors: &mut VectorProver,
) -> UpstreamBatches {
    let spartan_outer = keep!(
        transcript,
        vectors,
        {
            let batch = spartan_outer::verify::from_log_T(
                checked.log_T(),
                &mut transcript.fork(),
                &mut vectors.clone(),
            )
            .unwrap();
            let points = batch.empty_input_points();
            SpartanOuterBatchInputs {
                batch,
                claims: SpartanLaneBatchInputClaims {
                    spartan_outer: Default::default(),
                },
                points,
            }
        },
        prover_stages::spartan::lane::prove(checked, context, transcript, vectors)
    );
    let router_slots = keep!(
        transcript,
        vectors,
        router_slots::verify::from_upstream(checked, &spartan_outer.output).unwrap(),
        prover_stages::router::slots::prove(checked, context, transcript, &spartan_outer.output,)
    );
    let router_cycles = keep!(
        transcript,
        vectors,
        router_cycles::verify::from_upstream(checked, &spartan_outer.output, &router_slots.output)
            .unwrap(),
        prover_stages::router::cycles::prove(
            checked,
            context,
            (&mut *transcript, &mut *vectors),
            &spartan_outer.output,
            &router_slots.output,
        )
    );
    let memory_read = keep!(
        transcript,
        vectors,
        memory_read::verify::from_upstream(
            checked,
            &mut transcript.fork(),
            &mut vectors.clone(),
            &router_slots.output,
            &router_cycles.output,
        )
        .unwrap(),
        prover_stages::memory::read::prove(
            checked,
            context,
            transcript,
            vectors,
            &router_slots.output,
            &router_cycles.output,
        )
    );
    let (_, memory_image) = prover_stages::memory::image::prove(
        checked,
        context,
        transcript,
        &router_slots.output,
        &memory_read.output,
    )
    .unwrap();
    let memory_value = keep!(
        transcript,
        vectors,
        memory_value::verify::from_upstream(
            checked,
            &router_slots.output,
            &memory_read.output,
            Some(&memory_image),
            &Default::default(),
            Default::default(),
            ram_init::evaluate_words,
        )
        .unwrap(),
        prover_stages::memory::value::prove(
            checked,
            context,
            transcript,
            &router_slots.output,
            &memory_read.output,
            Some(&memory_image),
        )
    );
    let memory_bytecode = keep!(
        transcript,
        vectors,
        memory_bytecode::verify::from_upstream(
            checked,
            &router_slots.output,
            &router_cycles.output,
            &memory_read.output,
            &memory_value.output,
            None,
        )
        .unwrap(),
        prover_stages::memory::bytecode::prove(
            checked,
            context,
            transcript,
            &router_slots.output,
            &router_cycles.output,
            &memory_read.output,
            &memory_value.output,
        )
    );
    UpstreamBatches {
        spartan_outer,
        router_slots,
        router_cycles,
        memory_read,
        memory_image,
        memory_value,
        memory_bytecode,
    }
}

/// The witness's typed trace.
pub fn narrow(witness: &BinaryJoltWitness) -> TraceRef<'_, u64> {
    match witness.trace() {
        WitnessTraceRef::Narrow(trace) => trace,
        WitnessTraceRef::Wide(_) => unreachable!("every fixture layout fits 64-bit digits"),
    }
}

/// Proof state as full proving builds it for this preprocessing and witness.
pub fn proof_state(
    preprocessing: &ProverPreprocessing<TransparentBits>,
    witness: &BinaryJoltWitness,
) -> BinaryProofState {
    let routes = preprocessing
        .verifier()
        .route_tensors(witness.layout(), false)
        .unwrap();
    preprocessing
        .statics()
        .proof_state(narrow(witness), &routes)
        .unwrap()
}

pub fn reference_batches(
    statement: &Statement,
    preprocessing: &ProverPreprocessing<TransparentBits>,
    witness: &BinaryJoltWitness,
) -> ReferenceBatches {
    let checked = CheckedInputs::of_statement(
        preprocessing,
        statement,
        witness.trace_exponent().unwrap(),
        witness.layout().log_K_ram() as u8,
        witness.final_pc(),
    )
    .unwrap();
    let mut transcript = preamble::<TransparentBits, RecordedTranscript>(&checked, 1).unwrap();
    let mut vectors = VectorProver::for_statement(checked.phase_plan().unwrap());
    let geometry = BitsGeometry {
        log_rows: checked.log_T(),
    };
    let (_, state) = TransparentBits::commit(
        &(),
        HashSuite::Sha3_256,
        &Default::default(),
        geometry,
        TraceOpening::Public,
        witness.bits(),
        &mut transcript,
    )
    .unwrap();
    let backend = BinaryJoltBackend::optimized();
    let mut context = KernelContext::<_, _, BinaryJoltPlane, _>::with_plane(
        &backend,
        Box::new(narrow(witness).plane_view()),
        proof_state(preprocessing, witness),
    );
    let upstream = upstream_batches(&checked, &mut context, &mut transcript, &mut vectors);
    let reduce_cycles_output = keep!(
        transcript,
        vectors,
        reduce_cycles::verify::from_upstream(
            &checked,
            &upstream.router_slots.output,
            &upstream.router_cycles.output,
            &upstream.memory_read.output,
            &upstream.memory_value.output,
            &upstream.memory_bytecode.output,
        )
        .unwrap(),
        prover_stages::reduce::cycles::prove(
            &checked,
            &mut context,
            &mut transcript,
            &upstream.router_slots.output,
            &upstream.router_cycles.output,
            &upstream.memory_read.output,
            &upstream.memory_value.output,
            &upstream.memory_bytecode.output,
        )
    );
    let rho = transcript.challenge_vector(8).unwrap();
    let _ = TransparentBits::open(
        &(),
        state,
        &BitsOpening {
            geometry,
            column_point: &rho,
            row_point: &reduce_cycles_output.output.point,
            columns: &reduce_cycles_output.proof.values.0,
        },
        &mut transcript,
    )
    .unwrap();
    let _ = TransparentBits::open_static(
        &(),
        preprocessing.statics().state.as_ref().unwrap(),
        &StaticOpening {
            geometry: checked.static_geometry().unwrap(),
            bytecode: upstream.memory_bytecode.output.face_claim().unwrap(),
            image: Some(upstream.memory_image.face_claim()),
        },
        &mut transcript,
    )
    .unwrap();
    ReferenceBatches {
        upstream,
        reduce_cycles: reduce_cycles_output,
        transcript,
    }
}

pub mod program_scheme;
