#![expect(clippy::unwrap_used, reason = "fixture failures fail the test")]

use std::cell::Cell;

use binary_jolt_arith::{Addon, Configuration, Layout};
use binary_jolt_pcs::backend::CheckedCommitShape;
use binary_jolt_prover::backend::BinaryJoltBackend;
use binary_jolt_prover::commitment::BitsCommitmentProver;
use binary_jolt_prover::error::BinaryJoltProverError;
use binary_jolt_prover::optimized::source::SourcePreparation;
use binary_jolt_prover::plane::{BinaryJoltWitness, BinaryWitnessView, DigitWord};
use binary_jolt_prover::prover::{
    prove_admitted_in, CpuBackend, CpuKernels, ProverPreprocessing, ProvingBackend,
};
use binary_jolt_prover::test_programs::{program_words_fixture_with_facts, Program};
use binary_jolt_transcript::schedule::Output as WireOutput;
use binary_jolt_transcript::schedule::{
    run_host, EndState, Failure, FieldSource, Op, OpSink, ProducerInputs, RoundMessage, Run, Values,
};
use binary_jolt_transcript::{LaneKeccak, LANE_RATE_BYTES};
use binary_jolt_verifier::admission::{descriptor::rows, Admission, DescriptorPolicy};
use binary_jolt_verifier::commitment::{BitsCommitmentScheme, BitsGeometry};
use binary_jolt_verifier::hash_suite::HashSuite;
use binary_jolt_verifier::program::{Isa, MachineConfig, ProgramMode};
use binary_jolt_verifier::proof::ValEvaluationValues;
use binary_jolt_verifier::stages::memory::image::Output as MemoryImageBatchOutput;
use binary_jolt_verifier::stages::memory::read::Output as MemoryReadBatchOutput;
use binary_jolt_verifier::stages::router::slots::Output as RouterSlotsBatchOutput;
use binary_jolt_verifier::statement::{CheckedInputs, Statement};
use binary_jolt_verifier::transcript::PreparedTranscript;
use binary_jolt_verifier::verifier::{
    verify as verify_proof, ByteAdmission, Single, VerifyRequest,
};
use binary_jolt_verifier::whir::params::{ParameterSet, TraceOpening};
use binary_jolt_verifier::whir::WhirBits;
use jolt_field::{Zero, F128};
use jolt_transcript::{protocol_tag, ProverState};

use super::bytecode::replay_verifier;
use super::image::{prove_image, ImageDriver, ImageError, ImageLayout, StagedImage};
use super::value::ValueLayout;
use crate::device::image::{ImageGeometry, LANES};
use crate::device::schedule::ScheduleError;
use crate::device::{fits, Shape, DEVICE_BYTES};

type Fixture = (ProverPreprocessing<WhirBits>, Statement, BinaryJoltWitness);

const LOG_T: u8 = 6;

fn fixture(configuration: Configuration, mode: ProgramMode) -> Fixture {
    let program = Program::CountingLoop;
    let (statement, preprocessing, witness, _) =
        program_words_fixture_with_facts(program, LOG_T, program.words(), 3, mode, configuration);
    (preprocessing, statement, witness)
}

fn mask_63() -> Configuration {
    Configuration::from_mask(63).unwrap()
}

/// The committed mask-63 fixture, re-admitted under the descriptor row of `suite`.
fn descriptor_fixture(suite: HashSuite) -> Fixture {
    let configuration = mask_63();
    let (preprocessing, statement, witness) = fixture(configuration, ProgramMode::Committed);
    let row = rows::fixture_for(configuration, 2, suite).unwrap();
    let machine = MachineConfig {
        program: ProgramMode::Committed,
        isa: Isa::default(),
    };
    let preprocessing = ProverPreprocessing::new_descriptor(
        preprocessing.bytecode().clone(),
        preprocessing.image(),
        machine,
        (),
        row.digest(),
        &Admission::admit(DescriptorPolicy::experimental(), &row.encode()).unwrap(),
        preprocessing.program().metadata().entry_pc,
    )
    .unwrap();
    (preprocessing, statement, witness)
}

/// The committed fixtures: RV64I, RV64IM and mask 63, then mask 63 under the
/// Keccak256 and Sha3_256 descriptor rows.
fn committed_fixtures() -> Vec<(String, Fixture)> {
    let rv64i = Configuration::RV64I;
    let mut fixtures: Vec<_> = [rv64i, rv64i.with(Addon::M), mask_63()]
        .into_iter()
        .map(|cfg| (format!("{cfg:?}"), fixture(cfg, ProgramMode::Committed)))
        .collect();
    for suite in [HashSuite::Keccak256, HashSuite::Sha3_256] {
        fixtures.push((format!("mask 63 {suite:?}"), descriptor_fixture(suite)));
    }
    fixtures
}

fn log_image_words(preprocessing: &ProverPreprocessing<WhirBits>) -> usize {
    let program = preprocessing.verifier().program();
    program.metadata().geometry.log_image_words()
}

/// Proves and verifies `statement` through `proving`, returning the proof's bytes.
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

/// `factors[index mod 2^split] * factors[2^split + index / 2^split]`, the
/// kernels' split equality weight.
fn split_weight(factors: &[F128], index: usize, split: usize) -> F128 {
    let low = 1 << split;
    factors[index & (low - 1)] * factors[low + (index >> split)]
}

/// `lo + x (lo + hi)` on each adjacent pair: the table bound at `x` in its
/// lowest variable.
fn bind(table: &mut Vec<F128>, x: F128) {
    *table = (table.as_chunks::<2>().0.iter())
        .map(|&[lo, hi]| lo + x * (lo + hi))
        .collect();
}

/// The device schedule's producer over unscaled `h` and `r`: the claim
/// `sum_j h_j r_j`, then the rounds of `c * h * r`, where `c` is the first
/// draw. Each round binds the previous round's challenge and multiplies the
/// pair sums by `c`, as `ImageRounds` does.
struct Pairs {
    h: Vec<F128>,
    r: Vec<F128>,
}

impl OpSink for Pairs {
    fn round_message(
        &mut self,
        round: u32,
        inputs: ProducerInputs<'_>,
    ) -> Result<RoundMessage, Failure> {
        if round > 0 {
            let x = *inputs.recorded.squeezed.last().ok_or(Failure::Sink)?;
            bind(&mut self.h, x);
            bind(&mut self.r, x);
        }
        let (mut c0, mut c1, mut c2) = (F128::zero(), F128::zero(), F128::zero());
        let pairs = self
            .h
            .as_chunks::<2>()
            .0
            .iter()
            .zip(self.r.as_chunks::<2>().0);
        for (&[h0, h1], &[r0, r1]) in pairs {
            c0 += h0 * r0;
            c1 += h0 * (r0 + r1) + (h0 + h1) * r0;
            c2 += (h0 + h1) * (r0 + r1);
        }
        let c = *inputs.recorded.squeezed.first().ok_or(Failure::Sink)?;
        Ok(RoundMessage {
            compressed: vec![c * c0, c * c2],
            omitted: c * c1,
        })
    }

    fn computed_field(&mut self, _: u32, _: ProducerInputs<'_>) -> Result<F128, Failure> {
        Ok(self.h.iter().zip(&self.r).map(|(h, r)| *h * *r).sum())
    }
}

/// A host emulation of the image kernels (`cuda/image/image.cu`) and of the
/// device schedule, which runs it on a copy of the transcript.
struct HostImage<'a> {
    layout: &'a ImageLayout,
    words: Vec<u64>,
    offset: usize,
    h: Vec<F128>,
    r: Vec<F128>,
    prepares: usize,
}

impl<'a> HostImage<'a> {
    fn new(layout: &'a ImageLayout, staged: &StagedImage, offset: u64) -> Self {
        let words = (staged.words().iter())
            .flat_map(|field| {
                let raw = field.to_raw();
                [raw as u64, (raw >> 64) as u64]
            })
            .collect();
        Self {
            layout,
            words,
            offset: offset as usize,
            h: Vec::new(),
            r: Vec::new(),
            prepares: 0,
        }
    }

    fn geometry(&self) -> ImageGeometry {
        self.layout.geometry()
    }
}

impl ImageDriver for HostImage<'_> {
    fn prepare(&mut self, factors: &[F128]) -> Result<(), ImageError> {
        let geometry = self.geometry();
        let (n, split, weights) = (geometry.words(), geometry.split(), geometry.weight_index());
        assert_eq!(factors.len(), geometry.factor_fields(), "prepare factors");
        assert_eq!(weights, (1 << split) + (n >> split), "boundary weights");
        assert!(self.offset < n, "offset");
        self.prepares += 1;
        let offset = self.offset;
        self.h = (0..n)
            .map(|j| {
                let address = split_weight(factors, (j + offset) & (n - 1), split);
                address * factors[weights + usize::from(j >= n - offset)]
            })
            .collect();
        self.r = (self.words.iter())
            .map(|&raw| {
                (0..8)
                    .map(|byte| {
                        factors[weights + 2 + 256 * byte + ((raw >> (8 * byte)) & 255) as usize]
                    })
                    .sum()
            })
            .collect();
        Ok(())
    }

    fn rounds(
        &mut self,
        start: &EndState,
        values: &Values,
        host: &ProverState<LaneKeccak>,
    ) -> Result<Run, ImageError> {
        // The host has squeezed nothing for the batch and supplies no slot,
        // and the batch's start state seeds the device sponge.
        assert_eq!(EndState::capture(host).unwrap(), *start, "start state");
        let (absorb, squeeze) = (start.absorb_pos, start.squeeze_pos);
        assert!([absorb, squeeze]
            .iter()
            .all(|&pos| pos <= LANE_RATE_BYTES && pos.is_multiple_of(8)));
        assert!(
            absorb == 0 || squeeze == LANE_RATE_BYTES,
            "{absorb} {squeeze}"
        );
        let fields = self.layout.device().slot_counts().0;
        assert!((0..fields).all(|slot| values.read_field(slot).is_err()));
        let tag = protocol_tag(b"memory.image host rounds");
        let mut transcript = ProverState::<LaneKeccak>::new_with_seed(&tag.into(), &0_u64, [0; 32]);
        transcript.duplex_sponge_state = host.duplex_sponge_state.clone();
        let mut sink = Pairs {
            h: self.h.clone(),
            r: self.r.clone(),
        };
        run_host(
            self.layout.device(),
            &mut transcript,
            &mut values.clone(),
            &mut sink,
        )
        .map_err(|error| ImageError::Host {
            op_index: error.op_index,
            kind: error.kind,
        })
    }

    fn columns(&mut self, factors: &[F128]) -> Result<[F128; LANES], ImageError> {
        let geometry = self.geometry();
        let split = geometry.column_split();
        assert_eq!(
            factors.len(),
            geometry.column_factor_fields(),
            "column factors"
        );
        let mut columns = [F128::zero(); LANES];
        for row in 0..geometry.rows() {
            let weight = split_weight(factors, row, split);
            for (lane, column) in columns.iter_mut().enumerate() {
                if (self.words[4 * row + (lane >> 6)] >> (lane & 63)) & 1 == 1 {
                    *column += weight;
                }
            }
        }
        Ok(columns)
    }
}

/// The CPU backend, except that batch `memory.image` runs through
/// [`prove_image`] with [`HostImage`] as its driver.
struct HostSession<'a> {
    layout: Option<&'a ImageLayout>,
    staged: Option<StagedImage>,
    /// Calls of the image override.
    calls: Cell<usize>,
    /// Device runs, then the prepares of the last one.
    runs: Cell<usize>,
    prepares: Cell<Option<usize>>,
}

impl<'a> HostSession<'a> {
    fn new(shape: &'a Shape, preprocessing: &ProverPreprocessing<WhirBits>) -> Self {
        Self {
            layout: shape.memory_layouts().image.as_ref(),
            staged: StagedImage::new(preprocessing),
            calls: Cell::new(0),
            runs: Cell::new(0),
            prepares: Cell::new(None),
        }
    }
}

impl ProvingBackend for HostSession<'_> {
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

    fn memory_image_stream<S: BitsCommitmentScheme, T: PreparedTranscript, D: DigitWord>(
        &self,
        checked: &CheckedInputs<'_, S>,
        kernels: &mut CpuKernels<'_, D>,
        witness: BinaryWitnessView<'_>,
        channels: (&mut T, &mut WireOutput),
        slots: &RouterSlotsBatchOutput,
        read: &MemoryReadBatchOutput,
    ) -> Result<MemoryImageBatchOutput, BinaryJoltProverError> {
        self.calls.set(self.calls.get() + 1);
        let opened = Cell::new(None);
        let (proved, device) = prove_image(
            self.layout,
            self.staged.as_ref(),
            checked,
            kernels,
            witness,
            channels,
            slots,
            read,
            || Ok(()),
            |layout, staged, offset| Ok(Tracked(HostImage::new(layout, staged, offset), &opened)),
        )?;
        if device {
            self.runs.set(self.runs.get() + 1);
            self.prepares.set(opened.take());
        }
        Ok(proved)
    }
}

/// A [`HostImage`] that leaves its prepare count in `.1` when dropped.
struct Tracked<'a, 'c>(HostImage<'a>, &'c Cell<Option<usize>>);

impl Drop for Tracked<'_, '_> {
    fn drop(&mut self) {
        self.1.set(Some(self.0.prepares));
    }
}

impl ImageDriver for Tracked<'_, '_> {
    fn prepare(&mut self, factors: &[F128]) -> Result<(), ImageError> {
        self.0.prepare(factors)
    }

    fn rounds(
        &mut self,
        start: &EndState,
        values: &Values,
        host: &ProverState<LaneKeccak>,
    ) -> Result<Run, ImageError> {
        self.0.rounds(start, values, host)
    }

    fn columns(&mut self, factors: &[F128]) -> Result<[F128; LANES], ImageError> {
        self.0.columns(factors)
    }
}

fn image_shape(log_image_words: usize) -> Shape {
    let mut shape = Shape::new(LOG_T.into(), 1, Vec::new());
    shape.memory_image(log_image_words).unwrap();
    shape
}

// keep: (d) the host emulation of the image kernels and device schedule proves every committed fixture, including mask 63 under both hash suites, with the CPU's bytes, one prepare and no host squeeze before the device run
#[test]
fn emulated_image_batch_matches_cpu_bytes() {
    for (name, (preprocessing, statement, witness)) in committed_fixtures() {
        let shape = image_shape(log_image_words(&preprocessing));
        let session = HostSession::new(&shape, &preprocessing);
        assert!(session.staged.is_some(), "{name}: staged");
        let cpu = prove(&preprocessing, &statement, &witness, &CpuBackend);
        let device = prove(&preprocessing, &statement, &witness, &session);
        assert_eq!(device, cpu, "{name}");
        assert_eq!(session.runs.get(), 1, "{name}: the image ran on the driver");
        assert_eq!(session.prepares.take(), Some(1), "{name}: prepares");
    }
}

// keep: (a) a public program stages no image and the prover never calls the image override, so RV64I and mask 63 keep the CPU's bytes
#[test]
fn public_program_keeps_the_cpu_batch() {
    for configuration in [Configuration::RV64I, mask_63()] {
        let (preprocessing, statement, witness) = fixture(configuration, ProgramMode::Public);
        assert!(StagedImage::new(&preprocessing).is_none());
        let shape = image_shape(log_image_words(&preprocessing).max(2));
        let session = HostSession::new(&shape, &preprocessing);
        let cpu = prove(&preprocessing, &statement, &witness, &CpuBackend);
        assert_eq!(prove(&preprocessing, &statement, &witness, &session), cpu);
        assert_eq!(session.calls.get(), 0, "{configuration:?}");
        assert_eq!(session.runs.get(), 0, "{configuration:?}");
    }
}

// keep: (e) a layout for another image size, a missing layout, or the image of another program leaves the batch to the CPU before it touches the transcript
#[test]
fn mismatched_layout_or_image_falls_back() {
    let (preprocessing, statement, witness) = fixture(Configuration::RV64I, ProgramMode::Committed);
    let cpu = prove(&preprocessing, &statement, &witness, &CpuBackend);
    let m = log_image_words(&preprocessing);
    let other = image_shape(m + 1);
    let bare = Shape::new(LOG_T.into(), 1, Vec::new());
    let (foreign, ..) = descriptor_fixture(HashSuite::Keccak256);
    let own = image_shape(m);
    let sessions = [
        HostSession::new(&other, &preprocessing),
        HostSession::new(&bare, &preprocessing),
        HostSession {
            staged: StagedImage::new(&foreign),
            ..HostSession::new(&own, &preprocessing)
        },
    ];
    for (index, session) in sessions.iter().enumerate() {
        assert_eq!(
            prove(&preprocessing, &statement, &witness, session),
            cpu,
            "case {index}"
        );
        assert_eq!(session.calls.get(), 1, "case {index}");
        assert_eq!(session.runs.get(), 0, "case {index}");
    }
}

// keep: (a) the extracted schedule splits into one device schedule (the computed claim absorb, the coefficient squeeze and m rounds, with only their slots) and the 256 column absorbs
#[test]
fn schedule_splits_into_device_schedule_and_columns() {
    for m in [2, 3, 8, 20] {
        let mut shape = Shape::new(LOG_T.into(), 1, Vec::new());
        let layout = ImageLayout::declare(&mut shape, m).unwrap();
        let device = layout.device();
        let ops = device.ops();
        let claim = device.batch_claim().unwrap();
        assert_eq!((claim.inputs.start, claim.coefficients.start), (0, 1));
        assert!(
            matches!(
                ops[..2],
                [Op::Absorb { values, source: FieldSource::Computed, .. }, Op::Squeeze { into }]
                    if values == claim.inputs && into == claim.coefficients
            ),
            "m {m}"
        );
        let count = |pick: fn(&Op) -> bool| ops.iter().filter(|op| pick(op)).count();
        assert_eq!(count(|op| matches!(op, Op::AbsorbRound { .. })), m, "m {m}");
        assert_eq!(count(|op| matches!(op, Op::Squeeze { .. })), 1 + m, "m {m}");
        assert_eq!(count(|op| matches!(op, Op::Absorb { .. })), 1, "m {m}");
        assert!(matches!(ops.last(), Some(Op::Squeeze { .. })), "m {m}");
        // The claim, the coefficient and one challenge per round.
        assert_eq!(device.slot_counts().0 as usize, 2 + m, "m {m}");
        assert_eq!(layout.geometry().log_words(), m);
    }
}

/// Requires `left` and `right` to plan the same arena bytes and table placements.
fn same_plan(left: &Shape, right: &Shape) {
    let (left, right) = (fits(left).unwrap(), fits(right).unwrap());
    assert_eq!(left.bytes(), right.bytes(), "arena bytes");
    assert_eq!(left.tables, right.tables, "placements");
}

// keep: (e) a shape declares memory.image once; a second declaration is refused and leaves the layout and plan unchanged
#[test]
fn repeated_image_declaration_is_refused() {
    let mut shape = image_shape(10);
    let bytes = shape.memory_image_bytes();
    assert!(bytes.is_some_and(|bytes| bytes > 0));
    assert!(matches!(
        shape.memory_image(12),
        Err(ScheduleError::Declared("memory.image"))
    ));
    assert_eq!(shape.memory_image_bytes(), bytes);
    same_plan(&shape, &image_shape(10));
}

// keep: (e) an image size outside 2..=26 is refused without tables, so the shape plans as if it never ran and can declare again
#[test]
fn refused_image_declaration_leaves_the_plan() {
    let bare = || Shape::new(LOG_T.into(), 1, Vec::new());
    for m in [0, 1, 27] {
        let mut shape = bare();
        assert!(shape.memory_image(m).is_err(), "m {m}");
        assert!(shape.memory_image_bytes().is_none());
        same_plan(&shape, &bare());
        shape.memory_image(4).unwrap();
        same_plan(&shape, &image_shape(4));
    }
}

// keep: (a) at log T 26, the RV64I and mask-63 one-sheet shapes with the commit, outer tables and the largest admitted image fit the 31 GiB arena
#[test]
fn image_tables_fit_at_log_t_26() {
    let log_t = 26_u32;
    for (name, domains) in [("rv64i", Vec::new()), ("mask 63", vec![log_t - 2])] {
        let commit = CheckedCommitShape::trace(
            BitsGeometry {
                log_rows: log_t as usize,
            },
            ParameterSet::trace(1).unwrap(),
            TraceOpening::Public,
        )
        .unwrap();
        let mut shape = Shape::new(log_t, 1, domains);
        shape.commit(&commit).unwrap();
        shape.outer(1 << (log_t - 12)).unwrap();
        let before = fits(&shape).unwrap().bytes();
        // The benchmark rows admit a 2^22-word image.
        shape.memory_image(22).unwrap();
        let image = shape.memory_image_bytes().unwrap();
        let plan = fits(&shape).unwrap();
        assert!(plan.bytes() <= DEVICE_BYTES, "{name}: {}", plan.bytes());
        assert!(
            plan.bytes() <= before + image,
            "{name}: the image tables overlap"
        );
    }
}

/// The CUDA session tests: a session shape with the commit, the outer tables
/// and the program's image layout.
#[cfg(feature = "cuda")]
mod device;

// keep: (a) native memory declarations admit the reference T26 shapes within the arena cap
#[test]
fn native_memory_layouts_fit_t26() {
    for (configuration, families) in [(Configuration::RV64I, vec![]), (mask_63(), vec![24])] {
        let layout = Layout::new_with_configuration(16, 25, 0, configuration).unwrap();
        let mut shape = Shape::new(26, 1, families);
        shape.memory_read(&layout).unwrap();
        shape.memory_value(&layout).unwrap();
        shape.memory_bytecode(layout.log_K_bytecode()).unwrap();
        shape.memory_image(22).unwrap();
        let bytes = fits(&shape).unwrap().bytes();
        assert!(
            bytes <= DEVICE_BYTES,
            "{configuration:?} memory arena: {bytes} bytes"
        );
    }
}

// keep: (b) the native device schedule absorbs the verifier's terminal cells exactly once
#[test]
fn memory_value_terminal_matches_verifier_order() {
    let wire = ValEvaluationValues {
        rd_wa: F128::from_raw(2),
        store: F128::from_raw(3),
        inc: F128::from_raw(5),
        ram_ra: F128::from_raw(7),
        pair: None,
        ports: Default::default(),
    };
    let native_values = wire.expand().native_values();
    for configuration in [Configuration::RV64I, Configuration::RV64I.with(Addon::M)] {
        let layout =
            Layout::new_with_configuration(3, configuration.min_log_ram(), 0, configuration)
                .unwrap();
        let mut shape = Shape::new(u32::from(LOG_T), 1, Vec::new());
        let value = ValueLayout::declare(&mut shape, &layout).unwrap();
        let absorbed: usize = value
            .device_schedule()
            .ops()
            .iter()
            .filter_map(|op| match op {
                Op::Absorb {
                    values,
                    source: FieldSource::Computed,
                    ..
                } => Some(values.len as usize),
                _ => None,
            })
            .sum();
        assert_eq!(absorbed, native_values.len(), "{configuration:?}");
        assert_eq!(value.wire_values(&native_values), Some(wire.clone()));
    }
}

// keep: (b) bytecode receipt verification initializes its replay tag and copies the live sponge
#[test]
fn memory_bytecode_replay_initializes_on_host() {
    let transcript = ProverState::<LaneKeccak>::new_with_seed(&[1; 32].into(), &2_u64, [3; 32]);
    let verifier = replay_verifier(&transcript);
    assert_eq!(
        EndState::capture(&verifier).unwrap(),
        EndState::capture(&transcript).unwrap()
    );
}

// keep: (b) a strict proof must never reconstruct and upload missing memory columns
#[cfg(not(feature = "cuda"))]
#[test]
fn strict_memory_refuses_missing_expansion() {
    use binary_jolt_prover::plane::WitnessTraceRef;
    use binary_jolt_prover::state::BinaryProofState;

    use crate::backend::outer::tests::rv64i_shape;
    use crate::{CapabilityMiss, CudaBackend};

    let program = Program::CountingLoop;
    let (statement, prep, witness, _) = program_words_fixture_with_facts(
        program,
        8,
        program.words(),
        3,
        ProgramMode::Committed,
        Configuration::RV64I,
    );
    let checked = CheckedInputs::of_statement(
        prep.verifier(),
        &statement,
        witness.trace_exponent().unwrap(),
        witness.layout().log_K_ram() as u8,
        witness.final_pc(),
    )
    .unwrap();
    let WitnessTraceRef::Narrow(trace) = witness.trace() else {
        unreachable!("fixture digits fit in a word");
    };
    let cpu = BinaryJoltBackend::optimized();
    let kernels = CpuKernels::with_plane(
        &cpu,
        Box::new(trace.plane_view()),
        BinaryProofState::for_witness(trace).unwrap(),
    );
    let shape = rv64i_shape(&prep, &checked);
    let backend = CudaBackend::emulated(&shape).unwrap();
    let session = backend.session(&shape).unwrap();
    let source = &shape.memory_layouts().value.as_ref().unwrap().source;
    assert!(matches!(
        source.prepare(&session, &kernels, trace.plane_view(), &[F128::zero(); 6], None),
        Err(BinaryJoltProverError::Device(error))
            if error.downcast_ref() == Some(&CapabilityMiss::Stage { stage: "memory.source" })
    ));
}

// keep: (b) a replacement expansion cannot serve a different proof, even of the same witness
#[cfg(not(feature = "cuda"))]
#[test]
fn resident_memory_inputs_reject_a_replaced_expansion() {
    use binary_jolt_prover::plane::WitnessTraceRef;
    use binary_jolt_prover::state::BinaryProofState;

    use crate::backend::CudaBackend;
    use crate::device::whir::FoldedWhirError;
    use crate::device::ExpandCapacity;

    let (_, _, witness) = fixture(Configuration::RV64I, ProgramMode::Committed);
    let proof_scope = || match witness.trace() {
        WitnessTraceRef::Narrow(trace) => {
            BinaryProofState::for_witness(trace).unwrap().proof_scope()
        }
        WitnessTraceRef::Wide(trace) => BinaryProofState::for_witness(trace).unwrap().proof_scope(),
    };
    let (first, second) = (proof_scope(), proof_scope());
    let mut shape = Shape::new(LOG_T.into(), 1, Vec::new());
    shape
        .expand(ExpandCapacity::for_trace(
            LOG_T.into(),
            false,
            witness.bytecode().rows().len(),
        ))
        .unwrap();
    let backend = CudaBackend::emulated(&shape).unwrap();
    let session = backend.session(&shape).unwrap();
    let publish = |scope| {
        let mut slot = session.expanded.lock().unwrap();
        drop(slot.take());
        let trace = shape
            .expand_layout()
            .unwrap()
            .lease(session.context())
            .unwrap();
        *slot = Some(trace.bind_proof(scope));
    };
    let cycles = |scope| {
        session.with_proof_expansion(scope, |trace| Ok(trace.map(|trace| trace.index().len())))
    };
    publish(first);
    assert_eq!(cycles(first).unwrap(), Some(witness.cycle_count()));
    publish(second);
    assert!(matches!(
        cycles(first),
        Err(BinaryJoltProverError::Device(error))
            if error.downcast_ref() == Some(&FoldedWhirError::Binding)
    ));
    assert_eq!(cycles(second).unwrap(), Some(witness.cycle_count()));
}

// keep: (d) resident memory and hosted RecordCheck preserve proof bytes and select the declared routes
#[cfg(feature = "cuda")]
#[test]
#[ignore = "requires an NVIDIA CUDA device"]
fn native_memory_batches_match_cpu_bytes() {
    use binary_jolt_arith::integer::MOpcode;

    use self::device::Probe;
    use super::MemoryWork;
    use crate::backend::CudaBackend;
    use crate::device::ExpandCapacity;

    // The pinned expansion upload must fit a checkpoint and the static table.
    let log_t = 8_u8;
    let rv64im = Configuration::RV64I.with(Addon::M);
    for (program, configuration, declare_records) in [
        (Program::CountingLoop, Configuration::RV64I, false),
        (Program::ByteCopy, Configuration::RV64I, false),
        (Program::CountingLoop, rv64im, false),
        (Program::CountingLoop, rv64im, true),
    ] {
        let bytecode_on_gpu = !configuration.m() || declare_records;
        let mut words = program.words();
        if configuration.m() {
            let halt = words.pop().unwrap();
            // Two mul x5, x3, x3 instructions give RecordCheck a nonzero round count.
            words.extend([0x0231_82b3, 0x0231_82b3, halt]);
        }
        let (statement, preprocessing, witness, _) = program_words_fixture_with_facts(
            program,
            log_t,
            words,
            3,
            ProgramMode::Committed,
            configuration,
        );
        if configuration.m() {
            assert_eq!(
                witness.integer_records().unwrap().counts()[MOpcode::MUL as usize],
                2
            );
        }
        let probe = Probe::default();
        let cpu = prove(&preprocessing, &statement, &witness, &probe);
        let mut shape = Shape::new(
            u32::from(log_t),
            (probe.committed_rows() >> log_t) as u32,
            Vec::new(),
        );
        shape.outer(1 << log_t).unwrap();
        shape
            .expand(ExpandCapacity::for_trace(
                u32::from(log_t),
                false,
                witness.bytecode().rows().len(),
            ))
            .unwrap();
        shape.memory_read(witness.layout()).unwrap();
        shape.memory_value(witness.layout()).unwrap();
        shape
            .memory_bytecode(witness.layout().log_K_bytecode())
            .unwrap();
        shape.memory_image(log_image_words(&preprocessing)).unwrap();
        if declare_records {
            let counts = witness
                .integer_records()
                .unwrap()
                .counts()
                .map(|count| count as u64);
            let checked = CheckedInputs::of_statement(
                preprocessing.verifier(),
                &statement,
                witness.trace_exponent().unwrap(),
                witness.layout().log_K_ram() as u8,
                witness.final_pc(),
            )
            .unwrap()
            .with_integer_counts(&counts)
            .unwrap();
            let placement = checked.families().integer_placement().unwrap();
            assert_eq!(placement.log_records(), Some(1));
            shape.records(placement).unwrap();
        }
        let backend = CudaBackend::new(0, &shape).unwrap();
        let session = backend.session(&shape).unwrap();
        assert!(session.stage_image(&preprocessing));
        assert_eq!(
            prove(&preprocessing, &statement, &witness, &session),
            cpu,
            "{configuration:?}: proof bytes"
        );
        assert_eq!(session.expansions(), 1, "{configuration:?}");
        assert_eq!(session.resident_outer_runs(), 1, "{configuration:?}");
        assert_eq!(
            session.memory_fallbacks(),
            MemoryWork {
                bytecode: usize::from(!bytecode_on_gpu),
                ..MemoryWork::default()
            },
            "{configuration:?}: CPU calls"
        );
        assert_eq!(
            session.memory_work(),
            MemoryWork {
                read: 1,
                image: 1,
                value: 1,
                bytecode: usize::from(bytecode_on_gpu),
            },
            "{configuration:?}: CUDA calls"
        );
        let launches = session.memory_telemetry();
        assert!(
            launches.read.launches > 0,
            "{configuration:?}: read launches"
        );
        assert!(
            launches.image.launches > 0,
            "{configuration:?}: image launches"
        );
        assert!(
            launches.value.launches > 0,
            "{configuration:?}: value launches"
        );
        assert_eq!(
            launches.bytecode.launches > 0,
            bytecode_on_gpu,
            "{configuration:?}: bytecode launches"
        );
    }
}

mod hosted_bytecode;
