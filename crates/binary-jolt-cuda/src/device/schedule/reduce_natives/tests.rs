#![expect(clippy::unwrap_used, reason = "fixture failures fail the test")]

use std::cell::{Cell, RefCell};

use super::*;
use crate::device::schedule::compile::Step as Lowered;
use binary_jolt_arith::{Addon, Configuration};
use binary_jolt_prover::backend::BinaryJoltBackend;
use binary_jolt_prover::commitment::BitsCommitmentProver;
use binary_jolt_prover::error::BinaryJoltProverError;
use binary_jolt_prover::optimized::source::SourcePreparation;
use binary_jolt_prover::plane::{BinaryJoltWitness, DigitWord};
use binary_jolt_prover::prover::backend::{
    BatchProof, BitsColumns, ReduceCyclesBatchOutput, ReduceCyclesInputs, TensorClaim,
};
use binary_jolt_prover::prover::{
    prove_admitted_in, CpuBackend, CpuKernels, ProverPreprocessing, ProvingBackend,
};
use binary_jolt_prover::recorder::ClaimRecorder;
use binary_jolt_prover::test_programs::{program_words_fixture_with_facts, Program};
use binary_jolt_transcript::schedule::{
    extract, replay_stream, run_host, Channel, ClaimChannels, Error, OpSink, Output as Wire,
    ProducerInputs, RoundMessage, Run, Values,
};
use binary_jolt_transcript::LaneKeccak;
use binary_jolt_verifier::admission::{descriptor::rows, Admission, DescriptorPolicy};
use binary_jolt_verifier::commitment::BitsCommitmentScheme;
use binary_jolt_verifier::error::BinaryJoltVerifierError;
use binary_jolt_verifier::hash_suite::HashSuite;
use binary_jolt_verifier::program::{Isa, MachineConfig, ProgramMode};
use binary_jolt_verifier::public::routes::SHORT_VARIABLES;
use binary_jolt_verifier::stages::reduce::cycles::verify::from_upstream;
use binary_jolt_verifier::stages::reduce::cycles::{
    BytecodeReadCycleInputClaims, ChunkMirrorInputClaims, RamRaProductInputClaims,
    ReduceCyclesBatchChallenges, ReduceCyclesBatchInputClaims, ReduceCyclesBatchSumchecks,
};
use binary_jolt_verifier::statement::{CheckedInputs, Statement};
use binary_jolt_verifier::transcript::PreparedTranscript;
use binary_jolt_verifier::verifier::{
    verify as verify_proof, ByteAdmission, Single, VerifyRequest,
};
use binary_jolt_verifier::whir::params::ParameterSet;
use binary_jolt_verifier::whir::WhirBits;
use jolt_field::{One, Zero};
use jolt_poly::CompressedPoly;
use jolt_sumcheck::{ClearSumcheckRecorder, CompressedSumcheckProof, SumcheckRecorder};
use jolt_transcript::{protocol_tag, ProverState, TAG_BYTES};
use parity::Proved;

type Batch = ReduceCyclesBatchSumchecks<F128>;
type Challenges = ReduceCyclesBatchChallenges<F128>;
type Claims = ReduceCyclesBatchInputClaims<F128>;

const TAG: [u8; TAG_BYTES] = protocol_tag(b"folded reduce natives");
const BASE: usize = 1 << 20;

fn tape() -> ProverState<LaneKeccak> {
    ProverState::new_with_seed(&TAG.into(), &7u64, [0; 32])
}

fn field(seed: u64) -> F128 {
    let mix = |x: u64| x.wrapping_mul(0x9E37_79B9_7F4A_7C15).rotate_left(29) ^ x;
    F128::from_raw(u128::from(mix(seed)) << 64 | u128::from(mix(!seed)))
}

/// The native batch's schedule as `recorder` records it, with private input
/// claims and public columns.
fn recorded(
    recorder: impl SumcheckRecorder<F128>,
    batch: &Batch,
    challenges: &Challenges,
    claims: &Claims,
) -> Schedule {
    let channels = ClaimChannels {
        inputs: Channel::Private,
        outputs: Channel::Public,
    };
    let degrees = batch.degree_schedule().unwrap();
    extract(
        recorder,
        channels,
        &degrees,
        &[F128::one(); SHEET_COLUMNS],
        |rec, tape| {
            batch
                .begin_batch(claims, challenges, rec, tape)
                .map(|(head, _)| head)
        },
    )
    .unwrap()
}

/// The production schedule: the prover's `ClaimRecorder` absorbs each of the
/// 256 columns alone, as the verifier does.
fn schedule(batch: &Batch, challenges: &Challenges, claims: &Claims) -> Schedule {
    recorded(ClaimRecorder::default(), batch, challenges, claims)
}

/// The canonical schedule over `layout`, each column absorbed alone.
fn canonical(layout: &NativesLayout) -> Schedule {
    batch_schedule(layout, 1).unwrap()
}

/// A schedule of `ops` with `counts` slots and `claim`, if the generic
/// builder admits it.
fn rebuild(
    ops: &[Op],
    (values, digests, nonces): (u32, u32, u32),
    claim: Option<BatchClaim>,
) -> Result<Schedule, Error> {
    let mut builder = Schedule::builder(values, digests, nonces);
    for &op in ops {
        builder.push(op)?;
    }
    builder.build(claim)
}

/// The schedule's values: each member's input claim.
fn values(schedule: &Schedule, claims: [F128; MEMBERS]) -> Values {
    let mut fields = vec![None; schedule.slot_counts().0 as usize];
    let inputs = schedule.batch_claim().unwrap().inputs;
    assert_eq!(inputs.len as usize, MEMBERS);
    for (k, claim) in claims.into_iter().enumerate() {
        fields[inputs.start as usize + k] = Some(claim);
    }
    let mut values = Values::new(fields, Vec::new());
    values.mark_derived(inputs).unwrap();
    values
}

fn natives<'a>(
    batch: &'a Batch,
    claims: &'a Claims,
    challenges: &'a Challenges,
) -> NativesInputs<'a> {
    NativesInputs {
        bytecode: &batch.bytecode_read_cycle,
        ram: &batch.ram_ra_product,
        ram_challenges: &challenges.ram_ra_product,
        bits: &batch.bits_reduction,
        bits_claims: &claims.bits_reduction,
        bits_challenges: &challenges.bits_reduction,
        mirror: &batch.chunk_mirror,
        mirror_challenges: &challenges.chunk_mirror,
    }
}

/// Random relations at `log_t` over `layout`, with the increment link and a
/// bridge, their challenges from [`tape`], and random rows: the chunk values
/// are affine in the indicators, so any bits are a valid sheet.
pub(super) struct Synthetic {
    pub(super) layout: Layout,
    batch: Batch,
    claims: Claims,
    challenges: Challenges,
    pub(super) rows: Vec<BitsRow>,
}

impl Synthetic {
    pub(super) fn new(log_t: usize, (log_bytecode, log_ram): (usize, usize), seed: u64) -> Self {
        let layout = Layout::new(log_bytecode, log_ram, 0).unwrap();
        Self::with_layout(log_t, layout, seed, false)
    }

    fn with_layout(log_t: usize, layout: Layout, seed: u64, singular: bool) -> Self {
        let rows = (0..1u64 << log_t)
            .map(|t| [0, 1, 2, 3].map(|k| field(seed << 40 | t << 2 | k).to_raw() as u64))
            .collect();
        Self::relations(layout, rows, seed, singular)
    }

    fn exempt(log_t: usize) -> impl Iterator<Item = Self> {
        [
            ([1, 2], [2, 2], false),
            ([2, 2], [2, 1], false),
            ([1, 2], [2, 1], false),
            ([1, 2], [2, 1], true),
        ]
        .into_iter()
        .map(move |(bc, ram, singular)| {
            let layout = Layout::from_admitted_widths(
                bc.iter().copied().map(usize::from).sum(),
                ram.iter().copied().map(usize::from).sum(),
                0,
                Configuration::RV64I,
                &bc,
                &ram,
            )
            .unwrap();
            Self::with_layout(log_t, layout, 23, singular)
        })
    }

    pub(super) fn from_rows(layout: Layout, rows: Vec<BitsRow>, seed: u64) -> Self {
        Self::relations(layout, rows, seed, false)
    }

    fn relations(layout: Layout, rows: Vec<BitsRow>, seed: u64, singular: bool) -> Self {
        assert!(rows.len().is_power_of_two());
        let log_t = rows.len().trailing_zeros() as usize;
        let point = |len: usize, tag: u64| -> Vec<F128> {
            (0..len as u64)
                .map(|k| field(seed << 40 | tag << 32 | k))
                .collect()
        };
        let (r_3, r_4, r_5) = (point(log_t, 3), point(log_t, 4), point(log_t, 5));
        let mut a_bc = point(layout.log_K_bytecode(), 6);
        let mut a_ram = point(layout.log_K_ram(), 7);
        if singular {
            a_bc.fill(F128::one());
            a_ram.fill(F128::one());
        }
        let x = point(SHORT_VARIABLES, 8);
        let h = [0, 1, 2, 3, 4].map(|k| point(5, 9)[k]);
        let bits = BitsReduction::new(&layout, r_3.clone(), r_5.clone(), x.clone()).unwrap();
        let bridge = point(16, 10)
            .into_iter()
            .enumerate()
            .map(|(word, weight)| (16 * word, weight))
            .collect();
        let batch = Batch {
            bytecode_read_cycle: BytecodeReadCycle::new(
                &layout,
                h,
                a_bc.clone(),
                r_3.clone(),
                r_4.clone(),
                r_5.clone(),
            )
            .unwrap(),
            ram_ra_product: RamRaProduct::new(&layout, a_ram.clone(), r_4, r_5).unwrap(),
            bits_reduction: bits.with_inc_link().with_bridge(bridge),
            chunk_mirror: ChunkMirror::new(&layout, &a_bc, &a_ram, &x, r_3).unwrap(),
        };
        let mut challenges = batch.draw_challenges(&mut tape()).unwrap();
        if singular {
            challenges.chunk_mirror.mu.fill(F128::zero());
        }
        let claims = Claims {
            bytecode_read_cycle: BytecodeReadCycleInputClaims {
                address_claim: F128::zero(),
            },
            ram_ra_product: RamRaProductInputClaims {
                ram_ra_read: F128::zero(),
                ram_ra_val: F128::zero(),
            },
            bits_reduction: BitsReductionInputClaims {
                inc_link: Some(point(2, 11)[0]),
                bridge: Some(point(2, 11)[1]),
                ..Default::default()
            },
            chunk_mirror: ChunkMirrorInputClaims::default(),
        };
        Self {
            layout,
            batch,
            claims,
            challenges,
            rows,
        }
    }

    pub(super) fn inputs(&self) -> NativesInputs<'_> {
        natives(&self.batch, &self.claims, &self.challenges)
    }

    fn schedule(&self) -> Schedule {
        schedule(&self.batch, &self.challenges, &self.claims)
    }
}

/// Device memory as one host arena at fake addresses. Every access must fall
/// inside the table its address starts in.
#[derive(Default)]
pub(in crate::device::schedule) struct Arena {
    fields: RefCell<Vec<F128>>,
    tables: RefCell<Vec<Region>>,
}

impl Arena {
    pub(in crate::device::schedule) fn alloc(&self, values: &[F128]) -> Region {
        let mut fields = self.fields.borrow_mut();
        let region = Region {
            address: BASE + fields.len() * size_of::<F128>(),
            fields: values.len(),
            read_only: false,
        };
        fields.extend_from_slice(values);
        if values.is_empty() {
            fields.push(F128::default());
        }
        self.tables.borrow_mut().push(region);
        region
    }

    pub(in crate::device::schedule) fn zeros(&self, fields: usize) -> Region {
        self.alloc(&vec![F128::default(); fields])
    }

    pub(in crate::device::schedule) fn region(&self, at: *const c_void) -> Region {
        *self
            .tables
            .borrow()
            .iter()
            .find(|r| r.address == at.addr())
            .unwrap()
    }

    /// The arena index of field `index` of the table at `at`.
    fn locate(&self, at: *const c_void, index: usize) -> usize {
        let address = at.addr();
        let tables = self.tables.borrow();
        let table = tables
            .iter()
            .find(|t| (t.address..t.address + t.fields * size_of::<F128>()).contains(&address))
            .unwrap();
        let first = (address - table.address) / size_of::<F128>();
        assert!(first + index < table.fields, "field {index} past its table");
        (address - BASE) / size_of::<F128>() + index
    }

    pub(in crate::device::schedule) fn read_out(&self, region: Region, len: usize) -> Vec<F128> {
        assert!(len <= region.fields);
        let start = (region.address - BASE) / size_of::<F128>();
        self.fields.borrow()[start..start + len].to_vec()
    }

    pub(in crate::device::schedule) fn write_out(&self, region: Region, values: &[F128]) {
        assert!(values.len() <= region.fields && !region.read_only);
        let start = (region.address - BASE) / size_of::<F128>();
        self.fields.borrow_mut()[start..start + values.len()].copy_from_slice(values);
    }
}

impl Memory for Arena {
    fn read(&self, at: *const c_void, index: usize) -> F128 {
        self.fields.borrow()[self.locate(at, index)]
    }

    fn write(&self, at: *const c_void, index: usize, value: F128) {
        let index = self.locate(at, index);
        self.fields.borrow_mut()[index] = value;
    }
}

/// The address of field `index` of `region`.
fn at(region: Region, index: usize) -> *const c_void {
    ptr::without_provenance(region.address + index * size_of::<F128>())
}

/// A schedule step with draw `k` at field `k` of `draws`, the first `drawn`
/// set, leasing every table but `omitted`.
#[derive(Clone, Copy)]
struct Step {
    index: usize,
    op: Op,
    draws: Region,
    drawn: usize,
    out: Region,
    omitted: Option<Region>,
}

impl Slots<Region> for Step {
    fn index(&self) -> usize {
        self.index
    }

    fn op(&self) -> Op {
        self.op
    }

    fn draw(&self, draw: usize) -> Result<*const c_void, Failure> {
        (draw < self.drawn)
            .then(|| at(self.draws, draw))
            .ok_or(Failure::UnsetValue)
    }

    fn input(&self, table: Region) -> Result<*const c_void, Failure> {
        (self.omitted != Some(table))
            .then(|| at(table, 0))
            .ok_or(Failure::Sink)
    }

    fn destination(&self) -> (*mut c_void, Handle) {
        (at(self.out, 0).cast_mut(), ptr::null_mut())
    }
}

/// The tables of a run on `arena`: rows, constants, both banks and scratch.
pub(super) fn tables(
    arena: &Arena,
    layout: &NativesLayout,
    constants: &[F128],
    rows: &[BitsRow],
) -> NativesRegions {
    tables_with_rows(arena, layout, constants, arena.alloc(&row_fields(rows)))
}

fn tables_with_rows(
    arena: &Arena,
    layout: &NativesLayout,
    constants: &[F128],
    rows: Region,
) -> NativesRegions {
    let [a, b] = layout.bank_fields();
    NativesRegions {
        rows,
        consts: arena.alloc(constants),
        a: arena.zeros(a),
        b: arena.zeros(b),
        scratch: arena.zeros(layout.scratch_fields()),
    }
}

/// The folded producer on the fake driver: each step writes the squeezed
/// draws, enqueues its launches through the core and reads the destination.
struct Folded<'a> {
    arena: &'a Arena,
    emulator: Emulator<'a, Arena>,
    core: NativesCore<'a, Region>,
    plan: &'a NativesPlan,
    draws: Region,
    out: Region,
    outputs: Vec<F128>,
}

impl<'a> Folded<'a> {
    fn new(arena: &'a Arena, core: NativesCore<'a, Region>, plan: &'a NativesPlan) -> Self {
        Self {
            arena,
            emulator: Emulator::new(arena),
            core,
            plan,
            draws: arena.zeros(MEMBERS + MAX_ROUNDS),
            out: arena.zeros(SHEET_COLUMNS),
            outputs: Vec::new(),
        }
    }

    fn step(&self, index: usize, drawn: usize) -> Step {
        Step {
            index,
            op: self.plan.lowered().ops()[index],
            draws: self.draws,
            drawn,
            out: self.out,
            omitted: None,
        }
    }

    fn run(&self, index: usize, squeezed: &[F128], len: usize) -> Result<Vec<F128>, Failure> {
        for (k, &value) in squeezed.iter().enumerate() {
            self.arena.write(at(self.draws, 0), k, value);
        }
        let (status, _) = self
            .core
            .enqueue(&self.step(index, squeezed.len()), &self.emulator)?;
        (status == SUCCESS).then_some(()).ok_or(Failure::Sink)?;
        Ok(self.arena.read_out(self.out, len))
    }
}

impl OpSink for Folded<'_> {
    fn round_message(
        &mut self,
        round: u32,
        inputs: ProducerInputs<'_>,
    ) -> Result<RoundMessage, Failure> {
        let (index, degree) = (self.plan.steps().iter())
            .find_map(|planned| match planned.step {
                NativesStep::Round { round: k, degree } if k == round as usize => {
                    Some((planned.index, degree))
                }
                _ => None,
            })
            .ok_or(Failure::Sink)?;
        let reply = self.run(index, inputs.recorded.squeezed, degree + 1)?;
        Ok(RoundMessage {
            compressed: reply[..degree].to_vec(),
            omitted: reply[degree],
        })
    }

    fn computed_field(&mut self, slot: u32, inputs: ProducerInputs<'_>) -> Result<F128, Failure> {
        let (index, offset, len) = (self.plan.steps().iter())
            .find_map(|planned| match planned.step {
                NativesStep::Terminal {
                    slot: start, len, ..
                } => {
                    let offset = slot.checked_sub(start).filter(|&k| (k as usize) < len)?;
                    Some((planned.index, offset as usize, len))
                }
                NativesStep::Round { .. } => None,
            })
            .ok_or(Failure::Sink)?;
        if offset == 0 {
            self.outputs = self.run(index, inputs.recorded.squeezed, len)?;
        }
        self.outputs.get(offset).copied().ok_or(Failure::Sink)
    }
}

/// Answers with the folded producer and requires the host model's reply at
/// every op, with both rounds padded to the wire's width.
struct Both<'a>(Folded<'a>, NativesHost);

impl OpSink for Both<'_> {
    fn round_message(
        &mut self,
        round: u32,
        inputs: ProducerInputs<'_>,
    ) -> Result<RoundMessage, Failure> {
        let device = self.0.round_message(round, inputs)?;
        let mut host = self.1.round_message(round, inputs)?;
        host.compressed
            .resize(device.compressed.len(), F128::default());
        assert_eq!(device, host, "round {round}");
        Ok(device)
    }

    fn computed_field(&mut self, slot: u32, inputs: ProducerInputs<'_>) -> Result<F128, Failure> {
        let device = self.0.computed_field(slot, inputs)?;
        assert_eq!(device, self.1.computed_field(slot, inputs)?, "slot {slot}");
        Ok(device)
    }
}

/// The launches of a run at `log_t` with `terminals` computed absorbs.
fn launches(log_t: usize, decoded: usize, terminals: usize) -> Vec<Launch> {
    let mut launches = vec![Launch::Setup];
    for round in 0..log_t {
        if (1..decoded).contains(&round) {
            launches.push(Launch::Decode);
        } else if round < 12 {
            launches.push(Launch::Equality);
        }
        launches.push(Launch::Round);
    }
    launches.extend([Launch::Point, Launch::Columns]);
    launches.extend([Launch::Copy].repeat(terminals));
    launches
}

/// The native relations of one batch.
type Relations<'a> = (&'a Batch, &'a Claims, &'a Challenges);

/// Runs one native batch at `log T` from a transcript and returns its proof and point.
type Runner = fn(
    usize,
    &Layout,
    Relations<'_>,
    &[BitsRow],
    &mut ProverState<LaneKeccak>,
    &mut Wire,
) -> Proved;

/// The batch proof and point of `run`.
fn receipt(run: &Run, log_t: usize) -> Proved {
    let proof = BatchProof {
        rounds: CompressedSumcheckProof {
            round_polynomials: (run.records.rounds.iter())
                .map(|m| CompressedPoly::new(m.compressed.clone()))
                .collect(),
            pow_nonces: run.records.nonces.iter().flatten().copied().collect(),
        },
        values: BitsColumns(run.records.computed.clone()),
    };
    (
        proof,
        run.records.squeezed[MEMBERS..MEMBERS + log_t].to_vec(),
    )
}

/// Runs the plan's coalesced schedule from `transcript` through the fake
/// driver beside the host model, requires the launch log of one run, and
/// replays the receipt on the recorder's schedule from the same sponge.
fn prove_natives(
    log_t: usize,
    layout: &Layout,
    (batch, claims, challenges): Relations<'_>,
    rows: &[BitsRow],
    transcript: &mut ProverState<LaneKeccak>,
    out: &mut Wire,
) -> Proved {
    let schedule = schedule(batch, challenges, claims);
    let layout = NativesLayout::for_arena(layout, log_t).unwrap();
    let plan = NativesPlan::new(&schedule, layout).unwrap();
    let layout = plan.layout();
    let inputs = natives(batch, claims, challenges);
    let host = NativesHost::new(layout, &inputs, rows).unwrap();
    let values = values(&schedule, host.claims());
    let arena = Arena::default();
    let regions = tables(&arena, layout, &constants(layout, &inputs).unwrap(), rows);
    let core = NativesCore::new(&plan, regions).unwrap();
    let mut both = Both(Folded::new(&arena, core, &plan), host);
    let mut recorder = tape();
    recorder.duplex_sponge_state = transcript.duplex_sponge_state.clone();
    let run = run_host(plan.lowered(), transcript, &mut values.clone(), &mut both).unwrap();
    assert_eq!(plan.steps().len(), log_t + 1, "one coalesced absorb");
    assert_eq!(
        both.0.emulator.launches(),
        launches(log_t, layout.decoded_rounds(), 1),
        "log_t {log_t}"
    );
    // Replay fails unless it ends at the coalesced run's end state.
    let wire: Vec<F128> = (run.records.rounds.iter())
        .flat_map(|m| m.compressed.clone())
        .collect();
    let first = (2 * MEMBERS + log_t) as u32;
    let columns = |slot: u32, _: ProducerInputs<'_>| {
        let column = slot.checked_sub(first);
        let value = column.and_then(|k| run.records.computed.get(k as usize));
        value.copied().ok_or(Failure::Sink)
    };
    let _ = replay_stream(
        &schedule,
        &mut recorder,
        &mut values.clone(),
        &run,
        &wire,
        columns,
        out,
    )
    .unwrap();
    receipt(&run, log_t)
}

mod parity;

#[cfg(feature = "cuda")]
mod device {
    use super::parity::{matches_cpu, Proved};
    use super::*;
    use crate::device::schedule::TailMode;
    use crate::device::Device;
    use binary_jolt_transcript::schedule::EndState;

    /// Runs `schedule` over `layout` from `start` on device 0 in one captured launch.
    fn run_on_device(
        schedule: &Schedule,
        layout: &Layout,
        inputs: &NativesInputs<'_>,
        rows: &[BitsRow],
        values: &Values,
        start: &EndState,
    ) -> Run {
        let mut shape = Shape::new(rows.len().trailing_zeros(), 1, Vec::new());
        let declaration =
            NativesDeclaration::new(&mut shape, schedule.clone(), layout, 0..=0).unwrap();
        let device = Device::new(0, &shape).unwrap();
        let ctx = device.begin().unwrap();
        let prepared = declaration.prepare(&ctx, inputs, rows).unwrap();
        assert_eq!(prepared.launches(TailMode::Auto).unwrap(), 1);
        prepared.run(start, values, TailMode::Auto).unwrap()
    }

    /// Runs the native batch on device 0 from `transcript`'s end state, then
    /// replays the receipt into `transcript` with the host model's columns.
    fn prove_on_device(
        log_t: usize,
        layout: &Layout,
        (batch, claims, challenges): Relations<'_>,
        rows: &[BitsRow],
        transcript: &mut ProverState<LaneKeccak>,
        out: &mut Wire,
    ) -> Proved {
        let schedule = schedule(batch, challenges, claims);
        let natives_layout = NativesLayout::new(layout, log_t).unwrap();
        let inputs = natives(batch, claims, challenges);
        let mut host = NativesHost::new(&natives_layout, &inputs, rows).unwrap();
        let values = values(&schedule, host.claims());
        let start = EndState::capture(transcript).unwrap();
        let run = run_on_device(&schedule, layout, &inputs, rows, &values, &start);
        let wire: Vec<F128> = (run.records.rounds.iter())
            .flat_map(|m| m.compressed.clone())
            .collect();
        let columns = |slot: u32, inputs: ProducerInputs<'_>| host.computed_field(slot, inputs);
        let _ = replay_stream(
            &schedule,
            transcript,
            &mut values.clone(),
            &run,
            &wire,
            columns,
            out,
        )
        .unwrap();
        receipt(&run, log_t)
    }

    fn varying_chunks() -> Synthetic {
        // One-bit bytecode chunks need no mirrors, keeping the batch at 32 factors.
        let bytecode = [1; 8];
        let layout =
            Layout::from_admitted_widths(8, 14, 0, Configuration::RV64I, &bytecode, &[2; 7])
                .unwrap();
        let mut fixture = Synthetic::with_layout(10, layout, 19, false);
        // Cover zero through eight varying chunks, with non-unit constant factors.
        let (pairs, _) = fixture.rows.as_chunks_mut::<2>();
        for (degree, rows) in pairs.iter_mut().take(9).enumerate() {
            rows.fill([0; 4]);
            for side in [fixture.layout.bytecode_ra(), fixture.layout.ram_ra()] {
                for (k, chunk) in side.iter().enumerate() {
                    let bit = usize::from(chunk.start());
                    rows[0][bit / 64] |= 1 << (bit % 64);
                    if k >= degree {
                        rows[1][bit / 64] |= 1 << (bit % 64);
                    }
                }
            }
        }
        // A pending line survives three successive quadratic factors.
        pairs[9] = pairs[8];
        let bit = usize::from(fixture.layout.bytecode_ra()[0].start());
        pairs[9][1][bit / 64] |= 1 << (bit % 64);
        fixture
    }

    // keep: (a) on a device, one captured launch runs the batch with the host model's rounds, columns and end state
    #[test]
    #[ignore = "device suite: cargo nextest run --run-ignored only -p binary-jolt-cuda (5090 rental)"]
    fn device_natives_match_the_host_model() {
        let ordinary = [
            (3, (20, 20)),
            (4, (12, 20)),
            (9, (20, 20)),
            (12, (24, 14)),
            (16, (5, 5)),
        ]
        .into_iter()
        .map(|(log_t, sizes)| Synthetic::new(log_t, sizes, 7));
        // The minimum bank B allocation leaves the last two chunks in the raw rows.
        let singles = [1; 8];
        let narrow_layout =
            Layout::from_admitted_widths(8, 8, 0, Configuration::RV64I, &singles, &singles)
                .unwrap();
        let short = Synthetic::with_layout(5, narrow_layout, 29, false);
        let cases = ordinary.chain(Synthetic::exempt(13));
        for synthetic in cases.chain([varying_chunks(), short]) {
            let log_t = synthetic.rows.len().ilog2() as usize;
            let schedule = synthetic.schedule();
            let layout = NativesLayout::new(&synthetic.layout, log_t).unwrap();
            let mut model =
                NativesHost::new(&layout, &synthetic.inputs(), &synthetic.rows).unwrap();
            let values = values(&schedule, model.claims());
            let host = run_host(&schedule, &mut tape(), &mut values.clone(), &mut model).unwrap();
            let start = EndState::capture(&tape()).unwrap();
            let device = run_on_device(
                &schedule,
                &synthetic.layout,
                &synthetic.inputs(),
                &synthetic.rows,
                &values,
                &start,
            );
            assert_eq!(device, host, "log_t {log_t}");
        }
    }

    // keep: (a) borrowing a device table with later sheets uses the caller's lease and replays the same receipt as host upload
    #[test]
    #[ignore = "device suite: cargo nextest run --run-ignored only -p binary-jolt-cuda (5090 rental)"]
    fn device_natives_resident_rows_match_host_upload() {
        for synthetic in
            std::iter::once(Synthetic::new(5, (20, 20), 17)).chain(Synthetic::exempt(13))
        {
            check_device_resident_rows(&synthetic);
        }
    }

    fn check_device_resident_rows(synthetic: &Synthetic) {
        let log_t = synthetic.rows.len().ilog2() as usize;
        let schedule = synthetic.schedule();
        let layout = NativesLayout::new(&synthetic.layout, log_t).unwrap();
        let inputs = synthetic.inputs();
        let host = NativesHost::new(&layout, &inputs, &synthetic.rows).unwrap();
        let values = values(&schedule, host.claims());
        let start = EndState::capture(&tape()).unwrap();
        let uploaded = run_on_device(
            &schedule,
            &synthetic.layout,
            &inputs,
            &synthetic.rows,
            &values,
            &start,
        );
        let mut shape = Shape::new(log_t as u32, 2, Vec::new());
        let mut packed = row_fields(&synthetic.rows);
        packed.resize(4 << log_t, F128::one());
        let rows_id = shape.table(packed.len(), 0..=0).unwrap();
        let declaration = NativesDeclaration::new_with_resident_rows(
            &mut shape,
            schedule,
            &synthetic.layout,
            0..=0,
        )
        .unwrap();
        let device = Device::new(0, &shape).unwrap();
        let ctx = device.begin().unwrap();
        let resident = DeviceTable::from_host(&ctx, rows_id, &packed).unwrap();
        let prepared = declaration
            .prepare_with_resident_rows(&ctx, &inputs, &resident)
            .unwrap();
        assert!(ptr::eq(prepared.rows.table(), &raw const resident));
        assert_eq!(prepared.launches(TailMode::Graph).unwrap(), 1);
        assert_eq!(
            prepared.run(&start, &values, TailMode::Graph).unwrap(),
            uploaded
        );
    }

    // keep: (a) on a device, each configuration's native batch proves through ProofContext with the CPU's bytes
    #[test]
    #[ignore = "device suite: cargo nextest run --run-ignored only -p binary-jolt-cuda (5090 rental)"]
    fn device_natives_prove_with_cpu_bytes() {
        matches_cpu(prove_on_device);
    }
}
