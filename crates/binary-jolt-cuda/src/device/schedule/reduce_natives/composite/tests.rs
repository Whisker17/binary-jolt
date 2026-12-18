#![expect(clippy::unwrap_used, reason = "fixture failures fail the test")]

use std::ptr;
use std::rc::Rc;

#[cfg(not(feature = "cuda"))]
use binary_jolt_arith::BitsRow;
use binary_jolt_prover::recorder::ClaimRecorder;
use binary_jolt_prover::stages::hosted::{HostedProver, HostedRecorder};
use binary_jolt_transcript::schedule::{
    extract, run_host, BatchClaim, Channel, ClaimChannels, OpSink, ProducerInputs, Recorded,
    RoundMessage, ValueRange,
};
use binary_jolt_transcript::sumcheck::BinaryDegreeSchedule;
use binary_jolt_transcript::LaneKeccak;
use binary_jolt_verifier::public::routes::SHORT_VARIABLES;
use binary_jolt_verifier::stages::hosted::HostSchedule;
use jolt_poly::{CompressedPoly, UnivariatePoly};
use jolt_sumcheck::{
    BatchMember, BatchPrelude, CompressedSumcheckProof, DegreeSchedule, SumcheckRecorder,
};
use jolt_transcript::{protocol_tag, FieldTranscript, ProverState};

use super::super::tests::{Arena, Synthetic};
use super::super::{
    batch_schedule, BitsReduction, BytecodeReadCycle, ChunkMirror, Emulator, Memory, NativesHost,
    RamRaProduct,
};
use super::*;
use crate::device::schedule::hosted_records::tests as record_tests;
use crate::device::schedule::reduce_family::{row_fields, tests as family_tests, FamilyProgram};

const LOG_T: usize = 8;
const INDICATORS: usize = 11;
const ZERO: F128 = F128::from_raw(0);

fn tape() -> ProverState<LaneKeccak> {
    ProverState::new_with_seed(
        &protocol_tag(b"composite reduce cycles").into(),
        &7u64,
        [0; 32],
    )
}

struct Fixture {
    native: Synthetic,
    layout: NativesLayout,
    family: family_tests::Case,
    family_program: FamilyProgram,
    inputs: Vec<F128>,
    members: CompositeMembers,
    record_rounds: Vec<usize>,
    schedule: Schedule,
    values: Values,
}

impl Fixture {
    fn new(family_rounds: usize, record_rounds: &[usize]) -> Self {
        let (layout, family) = family_tests::placement(family_rounds, 1, 7);
        let mut rows = family.rows.clone();
        rows.resize(1 << LOG_T, [0; 4]);
        let native = Synthetic::from_rows(layout, rows, 75);
        let layout = NativesLayout::new(&native.layout, LOG_T).unwrap();
        let native_host = NativesHost::new(&layout, &native.inputs(), &native.rows).unwrap();
        let family_program = family_tests::program(&family);
        let family_prover = family_tests::prover(&family);
        let hosted = records(record_rounds).collect::<Vec<_>>();
        let hosted_degrees = std::iter::once(family_prover.degrees())
            .chain(hosted.iter().map(HostedProver::degrees))
            .collect::<Vec<_>>();
        let degrees = HostSchedule::new(&[(layout.degree(), 2); LOG_T], &hosted_degrees)
            .unwrap()
            .into_schedule();
        let inputs = native_host
            .claims()
            .into_iter()
            .chain(std::iter::once(family_prover.input_claim()))
            .chain(hosted.iter().map(HostedProver::input_claim))
            .collect::<Vec<_>>();
        let outputs = SHEET_COLUMNS
            + record_rounds
                .iter()
                .enumerate()
                .map(|(i, _)| indicators(i))
                .sum::<usize>();
        let schedule = extract(
            ClaimRecorder::default(),
            ClaimChannels {
                inputs: Channel::Private,
                outputs: Channel::Public,
            },
            &degrees,
            &vec![ZERO; outputs],
            |recorder, transcript| {
                recorder.absorb_input_claims(&inputs, transcript);
                let rounds = [LOG_T; MEMBERS]
                    .into_iter()
                    .chain([family_rounds])
                    .chain(record_rounds.iter().copied());
                let members = inputs
                    .iter()
                    .zip(rounds)
                    .map(|(&claim, rounds)| {
                        let coefficient = recorder.draw_batching_coefficient(transcript).unwrap();
                        batch_member(claim, coefficient, rounds)
                    })
                    .collect();
                BatchPrelude::try_new_scheduled(members, degrees.clone())
            },
        )
        .unwrap();
        let schedule = if !record_rounds.is_empty() {
            relocate(schedule)
        } else {
            schedule
        };
        let claims = schedule.batch_claim().unwrap().inputs;
        let mut slots = vec![None; schedule.slot_counts().0 as usize];
        for (k, &value) in inputs.iter().enumerate() {
            slots[claims.start as usize + k] = Some(value);
        }
        let mut values = Values::new(slots, Vec::new());
        // Native and family inputs are derived. The synthetic record members send theirs.
        values
            .mark_derived(ValueRange {
                start: claims.start,
                len: (MEMBERS + 1) as u32,
            })
            .unwrap();
        Self {
            native,
            layout,
            family,
            family_program,
            members: CompositeMembers {
                natives: std::array::from_fn(|k| k),
                family: Some(CompositeFamily {
                    claim: MEMBERS,
                    rounds: family_rounds,
                }),
                hosted: (MEMBERS + 1..inputs.len()).collect(),
            },
            inputs,
            record_rounds: record_rounds.to_vec(),
            schedule,
            values,
        }
    }

    fn images(&self) -> Vec<RecordImage> {
        records(&self.record_rounds)
            .map(|member| {
                RecordImage::lower(&member.device_spec().unwrap(), member.degrees()).unwrap()
            })
            .collect()
    }

    fn packed_rows(&self) -> Vec<F128> {
        let mut rows = family_tests::packed_rows(&self.family, &self.family_program);
        rows.resize(rows.len().max(self.native.rows.len() * 2), ZERO);
        rows
    }

    fn check_cpu(&self, run: &Run) {
        let mut native =
            NativesHost::new(&self.layout, &self.native.inputs(), &self.native.rows).unwrap();
        let mut hosted: Vec<Box<dyn HostedProver>> =
            vec![Box::new(family_tests::prover(&self.family))];
        hosted.extend(
            records(&self.record_rounds).map(|member| Box::new(member) as Box<dyn HostedProver>),
        );
        let mut recorder = HostedRecorder::new(ClaimRecorder::derived_inputs(), hosted);
        let mut transcript = tape();
        let prefix = (!self.record_rounds.is_empty()).then(|| transcript.challenge().unwrap());
        let claims = native.claims();
        recorder.absorb_input_claims(&claims, &mut transcript);
        let betas = claims.map(|_| recorder.draw_batching_coefficient(&mut transcript).unwrap());
        let prelude = BatchPrelude::try_new_scheduled(
            claims
                .into_iter()
                .zip(betas)
                .map(|(c, b)| batch_member(c, b, LOG_T))
                .collect(),
            DegreeSchedule::binary_uniform(LOG_T, self.layout.degree()),
        )
        .unwrap();
        recorder.schedule(&prelude, &mut transcript).unwrap();
        let mut draws = betas.to_vec();
        for round in 0..LOG_T as u32 {
            let input = self.native_input(&draws, &[]);
            let message = native.round_message(round, input).unwrap();
            let mut coefficients = message.compressed;
            coefficients.insert(1, message.omitted);
            let r = recorder
                .absorb_round(
                    &UnivariatePoly::new(coefficients),
                    self.layout.degree(),
                    &mut transcript,
                )
                .unwrap();
            draws.push(r);
        }
        let mut columns = Vec::new();
        for k in 0..SHEET_COLUMNS as u32 {
            let value = native
                .computed_field(k, self.native_input(&draws, &columns))
                .unwrap();
            columns.push(value);
        }
        let (recorded, outcomes) = recorder
            .finish_hosted(&columns, None, &mut transcript)
            .unwrap();
        let proof = CompressedSumcheckProof {
            round_polynomials: run
                .records
                .rounds
                .iter()
                .map(|m| CompressedPoly::new(m.compressed.clone()))
                .collect(),
            pow_nonces: run.records.nonces.iter().flatten().copied().collect(),
        };
        let round_bytes = |proof: &CompressedSumcheckProof<F128>| {
            proof
                .round_polynomials
                .iter()
                .map(|poly| {
                    poly.coeffs_except_linear_term()
                        .iter()
                        .flat_map(|v| v.to_raw().to_le_bytes())
                        .collect::<Vec<_>>()
                })
                .collect::<Vec<_>>()
        };
        assert_eq!(round_bytes(&proof), round_bytes(&recorded.proof));
        assert_eq!(proof.pow_nonces, recorded.proof.pow_nonces);
        columns.extend(
            outcomes
                .iter()
                .flat_map(|outcome| outcome.output_claims.iter().copied()),
        );
        assert_eq!(run.records.computed, columns);
        assert_eq!(
            run.records.squeezed,
            prefix
                .into_iter()
                .chain(betas)
                .chain(outcomes.iter().map(|outcome| outcome.coefficient))
                .chain(draws[MEMBERS..].iter().copied())
                .collect::<Vec<_>>()
        );
        assert_eq!(run.end_state, EndState::capture(&transcript).unwrap());

        // The linear coefficient is absent from the wire but must reflect the running claim.
        let mut claim: F128 = self
            .inputs
            .iter()
            .zip(&run.records.squeezed[usize::from(prefix.is_some())..])
            .map(|(c, b)| *c * *b)
            .sum();
        for (message, point) in run.records.rounds.iter().zip(&draws[MEMBERS..]) {
            assert_eq!(
                message.omitted,
                claim + message.compressed[1..].iter().sum::<F128>()
            );
            let mut coefficients = message.compressed.clone();
            coefficients.insert(1, message.omitted);
            claim = UnivariatePoly::new(coefficients).evaluate(*point);
        }
    }

    fn native_input<'a>(&'a self, draws: &'a [F128], computed: &'a [F128]) -> ProducerInputs<'a> {
        ProducerInputs {
            values: &self.values,
            recorded: Recorded {
                squeezed: draws,
                computed,
                rounds: &[],
                nonces: &[],
                digests: &[],
                words: &[],
            },
        }
    }
}

fn relocate(schedule: Schedule) -> Schedule {
    let shift = |range: ValueRange| ValueRange {
        start: range.start + 7,
        len: range.len,
    };
    let (fields, digests, nonces) = schedule.slot_counts();
    let mut builder = Schedule::builder(fields + 7, digests, nonces);
    builder
        .push(Op::Squeeze {
            into: ValueRange { start: 0, len: 1 },
        })
        .unwrap();
    for &op in schedule.ops() {
        let op = match op {
            Op::Absorb {
                channel,
                values,
                source,
            } => Op::Absorb {
                channel,
                values: shift(values),
                source,
            },
            Op::Squeeze { into } => Op::Squeeze { into: shift(into) },
            other => other,
        };
        builder.push(op).unwrap();
    }
    let claim = schedule.batch_claim().unwrap();
    builder
        .build(Some(BatchClaim {
            inputs: shift(claim.inputs),
            coefficients: shift(claim.coefficients),
        }))
        .unwrap()
}

fn indicators(index: usize) -> usize {
    INDICATORS + index
}

fn records(rounds: &[usize]) -> impl Iterator<Item = record_tests::Bigint> + '_ {
    rounds
        .iter()
        .enumerate()
        .map(|(index, &rounds)| record_tests::Bigint::new(rounds, indicators(index)))
}

fn batch_member(input_claim: F128, coefficient: F128, rounds: usize) -> BatchMember<F128> {
    BatchMember {
        input_claim,
        coefficient,
        windows: vec![(LOG_T - rounds, rounds)],
    }
}

struct HostStep {
    index: usize,
    op: Op,
    out: Region,
    draws: Region,
    available: usize,
}

fn address(region: Region) -> *const c_void {
    ptr::without_provenance(region.address)
}

impl Slots<Region> for HostStep {
    fn index(&self) -> usize {
        self.index
    }

    fn op(&self) -> Op {
        self.op
    }

    fn draw(&self, index: usize) -> Result<*const c_void, Failure> {
        (index < self.available)
            .then(|| address(self.draws).wrapping_byte_add(index * size_of::<F128>()))
            .ok_or(Failure::UnsetValue)
    }

    fn input(&self, table: Region) -> Result<*const c_void, Failure> {
        Ok(address(table))
    }

    fn destination(&self) -> (*mut c_void, Handle) {
        (address(self.out).cast_mut(), ptr::null_mut())
    }
}

struct Emulated<'a> {
    core: CompositeCore<'a, Region>,
    arena: &'a Arena,
    natives: Emulator<'a, Arena>,
    family: family_tests::Driver,
    hosted: record_tests::Driver,
    draws: Region,
    out: Region,
}

impl Emulated<'_> {
    fn emit(&self, index: usize, op: Op, draws: &[F128]) -> Result<u8, Failure> {
        for (k, &value) in draws.iter().enumerate() {
            self.arena.write(address(self.draws), k, value);
        }
        let step = HostStep {
            index,
            op,
            draws: self.draws,
            out: self.out,
            available: draws.len(),
        };
        let (status, width) = self.core.enqueue(
            &step,
            &Emitters {
                natives: &self.natives,
                family: &self.family,
                hosted: &self.hosted,
                round: &EmulatedRounds(self.arena),
            },
        )?;
        assert_eq!(status, SUCCESS);
        Ok(width)
    }
}

struct EmulatedRounds<'a>(&'a Arena);

impl RoundKernels for EmulatedRounds<'_> {
    fn add(&self, args: AddRound, _: Handle) -> Status {
        for k in 0..args.source_degree {
            let value = self.0.read(args.out, k) + self.0.read(args.source, k);
            self.0.write(args.out, k, value);
        }
        let linear =
            self.0.read(args.out, args.degree) + self.0.read(args.source, args.source_degree);
        self.0.write(args.out, args.degree, linear);
        SUCCESS
    }

    fn scale(&self, args: ScaleRound, _: Handle) -> Status {
        let mut weight = self.0.read(args.coefficient, 0);
        if !args.challenge.is_null() {
            weight *= F128::from_raw(1) - self.0.read(args.challenge, 0);
        }
        self.0.write(args.weight, 0, weight);
        if !args.out.is_null() {
            let [lo, hi] = args.claim.map(u128::from);
            let idle = weight * F128::from_raw(lo | hi << 64);
            self.0.write(args.out, 0, idle);
            self.0.write(args.out, 1, -idle);
        }
        SUCCESS
    }

    fn copy(&self, out: *mut c_void, source: *const c_void, fields: usize, _: Handle) -> Status {
        for k in 0..fields {
            self.0.write(out, k, self.0.read(source, k));
        }
        SUCCESS
    }
}

impl OpSink for Emulated<'_> {
    fn round_message(
        &mut self,
        round: u32,
        inputs: ProducerInputs<'_>,
    ) -> Result<RoundMessage, Failure> {
        let (index, &op) = self
            .core
            .plan
            .schedule
            .ops()
            .iter()
            .enumerate()
            .find(|(_, op)| matches!(op, Op::AbsorbRound { round: r, .. } if *r == round))
            .ok_or(Failure::Sink)?;
        let degree = usize::from(self.emit(index, op, inputs.recorded.squeezed)?);
        Ok(RoundMessage {
            compressed: self.arena.read_out(self.out, degree),
            omitted: self.arena.read(address(self.out), degree),
        })
    }

    fn computed_field(&mut self, slot: u32, inputs: ProducerInputs<'_>) -> Result<F128, Failure> {
        let (index, &op, offset) = self
            .core
            .plan
            .schedule
            .ops()
            .iter()
            .enumerate()
            .find_map(|(index, op)| {
                let Op::Absorb {
                    values,
                    source: FieldSource::Computed,
                    ..
                } = op
                else {
                    return None;
                };
                let offset = slot.checked_sub(values.start)?;
                (offset < values.len).then_some((index, op, offset as usize))
            })
            .ok_or(Failure::Sink)?;
        if offset == 0 {
            assert_eq!(self.emit(index, op, inputs.recorded.squeezed)?, 0);
        }
        Ok(self.arena.read(address(self.out), offset))
    }
}

// keep: (d) the composite matches the CPU hosted recorder on live-M placement geometry, with and without the higher-degree record member
#[test]
fn reduce_composite_matches_cpu_recorder() {
    check_emulator(Fixture::new(LOG_T, &[]));
    check_emulator(Fixture::new(LOG_T, &[LOG_T]));
}

// keep: (c) the arena admits both census layouts beyond the standalone bank limit
#[test]
fn reduce_composite_native_coefficients_match_dense_host() {
    check_coefficients(|_, declaration, _, inputs, packed, values| {
        emulate(
            &declaration.plan,
            &declaration.natives,
            inputs,
            packed,
            None,
            std::iter::empty(),
            &mut tape(),
            values,
        )
        .unwrap()
    });
}

fn check_coefficients(
    run: impl Fn(
        &Shape,
        &CompositeDeclaration,
        TableId<F128>,
        &NativesInputs<'_>,
        &[F128],
        &Values,
    ) -> Run,
) {
    for (log_t, bc_bits, ram_bits, bc, ram) in [
        (3, 6, 12, 1, 4),
        (11, 6, 12, 1, 4),
        (8, 1, 1, 1, 1),
        (8, 9, 9, 2, 2),
        (10, 13, 14, 3, 3),
        (8, 12, 12, 4, 4),
        (8, 15, 12, 5, 4),
        (14, 19, 20, 6, 6),
        (10, 19, 25, 5, 6),
        (10, 19, 25, 7, 8),
        (10, 19, 25, 10, 7),
        (8, 14, 12, 7, 4),
        (8, 18, 16, 9, 8),
        (8, 22, 20, 11, 10),
        (8, 24, 24, 12, 12),
    ] {
        let sheet = Layout::new(bc_bits, ram_bits, 0)
            .unwrap()
            .with_read_address_counts(bc, ram)
            .unwrap();
        let cycles = 1usize << log_t;
        let rows = (0..cycles)
            .map(|i| {
                let group = i / (cycles / 4);
                if group == 3 && i % 3 == 1 {
                    return [u64::MAX; 4];
                }
                let mut row = [0; 4];
                for (k, chunk) in sheet.chunks().enumerate() {
                    let digit = match group {
                        0 => 0,
                        1 if k == 0 || k == bc => i % 2,
                        1 => chunk.indicators(),
                        _ => (i + k + i / (k + 2)) % (chunk.indicators() + 1),
                    };
                    chunk.write_digit(&mut row, digit as u8).unwrap();
                }
                row
            })
            .collect();
        let native = Synthetic::from_rows(sheet, rows, 75);
        let sheet = &native.layout;
        let layout = NativesLayout::for_arena(sheet, log_t).unwrap();
        let mut inputs = native.inputs();
        let (bytecode, product, bits, mirror);
        if bc == 4 {
            let one = F128::from_raw(1);
            let (a, b, x) = (
                vec![one; bc_bits],
                vec![ZERO; ram_bits],
                vec![ZERO; SHORT_VARIABLES],
            );
            let (r3, r4, r5) = (
                vec![ZERO; log_t],
                vec![one; log_t],
                inputs.bits.r_5().to_vec(),
            );
            bytecode = BytecodeReadCycle::new(
                sheet,
                inputs.bytecode.folds(),
                a.clone(),
                r3.clone(),
                r4.clone(),
                r5.clone(),
            )
            .unwrap();
            product = RamRaProduct::new(sheet, b.clone(), r4, r5.clone()).unwrap();
            bits = BitsReduction::new(sheet, r3.clone(), r5, x.clone())
                .unwrap()
                .with_inc_link()
                .with_bridge(Vec::new());
            mirror = ChunkMirror::new(sheet, &a, &b, &x, r3).unwrap();
            inputs.bytecode = &bytecode;
            inputs.ram = &product;
            inputs.bits = &bits;
            inputs.mirror = &mirror;
        }
        let mut host = NativesHost::new(&layout, &inputs, &native.rows).unwrap();
        let schedule = batch_schedule(&layout, 1).unwrap();
        let mut slots = vec![None; schedule.slot_counts().0 as usize];
        for (slot, claim) in slots.iter_mut().zip(host.claims()) {
            *slot = Some(claim);
        }
        let values = Values::new(slots, Vec::new());
        let expected = run_host(&schedule, &mut tape(), &mut values.clone(), &mut host).unwrap();
        let mut shape = Shape::new(log_t as u32, 1, Vec::new());
        let packed = row_fields(&native.rows);
        let row_id = shape.table(packed.len(), 0..=0).unwrap();
        let members = CompositeMembers {
            natives: std::array::from_fn(|k| k),
            family: None,
            hosted: Vec::new(),
        };
        let declaration =
            CompositeDeclaration::new(&mut shape, schedule, sheet, members, Vec::new(), 0..=0)
                .unwrap();
        let actual = run(&shape, &declaration, row_id, &inputs, &packed, &values);
        assert_eq!(actual, expected, "log T {log_t}, sides {bc}/{ram}");
    }
}

// keep: (d) two record members share the seven-claim transcript and terminal wire
#[test]
fn reduce_composite_matches_cpu_with_seven_claims() {
    check_emulator(Fixture::new(LOG_T, &[LOG_T, LOG_T]));
}

// keep: (d) family and record members enter on different rounds of the same batch
#[test]
fn reduce_composite_matches_cpu_with_shorter_windows() {
    check_emulator(Fixture::new(LOG_T - 2, &[LOG_T - 1, LOG_T - 3]));
}

fn check_emulator(fixture: Fixture) {
    let images = fixture.images();
    let plan = CompositePlan::new(
        fixture.schedule.clone(),
        &fixture.layout,
        fixture.members.clone(),
        &images,
    )
    .unwrap();
    let native_plan = NativesPlan::for_layout(fixture.layout.clone()).unwrap();
    let run = emulate(
        &plan,
        &native_plan,
        &fixture.native.inputs(),
        &fixture.packed_rows(),
        Some(&fixture.family_program),
        images.iter(),
        &mut tape(),
        &fixture.values,
    )
    .unwrap();
    fixture.check_cpu(&run);
}

#[cfg(not(feature = "cuda"))]
impl CompositeDeclaration {
    pub(crate) fn run_host(
        &self,
        inputs: &NativesInputs<'_>,
        rows: &[BitsRow],
        family: Option<&FamilyProgram>,
        transcript: &mut ProverState<LaneKeccak>,
        values: &Values,
    ) -> Result<Run, ScheduleError> {
        emulate(
            &self.plan,
            &self.natives,
            inputs,
            &row_fields(rows),
            family,
            self.hosted.iter().map(|(image, _)| image),
            transcript,
            values,
        )
    }
}

#[expect(
    clippy::too_many_arguments,
    reason = "the emulator receives the same inputs as the prepared run"
)]
fn emulate<'a>(
    plan: &CompositePlan,
    native_plan: &NativesPlan,
    inputs: &NativesInputs<'_>,
    rows: &[F128],
    family: Option<&FamilyProgram>,
    images: impl Iterator<Item = &'a RecordImage>,
    transcript: &mut ProverState<LaneKeccak>,
    values: &Values,
) -> Result<Run, ScheduleError> {
    if plan.family().map(|member| member.degrees.len()) != family.map(FamilyProgram::log_t) {
        return Err(ScheduleError::at(0, Failure::ClaimShape));
    }
    let arena = Rc::<Arena>::default();
    let family_driver = family_tests::Driver::new(Rc::clone(&arena));
    let record_driver = record_tests::Driver::new(Rc::clone(&arena));
    let rows = arena.alloc(rows);
    let layout = native_plan.layout();
    let [a, b] = layout.bank_fields();
    let native_tables = NativesRegions {
        rows,
        consts: arena.alloc(&constants(layout, inputs)?),
        a: arena.zeros(a),
        b: arena.zeros(b),
        scratch: arena.zeros(layout.scratch_fields()),
    };
    let family = family
        .map(|program| {
            FamilyCore::for_batch(
                program.log_t(),
                family_tests::upload(&family_driver, program),
                rows,
                arena.zeros(program.work_fields()),
            )
        })
        .transpose()?;
    let core = CompositeCore {
        plan,
        natives: NativesCore::new(native_plan, native_tables)?,
        family: family.as_ref(),
        hosted: images
            .map(|image| RecordCore::for_batch(image, record_driver.regions(image)))
            .collect::<Result<_, _>>()?,
        temporary: (plan.temporary_fields() != 0).then(|| arena.zeros(plan.temporary_fields())),
        values: Some(values),
        prelaunched_round0: false,
    };
    let slots = plan.schedule.slot_counts().0 as usize;
    let mut producer = Emulated {
        core,
        arena: &arena,
        natives: Emulator::new(&arena),
        family: family_driver,
        hosted: record_driver,
        draws: arena.zeros(slots),
        out: arena.zeros(slots),
    };
    run_host(
        &plan.schedule,
        transcript,
        &mut values.clone(),
        &mut producer,
    )
    .map_err(|error| ScheduleError::at(error.op_index, error.kind))
}

// keep: (d) the captured CUDA graph matches the CPU recorder across composite shapes
#[cfg(feature = "cuda")]
#[test]
#[ignore = "device suite: cargo nextest run --run-ignored only -p binary-jolt-cuda (5090 rental)"]
fn device_reduce_composite_matches_cpu_recorder() {
    use crate::device::Device;

    for (family_rounds, record_rounds) in [
        (LOG_T, [].as_slice()),
        (LOG_T, &[LOG_T]),
        (LOG_T, &[LOG_T, LOG_T]),
        (LOG_T - 2, &[LOG_T - 1, LOG_T - 3]),
    ] {
        let fixture = Fixture::new(family_rounds, record_rounds);
        let mut shape = Shape::new(LOG_T as u32, 1, Vec::new());
        let family = &fixture.family_program;
        let rows = fixture.packed_rows();
        let [row_id, jobs_id, consts_id, work_id] = [
            rows.len(),
            family.jobs().len() / 2,
            family.consts().len(),
            family.work_fields(),
        ]
        .map(|fields| shape.table(fields, 0..=0).unwrap());
        let declaration = CompositeDeclaration::new(
            &mut shape,
            fixture.schedule.clone(),
            &fixture.native.layout,
            fixture.members.clone(),
            fixture.images(),
            0..=0,
        )
        .unwrap();
        let device = Device::new(0, &shape).unwrap();
        let ctx = device.begin().unwrap();
        let rows = DeviceTable::from_host(&ctx, row_id, &rows)
            .unwrap()
            .into_read_only();
        let work = ctx.reserve(work_id, family.work_fields()).unwrap();
        let program = PreparedFamily::new(&ctx, family, jobs_id, consts_id).unwrap();
        let prepared = declaration
            .prepare(
                &ctx,
                &fixture.native.inputs(),
                &rows,
                Some((&program, &work)),
            )
            .unwrap();
        assert_eq!(prepared.launches().unwrap(), 1);
        let start = EndState::capture(&tape()).unwrap();
        let run = prepared.run(&start, &fixture.values).unwrap();
        fixture.check_cpu(&run);
    }
    check_coefficients(|shape, declaration, row_id, inputs, packed, values| {
        let device = Device::new(0, shape).unwrap();
        let ctx = device.begin().unwrap();
        let rows = DeviceTable::from_host(&ctx, row_id, packed)
            .unwrap()
            .into_read_only();
        let prepared = declaration.prepare(&ctx, inputs, &rows, None).unwrap();
        assert_eq!(prepared.launches().unwrap(), 1);
        prepared
            .run(&EndState::capture(&tape()).unwrap(), values)
            .unwrap()
    });
}

// keep: (c) early native round 0 skips recomputation on hit and recomputes on mismatch or reuse
#[cfg(feature = "cuda")]
#[test]
#[ignore = "device suite: cargo nextest run --run-ignored only -p binary-jolt-cuda (5090 rental)"]
fn device_reduce_composite_prelaunch_matches_direct() {
    use crate::device::{Device, DeviceTelemetry};
    use jolt_transcript::Transcript;

    for (family_rounds, record_rounds) in [(LOG_T, [].as_slice()), (LOG_T, &[LOG_T])] {
        let fixture = Fixture::new(family_rounds, record_rounds);
        let mut shape = Shape::new(LOG_T as u32, 1, Vec::new());
        let family = &fixture.family_program;
        let rows = fixture.packed_rows();
        let [row_id, jobs_id, consts_id, work_id] = [
            rows.len(),
            family.jobs().len() / 2,
            family.consts().len(),
            family.work_fields(),
        ]
        .map(|fields| shape.table(fields, 0..=0).unwrap());
        let declaration = CompositeDeclaration::new(
            &mut shape,
            fixture.schedule.clone(),
            &fixture.native.layout,
            fixture.members.clone(),
            fixture.images(),
            0..=0,
        )
        .unwrap();
        let device = Device::new(0, &shape).unwrap();
        let ctx = device.begin().unwrap();
        let rows = DeviceTable::from_host(&ctx, row_id, &rows)
            .unwrap()
            .into_read_only();
        let work = ctx.reserve(work_id, family.work_fields()).unwrap();
        let program = PreparedFamily::new(&ctx, family, jobs_id, consts_id).unwrap();
        let transcript = tape();
        let start = EndState::capture(&transcript).unwrap();
        let t0 = DeviceTelemetry::local();
        let direct = declaration
            .prepare(
                &ctx,
                &fixture.native.inputs(),
                &rows,
                Some((&program, &work)),
            )
            .unwrap()
            .run(&start, &fixture.values)
            .unwrap();
        let direct_nodes = DeviceTelemetry::local().since(t0).graph_nodes;

        let t0 = DeviceTelemetry::local();
        let pre = declaration
            .prelaunch_round0_table(
                &ctx,
                &fixture.native.inputs(),
                &rows,
                &transcript,
                &fixture.values,
            )
            .unwrap();
        assert_eq!(DeviceTelemetry::local().since(t0).launches, 3);
        let prepared = declaration
            .prepare_with_prelaunched(&ctx, &rows, Some((&program, &work)), pre)
            .unwrap();
        let t0 = DeviceTelemetry::local();
        let early = prepared.run(&start, &fixture.values).unwrap();
        let early_nodes = DeviceTelemetry::local().since(t0).graph_nodes;
        assert_eq!(early_nodes + 3, direct_nodes);
        assert_eq!(early.records.rounds, direct.records.rounds);
        assert_eq!(early, direct);

        let mut other = tape();
        other.append(&1u64);
        let other_start = EndState::capture(&other).unwrap();
        let t0 = DeviceTelemetry::local();
        let second = prepared.run(&other_start, &fixture.values).unwrap();
        let second_nodes = DeviceTelemetry::local().since(t0).graph_nodes;
        assert_eq!(second_nodes, direct_nodes);
        drop(prepared);

        let direct_other = declaration
            .prepare(
                &ctx,
                &fixture.native.inputs(),
                &rows,
                Some((&program, &work)),
            )
            .unwrap()
            .run(&other_start, &fixture.values)
            .unwrap();
        assert_ne!(direct_other.records.rounds[0], direct.records.rounds[0]);
        assert_eq!(second.records.rounds, direct_other.records.rounds);
        assert_eq!(second, direct_other);

        let pre = declaration
            .prelaunch_round0_table(
                &ctx,
                &fixture.native.inputs(),
                &rows,
                &transcript,
                &fixture.values,
            )
            .unwrap();
        let prepared = declaration
            .prepare_with_prelaunched(&ctx, &rows, Some((&program, &work)), pre)
            .unwrap();
        let t0 = DeviceTelemetry::local();
        let mismatch = prepared.run(&other_start, &fixture.values).unwrap();
        let mismatch_nodes = DeviceTelemetry::local().since(t0).graph_nodes;
        assert_eq!(mismatch_nodes, direct_nodes);
        assert_eq!(mismatch.records.rounds, direct_other.records.rounds);
        assert_eq!(mismatch, direct_other);
        drop(prepared);

        let mut wrong_inputs = fixture.inputs.clone();
        if let Some(last) = wrong_inputs.last_mut() {
            *last = F128::from_raw(last.to_raw() ^ 1);
        }
        let claims = fixture.schedule.batch_claim().unwrap().inputs;
        let mut wrong_slots = vec![None; fixture.schedule.slot_counts().0 as usize];
        for (k, &value) in wrong_inputs.iter().enumerate() {
            wrong_slots[claims.start as usize + k] = Some(value);
        }
        let mut wrong_values = Values::new(wrong_slots, Vec::new());
        wrong_values
            .mark_derived(ValueRange {
                start: claims.start,
                len: (MEMBERS + 1) as u32,
            })
            .unwrap();
        let pre = declaration
            .prelaunch_round0_table(
                &ctx,
                &fixture.native.inputs(),
                &rows,
                &transcript,
                &wrong_values,
            )
            .unwrap();
        let prepared = declaration
            .prepare_with_prelaunched(&ctx, &rows, Some((&program, &work)), pre)
            .unwrap();
        let t0 = DeviceTelemetry::local();
        let recomputed = prepared.run(&start, &fixture.values).unwrap();
        let values_nodes = DeviceTelemetry::local().since(t0).graph_nodes;
        assert_eq!(values_nodes, direct_nodes);
        assert_eq!(recomputed.records.rounds, direct.records.rounds);
        assert_eq!(recomputed, direct);
    }
}
