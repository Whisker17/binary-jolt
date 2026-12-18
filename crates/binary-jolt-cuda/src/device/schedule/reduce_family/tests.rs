#![expect(clippy::unwrap_used, reason = "fixture failures fail the test")]

mod recipes;
mod session;

use std::cell::RefCell;
use std::rc::Rc;

use super::model::{self, Launch, Tables};
use super::*;
use crate::device::schedule::reduce_natives::tests::Arena;
use crate::device::schedule::reduce_natives::Memory;
use crate::device::Shape;
use binary_jolt_arith::family::segments::Rect;
use binary_jolt_arith::integer::placement::RecordPlacement;
use binary_jolt_arith::integer::MOpcode;
use binary_jolt_arith::{BitsRow, Configuration, Layout};
use binary_jolt_prover::stages::hosted::device::HostedDeviceSpec;
use binary_jolt_prover::stages::hosted::HostedProver;
use binary_jolt_prover::stages::reduce::cycles::family::FamilyProver;
use binary_jolt_transcript::schedule::{
    extract, run_host, BatchClaim, Channel, ClaimChannels, OpSink, ProducerInputs, RoundMessage,
};
use binary_jolt_transcript::sumcheck::BINARY_ROUND_ENCODING;
use binary_jolt_verifier::bitz::bridge::certificate::PointerCertificate;
use binary_jolt_verifier::stages::hosted::HostSchedule;
use binary_jolt_verifier::stages::reduce::cycles::family::{
    FamilyMember, TensorClaim, TensorRead, Window,
};
use jolt_field::{One, Zero};
use jolt_sumcheck::{
    BatchMember, BatchPrelude, ClearSumcheckRecorder, DegreeSchedule, ProveRounds, SumcheckRecorder,
};
use jolt_transcript::{protocol_tag, TAG_BYTES};

/// The op a tampered receipt must fail at, and the tampering.
type Tamper = (usize, fn(&mut Run));

const TAG: [u8; TAG_BYTES] = protocol_tag(b"device family reduction");

fn tape() -> ProverState<LaneKeccak> {
    ProverState::new_with_seed(&TAG.into(), &7u64, [0; 32])
}

fn mix(x: u64) -> u64 {
    x.wrapping_mul(0x9E37_79B9_7F4A_7C15).rotate_left(29) ^ x
}

fn field(seed: u64) -> F128 {
    F128::from_raw(u128::from(mix(seed)) << 64 | u128::from(mix(!seed)))
}

fn fields(seed: u64, len: usize) -> Vec<F128> {
    (0..len as u64)
        .map(|k| field(seed.wrapping_mul(1 << 20) + k))
        .collect()
}

/// Committed rows with dense, sparse, periodic and empty words.
fn table_rows(log_t: usize, log_sheets: usize) -> Vec<BitsRow> {
    (0..1u64 << (log_t + log_sheets))
        .map(|row| {
            [
                mix(row ^ 0x51),
                mix(row) & mix(row + 7) & mix(row + 11),
                if row % 8 < 3 { 0xF0F0 << (row % 5) } else { 0 },
                if row % 97 == 5 {
                    u64::MAX
                } else {
                    mix(row) >> 60
                },
            ]
        })
        .collect()
}

fn read(rect: Rect, windows: Vec<Window>) -> TensorRead {
    TensorRead {
        rect,
        windows,
        omitted: Vec::new(),
    }
}

fn rect(column: usize, row: u64, log_columns: u32, log_rows: u32) -> Rect {
    Rect {
        column,
        row,
        log_columns,
        log_rows,
    }
}

/// Reads over whole sheets, half sheets, small blocks, every slot count up to
/// five, a Boolean selector, a 16-column and a 128-column rectangle.
fn reads(log_t: usize, log_sheets: usize, seed: u64) -> Vec<TensorRead> {
    let l = log_t as u32;
    let last = ((1u64 << log_sheets) - 1) << log_t;
    let mut reads = vec![
        read(
            rect(0, 0, 6, l),
            vec![
                Window::Table(fields(seed, 64)),
                Window::Eq(fields(seed + 1, log_t)),
            ],
        ),
        read(
            rect(128, 1 << (l - 1), 7, l - 1),
            vec![
                Window::Table(fields(seed + 2, 128)),
                Window::Eq(fields(seed + 3, log_t - 1)),
            ],
        ),
        read(
            rect(64, last + 24, 6, 3),
            vec![
                Window::Table(fields(seed + 4, 256)),
                Window::Eq(fields(seed + 5, 1)),
            ],
        ),
        read(
            rect(16, last + 4, 4, 2),
            vec![
                Window::Table(fields(seed + 6, 16)),
                Window::Eq(vec![F128::one()]),
                Window::Eq(fields(seed + 7, 1)),
            ],
        ),
        read(
            rect(0, last + 32, 6, 4),
            vec![Window::Table(fields(seed + 8, 1 << 10))],
        ),
    ];
    if log_t >= 7 {
        reads.push(read(
            rect(192, 64, 6, 6),
            vec![
                Window::Table(fields(seed + 9, 1 << 11)),
                Window::Eq(fields(seed + 10, 1)),
            ],
        ));
    }
    reads
}

fn bit(rows: &[BitsRow], row: u64, column: usize) -> bool {
    rows[row as usize][column / 64] >> (column % 64) & 1 == 1
}

/// One claim per read, valued by enumeration.
fn claims(reads: Vec<TensorRead>, rows: &[BitsRow]) -> Vec<TensorClaim> {
    reads
        .into_iter()
        .map(|read| {
            let mut claim = TensorClaim {
                reads: vec![read],
                value: F128::zero(),
            };
            claim.value = value(&claim, rows);
            claim
        })
        .collect()
}

/// A drawn family member over `rows` and its standalone batch schedule.
pub(in crate::device::schedule) struct Case {
    log_t: usize,
    pub(in crate::device::schedule) rows: Vec<BitsRow>,
    member: FamilyMember,
    schedule: Schedule,
    values: Values,
}

fn degrees(member: &FamilyMember) -> DegreeSchedule {
    HostSchedule::standalone(&[&member.degrees()])
        .unwrap()
        .into_schedule()
        .with_round_encoding(BINARY_ROUND_ENCODING)
}

fn case(log_t: usize, log_sheets: usize, seed: u64) -> Case {
    let rows = table_rows(log_t, log_sheets);
    let claims = claims(reads(log_t, log_sheets, seed), &rows);
    let member = FamilyMember::draw(claims, log_t, log_sheets, log_sheets, &mut tape()).unwrap();
    batch(log_t, rows, member)
}

/// The pointer-certificate claims of a record placement under the add-on
/// `mask`, with `muls` MUL records: the read geometry a proof's family member
/// sees for that configuration.
fn placement_case(log_t: usize, mask: u16, muls: u64) -> Case {
    placement(log_t, mask, muls).1
}

pub(in crate::device::schedule) fn placement(log_t: usize, mask: u16, muls: u64) -> (Layout, Case) {
    let configuration = Configuration::from_mask(mask).unwrap();
    let base = Layout::new_with_configuration(6, 6, 0, configuration).unwrap();
    let counts = MOpcode::ALL.map(|op| u64::from(op == MOpcode::MUL) * muls);
    let (layout, placement) =
        RecordPlacement::with_native_layout(&base, log_t as u32, &counts, &[]).unwrap();
    let log_records = placement.log_records().unwrap() as usize;
    let certificate = PointerCertificate::new(
        &placement,
        &fields(31, log_t),
        fields(32, log_records),
        &fields(33, PointerCertificate::planned_read_count(&placement) - 1),
    )
    .unwrap();
    let values = vec![F128::zero(); certificate.read_count()];
    let geometry = placement.geometry();
    let rows = table_rows(geometry.log_rows(), 0);
    let mut claims = certificate
        .claims(&fields(33, log_records), &values)
        .unwrap();
    for claim in &mut claims {
        claim.value = value(claim, &rows);
    }
    let member = FamilyMember::draw(
        claims,
        log_t,
        geometry.log_committed_sheets(),
        layout.log_sheets(),
        &mut tape(),
    )
    .unwrap();
    (layout, batch(log_t, rows, member))
}

/// `Σ_x ω(x) Bits(x)` over every read of `claim`, by enumeration.
fn value(claim: &TensorClaim, rows: &[BitsRow]) -> F128 {
    claim
        .reads
        .iter()
        .flat_map(|read| {
            (0..1u64 << read.variables())
                .map(|x| read.rect.cell(x))
                .filter(|&(column, row)| bit(rows, row, column))
                .map(|(column, row)| read.lifted_at_cell(column, row))
        })
        .sum()
}

/// The standalone batch of `member`: its schedule and input values.
fn batch(log_t: usize, rows: Vec<BitsRow>, member: FamilyMember) -> Case {
    let degrees = degrees(&member);
    let channels = ClaimChannels {
        inputs: Channel::Private,
        outputs: Channel::Public,
    };
    let schedule = extract(
        ClearSumcheckRecorder::<F128>::new(),
        channels,
        &degrees,
        &[],
        |recorder, transcript| {
            recorder.absorb_input_claims(&[F128::zero()], transcript);
            let coefficient = recorder
                .draw_batching_coefficient(transcript)
                .map_err(drop)?;
            let member = BatchMember {
                input_claim: F128::zero(),
                coefficient,
                windows: vec![(0, log_t)],
            };
            BatchPrelude::try_new_scheduled(vec![member], degrees.clone()).map_err(drop)
        },
    )
    .unwrap();
    let mut slots = vec![None; schedule.slot_counts().0 as usize];
    slots[schedule.batch_claim().unwrap().inputs.start as usize] = Some(member.input_claim());
    Case {
        log_t,
        rows,
        member,
        schedule,
        values: Values::new(slots, Vec::new()),
    }
}

pub(in crate::device::schedule) fn prover(case: &Case) -> FamilyProver {
    FamilyProver::new(&case.member, &case.rows).unwrap()
}

pub(in crate::device::schedule) fn program(case: &Case) -> FamilyProgram {
    let prover = prover(case);
    let Some(HostedDeviceSpec::FamilyReduction(spec)) = prover.device_spec() else {
        unreachable!("a family prover has a family device spec");
    };
    FamilyProgram::new(&spec, case.log_t).unwrap()
}

pub(in crate::device::schedule) fn packed_rows(case: &Case, program: &FamilyProgram) -> Vec<F128> {
    let mut rows = row_fields(&case.rows);
    rows.resize(rows.len().max(program.row_fields()), F128::zero());
    rows
}

/// The CPU prover as a schedule sink: each round is the coefficient times the
/// member's polynomial.
struct Host(FamilyProver);

impl OpSink for Host {
    fn round_message(
        &mut self,
        round: u32,
        inputs: ProducerInputs<'_>,
    ) -> Result<RoundMessage, Failure> {
        let (j, squeezed) = (round as usize, inputs.recorded.squeezed);
        let bind = (j > 0).then(|| squeezed[j]);
        let poly = self.0.prove_round(bind, j, F128::zero()).unwrap();
        let [c0, c1, c2]: [F128; 3] = poly.coefficients().try_into().unwrap();
        let [c0, c1, c2] = [c0, c1, c2].map(|c| c * squeezed[0]);
        Ok(RoundMessage {
            compressed: vec![c0, c2],
            omitted: c1,
        })
    }

    fn computed_field(&mut self, _: u32, _: ProducerInputs<'_>) -> Result<F128, Failure> {
        Err(Failure::Sink)
    }
}

/// Runs the family kernels against the host arena and records the launches.
#[derive(Default)]
pub(in crate::device::schedule) struct Driver {
    arena: Rc<Arena>,
    log: RefCell<Vec<Kernel>>,
}

impl Driver {
    pub(in crate::device::schedule) fn new(arena: Rc<Arena>) -> Self {
        Self {
            arena,
            log: RefCell::default(),
        }
    }

    fn alloc(&self, values: &[F128]) -> Region {
        self.arena.alloc(values)
    }

    fn get(&self, at: *const c_void, index: usize) -> F128 {
        self.arena.read(at, index)
    }

    fn set(&self, at: *const c_void, index: usize, value: F128) {
        self.arena.write(at, index, value);
    }
}

fn words(values: &[F128]) -> Vec<u64> {
    values
        .iter()
        .flat_map(|v| [v.to_raw() as u64, (v.to_raw() >> 64) as u64])
        .collect()
}

impl Kernels for Driver {
    unsafe fn launch(&self, kernel: Kernel, args: &FamilyArgs, _: Handle) -> Status {
        let read = |at| {
            let region = self.arena.region(at);
            self.arena.read_out(region, region.fields)
        };
        let (rows, jobs, consts) = (read(args.rows), read(args.jobs), read(args.consts));
        let mut work = read(args.work);
        if kernel == Kernel::Prepare {
            model::prepare(
                &consts,
                args.end as usize,
                &mut work[args.dense_at as usize..],
            );
            self.arena.write_out(self.arena.region(args.work), &work);
            self.log.borrow_mut().push(kernel);
            return SUCCESS;
        }
        let consts = if args.generated != 0 {
            work[args.dense_at as usize..].to_vec()
        } else {
            consts
        };
        let challenge = if args.challenge.is_null() {
            F128::zero()
        } else {
            self.get(args.challenge, 0)
        };
        let launch = Launch {
            kernel,
            first: args.first as usize,
            end: args.end as usize,
            eq_hi: args.eq_hi as usize,
            challenge,
            coefficient: self.get(args.coefficient, 0),
        };
        let (rows, jobs) = (words(&rows), words(&jobs));
        let mut tables = Tables {
            rows: &rows,
            jobs: &jobs,
            consts: &consts,
            work: &mut work,
        };
        let message = model::run(launch, &mut tables);
        self.arena.write_out(self.arena.region(args.work), &work);
        if let Some(message) = message {
            for (k, value) in message.into_iter().enumerate() {
                self.set(args.out, k, value);
            }
        }
        self.log.borrow_mut().push(kernel);
        SUCCESS
    }
}

/// The fake address of field `index` of `region`. `outer`'s tests make
/// [`Region`] its own [`Table`].
fn at(region: Region, index: usize) -> *const c_void {
    ptr::without_provenance(region.address + index * size_of::<F128>())
}

/// A schedule step with draw `k` at field `k` of `draws`, the first `drawn`
/// set, leasing every region but `omitted`.
#[derive(Clone, Copy)]
struct Fake {
    index: usize,
    op: Op,
    draws: Region,
    drawn: usize,
    out: Region,
    omitted: Option<Region>,
}

impl Slots<Region> for Fake {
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

/// The fake arena's [`PreparedFamily::new`]: the program's own jobs and constants.
pub(in crate::device::schedule) fn upload<'a>(
    driver: &Driver,
    program: &'a FamilyProgram,
) -> Uploaded<'a, Region> {
    Uploaded {
        program,
        jobs: driver.alloc(&program.job_fields()),
        consts: driver.alloc(program.consts()),
    }
}

/// A core over `regions`, whose jobs and constants stand as `program`'s upload.
fn core<'a>(
    plan: &'a FamilyPlan,
    program: &'a FamilyProgram,
    regions: FamilyRegions<Region>,
) -> Result<FamilyCore<'a, Region>, ScheduleError> {
    let uploaded = Uploaded {
        program,
        jobs: regions.jobs,
        consts: regions.consts,
    };
    FamilyCore::new(plan, uploaded, regions.rows, regions.work)
}

/// The program's tables in a fake arena, with a work table of garbage that
/// the run must overwrite before reading.
fn arena(driver: &Driver, case: &Case, program: &FamilyProgram) -> FamilyRegions<Region> {
    let rows = driver.alloc(&packed_rows(case, program));
    let Uploaded { jobs, consts, .. } = upload(driver, program);
    FamilyRegions {
        rows,
        jobs,
        consts,
        work: driver.alloc(&fields(99, program.work_fields())),
    }
}

struct Folded<'a> {
    driver: &'a Driver,
    core: FamilyCore<'a, Region>,
    schedule: &'a Schedule,
    plan: &'a FamilyPlan,
    draws: Region,
    out: Region,
}

impl OpSink for Folded<'_> {
    fn round_message(
        &mut self,
        round: u32,
        inputs: ProducerInputs<'_>,
    ) -> Result<RoundMessage, Failure> {
        let index = self.plan.rounds()[round as usize];
        let squeezed = inputs.recorded.squeezed;
        for (k, &value) in squeezed.iter().enumerate() {
            self.driver.set(at(self.draws, 0), k, value);
        }
        let step = Fake {
            index,
            op: self.schedule.ops()[index],
            draws: self.draws,
            drawn: squeezed.len(),
            out: self.out,
            omitted: None,
        };
        let (status, width) = self.core.enqueue(&step, self.driver)?;
        (status == SUCCESS && width == DEGREE as u8)
            .then_some(())
            .ok_or(Failure::Sink)?;
        let out = |k| self.driver.get(at(self.out, 0), k);
        Ok(RoundMessage {
            compressed: vec![out(0), out(1)],
            omitted: out(2),
        })
    }

    fn computed_field(&mut self, _: u32, _: ProducerInputs<'_>) -> Result<F128, Failure> {
        Err(Failure::Sink)
    }
}

struct Runs {
    case: Case,
    plan: FamilyPlan,
    program: FamilyProgram,
    host: Run,
    device: Run,
    log: Vec<Kernel>,
}

fn runs(log_t: usize, log_sheets: usize, seed: u64) -> Runs {
    runs_of(case(log_t, log_sheets, seed))
}

fn recipe_program(case: &Case, advised_m: bool) -> FamilyProgram {
    let prover =
        FamilyProver::new_shared(&case.member, case.rows.clone().into(), advised_m).unwrap();
    let Some(HostedDeviceSpec::FamilyReduction(spec)) = prover.device_spec() else {
        unreachable!();
    };
    let (member, recipes) = spec.recipes().unwrap();
    let measured = FamilyProgram::new(&spec, case.log_t).unwrap();
    let mut shape = Shape::new(case.log_t as u32, 1, Vec::new());
    let tables =
        FamilyDeclaration::new(&mut shape, FamilyCapacity::for_program(&measured), 0..=0).unwrap();
    let plan = || {
        tables
            .program(member, recipes, case.rows.len() * 2)
            .unwrap()
    };
    let first = plan();
    assert!(Arc::ptr_eq(&first.jobs, &plan().jobs));
    first
}

fn runs_of(case: Case) -> Runs {
    let program = program(&case);
    runs_with_program(case, program)
}

fn runs_with_program(case: Case, program: FamilyProgram) -> Runs {
    let log_t = case.log_t;
    let plan = FamilyPlan::new(&case.schedule, log_t).unwrap();
    let host = run_host(
        &case.schedule,
        &mut tape(),
        &mut case.values.clone(),
        &mut Host(prover(&case)),
    )
    .unwrap();
    let driver = Driver::default();
    let tables = arena(&driver, &case, &program);
    let mut folded = Folded {
        driver: &driver,
        core: core(&plan, &program, tables).unwrap(),
        schedule: &case.schedule,
        plan: &plan,
        draws: driver.alloc(&vec![F128::zero(); log_t + 1]),
        out: driver.alloc(&[F128::zero(); OUTPUTS]),
    };
    let device = run_host(
        &case.schedule,
        &mut tape(),
        &mut case.values.clone(),
        &mut folded,
    )
    .unwrap();
    let log = driver.log.take();
    Runs {
        case,
        plan,
        program,
        host,
        device,
        log,
    }
}

/// The launches a run enqueues, in order.
fn launches(program: &FamilyProgram) -> Vec<Kernel> {
    (0..program.log_t())
        .flat_map(|round| {
            let ranges = *program.round(round).unwrap();
            KERNELS
                .into_iter()
                .zip(ranges)
                .filter(|(kernel, range)| FamilyProgram::launches(*kernel, range))
                .map(|(kernel, _)| kernel)
        })
        .collect()
}

// keep: (e) the fake-driver run matches the CPU FamilyProver byte for byte in every round, across slot, projected, collapsed and basis phases
#[test]
fn family_runs_match_the_family_prover() {
    for (log_t, log_sheets, seed) in [(6, 1, 1), (7, 0, 2), (9, 2, 3), (13, 1, 4), (14, 0, 5)] {
        let runs = runs(log_t, log_sheets, seed);
        assert_eq!(runs.device, runs.host, "log T {log_t}: receipt");
        assert_eq!(runs.log, launches(&runs.program), "log T {log_t}: launches");
        let footprint = runs.program.footprint();
        assert_eq!(footprint.launches, runs.log.len(), "log T {log_t}");
        assert!(footprint.launches <= 4 * log_t, "log T {log_t}");
        let banks = runs.program.banks();
        assert!(banks
            .iter()
            .any(|b| b.slot_bits == 0 && b.log_rows == log_t));
        assert!(banks.iter().any(|b| b.slot_bits == b.log_rows));
        assert!(banks
            .iter()
            .any(|b| b.slot_bits > 0 && b.slot_bits < b.log_rows));
        let basis = runs.program.sources().iter().any(|s| s.basis);
        assert_eq!(basis, log_t > 12, "log T {log_t}: basis");
    }
}

// keep: (e) on the mask-63 pointer-certificate geometry (M, Zicclsm, Zbc, Xgf128, Xkeccak, Xbigint) the fake-driver run matches the CPU FamilyProver byte for byte
#[test]
fn family_runs_match_the_prover_on_mask_63_placements() {
    for (log_t, muls) in [(13, 3 << 10), (14, 5 << 10)] {
        let runs = runs_of(placement_case(log_t, 63, muls));
        assert_eq!(runs.device, runs.host, "log T {log_t}: receipt");
        assert_eq!(runs.log, launches(&runs.program), "log T {log_t}: launches");
        assert!(
            runs.program.sources().iter().any(|s| s.basis),
            "log T {log_t}"
        );
    }
}

// keep: (e) the device receipt replays against its own wire, and a tampered round or draw fails at its op
#[test]
fn family_receipt_replays_and_rejects_tampering() {
    let Runs {
        case,
        plan,
        host,
        device,
        ..
    } = runs(6, 1, 7);
    assert_eq!(device, host);
    let wire: Vec<_> = device
        .records
        .rounds
        .iter()
        .flat_map(|m| m.compressed.clone())
        .collect();
    let replayed = |run: &Run| {
        replay_family(
            &case.schedule,
            &mut tape(),
            &mut case.values.clone(),
            run,
            &wire,
        )
    };
    let reduced = replayed(&device).unwrap().unwrap();
    assert_eq!(reduced.point.len(), case.log_t);

    let squeeze = |nth: usize| {
        let mut seen = 0;
        case.schedule
            .ops()
            .iter()
            .position(|op| {
                seen += match op {
                    Op::Squeeze { into } => into.len as usize,
                    _ => 0,
                };
                seen > nth
            })
            .unwrap()
    };
    let cases: [Tamper; 3] = [
        (plan.rounds()[3], |run| {
            run.records.rounds[3].compressed[1] += F128::one();
        }),
        (plan.rounds()[0], |run| {
            run.records.rounds[0].compressed[0] += F128::one();
        }),
        (squeeze(2), |run| run.records.squeezed[2] += F128::one()),
    ];
    for (expected, tamper) in cases {
        let mut tampered = device.clone();
        tamper(&mut tampered);
        assert_eq!(replayed(&tampered).unwrap_err().0.op_index, expected);
    }
}

// keep: (c) the job program depends only on the bank geometry, not on the drawn values
#[test]
fn family_program_is_value_independent() {
    for (log_t, log_sheets) in [(6, 1), (13, 1)] {
        let (a, b) = (case(log_t, log_sheets, 11), case(log_t, log_sheets, 12));
        let (a, b) = (program(&a), program(&b));
        assert_eq!(a.jobs(), b.jobs(), "log T {log_t}");
        assert_eq!(a.consts().len(), b.consts().len());
        assert_eq!(a.work_fields(), b.work_fields());
        assert_ne!(a.consts(), b.consts());
        let plan = FamilyPlan::new(&case(log_t, log_sheets, 11).schedule, log_t).unwrap();
        assert_eq!(plan.rounds().len(), log_t);
    }
}

// keep: (e) the plan refuses another round count, a foreign op and an op that is not a round
#[test]
fn family_plan_refuses_mismatched_ops() {
    let case = case(6, 1, 13);
    assert!(FamilyPlan::new(&case.schedule, 5).is_err());
    assert!(FamilyPlan::new(&case.schedule, 7).is_err());
    let plan = FamilyPlan::new(&case.schedule, 6).unwrap();
    let ops = case.schedule.ops();
    let [first, second] = [plan.rounds()[0], plan.rounds()[1]];
    assert_eq!(plan.round_for(second, ops[second]), Ok(1));
    assert_eq!(plan.round_for(first, ops[second]), Err(Failure::TableShape));
    assert_eq!(
        plan.round_for(first + 1, ops[first + 1]),
        Err(Failure::Sink)
    );
}

// keep: (e) the core refuses a read-only or short work table, short inputs and aliased tables
#[test]
fn family_core_refuses_bad_tables() {
    let case = case(6, 1, 14);
    let plan = FamilyPlan::new(&case.schedule, 6).unwrap();
    let program = program(&case);
    let driver = Driver::default();
    let tables = arena(&driver, &case, &program);
    assert!(core(&plan, &program, tables).is_ok());
    let short = |region: Region| Region {
        fields: region.fields - 1,
        ..region
    };
    let refused = [
        FamilyRegions {
            work: Region {
                read_only: true,
                ..tables.work
            },
            ..tables
        },
        FamilyRegions {
            work: short(tables.work),
            ..tables
        },
        FamilyRegions {
            rows: short(tables.rows),
            ..tables
        },
        FamilyRegions {
            jobs: short(tables.jobs),
            ..tables
        },
        FamilyRegions {
            consts: short(tables.consts),
            ..tables
        },
        FamilyRegions {
            consts: tables.rows,
            ..tables
        },
    ];
    for tables in refused {
        assert!(core(&plan, &program, tables).is_err(), "{tables:?}");
    }
    let other = program_at(&case, 7);
    assert!(other.is_err() || core(&plan, &other.unwrap(), tables).is_err());
}

/// A one-bank program at `log T = 6`: a two-row, word-0 bank at the start of
/// the sheet that begins at row `sheet_start`.
fn one_bank(sheet_start: usize, phi: &[[F128; 64]], point: &[F128]) -> FamilyProgram {
    let bank = BankInput {
        rect: rect(0, sheet_start as u64, 6, 1),
        slot_bits: 0,
        sheet_start,
        word: 0,
        phi,
        point,
    };
    FamilyProgram::from_banks(6, [bank]).unwrap()
}

// keep: (e) a core launches only its own program's jobs: another placement's same-length job table comes with that placement's row extent, which the first placement's row table cannot satisfy
#[test]
fn family_core_takes_jobs_from_their_own_program() {
    let case = case(6, 1, 16);
    let plan = FamilyPlan::new(&case.schedule, 6).unwrap();
    let (phi, point) = (vec![[F128::one(); 64]], fields(17, 1));
    let (a, b) = (one_bank(0, &phi, &point), one_bank(64, &phi, &point));
    assert_eq!(a.jobs().len(), b.jobs().len());
    assert_ne!(
        a.jobs(),
        b.jobs(),
        "the placements differ in their row operands"
    );
    assert!(a.row_fields() < b.row_fields());
    let driver = Driver::default();
    let rows = driver.alloc(&vec![F128::zero(); a.row_fields()]);
    let work = driver.alloc(&vec![F128::zero(); a.work_fields().max(b.work_fields())]);
    let (own, foreign) = (upload(&driver, &a), upload(&driver, &b));
    assert!(FamilyCore::new(&plan, own, rows, work).is_ok());
    assert!(
        FamilyCore::new(&plan, foreign, rows, work).is_err(),
        "admitted another placement's jobs over a row table that ends before them"
    );
}

/// A schedule of `ops` and `claim` over `schedule`'s slots.
fn rebuilt(schedule: &Schedule, ops: &[Op], claim: Option<BatchClaim>) -> Schedule {
    let (values, digests, nonces) = schedule.slot_counts();
    let mut builder = Schedule::builder(values, digests, nonces);
    for &op in ops {
        builder.push(op).unwrap();
    }
    builder.build(claim).unwrap()
}

/// `schedule` with op `index` replaced by a label, keeping its slots and claim.
fn without_op(schedule: &Schedule, index: usize) -> Schedule {
    let mut ops = schedule.ops().to_vec();
    ops[index] = Op::Label(&TAG);
    rebuilt(schedule, &ops, schedule.batch_claim())
}

// keep: (e) a batch whose coefficient is not draw 0 is refused before any family launch, though its ops, slots and lowered producer steps equal an accepted batch's
#[test]
fn family_run_refuses_mismatched_batch_coefficient_slot() {
    let log_t = 6;
    let case = case(log_t, 1, 19);
    let claim = case.schedule.batch_claim().unwrap();
    let slot = |start, len| ValueRange { start, len };
    let foreign = rebuilt(
        &case.schedule,
        case.schedule.ops(),
        Some(BatchClaim {
            coefficients: slot(3, 1),
            ..claim
        }),
    );
    assert_ne!(claim.coefficients, slot(3, 1));
    assert_eq!(foreign.ops(), case.schedule.ops());
    assert_eq!(foreign.slot_counts(), case.schedule.slot_counts());

    let mut shape = Shape::new(log_t as u32, 1, Vec::new());
    let family = FamilySchedule::new(&mut shape, &case.schedule, log_t).unwrap();
    let first = family.plan().rounds()[0];
    let lowered = SchedulePlan::new(&mut shape, foreign.clone()).unwrap();
    assert!(
        family.plan().check(&lowered).is_ok(),
        "the lowered producer steps do not record the claim"
    );

    let program = program(&case);
    let driver = Driver::default();
    let tables = arena(&driver, &case, &program);
    let draws = driver.alloc(&fields(5, log_t + 1));
    let out = driver.alloc(&[F128::zero(); OUTPUTS]);
    let round_zero = |plan: &FamilyPlan| {
        let step = Fake {
            index: first,
            op: foreign.ops()[first],
            draws,
            drawn: 1,
            out,
            omitted: None,
        };
        core(plan, &program, tables)
            .unwrap()
            .enqueue(&step, &driver)
    };
    let refused = FamilySchedule::new(&mut shape, &foreign, log_t)
        .map(|admitted| round_zero(admitted.plan()));
    assert!(
        matches!(
            refused,
            Err(ScheduleError::Op { op_index, kind: Failure::TableShape }) if op_index == first
        ),
        "{refused:?}"
    );
    assert!(driver.log.borrow().is_empty(), "launched before refusing");
    // Past that refusal, round 0 of the foreign batch passes every step check and launches.
    assert_eq!(round_zero(family.plan()), Ok((SUCCESS, DEGREE as u8)));
    assert!(!driver.log.borrow().is_empty());

    // Two coefficients, and query indices that overwrite draw 0 before round 0.
    let two = rebuilt(
        &case.schedule,
        case.schedule.ops(),
        Some(BatchClaim {
            inputs: slot(claim.inputs.start, 2),
            coefficients: slot(claim.coefficients.start, 2),
        }),
    );
    assert!(FamilyPlan::new(&two, log_t).is_err());
    let overwritten = |into| {
        let mut ops = case.schedule.ops().to_vec();
        ops.insert(
            first,
            Op::SqueezeIndices {
                count: 1,
                bits: 1,
                into,
            },
        );
        FamilyPlan::new(&rebuilt(&case.schedule, &ops, Some(claim)), log_t)
    };
    assert!(overwritten(claim.coefficients.start).is_err());
    assert!(overwritten(claim.inputs.start).is_ok());
}

// keep: (e) a lowered schedule that skips round 0 is refused before any family launch, though its round 1 alone would pass every step check and fold uninitialized work
#[test]
fn family_run_refuses_a_skipped_round_before_launching() {
    let log_t = 6;
    let case = case(log_t, 1, 18);
    let plan = FamilyPlan::new(&case.schedule, log_t).unwrap();
    let program = program(&case);
    let first = plan.rounds()[0];
    let skipped = without_op(&case.schedule, first);
    assert!(matches!(skipped.ops()[first], Op::Label(_)));
    let lower = |schedule: &Schedule| {
        SchedulePlan::new(
            &mut Shape::new(log_t as u32, 1, Vec::new()),
            schedule.clone(),
        )
        .unwrap()
    };
    let (lowered, lowered_skipped) = (lower(&case.schedule), lower(&skipped));
    assert!(plan.check(&lowered).is_ok());

    let driver = Driver::default();
    let tables = arena(&driver, &case, &program);
    let mut folded = Folded {
        driver: &driver,
        core: core(&plan, &program, tables).unwrap(),
        schedule: &skipped,
        plan: &plan,
        draws: driver.alloc(&vec![F128::zero(); log_t + 1]),
        out: driver.alloc(&[F128::zero(); OUTPUTS]),
    };
    let mut attempt = || {
        let mut values = case.values.clone();
        run_host(&skipped, &mut tape(), &mut values, &mut folded).is_ok()
    };
    let gate = core(&plan, &program, tables).unwrap();
    let refused = gate.preflight(&lowered_skipped, &mut attempt);
    assert!(
        matches!(
            refused,
            Err(ScheduleError::Op { op_index, kind: Failure::TableShape }) if op_index == first
        ),
        "{refused:?}"
    );
    assert!(driver.log.borrow().is_empty(), "launched before refusing");
    // Without the preflight, round 1 of the skipped schedule passes its step checks and launches.
    let _ = attempt();
    assert!(!driver.log.borrow().is_empty());
}

fn program_at(case: &Case, log_t: usize) -> Result<FamilyProgram, ProgramError> {
    let prover = prover(case);
    let Some(HostedDeviceSpec::FamilyReduction(spec)) = prover.device_spec() else {
        unreachable!("a family prover has a family device spec");
    };
    FamilyProgram::new(&spec, log_t)
}

// keep: (e) a step whose leases omit any of the four tables is refused before it launches
#[test]
fn family_steps_refuse_an_unleased_table() {
    let case = case(6, 1, 15);
    let plan = FamilyPlan::new(&case.schedule, 6).unwrap();
    let program = program(&case);
    let driver = Driver::default();
    let tables = arena(&driver, &case, &program);
    let core = core(&plan, &program, tables).unwrap();
    let draws = driver.alloc(&fields(5, 7));
    let out = driver.alloc(&[F128::zero(); OUTPUTS]);
    let index = plan.rounds()[2];
    let step = |omitted, drawn| Fake {
        index,
        op: case.schedule.ops()[index],
        draws,
        drawn,
        out,
        omitted,
    };
    for table in tables.all() {
        assert_eq!(
            core.enqueue(&step(Some(table), 7), &driver),
            Err(Failure::Sink)
        );
    }
    assert_eq!(
        core.enqueue(&step(None, 2), &driver),
        Err(Failure::UnsetValue)
    );
    assert!(driver.log.borrow().is_empty(), "launched before refusing");
    assert_eq!(
        core.enqueue(&step(None, 7), &driver),
        Ok((SUCCESS, DEGREE as u8))
    );
    assert!(!driver.log.borrow().is_empty());
}

// keep: (e) the program refuses banks it cannot lower, including a word index whose column would overflow
#[test]
fn family_program_refuses_unsupported_banks() {
    let phi = vec![[F128::one(); 64]; 2];
    let point = fields(3, 3);
    let bank = BankInput {
        rect: rect(64, 16, 6, 4),
        slot_bits: 1,
        sheet_start: 0,
        word: 1,
        phi: &phi,
        point: &point,
    };
    assert!(FamilyProgram::from_banks(6, [bank]).is_ok());
    let refused = [
        BankInput {
            rect: rect(64, 16, 5, 4),
            ..bank
        },
        BankInput { word: 2, ..bank },
        BankInput {
            word: usize::MAX,
            ..bank
        },
        BankInput {
            rect: rect(64, 24, 6, 4),
            ..bank
        },
        BankInput {
            sheet_start: 128,
            ..bank
        },
        BankInput {
            point: &point[..2],
            ..bank
        },
        BankInput {
            phi: &phi[..1],
            ..bank
        },
    ];
    for bank in refused {
        assert!(FamilyProgram::from_banks(6, [bank]).is_err());
    }
    assert_eq!(
        FamilyProgram::from_banks(
            6,
            [BankInput {
                word: usize::MAX,
                ..bank
            }]
        )
        .unwrap_err(),
        ProgramError::Geometry(0)
    );
    assert_eq!(
        FamilyProgram::from_banks(0, [bank]).unwrap_err(),
        ProgramError::LogT(0)
    );
}

#[cfg(feature = "cuda")]
mod device {
    use super::*;
    use crate::device::{Device, ProofContext};

    /// The arena regions of a family run on one device: the rows, the
    /// program's upload, the work and each lowered schedule.
    struct Regions {
        shape: Shape,
        rows: TableId<F128>,
        jobs: TableId<F128>,
        consts: TableId<F128>,
        work: TableId<F128>,
    }

    impl Regions {
        fn new(case: &Case, program: &FamilyProgram) -> Self {
            let mut shape = Shape::new(case.log_t as u32, 1, Vec::new());
            let lens = [
                packed_rows(case, program).len(),
                program.jobs().len() / 2,
                program.consts().len(),
                program.work_fields(),
            ];
            let [rows, jobs, consts, work] =
                lens.map(|len| shape.table::<F128>(len, 0..=0).unwrap());
            Self {
                shape,
                rows,
                jobs,
                consts,
                work,
            }
        }

        fn lower(&mut self, schedule: &Schedule) -> SchedulePlan {
            SchedulePlan::new(&mut self.shape, schedule.clone()).unwrap()
        }

        fn family(&mut self, case: &Case) -> FamilySchedule {
            FamilySchedule::new(&mut self.shape, &case.schedule, case.log_t).unwrap()
        }

        /// The uploaded rows and zeroed work.
        fn tables(
            &self,
            ctx: &ProofContext,
            case: &Case,
            program: &FamilyProgram,
        ) -> [DeviceTable<F128>; 2] {
            let zeros = vec![F128::zero(); program.work_fields()];
            [
                DeviceTable::from_host(ctx, self.rows, &packed_rows(case, program)).unwrap(),
                DeviceTable::from_host(ctx, self.work, &zeros).unwrap(),
            ]
        }
    }

    /// Runs the family producer on device 0 and compares each mode's receipt
    /// with the CPU prover's.
    fn device_matches_prover(case: &Case) {
        device_matches_program(case, &program(case));
    }

    pub(super) fn device_matches_program(case: &Case, program: &FamilyProgram) {
        let log_t = case.log_t;
        let host = run_host(
            &case.schedule,
            &mut tape(),
            &mut case.values.clone(),
            &mut Host(prover(case)),
        )
        .unwrap();

        let mut regions = Regions::new(case, program);
        let family = regions.family(case);
        let device = Device::new(0, &regions.shape).unwrap();
        let ctx = device.begin().unwrap();
        let [rows, work] = regions.tables(&ctx, case, program);
        let prepared = PreparedFamily::new(&ctx, program, regions.jobs, regions.consts).unwrap();
        let tables = FamilyTables {
            rows: &rows,
            work: &work,
        };
        let producer = ReduceFamily::new(&ctx, &family, &prepared, tables).unwrap();
        let start = EndState::capture(&tape()).unwrap();
        for mode in [TailMode::PerRound, TailMode::Auto] {
            let run = producer.run(&start, &case.values, mode).unwrap();
            assert_eq!(run, host, "log T {log_t}: {mode:?}");
        }
    }

    // keep: (e) on a 5090 the device rounds match the CPU FamilyProver byte for byte, before and after the basis cut and on mask-63 placements
    #[test]
    #[ignore = "device suite: cargo nextest run --run-ignored only -p binary-jolt-cuda (5090 rental)"]
    fn device_family_rounds_match_the_family_prover() {
        for (log_t, log_sheets, seed) in [(6, 1, 21), (9, 2, 22), (14, 1, 23), (16, 0, 24)] {
            device_matches_prover(&case(log_t, log_sheets, seed));
        }
        for (log_t, muls) in [(14, 5 << 10), (19, 458_752)] {
            device_matches_prover(&placement_case(log_t, 63, muls));
        }
    }

    // keep: (e) a device step whose leases omit the work table is refused at its op, and a schedule that skips round 0 is refused at that op before any launch
    #[test]
    #[ignore = "device suite: cargo nextest run --run-ignored only -p binary-jolt-cuda (5090 rental)"]
    fn device_family_refuses_an_unleased_work_table() {
        struct Leasing<'a> {
            inner: Checked<'a, 'a>,
            inputs: Vec<&'a DeviceTable<F128>>,
        }

        impl Producer for Leasing<'_> {
            fn inputs(&self) -> &[&DeviceTable<F128>] {
                &self.inputs
            }

            fn enqueue(&self, step: ProducerStep<'_>) -> Result<(i32, u8), Failure> {
                self.inner.enqueue(step)
            }
        }

        let log_t = 6;
        let case = case(log_t, 1, 25);
        let program = program(&case);
        let mut regions = Regions::new(&case, &program);
        let family = regions.family(&case);
        let first = family.plan().rounds()[0];
        let skipped = regions.lower(&without_op(&case.schedule, first));
        let device = Device::new(0, &regions.shape).unwrap();
        let ctx = device.begin().unwrap();
        let [rows, work] = regions.tables(&ctx, &case, &program);
        let prepared = PreparedFamily::new(&ctx, &program, regions.jobs, regions.consts).unwrap();
        let tables = FamilyTables {
            rows: &rows,
            work: &work,
        };
        let mut producer = ReduceFamily::new(&ctx, &family, &prepared, tables).unwrap();
        let leasing = Leasing {
            inner: Checked(&producer),
            inputs: vec![&rows, &prepared.jobs, &prepared.consts],
        };
        let start = EndState::capture(&tape()).unwrap();
        let refused = producer
            .schedule
            .run(&start, &case.values, &leasing, TailMode::PerRound);
        assert!(
            matches!(
                refused,
                Err(ScheduleError::Op { op_index, kind: Failure::Sink })
                    if op_index == first
            ),
            "{refused:?}"
        );
        // No caller can swap the commands; the run's preflight still checks them.
        producer.schedule = skipped.prepare(&ctx).unwrap();
        let refused = producer.run(&start, &case.values, TailMode::PerRound);
        assert!(
            matches!(
                refused,
                Err(ScheduleError::Op { op_index, kind: Failure::TableShape })
                    if op_index == first
            ),
            "{refused:?}"
        );
    }
}
