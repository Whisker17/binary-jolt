#![expect(clippy::unwrap_used, reason = "fixture failures fail the test")]

use std::cell::RefCell;
use std::ptr;
use std::rc::Rc;

use super::super::compile::Step;
use super::lower::{check_span, JOB_WORDS, LEVEL_WORDS, NONE, TERM_WORDS, VIEW_WORDS};
use super::*;
use crate::device::schedule::reduce_natives::tests::Arena;
use crate::device::schedule::reduce_natives::Memory;
use binary_jolt_arith::keccak::KeccakPartition;
use binary_jolt_kernels::link::{
    ColumnTable, PendingFolds, ProductTerm, RecordKernel, SharedColumnTable, SharedRecordTable,
};
use binary_jolt_kernels::round::{DenseProducts, ProductTerm as DenseTerm};
use binary_jolt_prover::stages::hosted::device::{
    BigintRecordSpec, HostedDeviceSpec, KeccakLinkSpec,
};
use binary_jolt_prover::stages::hosted::{
    prove_standalone, HostedOutcome, HostedProver, OuterProduct,
};
use binary_jolt_transcript::schedule::{
    run_host, BatchClaim, OpSink, ProducerInputs, RoundEncoding, RoundMessage, Values,
};
use binary_jolt_transcript::LaneKeccak;
use binary_jolt_verifier::points::equality_table;
use binary_jolt_verifier::stages::link::record::{RecordCheck, RecordGeometry};
use jolt_field::One;
use jolt_poly::UnivariatePoly;
use jolt_sumcheck::{ProveRounds, SumcheckError};
use jolt_transcript::{protocol_tag, FieldTranscript as _, ProverState, TAG_BYTES};

const TAG: [u8; TAG_BYTES] = protocol_tag(b"hosted record rounds");
const ZERO: F128 = F128::from_raw(0);
const SLOTS: usize = 5;
const CALLS: usize = 3;

fn tape() -> ProverState<LaneKeccak> {
    ProverState::new_with_seed(&TAG.into(), &11u64, [0; 32])
}

fn field(seed: u64) -> F128 {
    let mix = |x: u64| x.wrapping_mul(0x9E37_79B9_7F4A_7C15).rotate_left(29) ^ x;
    F128::from_raw(u128::from(mix(seed)) << 64 | u128::from(mix(!seed)))
}

fn fields(seed: u64, len: usize) -> Vec<F128> {
    (0..len as u64).map(|k| field(seed << 20 | k)).collect()
}

/// A Keccak link member: the `link_table` reads at two flags over `CALLS`
/// calls of `SLOTS` lanes, `live` of them live, whose dead records repeat the
/// padding lanes of `pad`; a lane function; and a read narrowed to slots 2..4
/// and the calls. `sent` lists the glue's output columns.
struct Link {
    kernel: RecordKernel,
    degrees: Vec<usize>,
    sent: Vec<usize>,
}

impl Link {
    fn new(pad: u8, live: usize, sent: Vec<usize>) -> Self {
        let geometry = RecordGeometry::new(CALLS, SLOTS).unwrap();
        let alpha = [field(1), field(2), field(3), field(4)];
        let check = RecordCheck::link_table(geometry, 2, alpha).unwrap();
        let rounds = geometry.rounds();
        let calls = SharedRecordTable::new(CALLS, fields(5, 1 << CALLS), vec![ZERO]).unwrap();
        let lanes = SharedRecordTable::new(SLOTS, fields(6, 1 << SLOTS), vec![ZERO]).unwrap();
        let flags =
            (0..1u8 << CALLS).map(|call| u8::from(usize::from(call) < live && call % 3 != 1));
        let mut tables = vec![
            SharedRecordTable::tensor(lanes, calls).unwrap(),
            SharedRecordTable::indexed(CALLS, flags.collect(), vec![ZERO, F128::one()], vec![ZERO])
                .unwrap(),
            SharedRecordTable::new(CALLS, fields(7, live), vec![ZERO]).unwrap(),
        ];
        for form in 0..6 {
            let mut padding = vec![ZERO; 1 << SLOTS];
            padding[0] = F128::from_raw(u128::from(pad) << form);
            padding[16] = F128::from_raw(0x80 + form as u128);
            let prefix = fields(8 + form as u64, live << SLOTS);
            tables.push(SharedRecordTable::new(rounds, prefix, padding).unwrap());
        }
        let mut variables: Vec<_> = (check.columns().iter())
            .map(|scope| {
                (0..rounds)
                    .map(|round| scope.contains(geometry, round))
                    .collect()
            })
            .collect();
        tables.push(SharedRecordTable::new(rounds, Vec::new(), fields(20, 1 << SLOTS)).unwrap());
        variables.push(vec![true; rounds]);
        tables.push(SharedRecordTable::new(5, fields(21, 19), fields(22, 2)).unwrap());
        variables.push(
            (0..rounds)
                .map(|round| (2..4).contains(&round) || round >= SLOTS)
                .collect(),
        );
        let mut terms: Vec<_> = (check.terms().iter())
            .map(|term| ProductTerm {
                coefficient: term.coefficient,
                factors: term.factors.clone(),
            })
            .collect();
        terms.push(ProductTerm {
            coefficient: field(30),
            factors: vec![0, 3, 4, 9, 10],
        });
        terms.push(ProductTerm {
            coefficient: field(31),
            factors: vec![10, 10, 2],
        });
        Self::from_tables(rounds, tables, variables, terms, sent)
    }

    /// A link member over `tables` scoped by `variables`, at the least degree
    /// of each round.
    fn from_tables(
        rounds: usize,
        tables: Vec<SharedRecordTable>,
        variables: Vec<Vec<bool>>,
        terms: Vec<ProductTerm>,
        sent: Vec<usize>,
    ) -> Self {
        let degrees = (0..rounds)
            .map(|round| {
                let varies = |term: &ProductTerm| {
                    term.factors
                        .iter()
                        .filter(|&&c| variables[c][round])
                        .count()
                };
                terms.iter().map(varies).max().unwrap_or(0).max(1)
            })
            .collect();
        let columns = (tables.into_iter().zip(variables))
            .map(|(table, variables)| SharedColumnTable {
                table,
                variables,
                common_weight: false,
            })
            .collect();
        let kernel = RecordKernel::from_shared(rounds, columns, terms).unwrap();
        Self {
            kernel,
            degrees,
            sent,
        }
    }
}

impl ProveRounds<F128> for Link {
    fn num_rounds(&self) -> usize {
        self.kernel.num_rounds()
    }

    fn prove_round(
        &mut self,
        bind: Option<F128>,
        round: usize,
        claim: F128,
    ) -> Result<UnivariatePoly<F128>, SumcheckError<F128>> {
        self.kernel.prove_round(bind, round, claim)
    }

    fn finish_rounds(&mut self, bind: F128) -> Result<(), SumcheckError<F128>> {
        self.kernel.finish_rounds(bind)
    }
}

impl HostedProver for Link {
    fn device_spec(&self) -> Option<HostedDeviceSpec<'_>> {
        Some(HostedDeviceSpec::KeccakLink(KeccakLinkSpec {
            partition: None,
            kernel: &self.kernel,
            outputs: &self.sent,
            check: None,
        }))
    }

    fn degrees(&self) -> &[usize] {
        &self.degrees
    }

    fn input_claim(&self) -> F128 {
        self.kernel.initial_sum()
    }

    fn pending_folds(&self) -> PendingFolds<'_> {
        self.kernel.pending_folds()
    }

    fn output_claims(&self) -> Result<Vec<F128>, SumcheckError<F128>> {
        let endpoint = self.kernel.endpoint().map_err(SumcheckError::backend)?;
        Ok(self.sent.iter().map(|&column| endpoint[column]).collect())
    }
}

/// A bigint record member: products up to degree 14 over six tables and an
/// indicator bank of `count` indicators, as `bitz::bridge::bigint_record`.
pub(in crate::device::schedule) struct Bigint {
    products: DenseProducts<15>,
    degrees: Vec<usize>,
    input: F128,
    derived_input: bool,
    bank: Vec<u64>,
    count: usize,
    point: Vec<F128>,
}

impl Bigint {
    pub(in crate::device::schedule) fn new(rounds: usize, count: usize) -> Self {
        let records = 1usize << rounds;
        let tables = (0..6).map(|table| fields(40 + table, records)).collect();
        let term = |seed, factors: &[usize]| DenseTerm {
            coefficient: field(seed),
            factors: factors.to_vec(),
        };
        let terms = vec![
            term(41, &[0, 1, 2]),
            term(42, &[0, 3]),
            term(43, &[0, 1, 2, 3, 4, 5, 1, 2, 3, 4, 5, 1, 2, 3]),
            term(44, &[0, 1, 5]),
            term(45, &[]),
        ];
        let products = DenseProducts::new(tables, terms, rounds).unwrap();
        let words = count.div_ceil(64);
        let bank = (0..(records * words) as u64)
            .map(|k| field(k).to_raw() as u64)
            .collect();
        Self {
            input: products.sum(),
            derived_input: false,
            products,
            degrees: vec![14; rounds],
            bank,
            count,
            point: Vec::new(),
        }
    }

    pub(in crate::device::schedule) fn with_derived_input(mut self) -> Self {
        self.derived_input = true;
        self
    }
}

impl ProveRounds<F128> for Bigint {
    fn num_rounds(&self) -> usize {
        self.degrees.len()
    }

    fn prove_round(
        &mut self,
        bind: Option<F128>,
        _: usize,
        _: F128,
    ) -> Result<UnivariatePoly<F128>, SumcheckError<F128>> {
        if let Some(bind) = bind {
            self.products.bind(bind).map_err(SumcheckError::backend)?;
            self.point.push(bind);
        }
        Ok(UnivariatePoly::new(self.products.message()))
    }

    fn finish_rounds(&mut self, bind: F128) -> Result<(), SumcheckError<F128>> {
        self.point.push(bind);
        self.products.bind(bind).map_err(SumcheckError::backend)
    }
}

impl HostedProver for Bigint {
    fn absorbs_input(&self) -> bool {
        !self.derived_input
    }

    fn device_spec(&self) -> Option<HostedDeviceSpec<'_>> {
        let (tables, products) = self.products.device_view();
        Some(HostedDeviceSpec::BigintRecord(BigintRecordSpec {
            tables,
            products,
            indicators: &self.bank,
            indicator_count: self.count,
            words_per_record: self.count.div_ceil(64),
            reduction: None,
        }))
    }

    fn degrees(&self) -> &[usize] {
        &self.degrees
    }

    fn input_claim(&self) -> F128 {
        self.input
    }

    fn output_claims(&self) -> Result<Vec<F128>, SumcheckError<F128>> {
        let weights = equality_table(&self.point).unwrap();
        let words = self.count.div_ceil(64);
        let mut sums = vec![ZERO; self.count];
        for (record, weight) in self.bank.chunks(words).zip(weights) {
            for (c, sum) in sums.iter_mut().enumerate() {
                if record[c / 64] >> (c % 64) & 1 != 0 {
                    *sum += weight;
                }
            }
        }
        Ok(sums)
    }
}

type Make = fn() -> Box<dyn HostedProver>;

const SINGLETONS: [(&str, Make); 2] = [
    ("singleton keccak", || {
        Box::new(Link::from_tables(
            0,
            vec![SharedRecordTable::new(0, vec![field(1)], vec![ZERO]).unwrap()],
            vec![vec![]],
            vec![ProductTerm {
                coefficient: field(2),
                factors: vec![0, 0],
            }],
            vec![0],
        ))
    }),
    ("singleton bigint", || Box::new(Bigint::new(0, 70))),
];

const MEMBERS: [(&str, Make); 4] = [
    ("keccak256", || {
        Box::new(Link::new(0x01, 5, vec![0, 1, 3, 4, 9, 10]))
    }),
    ("sha3_256", || {
        Box::new(Link::new(0x06, 7, (0..11).collect()))
    }),
    ("link without outputs", || {
        Box::new(Link::new(0x01, 8, Vec::new()))
    }),
    ("bigint", || Box::new(Bigint::new(5, 70))),
];

fn carryless<const ROUNDS: u8, const CLASS: u8>() -> Box<dyn HostedProver> {
    let descriptor = binary::oracle::descriptor(10, [0, ROUNDS + 1]);
    binary::oracle::member(&descriptor, 0, CLASS, false).1
}

const ZBC_CASES: [(&str, Make); 8] = [
    ("singleton CLMUL", carryless::<0, 0>),
    ("singleton CLMULH", carryless::<0, 1>),
    ("singleton CLMULR", carryless::<0, 2>),
    ("two CLMUL", carryless::<1, 0>),
    ("two CLMULH", carryless::<1, 1>),
    ("padded CLMUL", carryless::<2, 0>),
    ("padded CLMULH", carryless::<2, 1>),
    ("padded CLMULR", carryless::<2, 2>),
];

/// The fake driver: device memory is one host arena at fake addresses, and each
/// launch runs its kernel's arithmetic there, block by block, and is logged.
#[derive(Default)]
pub(in crate::device::schedule) struct Driver {
    arena: Rc<Arena>,
    log: RefCell<Vec<&'static str>>,
}

fn start(region: Region) -> *const c_void {
    ptr::without_provenance(region.address)
}

impl Driver {
    pub(in crate::device::schedule) fn new(arena: Rc<Arena>) -> Self {
        Self {
            arena,
            log: RefCell::default(),
        }
    }

    pub(in crate::device::schedule) fn regions(&self, image: &RecordImage) -> RecordRegions {
        let [_, _, levels, scratch] = image.fields();
        RecordRegions {
            inputs: self.alloc(&image.inputs),
            meta: self.alloc(&image.meta),
            levels: self.arena.zeros(levels),
            scratch: self.arena.zeros(scratch),
        }
    }

    fn alloc(&self, values: &[F128]) -> Region {
        self.arena.alloc(values)
    }

    fn get(&self, at: *const c_void, index: u64) -> F128 {
        self.arena.read(at, index as usize)
    }

    fn set(&self, at: *const c_void, index: u64, value: F128) {
        self.arena.write(at, index as usize, value);
    }

    fn word(&self, meta: *const c_void, word: u32) -> u32 {
        (self.get(meta, u64::from(word / 4)).to_raw() >> (32 * (word % 4))) as u32
    }

    fn level(
        &self,
        [inputs, meta, levels]: [*const c_void; 3],
        at: u32,
        level: u32,
        row: u64,
    ) -> F128 {
        let w = |k| self.word(meta, at + LEVEL_WORDS as u32 * level + k);
        let base = if w(0) == 0 { inputs } else { levels };
        if row < u64::from(w(2)) {
            if w(5) != NONE {
                let byte = u64::from(w(6)) + row;
                let index = (self.get(meta, byte / 16).to_raw() >> (8 * (byte % 16))) as u8;
                return self.get(inputs, u64::from(w(5) + u32::from(index)));
            }
            return self.get(base, u64::from(w(1)) + row);
        }
        self.get(base, u64::from(w(3)) + (row & u64::from(w(4))))
    }

    fn column(&self, tables: [*const c_void; 3], at: u32, view: u32, x: u64) -> F128 {
        let v = |k| self.word(tables[1], view + k);
        let local = if v(2) != NONE {
            (x >> (v(2) & 0xffff)) & ((1u64 << (v(2) >> 16)) - 1)
        } else {
            let mask = u64::from(v(0)) | u64::from(v(1)) << 32;
            (0..64)
                .filter(|b| mask >> b & 1 != 0)
                .enumerate()
                .fold(0, |local, (k, b)| local | (x >> b & 1) << k)
        };
        (0..v(3)).fold(F128::one(), |value, k| {
            let shape = v(5 + 2 * k);
            let row = (local >> (shape & 0xffff)) & ((1u64 << (shape >> 16)) - 1);
            value * self.level(tables, at, v(4 + 2 * k), row)
        })
    }

    fn fold(&self, a: &FoldArgs) {
        let tables = [a.inputs, a.meta, a.levels];
        let r = self.get(a.challenge, 0);
        for job in 0..a.jobs {
            let w = |k| self.word(a.meta, a.jobs_at + 4 * job + k);
            let src = |k| self.word(a.meta, a.level_at + LEVEL_WORDS as u32 * w(0) + k);
            let dst = |k| self.word(a.meta, a.level_at + LEVEL_WORDS as u32 * w(1) + k);
            let pair = |lo: F128, hi: F128| lo + r * (lo + hi);
            for i in 0..u64::from(w(2)) {
                let at = |row| self.level(tables, a.level_at, w(0), row);
                self.set(
                    a.levels,
                    u64::from(dst(1)) + i,
                    pair(at(2 * i), at(2 * i + 1)),
                );
            }
            let base = if src(0) == 0 { a.inputs } else { a.levels };
            let from = |k| self.get(base, u64::from(src(3)) + k);
            for p in 0..u64::from(w(3)) {
                let value = if src(4) == 0 {
                    from(0)
                } else {
                    pair(from(2 * p), from(2 * p + 1))
                };
                self.set(a.levels, u64::from(dst(3)) + p, value);
            }
        }
    }

    fn round(&self, a: &RoundArgs) {
        let tables = [a.inputs, a.meta, a.levels];
        let threads = u64::from(a.blocks) * THREADS as u64;
        let mut partials = vec![[ZERO; MAX_WIDTH]; a.blocks as usize];
        for i in 0..a.pairs {
            let block = &mut partials[(i % threads / THREADS as u64) as usize];
            for t in 0..a.terms {
                let term = |k| self.word(a.meta, a.terms_at + 4 * t + k);
                let mut p = vec![self.get(a.inputs, u64::from(term(0)))];
                for f in 0..term(2) {
                    let view = a.view_at + VIEW_WORDS as u32 * self.word(a.meta, term(1) + f);
                    let lo = self.column(tables, a.level_at, view, 2 * i);
                    let d = lo + self.column(tables, a.level_at, view, 2 * i + 1);
                    if self.word(a.meta, view) & 1 == 0 {
                        for c in &mut p {
                            *c *= lo;
                        }
                        continue;
                    }
                    p.push(ZERO);
                    for k in (1..p.len()).rev() {
                        p[k] = p[k] * lo + p[k - 1] * d;
                    }
                    p[0] *= lo;
                }
                for (sum, c) in block.iter_mut().zip(p) {
                    *sum += c;
                }
            }
        }
        for (b, block) in partials.iter().enumerate() {
            for (k, &sum) in block.iter().enumerate().take(a.width as usize) {
                self.set(a.partials, (b * MAX_WIDTH + k) as u64, sum);
            }
        }
    }

    fn reply(&self, a: &ReplyArgs) {
        let c = |k: u32| -> F128 {
            let partial = |b| self.get(a.partials, b * MAX_WIDTH as u64 + u64::from(k));
            if k < a.width {
                (0..u64::from(a.blocks)).map(partial).sum()
            } else {
                ZERO
            }
        };
        let coefficient = self.get(a.coefficient, 0);
        for j in 0..=a.degree {
            let from = if j == 0 {
                0
            } else if j == a.degree {
                1
            } else {
                j + 1
            };
            self.set(a.out, u64::from(j), c(from) * coefficient);
        }
    }

    fn indicators(&self, a: &IndicatorArgs) {
        let point: Vec<_> = (0..a.rounds as usize)
            .map(|k| self.get(a.point[k], 0))
            .collect();
        let threads = u64::from(a.blocks) * THREADS as u64;
        for group in 0..u64::from(a.groups) {
            let mut sums = vec![[ZERO; 8]; a.blocks as usize];
            for r in 0..a.records {
                let at = a.bank_at + 2 * (r * u64::from(a.words) + group / 8) as u32;
                let word =
                    u64::from(self.word(a.meta, at)) | u64::from(self.word(a.meta, at + 1)) << 32;
                let bits = word >> (8 * (group % 8)) & 0xff;
                let weight = (point.iter().enumerate())
                    .map(|(k, &x)| if r >> k & 1 != 0 { x } else { F128::one() + x })
                    .product::<F128>();
                for (k, sum) in sums[(r % threads / THREADS as u64) as usize]
                    .iter_mut()
                    .enumerate()
                {
                    if bits >> k & 1 != 0 && group * 8 + (k as u64) < u64::from(a.count) {
                        *sum += weight;
                    }
                }
            }
            for (b, block) in sums.iter().enumerate() {
                for (k, &sum) in block.iter().enumerate() {
                    self.set(
                        a.partials,
                        (group * u64::from(a.blocks) + b as u64) * 8 + k as u64,
                        sum,
                    );
                }
            }
        }
    }
}

impl Kernels for Driver {
    unsafe fn launch(&self, launch: Launch<'_>, _: Handle) -> Status {
        let name = match launch {
            Launch::Fold(a) => {
                self.fold(a);
                "fold"
            }
            Launch::Round(a) => {
                self.round(a);
                "round"
            }
            Launch::Reply(a) => {
                self.reply(a);
                "reply"
            }
            Launch::Endpoint(a) => {
                let tables = [a.inputs, a.meta, a.levels];
                for i in 0..a.len {
                    let column = self.word(a.meta, a.columns_at + i);
                    let view = a.view_at + VIEW_WORDS as u32 * column;
                    self.set(
                        a.out,
                        u64::from(i),
                        self.column(tables, a.level_at, view, 0),
                    );
                }
                "endpoint"
            }
            Launch::Indicators(a) => {
                self.indicators(a);
                "indicators"
            }
            Launch::Collect(a) => {
                for i in 0..a.len {
                    let (c, blocks) = (u64::from(a.first + i), u64::from(a.blocks));
                    let partial = |b| self.get(a.partials, (c / 8 * blocks + b) * 8 + c % 8);
                    self.set(a.out, u64::from(i), (0..blocks).map(partial).sum());
                }
                "collect"
            }
        };
        self.log.borrow_mut().push(name);
        SUCCESS
    }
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
            .then(|| start(self.draws).wrapping_byte_add(draw * size_of::<F128>()))
            .ok_or(Failure::UnsetValue)
    }

    fn input(&self, table: Region) -> Result<*const c_void, Failure> {
        (self.omitted != Some(table))
            .then(|| start(table))
            .ok_or(Failure::Sink)
    }

    fn destination(&self) -> (*mut c_void, Handle) {
        (start(self.out).cast_mut(), ptr::null_mut())
    }
}

/// One member's program and CPU proof.
struct Case {
    make: Make,
    program: RecordProgram,
    schedule: Schedule,
    values: Values,
    wire: Vec<Vec<F128>>,
    outcome: HostedOutcome,
    next: F128,
}

fn host_shape() -> Shape {
    Shape::new(16, 1, Vec::new())
}

impl Case {
    fn new(make: Make, shape: &mut Shape) -> Self {
        let member = make();
        let degrees = member.degrees().to_vec();
        let image = RecordImage::lower(&member.device_spec().unwrap(), &degrees).unwrap();
        let schedule = standalone_schedule(&degrees, image.outputs().len()).unwrap();
        let program = RecordProgram::new(shape, image, schedule.clone(), 0..=0).unwrap();
        let mut transcript = tape();
        let rounds = degree_schedule(&degrees).unwrap();
        let (recorded, mut outcomes) =
            prove_standalone(vec![make()], rounds, &mut transcript).unwrap();
        let wire = (recorded.proof.round_polynomials.iter())
            .map(|poly| poly.coeffs_except_linear_term().to_vec())
            .collect();
        Self {
            make,
            values: program.values(member.input_claim()),
            program,
            schedule,
            wire,
            outcome: outcomes.pop().unwrap(),
            next: transcript.challenge().unwrap(),
        }
    }

    fn host(make: Make) -> Self {
        Self::new(make, &mut host_shape())
    }

    fn image(&self) -> &RecordImage {
        self.program.image()
    }

    fn plan(&self) -> &RecordPlan {
        self.program.plan()
    }

    /// Checks a device run against the CPU proof: every round message, the
    /// outputs, the transcript after the batch and the completed outcome.
    fn check(&self, run: &Run, transcript: &mut ProverState<LaneKeccak>, name: &str) {
        let compressed: Vec<_> = run
            .records
            .rounds
            .iter()
            .map(|m| m.compressed.clone())
            .collect();
        assert_eq!(compressed, self.wire, "{name}: wire");
        assert_eq!(
            run.records.computed, self.outcome.output_claims,
            "{name}: outputs"
        );
        assert_eq!(
            transcript.challenge().ok(),
            Some(self.next),
            "{name}: transcript"
        );
        let terminal = self.program.terminal(run).unwrap();
        let point = self.program.batch_point(run).unwrap();
        let done = terminal.complete((self.make)(), point, None).unwrap();
        let fields = |o: &HostedOutcome| {
            (
                o.point.clone(),
                o.coefficient,
                o.scale,
                o.final_claim,
                o.output_claims.clone(),
            )
        };
        assert_eq!(fields(&done), fields(&self.outcome), "{name}: outcome");
    }

    fn regions(&self, driver: &Driver) -> RecordRegions {
        driver.regions(self.image())
    }
}

/// Drives a record core on the fake driver as the host executor's producer.
struct Device<'a> {
    driver: &'a Driver,
    core: RecordCore<'a, Region>,
    plan: &'a RecordPlan,
    schedule: &'a Schedule,
    draws: Region,
    out: Region,
    outputs: Vec<F128>,
}

impl Device<'_> {
    fn run(&self, index: usize, squeezed: &[F128], len: usize) -> Result<Vec<F128>, Failure> {
        for (k, &draw) in squeezed.iter().enumerate() {
            self.driver.set(start(self.draws), k as u64, draw);
        }
        let step = Fake {
            index,
            op: self.schedule.ops()[index],
            draws: self.draws,
            drawn: squeezed.len(),
            out: self.out,
            omitted: None,
        };
        let (status, _) = self.core.enqueue(&step, self.driver)?;
        (status == SUCCESS).then_some(()).ok_or(Failure::Sink)?;
        Ok((0..len as u64)
            .map(|k| self.driver.get(start(self.out), k))
            .collect())
    }
}

impl OpSink for Device<'_> {
    fn round_message(
        &mut self,
        round: u32,
        inputs: ProducerInputs<'_>,
    ) -> Result<RoundMessage, Failure> {
        let steps = self.plan.steps().iter();
        let (index, degree) = (steps.filter_map(|&(index, step)| match step {
            RecordStep::Round { degree, .. } => Some((index, degree)),
            RecordStep::Terminal { .. } => None,
        }))
        .nth(round as usize)
        .ok_or(Failure::Sink)?;
        let mut reply = self.run(index, inputs.recorded.squeezed, degree + 1)?;
        let omitted = reply.pop().ok_or(Failure::Sink)?;
        Ok(RoundMessage {
            compressed: reply,
            omitted,
        })
    }

    fn computed_field(&mut self, _: u32, inputs: ProducerInputs<'_>) -> Result<F128, Failure> {
        let k = inputs.recorded.computed.len();
        let (index, first, len) = (self.plan.steps().iter())
            .find_map(|&(index, step)| match step {
                RecordStep::Terminal { first, len } if (first..first + len).contains(&k) => {
                    Some((index, first, len))
                }
                _ => None,
            })
            .ok_or(Failure::Sink)?;
        if k == first {
            self.outputs = self.run(index, inputs.recorded.squeezed, len)?;
        }
        Ok(self.outputs[k - first])
    }
}

/// Runs `case` on the fake driver; returns the run, its transcript and the
/// launch log.
fn fake_run(case: &Case) -> (Run, ProverState<LaneKeccak>, Vec<&'static str>) {
    run_program(&case.program, &case.schedule, case.values.clone())
}

fn run_program(
    program: &RecordProgram,
    schedule: &Schedule,
    mut values: Values,
) -> (Run, ProverState<LaneKeccak>, Vec<&'static str>) {
    let driver = Driver::default();
    let image = program.image();
    let core = RecordCore::new(program.plan(), image, driver.regions(image)).unwrap();
    let mut device = Device {
        driver: &driver,
        core,
        plan: program.plan(),
        schedule,
        draws: driver.alloc(&vec![ZERO; image.rounds() + 1]),
        out: driver.alloc(&[ZERO; 256]),
        outputs: Vec::new(),
    };
    let mut transcript = tape();
    let run = run_host(schedule, &mut transcript, &mut values, &mut device).unwrap();
    let log = driver.log.take();
    (run, transcript, log)
}

#[cfg(not(feature = "cuda"))]
impl RecordImage {
    pub(crate) fn check_occupied(member: &dyn HostedProver) {
        let degrees = member.degrees();
        let image = Self::lower_strict(&member.device_spec().unwrap(), degrees).unwrap();
        let schedule = standalone_schedule(degrees, image.outputs.len()).unwrap();
        let program =
            RecordProgram::new(&mut host_shape(), image, schedule.clone(), 0..=0).unwrap();
        let (run, _, _) = run_program(&program, &schedule, program.values(member.input_claim()));
        let terminal = program.terminal(&run).unwrap();
        if degrees.is_empty() {
            assert_eq!(terminal.final_claim, member.input_claim());
            assert_eq!(terminal.output_claims, member.output_claims().unwrap());
        }
    }
}

pub(super) fn check_projection(member: Box<dyn HostedProver>) -> HostedOutcome {
    let image = RecordImage::lower(&member.device_spec().unwrap(), member.degrees()).unwrap();
    check_image(member, image)
}

// keep: (d) The product image must match CPU rounds, endpoint and transcript for every live prefix.
#[test]
fn outer_product_prefixes_match_cpu() {
    use binary_jolt_verifier::stages::hosted::HostedMember;

    for (n, capacity) in [(0, 1), (3, 5), (9, 257)] {
        let tau = fields(7, n);
        let bound = RecordImage::outer_product_caps(n, capacity).unwrap();
        for live in [0, 1, capacity] {
            let rows = (0..live as u64)
                .map(|i| {
                    let [a, b, h] = [field(i), field(i + 1), field(i + 2)];
                    [a, b, a * b + h, h]
                })
                .collect::<Vec<_>>();
            let image = RecordImage::outer_product(&tau, &rows).unwrap();
            assert!(bound.fits(image.caps()));
            if live == capacity {
                assert_eq!(image.caps(), bound);
            }
            let product = OuterProduct {
                rows: &rows,
                tau: &tau,
            };
            let outcome = check_image(product.fixture_member().unwrap(), image);
            assert_eq!(outcome.point.len(), n);
            let values = outcome.output_claims.try_into().unwrap();
            assert_eq!(
                product
                    .check(values)
                    .expected_final_claim(&outcome.point)
                    .unwrap(),
                outcome.final_claim
            );
        }
    }
    assert!(RecordImage::outer_product(&[], &[[ZERO; 4]; 2]).is_err());
    assert!(RecordImage::outer_product_caps(0, 2).is_err());
}

fn check_image(member: Box<dyn HostedProver>, image: RecordImage) -> HostedOutcome {
    let degrees = member.degrees();
    let schedule = standalone_schedule(degrees, image.outputs().len()).unwrap();
    let program = RecordProgram::new(&mut host_shape(), image, schedule.clone(), 0..=0).unwrap();
    let (run, mut transcript, _) =
        run_program(&program, &schedule, program.values(member.input_claim()));
    let mut cpu = tape();
    let rounds = degree_schedule(degrees).unwrap();
    let (proof, mut outcomes) = prove_standalone(vec![member], rounds, &mut cpu).unwrap();
    assert!(run
        .records
        .rounds
        .iter()
        .map(|p| p.compressed.as_slice())
        .eq(proof
            .proof
            .round_polynomials
            .iter()
            .map(|p| p.coeffs_except_linear_term())));
    let outcome = outcomes.pop().unwrap();
    assert_eq!(run.records.computed, outcome.output_claims);
    let next: F128 = cpu.challenge().unwrap();
    assert_eq!(transcript.challenge().ok(), Some(next));
    let terminal = program.terminal(&run).unwrap();
    assert_eq!(terminal.final_claim, outcome.final_claim);
    assert_eq!(program.batch_point(&run).unwrap(), outcome.point);
    outcome
}

mod checks;
