#![expect(clippy::unwrap_used, reason = "fixture failures fail the test")]

use std::ffi::c_void;
use std::ptr;
use std::sync::Arc;

use binary_jolt_arith::{Addon, Configuration, CycleFacts, Layout as TraceGeometry};
use binary_jolt_kernels::router::cycle::{RouterCycleMember, RouterRoundPlan, RoutersCycleCore};
use binary_jolt_kernels::router::lift::{lift_plan, source_lift_deferred, LiftPlan};
use binary_jolt_kernels::router::shape::{synthetic_router_shapes, RouterShape};
use binary_jolt_kernels::source::layout::TraceLayout;
use binary_jolt_kernels::source::trace::TraceView;
use binary_jolt_kernels::source::{CycleSource, OptionalGroup, PrepareRequest, ValidatedTrace};
use binary_jolt_kernels::synth::{SynthProfile, SyntheticTrace};
use binary_jolt_pcs::backend::CheckedCommitShape;
use binary_jolt_prover::key::StaticBytecode;
use binary_jolt_prover::optimized::routers::router_shapes;
use binary_jolt_prover::plane::{BinaryJoltWitness, WitnessTraceRef};
use binary_jolt_prover::test_programs::{program_facts_under, Program};
use binary_jolt_transcript::schedule::{
    run_host, BatchClaim, Channel, OpSink, ProducerInputs, RoundEncoding, RoundMessage, Run,
    ValueRange, Values,
};
use binary_jolt_transcript::LaneKeccak;
use binary_jolt_verifier::commitment::BitsGeometry;
use binary_jolt_verifier::program::ProgramMode;
use binary_jolt_verifier::public::routes::RouteTensors;
use binary_jolt_verifier::whir::params::{ParameterSet, TraceOpening};
use jolt_sumcheck::{GroupMemberInput, GroupedRounds, ProveRounds};
use jolt_transcript::{protocol_tag, ProverState, TAG_BYTES};

use super::model::{Driver, ROUND_SUM};
use super::state::FIELDS;
use super::*;
use crate::device::budget::ROUTER_CYCLES;
use crate::device::{fits, ConstantSuffix, ExpandCapacity, DEVICE_BYTES};

/// A named change to a good set of regions.
type Tamper = (&'static str, fn(&mut Regions<Region>));

const TAG: [u8; TAG_BYTES] = protocol_tag(b"folded router cycles");
const ZERO: F128 = F128::from_raw(0);
const ONE: F128 = F128::from_raw(1);
/// The factor positions of each role, as `WeightedRoles::columns` orders them.
const ROLE_FACTORS: [&[usize]; SHAPES] = [&[0], &[1, 2, 3], &[1, 2, 4], &[1, 5], &[6, 7]];

fn tape() -> ProverState<LaneKeccak> {
    ProverState::new_with_seed(&TAG.into(), &11u64, [0; 32])
}

fn field(seed: u64) -> F128 {
    let mix = |x: u64| x.wrapping_mul(0x9E37_79B9_7F4A_7C15).rotate_left(29) ^ x;
    F128::from_raw(u128::from(mix(seed)) << 64 | u128::from(mix(!seed)))
}

fn point(len: usize, seed: u64) -> Vec<F128> {
    (0..len as u64).map(|k| field(seed << 16 | k)).collect()
}

/// The value at `point` of the multilinear extension of `column`.
fn evaluate(column: &[F128], point: &[F128]) -> F128 {
    let weights = equality(point);
    column.iter().zip(&weights).map(|(&v, &w)| v * w).sum()
}

/// Slot layout of a synthetic `router.cycles` schedule: the member claims,
/// the batching draws, one challenge per round, then the terminal outputs.
#[derive(Clone, Copy)]
struct Layout {
    log_t: usize,
    members: usize,
    outputs: usize,
}

impl Layout {
    fn challenges(self) -> u32 {
        2 * self.members as u32
    }

    fn out(self) -> u32 {
        self.challenges() + self.log_t as u32
    }

    fn slots(self) -> u32 {
        self.out() + self.outputs as u32
    }
}

/// The batch claim of `layout`: member claims, then the batching draws.
fn batch_claim(layout: Layout) -> BatchClaim {
    let members = layout.members as u32;
    BatchClaim {
        inputs: ValueRange {
            start: 0,
            len: members,
        },
        coefficients: ValueRange {
            start: members,
            len: members,
        },
    }
}

/// The batch at `layout`: draws, rounds of degree `degree` and challenges,
/// then the outputs in absorbs of `split` fields and the rest.
fn schedule_with(layout: Layout, degree: usize, split: usize) -> Schedule {
    build(layout, degree, split, batch_claim(layout), None)
}

/// [`schedule_with`] under `claim`, with `extra` first when given.
fn build(
    layout: Layout,
    degree: usize,
    split: usize,
    claim: BatchClaim,
    extra: Option<Op>,
) -> Schedule {
    let rounds = Rounds {
        degree,
        encoding: RoundEncoding::Private,
        digests: 0,
    };
    build_with(layout, rounds, split, claim, extra)
}

/// How [`build_with`] encodes its rounds, and the digest slots it declares.
#[derive(Clone, Copy)]
struct Rounds {
    degree: usize,
    encoding: RoundEncoding,
    digests: u32,
}

/// [`build`] with `rounds`.
fn build_with(
    layout: Layout,
    rounds: Rounds,
    split: usize,
    claim: BatchClaim,
    extra: Option<Op>,
) -> Schedule {
    let Rounds {
        degree,
        encoding,
        digests,
    } = rounds;
    let mut builder = Schedule::builder(layout.slots(), digests, 0);
    let members = layout.members as u32;
    if let Some(op) = extra {
        builder.push(op).unwrap();
    }
    builder
        .push(Op::Squeeze {
            into: ValueRange {
                start: members,
                len: members,
            },
        })
        .unwrap();
    for round in 0..layout.log_t as u32 {
        builder
            .push(Op::AbsorbRound {
                round,
                form: RoundForm::Plain { degree },
                encoding,
            })
            .unwrap();
        builder
            .push(Op::Squeeze {
                into: ValueRange {
                    start: layout.challenges() + round,
                    len: 1,
                },
            })
            .unwrap();
    }
    let split = split.min(layout.outputs) as u32;
    for (start, len) in [(0, split), (split, layout.outputs as u32 - split)] {
        builder
            .push(Op::Absorb {
                channel: Channel::Public,
                values: ValueRange {
                    start: layout.out() + start,
                    len,
                },
                source: FieldSource::Computed,
            })
            .unwrap();
    }
    builder.build(Some(claim)).unwrap()
}

fn schedule(layout: Layout) -> Schedule {
    schedule_with(layout, DEGREE, SHAPES)
}

fn plan_for(layout: Layout, additive: bool) -> Result<RouterCyclesPlan, ScheduleError> {
    RouterCyclesPlan::new(&schedule(layout), layout.log_t, additive)
}

struct ResidentOpenings {
    rows: Vec<u64>,
    columns: Vec<(RouterCyclesOpening, Vec<F128>)>,
    prefix: usize,
}

/// A trace with its five router shapes and the CPU's lift.
struct Fixture<S: CycleSource = SyntheticTrace> {
    log_t: usize,
    trace: ValidatedTrace<S>,
    shapes: Vec<RouterShape>,
    x: Vec<F128>,
    r_cycle: Vec<F128>,
    unit: RouterRoundPlan,
    image: RouterCyclesImage,
    /// Each column at every cycle, unscaled: sources, factors, then the flag.
    dense: Vec<Vec<F128>>,
    flags: Option<Vec<bool>>,
    resident: Option<ResidentOpenings>,
}

impl Fixture {
    fn new(log_t: usize, seed: u64, additive: bool) -> Self {
        let rows = 1 << log_t.saturating_sub(2);
        let source =
            Arc::new(SyntheticTrace::new(SynthProfile::AllRows, log_t, rows, seed).unwrap());
        let flags = additive.then(|| {
            (0..source.cycles())
                .map(|c| source.bytecode_index(c) % 3 == 1)
                .collect::<Vec<_>>()
        });
        let shapes = synthetic_router_shapes().unwrap();
        Self::from_trace(source.clone(), shapes, seed, flags, |lift, unit| {
            RouterCyclesImage::compile(source.as_ref(), lift, unit, additive).unwrap()
        })
    }
}

impl<S: CycleSource> Fixture<S> {
    fn from_trace(
        source: Arc<S>,
        shapes: Vec<RouterShape>,
        seed: u64,
        flags: Option<Vec<bool>>,
        compile: impl FnOnce(&LiftPlan, &RouterRoundPlan) -> RouterCyclesImage,
    ) -> Self {
        let log_t = source.cycles().ilog2() as usize;
        let trace = ValidatedTrace::new(source.clone()).unwrap();
        let x = point(17, seed);
        let mut r_cycle = point(log_t, seed + 1);
        if seed % 3 == 2 {
            // A singular coordinate: round 0's linear factor has `l1 = 0`.
            r_cycle[0] = ZERO;
        }
        let unit_members: Vec<_> = (0..SHAPES)
            .map(|slot| GroupMemberInput {
                slot,
                coefficient: ONE,
                input_claim: ZERO,
            })
            .collect();
        let unit = RouterRoundPlan::new(&shapes, &x, &unit_members).unwrap();
        let lift = lift_plan(&trace, &shapes, &x).unwrap();
        let image = compile(&lift, &unit);
        let (deferred, _) = source_lift_deferred(&trace, &shapes, &x, |_| true).unwrap();
        let mut dense = deferred.materialize_tables();
        for (table, &column) in unit.tables().iter().zip(unit.columns()) {
            dense.push(
                (0..source.cycles())
                    .map(|c| source.digit(column, c).map_or(ZERO, |d| table[d]))
                    .collect(),
            );
        }
        if let Some(flags) = &flags {
            dense.push(
                flags
                    .iter()
                    .map(|&f| F128::from_raw(u128::from(f)))
                    .collect(),
            );
        }
        Self {
            log_t,
            trace,
            shapes,
            x,
            r_cycle,
            unit,
            image,
            dense,
            flags,
            resident: None,
        }
    }

    fn layout(&self) -> Layout {
        Layout {
            log_t: self.log_t,
            members: SHAPES,
            outputs: self.resident.as_ref().map_or(
                SHAPES + FACTORS + usize::from(self.flags.is_some()),
                |resident| resident.columns.len(),
            ),
        }
    }

    fn plan(&self) -> RouterCyclesPlan {
        let layout = self.layout();
        let additive = self.flags.is_some();
        if let Some(resident) = &self.resident {
            let openings: Vec<_> = resident
                .columns
                .iter()
                .map(|(opening, _)| *opening)
                .collect();
            RouterCyclesPlan::build(
                &schedule(layout),
                self.log_t,
                additive,
                std::array::from_fn(|i| i),
                Some(&openings),
            )
            .unwrap()
        } else {
            plan_for(layout, additive).unwrap()
        }
    }

    /// Each shape's honest claim at `r_cycle`.
    fn claims(&self) -> Vec<F128> {
        let weights = equality(&self.r_cycle);
        let roles = self.unit.roles();
        let mut claims = vec![ZERO; SHAPES];
        for (role, factors) in ROLE_FACTORS.iter().enumerate() {
            let shape = roles.sources()[role];
            claims[shape] = (0..1 << self.log_t)
                .map(|c| {
                    let mut selector: F128 = (factors.iter())
                        .map(|&p| self.dense[SHAPES + roles.columns()[p]][c])
                        .product();
                    if role == 4 && self.flags.is_some() {
                        selector += self.dense[COLUMNS - 1][c];
                    }
                    weights[c] * self.dense[shape][c] * selector
                })
                .sum();
        }
        claims
    }

    fn values(&self) -> Values {
        let layout = self.layout();
        let mut fields = vec![None; layout.slots() as usize];
        for (slot, claim) in self.claims().into_iter().enumerate() {
            fields[slot] = Some(claim);
        }
        Values::new(fields, Vec::new())
    }

    fn optional_group(&self) -> OptionalGroup {
        let request = PrepareRequest {
            present: vec![],
            optional: vec![RoutersCycleCore::columns(&self.shapes)],
        };
        let (_, mut groups) =
            ValidatedTrace::prepare(Arc::clone(self.trace.source()), request).unwrap();
        groups.optional.remove(0)
    }
}

fn resident_fixture(additive: bool, compress_suffix: bool) -> Fixture<TraceView<u64>> {
    resident_fixture_at(6, additive, compress_suffix)
}

fn resident_fixture_at(
    log_t: u8,
    additive: bool,
    compress_suffix: bool,
) -> Fixture<TraceView<u64>> {
    let configuration = if additive {
        Configuration::RV64I.with(Addon::Xgf128)
    } else {
        Configuration::RV64I
    };
    let (_, _, mut witness, mut facts) = program_facts_under(
        Program::ByteCopy,
        log_t,
        ProgramMode::Committed,
        configuration,
    );
    if additive {
        let bytecode = (**witness.bytecode()).clone().with_continuations().unwrap();
        let pad_pc = bytecode.pad_pc().unwrap();
        let [.., penultimate, last] = facts.as_mut_slice() else {
            unreachable!("ByteCopy runs at least two cycles");
        };
        penultimate.next_pc = pad_pc;
        *last = CycleFacts {
            bytecode_index: bytecode.pad_index().unwrap() as u32,
            next_pc: pad_pc,
            ..CycleFacts::default()
        };
        let layout = TraceGeometry::new_with_configuration(
            bytecode.log_K(),
            witness.layout().log_K_ram(),
            witness.layout().lowest_address(),
            configuration,
        )
        .unwrap();
        witness = BinaryJoltWitness::from_facts(
            layout,
            StaticBytecode::new(Arc::new(bytecode)).unwrap(),
            &facts,
            witness.initial_ram().to_vec(),
        )
        .unwrap();
    }
    let WitnessTraceRef::Narrow(trace) = witness.trace() else {
        unreachable!("fixture digits fit in a word");
    };
    let source = trace.view();
    let layout = witness.layout();
    let columns = TraceLayout::new(layout);
    let bytecode = witness.bytecode().rows();
    let routes = RouteTensors::lane(layout, false).unwrap();
    let shapes = router_shapes(&columns, layout, &routes).unwrap();
    let flags = additive.then(|| {
        let flags: Vec<_> = (0..source.cycles())
            .map(|c| bytecode[source.bytecode_index(c)].exit)
            .collect();
        assert_eq!(flags.iter().filter(|&&exit| exit).count(), 1);
        flags
    });
    let mut fixture = Fixture::from_trace(Arc::clone(source), shapes, 1560, flags, |lift, unit| {
        let program = Arc::new(ResidentProgram::new(lift, unit, &columns, bytecode).unwrap());
        let reference =
            RouterCyclesImage::compile_resident(lift, unit, additive, &columns, &program).unwrap();
        let mut shape = Shape::new(u32::from(log_t), 1, Vec::new());
        let device = ResidentProgram::declare(&mut shape, lift, unit, &columns, bytecode).unwrap();
        let compact =
            RouterCyclesImage::compile_resident(lift, unit, additive, &columns, &device).unwrap();
        let prefix = compact.values();
        let args = compact.args();
        assert_eq!(args.rows as usize, prefix.len());
        assert_eq!(args.endpoints as usize, prefix.len() + 5 * bytecode.len());
        assert_eq!(
            compact.device_fields(),
            prefix.len() + 10 * bytecode.len() + 5
        );
        let recipes = &prefix[prefix.len() - 25..];
        let expected = reference.values();
        for (row, packed) in device.packed().as_chunks::<3>().0.iter().enumerate() {
            let lift_word = |word: u64| {
                (0..8)
                    .map(|i| prefix[i * 256 + ((word >> (8 * i)) & 255) as usize])
                    .sum::<F128>()
            };
            let words = [packed[0], packed[1]].map(F128::to_raw);
            let values = [
                words[0] as u64,
                (words[0] >> 64) as u64,
                words[1] as u64,
                (words[1] >> 64) as u64,
            ]
            .map(lift_word);
            let endpoint = reference.args().endpoints as usize + 1 + 5 * row;
            assert_eq!(values, expected[endpoint..endpoint + 4]);
            assert_eq!(packed[2], expected[endpoint + 4]);
            for (s, recipe) in recipes.as_chunks::<5>().0.iter().enumerate() {
                let value = recipe[0]
                    + recipe[1..]
                        .iter()
                        .zip(values)
                        .map(|(&c, w)| c * w)
                        .sum::<F128>();
                assert_eq!(
                    value,
                    expected[reference.args().rows as usize + row * SHAPES + s]
                );
            }
        }
        reference
    });
    let lift = lift_plan(&fixture.trace, &fixture.shapes, &fixture.x).unwrap();
    let words = [
        (
            RouterCyclesOpening::Word(SourceWord::Rs1Value),
            (0..source.cycles())
                .map(|c| {
                    lift.lift()
                        .evaluate(source.trace_word(TraceLayout::rs1_value(), c))
                })
                .collect(),
        ),
        (
            RouterCyclesOpening::Word(SourceWord::PC),
            (0..source.cycles())
                .map(|c| {
                    lift.lift()
                        .evaluate(source.bytecode_word(TraceLayout::pc(), source.bytecode_index(c)))
                })
                .collect(),
        ),
    ];
    let factors = [
        (Factor::Variant, columns.variant()),
        (Factor::Pos(0), columns.pos(0).unwrap()),
        (Factor::AccessKind, columns.access_kind()),
        (Factor::ShouldBranch, columns.should_branch()),
    ]
    .map(|(factor, column)| {
        let index = fixture
            .unit
            .columns()
            .iter()
            .position(|&c| c == column)
            .unwrap();
        (
            RouterCyclesOpening::Factor(factor),
            fixture.dense[SHAPES + index].clone(),
        )
    });
    let mut openings: Vec<_> = words.into_iter().chain(factors).collect();
    if additive {
        openings.push((
            RouterCyclesOpening::Exit,
            fixture.dense[COLUMNS - 1].clone(),
        ));
    }
    fixture.resident = Some(ResidentOpenings {
        rows: witness.bits().as_flattened().to_vec(),
        columns: openings,
        prefix: if compress_suffix {
            ConstantSuffix::of_reader(&trace.reader(), source.cycles())
                .unwrap()
                .start
        } else {
            source.cycles()
        },
    });
    fixture
}

/// The CPU reference: the weighted `RoutersCycleCore` for the native
/// members, and the dense columns' values at the final point for the outputs.
struct Reference<'a, S: CycleSource> {
    fixture: &'a Fixture<S>,
    core: RoutersCycleCore,
    members: Vec<RouterCycleMember>,
    claim: F128,
    message: Vec<F128>,
    outputs: Vec<F128>,
}

impl<'a, S: CycleSource> Reference<'a, S> {
    fn new(fixture: &'a Fixture<S>) -> Self {
        let (deferred, _) =
            source_lift_deferred(&fixture.trace, &fixture.shapes, &fixture.x, |_| true).unwrap();
        let mut core = RoutersCycleCore::new(
            fixture.optional_group(),
            &fixture.shapes,
            &fixture.r_cycle,
            &fixture.x,
            deferred.materialize_tables(),
        )
        .unwrap();
        if let Some(flags) = &fixture.flags {
            let branch = fixture.unit.roles().sources()[4];
            core = core.with_additive(branch, flags.clone()).unwrap();
        }
        let members = core.members();
        Self {
            fixture,
            core,
            members,
            claim: ZERO,
            message: Vec::new(),
            outputs: Vec::new(),
        }
    }

    /// Configures the core for round 0 under draws `squeezed` and `claims`,
    /// and returns the batched claim.
    fn configure(&mut self, squeezed: &[F128], claims: &[F128]) -> F128 {
        let inputs: Vec<_> = (0..SHAPES)
            .map(|slot| GroupMemberInput {
                slot,
                coefficient: squeezed[slot],
                input_claim: claims[slot],
            })
            .collect();
        self.core.configure(&inputs).unwrap();
        inputs.iter().map(|i| i.coefficient * i.input_claim).sum()
    }

    /// Round `round`'s wire `[c0, c2, c3, c4, c5, c1]` under draws `squeezed`.
    fn round(&mut self, round: usize, squeezed: &[F128]) -> [F128; DEGREE + 1] {
        let bind = round.checked_sub(1).map(|k| squeezed[SHAPES + k]);
        self.claim = match bind {
            None => self.configure(squeezed, &self.fixture.claims()),
            Some(r) => (self.message.iter().rev()).fold(ZERO, |v, &c| v * r + c),
        };
        let message = self.core.prove_round(bind, round, self.claim).unwrap();
        for member in &mut self.members {
            member.accept_group_round(bind, round).unwrap();
        }
        let mut total = message.coefficients().to_vec();
        total.resize(DEGREE + 1, ZERO);
        self.message = total.clone();
        [total[0], total[2], total[3], total[4], total[5], total[1]]
    }

    /// The outputs at the final point, after checking every CPU member's
    /// terminal values against them.
    fn outputs(&mut self, squeezed: &[F128]) -> Vec<F128> {
        let fixture = self.fixture;
        let point = &squeezed[SHAPES..SHAPES + fixture.log_t];
        let last = point[fixture.log_t - 1];
        self.core.finish_rounds(last).unwrap();
        for member in &mut self.members {
            member.accept_group_finish(last).unwrap();
        }
        let outputs: Vec<F128> = fixture.dense.iter().map(|c| evaluate(c, point)).collect();
        let roles = fixture.unit.roles();
        for (role, factors) in ROLE_FACTORS.iter().enumerate() {
            let shape = roles.sources()[role];
            let (source, mut selectors) = self.members[shape].final_values().unwrap();
            assert_eq!(source, outputs[shape], "shape {shape} source");
            let mut expected: Vec<_> = (factors.iter())
                .map(|&p| outputs[SHAPES + roles.columns()[p]])
                .collect();
            if role == 4 && fixture.flags.is_some() {
                assert_eq!(selectors.pop(), Some(outputs[COLUMNS - 1]), "additive");
            }
            selectors.sort_unstable_by_key(|v| v.to_raw());
            expected.sort_unstable_by_key(|v| v.to_raw());
            assert_eq!(selectors, expected, "shape {shape} selectors");
        }
        if let Some(resident) = &fixture.resident {
            resident
                .columns
                .iter()
                .map(|(_, column)| evaluate(column, point))
                .collect()
        } else {
            outputs
        }
    }
}

/// A schedule step with draw `k` at field `k` of `draws`, the first `drawn`
/// set, leasing every region but `omitted`, with the schedule's status field
/// at `status`.
#[derive(Clone, Copy)]
struct Step {
    index: usize,
    op: Op,
    draws: Region,
    drawn: usize,
    out: Region,
    status: Region,
    omitted: Option<Region>,
}

fn address(region: Region, index: usize) -> *const c_void {
    ptr::without_provenance(region.address + index * size_of::<F128>())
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
            .then(|| address(self.draws, draw))
            .ok_or(Failure::UnsetValue)
    }

    fn input(&self, table: Region) -> Result<*const c_void, Failure> {
        (self.omitted != Some(table))
            .then(|| address(table, 0))
            .ok_or(Failure::Sink)
    }

    fn destination(&self) -> (*mut c_void, Handle) {
        (address(self.out, 0).cast_mut(), ptr::null_mut())
    }
}

impl StatusField for Step {
    fn status(&self) -> *mut c_void {
        address(self.status, 0).cast_mut()
    }
}

/// The fake-driver arena of a fixture's run.
fn regions<S: CycleSource>(
    driver: &Driver,
    fixture: &Fixture<S>,
    plan: &RouterCyclesPlan,
) -> Regions<Region> {
    let source = fixture.trace.source().as_ref();
    let cycles = source.cycles();
    let words: Vec<_> = (0..source.trace_words())
        .map(|w| {
            driver.u64s(
                &(0..cycles)
                    .map(|c| source.trace_word(w, c))
                    .collect::<Vec<_>>(),
            )
        })
        .collect();
    let indices: Vec<u32> = (0..cycles)
        .map(|c| source.bytecode_index(c) as u32)
        .collect();
    let index = driver.u32s(&indices);
    let resident = fixture.resident.as_ref().map(|fixture| {
        let mut addresses = [0; MAX_WORDS];
        for (address, word) in addresses.iter_mut().zip(&words) {
            *address = word.address as u64;
        }
        RouterCyclesResident {
            words: addresses,
            index: index.address as u64,
            rows: driver.u64s(&fixture.rows).address as u64,
            image: 0,
            image_bytes: 0,
            image_endpoints: 0,
            row_count: 0,
            endpoint: 0,
            cycles,
            prefix: fixture.prefix,
            word_count: words.len(),
            sheets: fixture.rows.len() / (4 * cycles),
            crossings: [0; 2],
            history_fault: 0,
        }
    });
    let digits = (resident.is_none() && fixture.image.layout().digits != 0)
        .then(|| driver.u64s(&digit_words(source, &fixture.image)));
    let flags = fixture
        .flags
        .as_ref()
        .filter(|_| resident.is_none())
        .map(|flags| {
            let mut words = vec![0_u64; cycles.div_ceil(64)];
            for (c, _) in flags.iter().enumerate().filter(|(_, &f)| f) {
                words[c / 64] |= 1 << (c % 64);
            }
            driver.u64s(&words)
        });
    let mut public = fixture.r_cycle.clone();
    public.extend(fixture.claims());
    public.extend(plan.cycle_equality(&fixture.r_cycle).unwrap());
    let [a, b] = plan.bank_fields();
    Regions {
        words,
        index,
        digits,
        flags,
        image: driver.fields(fixture.image.values()),
        public: driver.fields(&public),
        banks: [driver.zeros(a * COLUMNS), driver.zeros(b * COLUMNS)],
        state: driver.zeros(FIELDS),
        resident,
        endpoint: resident.map(|_| driver.zeros(endpoint_fields(plan.log_t()))),
    }
}

/// The folded producer on the fake driver.
struct Folded<'a> {
    driver: &'a Driver,
    core: RouterCyclesCore<'a, Region>,
    plan: &'a RouterCyclesPlan,
    draws: Region,
    out: Region,
    status: Region,
    outputs: Vec<F128>,
    out_slot: u32,
}

impl<'a> Folded<'a> {
    fn new<S: CycleSource>(
        driver: &'a Driver,
        fixture: &'a Fixture<S>,
        plan: &'a RouterCyclesPlan,
        tables: Regions<Region>,
    ) -> Self {
        let core = RouterCyclesCore::new(plan, &fixture.image, tables).unwrap();
        let layout = fixture.layout();
        Self {
            driver,
            core,
            plan,
            draws: driver.zeros(layout.members + layout.log_t),
            out: driver.zeros(COLUMNS),
            status: driver.zeros(1),
            outputs: Vec::new(),
            out_slot: layout.out(),
        }
    }

    /// Runs op `index` under draws `squeezed` and reads `len` outputs.
    fn run(&self, index: usize, squeezed: &[F128], len: usize) -> Result<Vec<F128>, Failure> {
        for (k, &draw) in squeezed.iter().enumerate() {
            self.driver.set(self.draws.address as u64, k as u64, draw);
        }
        let op = self.plan.ops[self.plan.steps.iter().position(|s| s.0 == index).unwrap()];
        let step = Step {
            index,
            op,
            draws: self.draws,
            drawn: squeezed.len(),
            out: self.out,
            status: self.status,
            omitted: None,
        };
        let (status, _) = self.core.enqueue(&step, self.driver)?;
        (status == SUCCESS).then_some(()).ok_or(Failure::Sink)?;
        let out = self.out.address as u64;
        Ok((0..len as u64).map(|k| self.driver.get(out, k)).collect())
    }

    fn round(&self, round: usize, squeezed: &[F128]) -> Result<Vec<F128>, Failure> {
        let index = (self.plan.steps().iter())
            .find_map(|&(index, step)| {
                matches!(step, RouterCyclesStep::Round { round: r, .. } if r == round)
                    .then_some(index)
            })
            .ok_or(Failure::Sink)?;
        self.run(index, squeezed, DEGREE + 1)
    }

    /// The schedule's status field: zero unless a step failed the batch.
    fn status(&self) -> F128 {
        self.driver.get(self.status.address as u64, 0)
    }
}

impl OpSink for Folded<'_> {
    fn round_message(
        &mut self,
        round: u32,
        inputs: ProducerInputs<'_>,
    ) -> Result<RoundMessage, Failure> {
        let wire = self.round(round as usize, inputs.recorded.squeezed)?;
        Ok(RoundMessage {
            compressed: wire[..DEGREE].to_vec(),
            omitted: wire[DEGREE],
        })
    }

    fn computed_field(&mut self, slot: u32, inputs: ProducerInputs<'_>) -> Result<F128, Failure> {
        let offset = slot.checked_sub(self.out_slot).ok_or(Failure::Sink)? as usize;
        let (index, first, len) = (self.plan.steps().iter())
            .find_map(|&(index, step)| match step {
                RouterCyclesStep::Terminal { first, len, .. }
                    if (first..first + len).contains(&offset) =>
                {
                    Some((index, first, len))
                }
                _ => None,
            })
            .ok_or(Failure::Sink)?;
        if offset == first {
            let values = self.run(index, inputs.recorded.squeezed, len)?;
            self.outputs.truncate(first);
            self.outputs.extend(values);
        }
        self.outputs.get(offset).copied().ok_or(Failure::Sink)
    }
}

impl<S: CycleSource> OpSink for Reference<'_, S> {
    fn round_message(
        &mut self,
        round: u32,
        inputs: ProducerInputs<'_>,
    ) -> Result<RoundMessage, Failure> {
        let wire = self.round(round as usize, inputs.recorded.squeezed);
        Ok(RoundMessage {
            compressed: wire[..DEGREE].to_vec(),
            omitted: wire[DEGREE],
        })
    }

    fn computed_field(&mut self, slot: u32, inputs: ProducerInputs<'_>) -> Result<F128, Failure> {
        let offset = (slot - self.fixture.layout().out()) as usize;
        if self.outputs.is_empty() {
            self.outputs = self.outputs(inputs.recorded.squeezed);
        }
        self.outputs.get(offset).copied().ok_or(Failure::Sink)
    }
}

/// The CPU reference run and the fake-driver run of `fixture`'s schedule, and
/// the driver's launch log.
fn runs(fixture: &Fixture) -> (Run, Run, Vec<&'static str>) {
    let driver = Driver::default();
    let (host, device) = runs_with_driver(fixture, &driver);
    (host, device, driver.log.take())
}

fn runs_with_driver<S: CycleSource>(fixture: &Fixture<S>, driver: &Driver) -> (Run, Run) {
    let schedule = schedule(fixture.layout());
    let plan = fixture.plan();
    let mut reference = Reference::new(fixture);
    let host = run_host(
        &schedule,
        &mut tape(),
        &mut fixture.values(),
        &mut reference,
    )
    .unwrap();
    let tables = regions(driver, fixture, &plan);
    let mut folded = Folded::new(driver, fixture, &plan, tables);
    let device = run_host(&schedule, &mut tape(), &mut fixture.values(), &mut folded).unwrap();
    assert_eq!(folded.status(), ZERO, "status");
    (host, device)
}

/// The launches a run of `plan` enqueues, in order.
fn launches(plan: &RouterCyclesPlan) -> Vec<&'static str> {
    let mut log = Vec::new();
    for &(_, step) in plan.steps() {
        match step {
            RouterCyclesStep::Round { round, .. } => {
                if round == 0 {
                    log.push("configure");
                }
                log.push("round");
                log.push("finish");
            }
            RouterCyclesStep::Terminal { .. } => log.push("terminal"),
        }
    }
    log
}

// keep: (e) from log T 1 to 10 the fake-driver run of the five native members matches the CPU's weighted RoutersCycleCore byte for byte, messages and terminal values, with and without the branch's additive column
#[test]
fn native_rounds_match_the_cpu_router_cycles_core() {
    for log_t in [1, 2, 3, 4, 5, 6, 7, 10] {
        for additive in [false, true] {
            let fixture = Fixture::new(log_t, 1500 + log_t as u64, additive);
            let (host, device, log) = runs(&fixture);
            assert_eq!(device, host, "log T {log_t}, additive {additive}");
            assert_eq!(log, launches(&fixture.plan()), "log T {log_t}");
        }
    }
}

fn check_resident_image_transfers(fixture: &Fixture<TraceView<u64>>) {
    use crate::device::{Device, DeviceTelemetry};

    let reference = fixture.image.resident.as_ref().unwrap();
    let layout = TraceLayout::new(&reference.origin().layout);
    let mut shape = Shape::new(fixture.log_t as u32, 1, Vec::new());
    let lift = lift_plan(&fixture.trace, &fixture.shapes, &fixture.x).unwrap();
    let program =
        ResidentProgram::declare(&mut shape, &lift, &fixture.unit, &layout, reference.rows())
            .unwrap();
    let stream = StreamInputs::new(program.shared_rows(), program.origin());
    let additive = fixture.flags.is_some();
    let image =
        RouterCyclesImage::compile_resident(&lift, &fixture.unit, additive, &layout, &program)
            .unwrap();
    let id = shape
        .table(image.device_fields(), ROUTER_CYCLES..=ROUTER_CYCLES)
        .unwrap();
    #[cfg(feature = "cuda")]
    let device = Device::new(0, &shape).unwrap();
    #[cfg(not(feature = "cuda"))]
    let device = Device::emulated(&shape).unwrap();
    let ctx = device.begin().unwrap();
    let members = (0..SHAPES)
        .map(|slot| GroupMemberInput {
            slot,
            coefficient: ONE,
            input_claim: ZERO,
        })
        .collect::<Vec<_>>();
    for cut in 0..3 {
        let x = point(17, 2300 + cut);
        let lift = lift_plan(&fixture.trace, &fixture.shapes, &x).unwrap();
        let unit = RouterRoundPlan::new(&fixture.shapes, &x, &members).unwrap();
        let image =
            RouterCyclesImage::compile_resident(&lift, &unit, additive, &layout, &program).unwrap();
        let before = DeviceTelemetry::local();
        let staged = DeviceImage::prepare(&ctx, id, &image, Some(&stream)).unwrap();
        let delta = DeviceTelemetry::local().since(before);
        let fixed = if cut == 0 { program.packed().len() } else { 0 };
        assert_eq!(delta.h2d_bytes, (image.values().len() + fixed) as u64 * 16);
        assert_eq!(delta.d2h_bytes, 0);
        assert_eq!(staged.table.len(), image.device_fields());
        #[cfg(feature = "cuda")]
        {
            assert_eq!(delta.launches, 1);
            let expected =
                RouterCyclesImage::compile_resident(&lift, &unit, additive, &layout, reference)
                    .unwrap();
            let actual = staged.table.to_host().unwrap();
            let start = expected.args().rows as usize;
            let end = start + SHAPES * reference.rows().len();
            assert_eq!(
                &actual[image.args().rows as usize..image.args().endpoints as usize],
                &expected.values()[start..end]
            );
            assert_eq!(
                &actual[image.args().endpoints as usize..],
                &expected.values()[expected.args().endpoints as usize..]
            );
        }
    }
}

// keep: (b) resident round 2 writes the bank consumed by round 3, with and without the additive Exit column
#[test]
fn resident_round_two_bank_handoff_matches_cpu() {
    for additive in [false, true] {
        let fixture = resident_fixture(additive, false);
        #[cfg(not(feature = "cuda"))]
        check_resident_image_transfers(&fixture);
        let driver = Driver::default();
        let (host, device) = runs_with_driver(&fixture, &driver);
        assert_eq!(device, host, "additive {additive}");
        let rounds = driver.rounds.borrow();
        let (write, read) = (&rounds[2], &rounds[3]);
        assert_eq!((write.decoded, write.bound, read.decoded), (1, 2, 0));
        assert_ne!(write.rows, 0);
        assert_eq!((write.digits, write.flags), (0, 0));
        assert_ne!(write.write, 0);
        assert_eq!(
            (read.read, read.read_stride),
            (write.write, write.write_stride)
        );
    }
}

// keep: (d) a contracted padding suffix preserves all round and opening bytes against the dense CPU prover
#[test]
fn resident_constant_suffix_matches_dense_cpu() {
    let fixture = resident_fixture(false, true);
    let driver = Driver::default();
    let (host, device) = runs_with_driver(&fixture, &driver);
    assert_eq!(device, host);
    let rounds = driver.rounds.borrow();
    assert!(rounds[0].prefix_pairs + 1 < rounds[0].pairs);
    assert!(rounds[3].read_last + 1 < 4 * rounds[3].pairs);
}

// keep: (e) a singular cycle coordinate (`l1 = 0` at round 0) recovers `q(1)` from the reply, as the CPU does
#[test]
fn singular_rounds_match_the_cpu() {
    for log_t in [2, 5] {
        let fixture = Fixture::new(log_t, 1502 + 3 * log_t as u64, true);
        assert_eq!(fixture.r_cycle[0], ZERO);
        let (host, device, _) = runs(&fixture);
        assert_eq!(device, host, "log T {log_t}");
    }
}

// keep: (e) the endpoint remains available when a later cycle coordinate is zero or a bind cancels prefix equality
#[test]
fn later_singular_rounds_match_the_cpu() {
    for zero_coordinate in [true, false] {
        let mut fixture = Fixture::new(6, 1551, true);
        if zero_coordinate {
            fixture.r_cycle[4] = ZERO;
        }
        let plan = fixture.plan();
        let driver = Driver::default();
        let tables = regions(&driver, &fixture, &plan);
        let folded = Folded::new(&driver, &fixture, &plan, tables);
        let mut reference = Reference::new(&fixture);
        let mut draws = point(SHAPES + fixture.log_t, 1552);
        if !zero_coordinate {
            draws[SHAPES + 1] = ONE + fixture.r_cycle[1];
        }
        for round in 0..fixture.log_t {
            let prefix = &draws[..SHAPES + round];
            assert_eq!(
                folded.round(round, prefix).unwrap(),
                reference.round(round, prefix)
            );
        }
        assert_eq!(folded.status(), ZERO);
    }
}

// keep: (e) a singular round whose claim misses `l0 q(0)` sets the schedule status to RoundSum at its op, which the receipt reports, where the CPU refuses the round; an honest claim leaves the status clear
#[test]
fn inconsistent_singular_claims_fail_the_batch() {
    let log_t = 5;
    let fixture = Fixture::new(log_t, 1517, true);
    assert_eq!(fixture.r_cycle[0], ZERO);
    let plan = fixture.plan();
    let driver = Driver::default();
    let tables = regions(&driver, &fixture, &plan);
    let folded = Folded::new(&driver, &fixture, &plan, tables.clone());
    let squeezed = point(SHAPES, 1517);
    let honest = Reference::new(&fixture).round(0, &squeezed);
    assert_eq!(folded.round(0, &squeezed).unwrap(), honest);
    assert_eq!(folded.status(), ZERO, "honest claim");
    let mut claims = fixture.claims();
    for (shape, claim) in claims.iter_mut().enumerate() {
        *claim += field(1900 + shape as u64);
    }
    for (shape, &claim) in claims.iter().enumerate() {
        let at = (log_t + shape) as u64;
        driver.set(tables.public.address as u64, at, claim);
    }
    let _ = folded.round(0, &squeezed).unwrap();
    let index = plan.steps()[0].0;
    let status = u128::from(ROUND_SUM) << 64 | (index as u128 + 1);
    assert_eq!(folded.status(), F128::from_raw(status));
    // A later round keeps the first failure.
    let _ = folded
        .round(1, &[&squeezed[..], &[field(1999)]].concat())
        .unwrap();
    assert_eq!(folded.status(), F128::from_raw(status));

    let mut shape = Shape::new(log_t as u32, 1, Vec::new());
    let lowered = SchedulePlan::new(&mut shape, schedule(fixture.layout())).unwrap();
    let mut data = vec![ZERO; lowered.data_len];
    data[0] = folded.status();
    assert!(matches!(
        lowered.receipt(&data),
        Err(ScheduleError::Op { op_index, kind: Failure::RoundSum }) if op_index == index
    ));
    let mut reference = Reference::new(&fixture);
    let claim = reference.configure(&squeezed, &claims);
    assert!(reference.core.prove_round(None, 0, claim).is_err(), "CPU");
}

// keep: (e) a zero member coefficient drops that role, as the CPU's weighted configuration does, and its factor stays unscaled
#[test]
fn zero_coefficients_match_the_cpu() {
    let log_t = 5;
    for zero in 0..SHAPES {
        let fixture = Fixture::new(log_t, 1700 + zero as u64, true);
        let plan = fixture.plan();
        let driver = Driver::default();
        let tables = regions(&driver, &fixture, &plan);
        let folded = Folded::new(&driver, &fixture, &plan, tables);
        let mut reference = Reference::new(&fixture);
        let mut squeezed = point(SHAPES, 1700 + zero as u64);
        squeezed[zero] = ZERO;
        for round in 0..log_t {
            assert_eq!(
                folded.round(round, &squeezed).unwrap(),
                reference.round(round, &squeezed),
                "zero {zero}, round {round}"
            );
            squeezed.push(field(1800 + round as u64));
        }
        let index = plan.steps().last().unwrap().0;
        let RouterCyclesStep::Terminal { first, len, .. } = plan.steps().last().unwrap().1 else {
            unreachable!("the plan ends in a terminal");
        };
        let mut outputs = folded
            .run(plan.steps()[log_t].0, &squeezed, SHAPES)
            .unwrap();
        outputs.extend(folded.run(index, &squeezed, len).unwrap());
        assert_eq!(first, SHAPES);
        assert_eq!(outputs, reference.outputs(&squeezed), "zero {zero}");
    }
}

// keep: (c) the plan accepts exactly the five-member router.cycles batch shape with private rounds, takes its member coefficients from the schedule's batch claim, and fails closed on every other
#[test]
fn plan_fails_closed_on_other_schedules() {
    let layout = Layout {
        log_t: 4,
        members: SHAPES,
        outputs: SHAPES + FACTORS + 1,
    };
    let plan = plan_for(layout, true).unwrap();
    assert_eq!(plan.steps().len(), layout.log_t + 2);
    assert_eq!(plan.first_write(), 3);
    assert_eq!(plan.batch_claim(), batch_claim(layout));
    assert_eq!(plan.coefficients, [0, 1, 2, 3, 4]);
    let refused = |schedule: &Schedule, log_t: usize, additive| {
        RouterCyclesPlan::new(schedule, log_t, additive).is_err()
    };
    let primary = schedule(layout);
    // Canonical grinds follow the absorbed message and precede the bind.
    let with_grinds = |nonce_offset| {
        let mut builder = Schedule::builder(layout.slots(), 0, layout.log_t as u32 + 1);
        for &op in primary.ops() {
            builder.push(op).unwrap();
            if let Op::AbsorbRound { round, .. } = op {
                builder
                    .push(Op::Grind {
                        bits: 1,
                        nonce: round + nonce_offset,
                    })
                    .unwrap();
            }
        }
        builder.build(Some(batch_claim(layout))).unwrap()
    };
    assert!(!refused(&with_grinds(0), 4, true), "canonical grinds");
    assert!(refused(&with_grinds(1), 4, true), "wrong grind nonce index");
    assert!(refused(&primary, 5, true), "log T");
    assert!(refused(&primary, 3, true), "log T");
    assert!(refused(&primary, 4, false), "outputs");
    assert!(refused(&primary, 0, true), "empty");
    let max = usize::from(LOG_T_MAX);
    let at_max = Layout {
        log_t: max,
        ..layout
    };
    let above_max = Layout {
        log_t: max + 1,
        ..layout
    };
    assert!(plan_for(at_max, true).is_ok());
    assert!(plan_for(above_max, true).is_err());
    let degree = schedule_with(layout, DEGREE - 1, SHAPES);
    assert!(refused(&degree, 4, true), "degree");
    let public = Rounds {
        degree: DEGREE,
        encoding: RoundEncoding::PublicWords { prefix: 1 },
        digests: 0,
    };
    let public = build_with(layout, public, SHAPES, batch_claim(layout), None);
    assert!(refused(&public, 4, true), "public words");
    for members in [SHAPES + 1, SHAPES + 6] {
        let many = Layout { members, ..layout };
        assert!(refused(&schedule(many), 4, true), "{members} members");
    }
    // The batch claim decides which draws weight the members.
    let claim = batch_claim(layout);
    let range = |start, len| ValueRange { start, len };
    let with = |claim: BatchClaim| build(layout, DEGREE, SHAPES, claim, None);
    let late = BatchClaim {
        inputs: range(0, 2),
        coefficients: range(layout.challenges(), 2),
    };
    let undrawn = BatchClaim {
        inputs: range(layout.members as u32, layout.members as u32),
        coefficients: range(0, layout.members as u32),
    };
    let drawn_inputs = BatchClaim {
        inputs: claim.coefficients,
        ..claim
    };
    let few = BatchClaim {
        inputs: range(0, SHAPES as u32 - 1),
        coefficients: range(layout.members as u32, SHAPES as u32 - 1),
    };
    for (name, claim) in [
        ("late draw", late),
        ("undrawn", undrawn),
        ("drawn input", drawn_inputs),
        ("few members", few),
    ] {
        assert!(refused(&with(claim), 4, true), "{name}");
    }
    // A coefficient slot drawn twice before round 0 takes its later draw.
    let redrawn = Op::Squeeze {
        into: claim.coefficients,
    };
    let twice = build(layout, DEGREE, SHAPES, claim, Some(redrawn));
    let shifted = RouterCyclesPlan::new(&twice, 4, true).unwrap();
    assert_eq!(shifted.coefficients, [5, 6, 7, 8, 9]);
    let extra = build(layout, DEGREE, SHAPES, claim, Some(Op::AbsorbWord(7)));
    assert!(refused(&extra, 4, true), "other op");
    // Every op outside the plan, or a different op at a planned index, is refused.
    let (index, step) = plan.steps()[1];
    assert_eq!(plan.step_for(index, primary.ops()[index]), Ok(step));
    assert_eq!(
        plan.step_for(index + 1, primary.ops()[index + 1]),
        Err(Failure::Sink)
    );
    assert_eq!(
        plan.step_for(index, Op::AbsorbWord(0)),
        Err(Failure::TableShape)
    );
}

// keep: (b) an oversized squeeze returns a typed error before allocating draw records
#[test]
fn plan_rejects_oversized_squeeze() {
    let layout = Layout {
        log_t: 1,
        members: SHAPES,
        outputs: SHAPES + FACTORS,
    };
    let start = SHAPES as u32;
    let len = u32::MAX - 32;
    let mut builder = Schedule::builder(start + len, 0, 0);
    for op in [
        Op::Squeeze {
            into: ValueRange { start, len },
        },
        Op::AbsorbRound {
            round: 0,
            form: RoundForm::Plain { degree: DEGREE },
            encoding: RoundEncoding::Private,
        },
        Op::Squeeze {
            into: ValueRange { start, len: 1 },
        },
        Op::Absorb {
            channel: Channel::Public,
            values: ValueRange {
                start: layout.out(),
                len: layout.outputs as u32,
            },
            source: FieldSource::Computed,
        },
    ] {
        builder.push(op).unwrap();
    }
    let schedule = builder.build(Some(batch_claim(layout))).unwrap();
    assert!(matches!(
        RouterCyclesPlan::new(&schedule, layout.log_t, false),
        Err(ScheduleError::Op {
            op_index: 0,
            kind: Failure::TableShape,
        })
    ));
}

// keep: (c) the core refuses short, read-only or overlapping tables, and a word count, digit or flag table the image does not match
#[test]
fn core_fails_closed_on_bad_tables() {
    let fixture = Fixture::new(4, 1900, true);
    let plan = fixture.plan();
    let driver = Driver::default();
    let good = regions(&driver, &fixture, &plan);
    assert!(RouterCyclesCore::new(&plan, &fixture.image, good.clone()).is_ok());
    let tampers: Vec<Tamper> = vec![
        ("short bank a", |t| {
            t.banks[0] = Region {
                fields: t.banks[0].fields - 1,
                ..t.banks[0]
            }
        }),
        ("short bank b", |t| {
            t.banks[1] = Region {
                fields: t.banks[1].fields - 1,
                ..t.banks[1]
            }
        }),
        ("short state", |t| {
            t.state = Region {
                fields: t.state.fields - 1,
                ..t.state
            }
        }),
        ("short public", |t| {
            t.public = Region {
                fields: t.public.fields - 1,
                ..t.public
            }
        }),
        ("read-only state", |t| {
            t.state = Region {
                read_only: true,
                ..t.state
            }
        }),
        ("read-only bank", |t| {
            t.banks[1] = Region {
                read_only: true,
                ..t.banks[1]
            }
        }),
        ("overlap", |t| {
            t.banks[1] = Region {
                address: t.banks[0].address,
                ..t.banks[1]
            }
        }),
        ("words", |t| t.words.truncate(t.words.len() - 1)),
        ("word length", |t| t.words[0].len -= 1),
        ("index length", |t| t.index.len -= 1),
        ("digits", |t| t.digits = None),
        ("flags", |t| t.flags = None),
    ];
    for (name, tamper) in tampers {
        let mut tables = good.clone();
        tamper(&mut tables);
        assert!(
            RouterCyclesCore::new(&plan, &fixture.image, tables).is_err(),
            "{name}"
        );
    }
}

// keep: (c) a step holding other than the planned draws, or missing a lease, launches nothing
#[test]
fn unset_draws_and_unleased_tables_launch_nothing() {
    let fixture = Fixture::new(4, 1910, true);
    let plan = fixture.plan();
    let driver = Driver::default();
    let tables = regions(&driver, &fixture, &plan);
    let core = RouterCyclesCore::new(&plan, &fixture.image, tables.clone()).unwrap();
    let draws = driver.zeros(32);
    let out = driver.zeros(COLUMNS);
    let status = driver.zeros(1);
    for &(index, step) in plan.steps() {
        let op = schedule(fixture.layout()).ops()[index];
        let needed = match step {
            RouterCyclesStep::Round { round, .. } => SHAPES + round,
            RouterCyclesStep::Terminal { bind, .. } => bind + 1,
        };
        let enqueue_at = |drawn, omitted| Step {
            index,
            op,
            draws,
            drawn,
            out,
            status,
            omitted,
        };
        driver.log.borrow_mut().clear();
        assert_eq!(plan.draws_at(step), needed, "op {index}");
        for drawn in [needed - 1, needed + 1] {
            assert!(
                core.enqueue(&enqueue_at(drawn, None), &driver).is_err(),
                "op {index}: {drawn} draws"
            );
        }
        let used: Vec<_> = match step {
            RouterCyclesStep::Round { round, .. } => {
                let mut used = vec![tables.image, tables.public, tables.state];
                if round >= plan.first_write() {
                    used.push(tables.banks[usize::from(!plan.writes_a(round))]);
                }
                if round > plan.first_write() {
                    used.push(tables.banks[usize::from(!plan.writes_a(round - 1))]);
                }
                used
            }
            RouterCyclesStep::Terminal { .. } => {
                let last = plan.log_t() - 1;
                vec![
                    tables.banks[usize::from(!plan.writes_a(last))],
                    tables.state,
                ]
            }
        };
        for table in used {
            assert_eq!(
                core.enqueue(&enqueue_at(needed, Some(table)), &driver),
                Err(Failure::Sink),
                "op {index}: {table:?}"
            );
        }
        assert!(driver.log.borrow().is_empty(), "op {index}: launched");
    }
    assert_eq!(driver.get(status.address as u64, 0), ZERO, "status");
}

// keep: (d) at log T 26 both banks take 42 bytes per cycle, within the 63 that the arena plan reserves for router.cycles native and links
#[test]
fn banks_fit_the_router_cycles_reservation() {
    let cycles = 1_u64 << 26;
    assert_eq!(bank_bytes(26), 42 * cycles);
    for log_t in 1..=30 {
        let bytes = bank_bytes(log_t);
        assert!(
            bytes <= 63 * (1 << log_t) + 2 * 2 * COLUMNS as u64 * 16,
            "log T {log_t}"
        );
    }
    let plan = plan_for(
        Layout {
            log_t: 26,
            members: SHAPES,
            outputs: SHAPES + FACTORS,
        },
        false,
    )
    .unwrap();
    assert_eq!(plan.bank_fields(), [1 << 23, 1 << 22]);
    assert!(FIELDS * size_of::<F128>() < 2 << 20);
}

// keep: (d) every launch argument matches its CUDA struct size, and a log T 26 run takes 55 launches
#[test]
fn argument_layouts_and_launch_count() {
    assert_eq!(size_of::<ImageArgs>(), 920);
    assert_eq!(size_of::<RoundArgs>(), 1192);
    assert_eq!(size_of::<ConfigureArgs>(), 216);
    assert_eq!(size_of::<FinishArgs>(), 104);
    assert_eq!(size_of::<EndpointArgs>(), 1328);
    assert_eq!(size_of::<TerminalArgs>(), 1112);
    let plan = plan_for(
        Layout {
            log_t: 26,
            members: SHAPES,
            outputs: SHAPES + FACTORS,
        },
        false,
    )
    .unwrap();
    assert_eq!(launches(&plan).len(), 1 + 2 * 26 + 2);
    assert_eq!(plan.producer_launches(), 55);
}

// keep: (b) the program lowers the schedule it validated and refuses an image or shape that does not match it; a log T 26 batch is 29 interpreter and 55 producer kernels, no grinds, in 57 spans
#[test]
fn program_binds_the_schedule_and_counts_graph_nodes() {
    let fixture = Fixture::new(4, 2100, true);
    let layout = fixture.layout();
    let program = |log_t: u32, schedule: Schedule, image: RouterCyclesImage| {
        let mut shape = Shape::new(log_t, 1, Vec::new());
        RouterCyclesProgram::new(&mut shape, schedule, image, 0..=0)
    };
    let bound = program(4, schedule(layout), fixture.image.clone()).unwrap();
    assert_eq!(bound.plan(), &fixture.plan());
    let nodes = bound.graph_nodes();
    let rounds = layout.log_t;
    assert_eq!(
        nodes,
        GraphNodes {
            interpreters: rounds + 3,
            producer: 1 + 2 * rounds + 2,
            grinds: 0,
            spans: 2 * (rounds + 2) + 1,
        }
    );
    assert_eq!(nodes.producer, launches(&fixture.plan()).len());
    let plain = Fixture::new(4, 2101, false);
    let image = || fixture.image.clone();
    assert!(program(5, schedule(layout), image()).is_err(), "log T");
    assert!(
        program(4, schedule(layout), plain.image.clone()).is_err(),
        "additive"
    );
    let members = Layout {
        members: SHAPES + 1,
        ..layout
    };
    assert!(program(4, schedule(members), image()).is_err(), "members");
    assert!(program(4, schedule(plain.layout()), plain.image.clone()).is_ok());

    let layout = Layout {
        log_t: 26,
        members: SHAPES,
        outputs: SHAPES + FACTORS,
    };
    let plan = plan_for(layout, false).unwrap();
    let mut shape = Shape::new(26, 1, Vec::new());
    let lowered = SchedulePlan::new(&mut shape, schedule(layout)).unwrap();
    let nodes = graph_nodes(&lowered, &plan);
    assert_eq!(
        nodes,
        GraphNodes {
            interpreters: 29,
            producer: 55,
            grinds: 0,
            spans: 57,
        }
    );
    assert_eq!(nodes.total(), 29 + 55);
}

// keep: (b) a program refused before or after it declares its tables leaves the shape's plan, and so its peak, unchanged, and the corrected program then plans as on a fresh shape
#[test]
fn refused_programs_leave_the_shape_unchanged() {
    let image = Fixture::new(4, 2200, true).image;
    let layout = Layout {
        log_t: 20,
        members: SHAPES,
        outputs: SHAPES + FACTORS + 1,
    };
    let live = 0..=9;
    let mut shape = Shape::new(20, 1, Vec::new());
    let before = fits(&shape).unwrap();
    let declare = |shape: &mut Shape, schedule| {
        RouterCyclesProgram::new(shape, schedule, image.clone(), live.clone())
    };
    // Public-word rounds are refused before any table is declared.
    let public = Rounds {
        degree: DEGREE,
        encoding: RoundEncoding::PublicWords { prefix: 1 },
        digests: 0,
    };
    let public = build_with(layout, public, SHAPES, batch_claim(layout), None);
    assert!(declare(&mut shape, public).is_err(), "public words");
    assert_eq!(fits(&shape).unwrap(), before, "public words");
    // The lowering refuses a data table past `u32` slots after the router
    // plan accepted the schedule and the program declared its tables.
    let wide = Rounds {
        degree: DEGREE,
        encoding: RoundEncoding::Private,
        digests: u32::MAX / 2,
    };
    let wide = build_with(layout, wide, SHAPES, batch_claim(layout), None);
    assert!(RouterCyclesPlan::new(&wide, layout.log_t, true).is_ok());
    assert!(declare(&mut shape, wide).is_err(), "lowering");
    assert_eq!(fits(&shape).unwrap(), before, "lowering");

    assert!(declare(&mut shape, schedule(layout)).is_ok());
    let mut fresh = Shape::new(20, 1, Vec::new());
    assert!(declare(&mut fresh, schedule(layout)).is_ok());
    let (after, expected) = (fits(&shape).unwrap(), fits(&fresh).unwrap());
    assert_eq!(after.bytes(), expected.bytes());
    assert_eq!(after.tables.len(), expected.tables.len());
    assert!(after.bytes() > before.bytes(), "the program's tables count");
}

// keep: (d) at log T 26 the native program with the additive column declares its 42-byte banks plus 2 bytes per packed digit per cycle, and the whole plan with the WHIR commit, spartan.outer, trace expansion, the estimated router.cycles region and these tables stays within the 31 GiB arena
#[test]
fn native_program_fits_the_t26_arena() {
    let log_t = 26;
    let image = Fixture::new(4, 2300, true).image;
    let commit = CheckedCommitShape::trace(
        BitsGeometry { log_rows: log_t },
        ParameterSet::trace(1).unwrap(),
        TraceOpening::Public,
    )
    .unwrap();
    // The mask-63 block's estimated record domain of a quarter of the cycles.
    let mut shape = Shape::new(log_t as u32, 1, vec![log_t as u32 - 2]);
    shape.commit(&commit).unwrap();
    shape.outer(1 << (log_t - 12)).unwrap();
    shape
        .expand(ExpandCapacity::for_trace(log_t as u32, true, 1 << 16))
        .unwrap();
    let without = fits(&shape).unwrap();
    let layout = Layout {
        log_t,
        members: SHAPES,
        outputs: SHAPES + FACTORS + 1,
    };
    let live = ROUTER_CYCLES..=ROUTER_CYCLES;
    let program =
        RouterCyclesProgram::new(&mut shape, schedule(layout), image.clone(), live).unwrap();
    let cycles = 1_u64 << log_t;
    let fields = FIELDS + program.plan().public_fields() + image.values().len();
    let digits = (cycles * u64::from(image.layout().digits)).div_ceil(4);
    let declared = bank_bytes(log_t) + fields as u64 * 16 + 8 * digits + 8 * cycles.div_ceil(64);
    // The banks take 42 bytes per cycle and the packed digits 2 per digit:
    // 72 bytes per cycle with the synthetic shapes' 15 digits, more than the
    // 63 that the estimated router.cycles region holds.
    assert_eq!(bank_bytes(log_t), 42 * cycles);
    let bound = (42 + 2 * MAX_DIGITS as u64 + 1) * cycles;
    assert!(declared <= bound, "{declared} > {bound}");
    // The plan still reserves that estimated region beside the tables, and
    // the whole arena stays within the device.
    let plan = fits(&shape).unwrap();
    assert!(plan.bytes() >= without.bytes());
    assert!(plan.bytes() <= without.bytes() + declared);
    assert!(
        plan.bytes() < DEVICE_BYTES,
        "peak {} >= {DEVICE_BYTES}",
        plan.bytes()
    );
}

#[cfg(feature = "cuda")]
mod device {
    use super::*;
    use crate::device::{Device, ExpandedTrace};
    use binary_jolt_transcript::schedule::EndState;

    /// The fixture's trace words and bytecode index in tables that
    /// [`Self::declare`] adds to the shape before the device opens and
    /// [`Self::upload`] fills read-only.
    struct Trace {
        words: Vec<(TableId<u64>, Vec<u64>)>,
        index: (TableId<u32>, Vec<u32>),
    }

    impl Trace {
        fn declare(shape: &mut Shape, fixture: &Fixture) -> Self {
            let source = fixture.trace.source().as_ref();
            let cycles = source.cycles();
            let words = (0..source.trace_words())
                .map(|w| {
                    let values = (0..cycles).map(|c| source.trace_word(w, c)).collect();
                    (shape.table::<u64>(cycles, 0..=0).unwrap(), values)
                })
                .collect();
            let index = (0..cycles)
                .map(|c| source.bytecode_index(c) as u32)
                .collect();
            Self {
                words,
                index: (shape.table::<u32>(cycles, 0..=0).unwrap(), index),
            }
        }

        fn upload(&self, ctx: &ProofContext) -> ExpandedTrace {
            let words = (self.words.iter())
                .map(|(id, w)| DeviceTable::from_host(ctx, *id, w).unwrap())
                .map(DeviceTable::into_read_only)
                .collect();
            let (id, index) = &self.index;
            let index = DeviceTable::from_host(ctx, *id, index).unwrap();
            ExpandedTrace::from_tables(words, index.into_read_only())
        }
    }

    /// The fixture's digit words and additive flag words.
    fn inputs(fixture: &Fixture) -> (Vec<u64>, Vec<u64>) {
        let source = fixture.trace.source().as_ref();
        let digits = if fixture.image.layout().digits == 0 {
            Vec::new()
        } else {
            digit_words(source, &fixture.image)
        };
        let flags = fixture.flags.as_ref().map_or_else(Vec::new, |flags| {
            let mut words = vec![0_u64; source.cycles().div_ceil(64)];
            for (c, &flag) in flags.iter().enumerate() {
                words[c / 64] |= u64::from(flag) << (c % 64);
            }
            words
        });
        (digits, flags)
    }

    // keep: (e) on the device the prepared unit's run from the same freshly initialized transcript equals the CPU reference's run (records and end state) at log T 1 to 10, per round and as one graph, and a run under other claims is refused
    #[test]
    #[ignore = "device suite: cargo nextest run --run-ignored only -p binary-jolt-cuda (5090 rental)"]
    fn device_receipt_matches_the_cpu() {
        for additive in [false, true] {
            check_resident_image_transfers(&resident_fixture(additive, false));
        }
        for (log_t, additive) in [(1, true), (4, false), (7, true), (10, true)] {
            let fixture = Fixture::new(log_t, 2000 + log_t as u64, additive);
            let schedule = schedule(fixture.layout());
            let start = EndState::capture(&tape()).unwrap();
            let mut reference = Reference::new(&fixture);
            let host = run_host(
                &schedule,
                &mut tape(),
                &mut fixture.values(),
                &mut reference,
            )
            .unwrap();

            let mut shape = Shape::new(log_t as u32, 1, Vec::new());
            let trace = Trace::declare(&mut shape, &fixture);
            let image = fixture.image.clone();
            let program = RouterCyclesProgram::new(&mut shape, schedule, image, 0..=0).unwrap();
            let device = Device::new(0, &shape).unwrap();
            let ctx = device.begin().unwrap();
            let expanded = trace.upload(&ctx);
            let (digits, flags) = inputs(&fixture);
            let claims = fixture.claims();
            let inputs = RouterCyclesInputs {
                trace: &expanded,
                r_cycle: &fixture.r_cycle,
                claims: &claims,
                digits: &digits,
                flags: &flags,
            };
            let unit = program.prepare(&ctx, inputs).unwrap();
            for mode in [TailMode::PerRound, TailMode::Graph] {
                let run = unit.run(&start, &fixture.values(), mode).unwrap();
                assert_eq!(run, host, "log T {log_t}, {mode:?}");
            }
            assert_eq!(unit.launches(TailMode::Graph).unwrap(), 1);
            let spans = program.graph_nodes().spans;
            assert_eq!(unit.launches(TailMode::PerRound).unwrap(), spans);
            let mut fields = vec![None; fixture.layout().slots() as usize];
            for (slot, claim) in claims.iter().enumerate() {
                fields[slot] = Some(*claim + ONE);
            }
            let other = Values::new(fields, Vec::new());
            assert!(unit.run(&start, &other, TailMode::Graph).is_err());
            let short = RouterCyclesInputs {
                claims: &claims[1..],
                ..inputs
            };
            assert!(program.prepare(&ctx, short).is_err());
        }
    }

    // keep: (e) on the device a singular round whose uploaded claims miss `l0 q(0)` fails the public run with RoundSum at that round's op, per round and as one graph, where the honest claims run
    #[test]
    #[ignore = "device suite: cargo nextest run --run-ignored only -p binary-jolt-cuda (5090 rental)"]
    fn device_run_refuses_an_inconsistent_singular_claim() {
        let log_t = 5;
        let fixture = Fixture::new(log_t, 1517, true);
        assert_eq!(fixture.r_cycle[0], ZERO);
        let schedule = schedule(fixture.layout());
        let start = EndState::capture(&tape()).unwrap();
        let mut shape = Shape::new(log_t as u32, 1, Vec::new());
        let trace = Trace::declare(&mut shape, &fixture);
        let image = fixture.image.clone();
        let program = RouterCyclesProgram::new(&mut shape, schedule, image, 0..=0).unwrap();
        let round = program.plan().steps()[0].0;
        let device = Device::new(0, &shape).unwrap();
        let ctx = device.begin().unwrap();
        let expanded = trace.upload(&ctx);
        let (digits, flags) = inputs(&fixture);
        let honest = fixture.claims();
        let tampered: Vec<F128> = (honest.iter().enumerate())
            .map(|(shape, &claim)| claim + field(1900 + shape as u64))
            .collect();
        for (claims, refused) in [(&honest, false), (&tampered, true)] {
            let inputs = RouterCyclesInputs {
                trace: &expanded,
                r_cycle: &fixture.r_cycle,
                claims,
                digits: &digits,
                flags: &flags,
            };
            let unit = program.prepare(&ctx, inputs).unwrap();
            let mut fields = vec![None; fixture.layout().slots() as usize];
            for (slot, &claim) in claims.iter().enumerate() {
                fields[slot] = Some(claim);
            }
            let values = Values::new(fields, Vec::new());
            for mode in [TailMode::PerRound, TailMode::Graph] {
                let run = unit.run(&start, &values, mode);
                if refused {
                    assert!(
                        matches!(
                            run,
                            Err(ScheduleError::Op { op_index, kind: Failure::RoundSum })
                                if op_index == round
                        ),
                        "{mode:?}: {run:?}"
                    );
                } else {
                    assert!(run.is_ok(), "{mode:?}: {run:?}");
                }
            }
        }
    }
}

// keep: (b) a nested reader used to hide an overlapping writer from the adjacent-span check
#[test]
fn nested_ranges_match_pairwise_admission() {
    let region = |lo, hi, read_only| Region {
        address: lo * size_of::<F128>(),
        fields: hi - lo,
        read_only,
    };
    let choices = [
        region(0, 16, true),
        region(2, 4, true),
        region(8, 10, false),
        region(0, 16, false),
        region(4, 8, false),
        region(3, 3, false),
        region(0, 4, true),
    ];
    for a in choices {
        for b in choices {
            for c in choices {
                let ok = [(a, b), (b, c), (a, c)].iter().all(|(x, y)| {
                    x.fields == 0
                        || y.fields == 0
                        || (x.read_only && y.read_only)
                        || x.address + x.fields * size_of::<F128>() <= y.address
                        || y.address + y.fields * size_of::<F128>() <= x.address
                });
                assert_eq!(super::disjoint([a, b, c].into_iter()), ok);
            }
        }
    }
    for bad in [
        Region {
            address: usize::MAX,
            ..choices[0]
        },
        Region {
            fields: usize::MAX,
            ..choices[0]
        },
    ] {
        assert!(!super::disjoint([bad].into_iter()));
    }
}

// keep: (c) placed straddle counts in router.cycles recover VariantBits, open C_L/C_S, gate on fault, and reject uncertified suffix compression
#[test]
fn placed_straddle_counts_recover_variant_bits_and_gate_tail() {
    use binary_jolt_arith::straddle::Family;
    use binary_jolt_verifier::public::routes::variant_count_weights;

    let base = resident_fixture(false, false);
    let cycles = 1_usize << base.log_t;
    let x = point(17, 4201);
    let weights = variant_count_weights(&x).unwrap();
    let program = base.image.resident.as_ref().unwrap();
    let lift = lift_plan(&base.trace, &base.shapes, &x).unwrap();
    let unit = RouterRoundPlan::new(
        &base.shapes,
        &x,
        &(0..SHAPES)
            .map(|slot| GroupMemberInput {
                slot,
                coefficient: ONE,
                input_claim: ZERO,
            })
            .collect::<Vec<_>>(),
    )
    .unwrap();
    let image = RouterCyclesImage::compile_resident_with_counts(
        &lift,
        &unit,
        false,
        base.trace.source().layout(),
        program,
        Some(weights),
    )
    .unwrap();

    let openings = vec![
        RouterCyclesOpening::VariantBits,
        RouterCyclesOpening::StraddleCount(Family::StraddleLoad),
        RouterCyclesOpening::StraddleCount(Family::StraddleStore),
    ];
    let sched = schedule(Layout {
        log_t: base.log_t,
        members: SHAPES,
        outputs: openings.len(),
    });
    let plan = RouterCyclesPlan::build(
        &sched,
        base.log_t,
        false,
        std::array::from_fn(|i| i),
        Some(&openings),
    )
    .unwrap();

    let mut load_bits = vec![0_u64; cycles.div_ceil(64)];
    let mut store_bits = vec![0_u64; cycles.div_ceil(64)];
    for c in (1..cycles).step_by(3) {
        load_bits[c / 64] |= 1_u64 << (c % 64);
    }
    for c in (2..cycles).step_by(5) {
        store_bits[c / 64] |= 1_u64 << (c % 64);
    }

    let run_case = |fault: u32, with_crossings: bool, custom_prefix: Option<usize>| {
        let driver = Driver::default();
        let mut fixture = resident_fixture(false, false);
        fixture.image = image.clone();
        let mut tables = regions(&driver, &fixture, &plan);
        let load_raw = driver.u64s(&load_bits);
        let store_raw = driver.u64s(&store_bits);
        let fault_raw = driver.u32s(&[fault]);
        let resident = tables.resident.as_mut().unwrap();
        if with_crossings {
            resident.crossings = [load_raw.address as u64, store_raw.address as u64];
            resident.history_fault = fault_raw.address as u64;
        }
        if let Some(prefix) = custom_prefix {
            resident.prefix = prefix;
        }
        if custom_prefix.is_some() {
            assert!(RouterCyclesCore::new(&plan, &fixture.image, tables).is_err());
            return Err(ScheduleError::at(0, Failure::TableShape));
        }
        let eq = equality(&fixture.r_cycle);
        let variant_shape = fixture.image.args().sources[0] as usize;
        let mut claims = fixture.claims();
        if with_crossings && fault == 0 {
            let mut delta = ZERO;
            for c in 0..cycles {
                let row = fixture.trace.source().bytecode_index(c);
                let sel = program.rows()[row]
                    .variant
                    .and_then(|v| {
                        fixture
                            .trace
                            .source()
                            .layout()
                            .layout()
                            .configuration()
                            .selector(v)
                    })
                    .unwrap_or(0);
                let factor = unit.tables()[fixture.image.args().columns[0] as usize]
                    .get(sel)
                    .copied()
                    .unwrap_or(ZERO);
                let mut add = ZERO;
                if (load_bits[c / 64] >> (c % 64)) & 1 != 0 {
                    add += weights[0];
                }
                if (store_bits[c / 64] >> (c % 64)) & 1 != 0 {
                    add += weights[1];
                }
                delta += eq[c] * add * factor;
            }
            claims[variant_shape] += delta;
        }
        let mut pub_vals = fixture.r_cycle.clone();
        pub_vals.extend(claims);
        pub_vals.extend(plan.cycle_equality(&fixture.r_cycle).unwrap());
        tables.public = driver.fields(&pub_vals);
        let folded = Folded::new(&driver, &fixture, &plan, tables);
        let mut squeezed = point(SHAPES, 4300);
        for round in 0..base.log_t {
            let _ = folded.round(round, &squeezed).unwrap();
            squeezed.push(field(4400 + round as u64));
        }
        let out = folded
            .run(plan.steps()[base.log_t].0, &squeezed, openings.len())
            .unwrap();
        Ok((out, squeezed[SHAPES..].to_vec()))
    };

    // Uncertified count tail must reject prefix < cycles.
    assert!(run_case(0, true, Some(cycles / 2)).is_err());

    let (clean, r3) = run_case(0, false, None).unwrap();
    let (with_counts, r3_c) = run_case(0, true, None).unwrap();
    let (faulted, _) = run_case(1, true, None).unwrap();
    assert_eq!(r3, r3_c);
    let eq_r3 = equality(&r3);
    let exp_load: F128 = (0..cycles)
        .filter(|&c| (load_bits[c / 64] >> (c % 64)) & 1 != 0)
        .map(|c| eq_r3[c])
        .sum();
    let exp_store: F128 = (0..cycles)
        .filter(|&c| (store_bits[c / 64] >> (c % 64)) & 1 != 0)
        .map(|c| eq_r3[c])
        .sum();
    assert_eq!(
        with_counts[0], clean[0],
        "VariantBits cancels λ_L C_L + λ_S C_S"
    );
    assert_eq!(with_counts[1], exp_load);
    assert_eq!(with_counts[2], exp_store);
    assert_eq!(
        faulted, clean,
        "history_fault zeroes crossing contributions"
    );
}

// keep: (c) endpoint PC histogram compression matches CPU openings for both full and suffix-compressed traces without clobbering the live bank
#[test]
fn resident_endpoint_pc_histogram_matches_cpu_openings() {
    for compress_suffix in [false, true] {
        let mut fixture = resident_fixture_at(9, false, compress_suffix);
        let rows = fixture.image.args().row_count as usize;
        if compress_suffix {
            let resident = fixture.resident.as_mut().unwrap();
            assert!(resident.prefix <= 256);
            resident.prefix = 256;
        }
        let resident = fixture.resident.as_ref().unwrap();
        assert!(resident.prefix >= 256 && resident.prefix >= 4 * rows);
        let plan = fixture.plan();
        let driver = Driver::default();
        let tables = regions(&driver, &fixture, &plan);
        let folded = Folded::new(&driver, &fixture, &plan, tables);
        let mut squeezed = point(SHAPES, 4500);
        for round in 0..fixture.log_t {
            let _ = folded.round(round, &squeezed).unwrap();
            squeezed.push(field(4600 + round as u64));
        }
        let r_end = &squeezed[SHAPES..];
        let mut produced = Vec::new();
        for &(index, step) in plan.steps() {
            if let RouterCyclesStep::Terminal { len, .. } = step {
                produced.extend(folded.run(index, &squeezed, len).unwrap());
            }
        }
        let expected: Vec<_> = resident
            .columns
            .iter()
            .map(|(_, column)| evaluate(column, r_end))
            .collect();
        assert_eq!(produced, expected, "compress_suffix={compress_suffix}");
    }
}
