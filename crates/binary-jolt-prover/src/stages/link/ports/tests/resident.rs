//! CPU reference for the late port batch. Keep the T26 pointer widths, but
//! enumerate small record cubes so every sample and committed bit is checkable.

mod admission;
mod samples;
mod sender;

use super::super::tables::FamilyTables;
use super::*;
use binary_jolt_arith::family::capacity::{RecordEntries, RecordEntry, RecordType};
use binary_jolt_arith::family::segments::Placement;
use binary_jolt_arith::keccak::KeccakPartition;
use binary_jolt_arith::straddle::Family;
use binary_jolt_arith::{Addon, Configuration};
use binary_jolt_verifier::grinding::{PhaseTable, VectorProver};
use binary_jolt_verifier::hash_suite::HashSuite;
use binary_jolt_verifier::stages::link::keccak_port::KeccakPortShape;
use binary_jolt_verifier::stages::memory::read::ports::RamPortPlan;
use binary_jolt_verifier::stages::reduce::ports::{
    delta_words, draw_parameters, family_members, kind_projection, member_targets,
    parameter_groups, segment_variables, straddle_family, FamilyBound, FamilyDraws, LateLink,
    LinkSelector, LinkTerm, PortClaims, PortEndpoint, PortGeometry, PortLink, StraddleBound,
};
use binary_jolt_verifier::stages::router::cycles::straddle::StraddleDraws;
use binary_jolt_verifier::transcript::{Identity, ProgramMode};
use jolt_transcript::FieldTranscript;
use sha3::{Digest, Sha3_256};
use std::collections::BTreeMap;

const CONFIG: Configuration = Configuration::ALL_ON.with(Addon::Xbigint);
const CYCLE_BITS: usize = 26;
const RAM_BITS: usize = 25;
const ORIGIN: u64 = 0x7c00_0000;
const SPONGE_FLOOR: usize = 9;

fn ram(chunks: usize) -> Layout {
    ram_at(chunks, ORIGIN)
}

fn ram_at(chunks: usize, origin: u64) -> Layout {
    Layout::new_with_configuration(19, RAM_BITS, origin, CONFIG)
        .unwrap()
        .with_read_address_counts(7, chunks)
        .unwrap()
}

struct Fixture {
    id: usize,
    family: PortFamily,
    records: Vec<PortRecord>,
    source: Source,
}

enum Source {
    Crossing(Family),
    Virtual(After),
}

fn tiles(kind: Family, live: usize, bits: usize) -> TileTable {
    let entries = RecordEntries::new(kind.pairs().iter().take(live).enumerate().map(
        |(h, &pair)| {
            let capacity = if h == 0 { (1 << bits) - live + 1 } else { 1 };
            RecordEntry::new(
                RecordType::straddle(pair).unwrap(),
                capacity as u32,
                Some(1),
            )
            .unwrap()
        },
    ))
    .unwrap();
    TileTable::straddle(&entries, kind).unwrap()
}

fn crossing(kind: Family, live: usize) -> Fixture {
    let bits = live.next_power_of_two().ilog2() as usize;
    let cycle = PointerLayout::affine(CYCLE_BITS, 7).unwrap();
    let base = PointerLayout::affine(RAM_BITS, 7).unwrap();
    let indicators = |p: &PointerLayout| p.chunks().iter().map(|c| c.columns.len()).sum::<usize>();
    assert_eq!((indicators(&cycle), indicators(&base)), (89, 81));
    let family =
        straddle_family(kind, bits, cycle, base, &ram(8), tiles(kind, live, bits)).unwrap();
    let mut history = BTreeMap::new();
    let store = kind == Family::StraddleStore;
    let records = (0..live)
        .map(|g| {
            let last = g + 1 == live;
            let base = if last {
                (1 << RAM_BITS) - 2
            } else {
                [15, 15, 255, 4095][g % 4]
            };
            let cycle = if last {
                (1 << CYCLE_BITS) - 2
            } else {
                17 + 3 * g
            };
            let cycle = cycle + usize::from(store);
            let old = history
                .entry(base)
                .or_insert([before(base), 0xfedc_ba98_f6d4_e2ff]);
            let source = output(g, 0);
            let record = straddle_record(kind, g, cycle, base, *old, source);
            if store {
                let delta = delta_words(kind.pairs()[g], *old, source);
                *old = [old[0] ^ delta[0], old[1] ^ delta[1]];
            }
            record
        })
        .collect();
    Fixture {
        id: kind.ram_port_id(),
        family,
        records,
        source: Source::Crossing(kind),
    }
}

fn sponge_shape(layout: &Layout) -> KeccakPortShape {
    KeccakPortShape::with_records(KeccakPartition::Sponge, SPONGE_FLOOR, CYCLE_BITS, layout)
        .unwrap()
}

fn sponge(chunks: usize) -> Fixture {
    let (template, mut records, after) = keccak();
    records.truncate(2);
    records[1].bases[1] = records[1].bases[0];
    let layout = ram(chunks);
    // Preserve the production segments, including the S12 prefix, on four records.
    let mut family = sponge_shape(&layout)
        .port_family(template.lowering, layout)
        .unwrap();
    family.records = 2;
    Fixture {
        id: RamPortPlan::family(PortCall::Keccak(KeccakCall::KeccakF)),
        family,
        records,
        source: Source::Virtual(after),
    }
}

fn class(index: u8, chunks: usize, live: u32) -> Fixture {
    let flavour = BigintFlavour::from_index(index).unwrap();
    let call = PortCall::Bigint(flavour);
    let (_, mut records, after) = mulmod();
    records.truncate(live as usize);
    let writer = flavour.ports().iter().position(|p| p.output).unwrap();
    let source = WordSource::Increment(writer);
    for record in &mut records {
        record.bases.truncate(writer + 1);
        record.words[0].0 = source;
    }
    // The last live/dead pair changes every pointer digit in the first record round.
    let last = records.last_mut().unwrap();
    last.cycle = (1 << CYCLE_BITS) - 8 + usize::from(index % 2) + 3;
    last.bases.fill((1 << RAM_BITS) - 4);
    let cycle = PointerLayout::affine(CYCLE_BITS, 9).unwrap();
    let bases = vec![PointerLayout::affine(RAM_BITS, chunks).unwrap(); writer + 1];
    let layout = PortSegments::bigint(&cycle, &bases, writer, 2);
    let family = PortFamily::new(
        FamilyLowering::new(&[call]).unwrap(),
        2,
        Selector::Tiles(TileTable::one_class(index, live, 2).unwrap()),
        cycle,
        bases,
        ram(chunks),
        layout,
    )
    .unwrap();
    Fixture {
        id: RamPortPlan::family(call),
        family,
        records,
        source: Source::Virtual(after),
    }
}

fn words(record: &PortRecord, key: WordSource) -> &[u64] {
    let [(source, lanes)] = record.words.as_slice() else {
        panic!("expected one increment segment")
    };
    assert_eq!(*source, key);
    lanes
}

// keep: (c) only a store commits words, exactly the selected pair of increments
#[test]
fn crossing_words_match_integer_accesses() {
    for (family, count) in Family::ALL.into_iter().zip([26, 11]) {
        assert_eq!(family.pairs().len(), count);
        for (h, &pair) in family.pairs().iter().enumerate() {
            for old in [
                [0; 2],
                [u64::MAX; 2],
                [before(0), before(1)],
                [before(1), before(0)],
            ] {
                for source in [0, u64::MAX, output(h, 1)] {
                    let record = straddle_record(family, h, 1, 15, old, source);
                    assert_eq!(record.flavour, Some(h));
                    match family {
                        Family::StraddleLoad => assert_eq!(record.words.as_slice(), []),
                        Family::StraddleStore => {
                            assert_eq!(record.words.len(), 1);
                            assert_eq!(
                                words(&record, WordSource::Delta(0)),
                                delta_words(pair, old, source)
                            );
                        }
                    }
                }
            }
        }
    }
}

fn at(point: &[F128], index: usize) -> F128 {
    eq_index(point, index).unwrap()
}

fn crossing_targets(kind: Family, records: &[PortRecord], draws: &Draws) -> Vec<F128> {
    let points = &draws.points;
    let router = points.straddle.as_ref().unwrap();
    let link = router.link(kind).unwrap();
    let [code, address] = link.alpha;
    let bit = |word| lift(word, &points.r_bit).unwrap();
    let zero = F128::zero();
    let [mut weights, mut count, mut table, mut access, mut write] = [zero; 5];
    for (g, record) in records.iter().enumerate() {
        let pair = kind.pairs()[record.flavour.unwrap()];
        let base = record.bases[0];
        let cycle = at(&router.r_3, record.cycle);
        count += cycle;
        weights += at(&link.u, g) * cycle;
        table += at(&link.u, g)
            * (code * kind_projection(pair.kind)
                + address * bit(8 * base as u64 + u64::from(pair.offset)));
        for lane in 0..2 {
            let rho = draws.pushed(0, 2 * g + lane);
            let ram = at(&points.a_ram, base + lane);
            let read = at(&points.r_4, record.cycle);
            access += draws.virtual_fold * rho * ram * read;
            if kind == Family::StraddleStore {
                let cycles = at(&points.r_5, record.cycle) + draws.mu.unwrap_or_default() * read;
                write += bit(words(record, WordSource::Delta(0))[lane]) * ram * cycles;
            }
        }
    }
    let mut targets = vec![weights, count, table, zero, access];
    if kind == Family::StraddleStore {
        targets.push(write);
    }
    targets.extend([zero, zero]);
    targets
}

fn virtual_links(fixture: &Fixture, draws: &Draws) -> LateLink {
    let family = &fixture.family;
    let mut random = random_fields(0x510e_527f + fixture.id as u128);
    let record = random.by_ref().take(family.records).collect::<Vec<_>>();
    let class = matches!(family.selector, Selector::Tiles(_));
    let terms = family
        .lowering
        .active()
        .map(|(flag, port, _)| LinkTerm {
            port,
            coefficient: random.next().unwrap(),
            selector: if class {
                LinkSelector::Live
            } else {
                LinkSelector::Flag(flag)
            },
        })
        .collect::<Vec<_>>();
    let [mut target, mut weight] = [F128::zero(); 2];
    for (g, data) in fixture.records.iter().enumerate() {
        let e = at(&record, g);
        if class {
            weight += e * at(draws.points.r_3.as_ref().unwrap(), data.cycle);
        }
        for term in &terms {
            if matches!(term.selector, LinkSelector::Flag(h) if Some(h) != data.flavour) {
                continue;
            }
            let addr = family.ram.lowest_address() + 8 * data.bases[term.port] as u64;
            target += e * term.coefficient * lift(addr, &draws.points.r_bit).unwrap();
        }
    }
    LateLink {
        link: PortLink { record, terms },
        target,
        weight: class.then_some(weight),
    }
}

struct Case {
    fixture: Fixture,
    draws: Draws,
    members: Vec<PortMember>,
    targets: Vec<F128>,
    parameters: FamilyDraws,
    link: Option<LateLink>,
}

impl Case {
    fn new(
        fixture: Fixture,
        parameters: FamilyDraws,
        fields: RamPortFields,
        points: &PortPoints,
    ) -> Self {
        let family = &fixture.family;
        let mut draws = Draws::new(family, 0x6a09_e667 + fixture.id as u128);
        draws.points = points.clone();
        draws.tau.clone_from(&parameters.tau);
        draws.mirror.clone_from(&parameters.mirror);
        draws.mu = parameters.mu;
        // The parent RAM oracle uses the same point for both views.
        draws.mu_prime = parameters.mu_prime.unwrap_or_default() * view_scale(PortView::Out);
        let reads = draws.reads(family);
        let mut members =
            family_members(family, &reads, &parameters, draws.virtual_fold, fields).unwrap();
        assert!(members
            .iter()
            .map(|m| m.check().relation())
            .eq(family.members()));
        let (targets, link) = match fixture.source {
            Source::Crossing(kind) => (crossing_targets(kind, &fixture.records, &draws), None),
            Source::Virtual(after) => {
                let records = &fixture.records;
                let mut targets: Vec<_> = members
                    .iter()
                    .map(|m| honest::target(m.check().relation(), family, records, after, &draws))
                    .collect();
                let link = virtual_links(&fixture, &draws);
                let built = family.link_members(&reads, points, &link.family()).unwrap();
                let expected = std::iter::once(link.target).chain(link.weight);
                assert!(built.iter().map(|(_, claim)| *claim).eq(expected.clone()));
                members.extend(built.into_iter().map(|(member, _)| member));
                targets.extend(expected);
                (targets, Some(link))
            }
        };
        let case = Self {
            fixture,
            draws,
            members,
            targets,
            parameters,
            link,
        };
        assert_eq!(case.members.len(), case.targets.len());
        case.check_bound();
        case
    }

    fn bound(&self) -> FamilyBound<'_> {
        let family = &self.fixture.family;
        let parameters = &self.parameters;
        let crossing = matches!(self.fixture.source, Source::Crossing(_));
        let mut bound = FamilyBound {
            link: crossing.then(|| StraddleBound {
                weights: self.targets[0],
                count: self.targets[1],
                link: self.targets[2],
            }),
            access: Some(self.targets[if crossing { 4 } else { 0 }]),
            ..FamilyBound::default()
        };
        if family.lowering.writes() {
            let points = &self.draws.points;
            let [mut written, mut protected, mut residual] = [F128::zero(); 3];
            for (g, data) in self.fixture.records.iter().enumerate() {
                let (port, source) = match (&self.fixture.source, data.words[0].0) {
                    (Source::Crossing(_), _) => (0, WordSource::Delta(0)),
                    (_, source @ WordSource::Increment(port)) => (port, source),
                    _ => panic!("missing writer"),
                };
                for (lane, &word) in words(data, source).iter().enumerate() {
                    let delta = lift(word, &points.r_bit).unwrap();
                    let cell = delta * at(&points.a_ram, data.bases[port] + lane);
                    written += cell * at(&points.r_5, data.cycle);
                    protected += cell * at(&points.r_4, data.cycle);
                    let row = (g << family.lane_bits()) + lane;
                    residual += delta * view_scale(PortView::Out) * self.draws.pushed(port, row);
                }
            }
            bound.written = Some(written);
            bound.protected = parameters.mu.map(|_| protected);
            bound.residual = parameters.mu_prime.map(|_| residual);
        }
        bound
    }

    fn check_bound(&self) {
        let family = &self.fixture.family;
        let check = |bound| member_targets(family, &self.parameters, &bound);
        let bound = self.bound();
        let actual = check(bound).unwrap();
        assert_eq!(actual, self.targets[..family.members().len()]);
        if self.parameters.mu.is_some() {
            let mut missing = bound;
            missing.protected = None;
            assert!(check(missing).is_err());
        }
        if self.parameters.mu_prime.is_some() {
            let mut missing = bound;
            missing.residual = None;
            assert!(check(missing).is_err());
        }
    }

    fn push(&self) -> impl Fn(usize, PortView, usize) -> F128 + Sync + '_ {
        move |port, view, row| view_scale(view) * self.draws.pushed(port, row)
    }

    fn weight(&self) -> impl Fn(usize, PortView, &[F128]) -> Result<F128, PortError> + '_ {
        move |port, view, point| Ok(view_scale(view) * eq(&self.draws.pushed[port], point)?)
    }

    fn bank(&self, records: &[PortRecord]) -> FamilyTables {
        self.draws
            .witness(&self.fixture.family, records, &self.push())
            .family(&self.members.iter().collect::<Vec<_>>())
            .unwrap()
    }

    fn tables(&self) -> Vec<Vec<Vec<F128>>> {
        let push = self.push();
        let witness = self
            .draws
            .witness(&self.fixture.family, &self.fixture.records, &push);
        self.members
            .iter()
            .map(|m| witness.tables(m).unwrap())
            .collect()
    }
}

fn sums(provers: &[PortProver]) -> Vec<F128> {
    provers
        .iter()
        .map(|p| p.kernel.initial_sum().unwrap())
        .collect()
}

fn crossings() -> Vec<Fixture> {
    Family::ALL.map(|kind| crossing(kind, 3)).into()
}

fn seed(suite: HashSuite) -> [u8; 32] {
    Identity::new(CONFIG, ProgramMode::Committed, 1)
        .with_hash_suite(suite)
        .session_id(false)
}

fn prefix<'a>(
    fixtures: impl Iterator<Item = &'a Fixture> + Clone,
    transcript: &mut impl FieldTranscript<F128>,
) -> ([Option<usize>; 2], StraddleDraws, Vec<F128>) {
    let bits = Family::ALL.map(|kind| {
        fixtures
            .clone()
            .find(|f| f.id == kind.ram_port_id())
            .map(|f| f.family.records)
    });
    let router = StraddleDraws::draw(bits, transcript).unwrap();
    let cycle = transcript.challenge_vector(CYCLE_BITS).unwrap();
    (bits, router, cycle)
}

fn cases(fixtures: Vec<Fixture>, protected: bool, suite: HashSuite) -> Vec<Case> {
    use jolt_transcript::ProverTranscript;

    let seed = seed(suite);
    let mut actual = recorded_fixture(&seed);
    let mut reference = recorded_fixture(&seed);
    let (bits, router, r_3) = prefix(fixtures.iter(), &mut actual);
    for (link, width) in router.links.iter().zip(bits) {
        assert_eq!(link.is_some(), width.is_some());
        if let (Some(link), Some(width)) = (link, width) {
            assert_eq!(
                link.alpha.as_slice(),
                reference.challenge_vector(2).unwrap()
            );
            assert_eq!(link.u, reference.challenge_vector(width).unwrap());
        }
    }
    assert_eq!(r_3, reference.challenge_vector(CYCLE_BITS).unwrap());
    let families = || fixtures.iter().map(|fixture| &fixture.family);
    let writers = families().filter(|f| f.lowering.writes()).count();
    let fields = RamPortFields {
        virtual_readers: fixtures.len(),
        read_writers: if protected { writers } else { 0 },
        value_writers: writers,
    };
    let phase = parameter_groups(families(), fields);
    let plan = PhaseTable::for_phases([phase]).unwrap();
    let mut vectors = VectorProver::for_statement(plan.planned_phases());
    let parameters = draw_parameters(families(), fields, &mut actual, &mut vectors).unwrap();
    let nonces = vectors.finish().unwrap();
    let grind = plan.nonce_bits().next().map_or(0, |bits| bits.get().into());
    let nonce = reference.public_grind(grind).unwrap();
    assert!(nonces.0.into_iter().eq(nonce));
    let mut take = |len| {
        if len == 0 {
            Vec::new()
        } else {
            reference.challenge_vector(len).unwrap()
        }
    };
    let mirror = |layout: &PointerLayout, take: &mut dyn FnMut(usize) -> Vec<F128>| {
        let fields = take(MirrorCoefficients::draws(layout));
        MirrorCoefficients::split(layout, &fields).unwrap()
    };
    for (family, p) in families().zip(&parameters) {
        let crossing = family.lowering.straddle_family().is_some();
        assert_eq!(p.group.as_slice(), []);
        let cycle = crossing.then(|| mirror(&family.cycle, &mut take));
        let writer = protected && family.lowering.writes();
        let residual = family.lowering.increment_residual();
        assert_eq!(p.mu, writer.then(|| take(1)[0]));
        assert_eq!(p.mu_prime, residual.then(|| take(1)[0]));
        assert_eq!(p.tau, take(family.records));
        assert_eq!(p.eta, take(family.bases.len()));
        let mirrors = family.bases.iter().map(|base| mirror(base, &mut take));
        assert!(mirrors.chain(cycle).eq(p.mirror.iter().cloned()));
    }
    assert_eq!(actual.challenge_vector(1).unwrap(), take(1));
    let mut points = Draws::new(&fixtures[0].family, 0x3c6e_f372).points;
    if families()
        .any(|f| f.lowering.straddle_family().is_none() && matches!(f.selector, Selector::Tiles(_)))
    {
        points.r_3 = Some(r_3.clone());
    }
    if bits.iter().any(Option::is_some) {
        points.straddle = Some(router.points(r_3));
    }
    assert_eq!(fixtures.len(), parameters.len());
    fixtures
        .into_iter()
        .zip(parameters)
        .map(|(f, p)| Case::new(f, p, fields, &points))
        .collect()
}

fn view_scale(view: PortView) -> F128 {
    match view {
        PortView::In => F128::one(),
        PortView::Out => F128::from_raw(7),
    }
}

const STANDALONE: &[u8] = b"rf-resident-ports";

fn prove(cases: &[Case], dense: bool) -> Vec<HostedOutcome> {
    let mut provers = Vec::new();
    let mut inputs = Vec::new();
    for case in cases {
        let kernels = if dense {
            case.members
                .iter()
                .zip(case.tables())
                .map(|(m, columns)| PortProver::new(m, columns).unwrap())
                .collect()
        } else {
            case.bank(&case.fixture.records).provers
        };
        assert_eq!(sums(&kernels), case.targets);
        provers.extend(kernels);
        let members = case.members.iter().zip(&case.targets);
        inputs.extend(members.map(|(m, &t)| (m, t, case.weight())));
    }
    let (outcomes, verdict) = standalone(STANDALONE, provers, inputs);
    verdict.unwrap();
    outcomes
}

fn field(hash: &mut Sha3_256, value: F128) {
    hash.update(value.to_raw().to_le_bytes());
}

// Bind the shared bank in family order. The ungrouped oracle sums the
// verifier's expression over the unbound Boolean suffix for every sample.
fn replay(case: &Case, ends: &[HostedOutcome], hash: &mut Sha3_256) -> PortEndpoint {
    let family = &case.fixture.family;
    let mut bank = case.bank(&case.fixture.records);
    let mut tables = case.tables();
    let mut claims = case.targets.clone();
    let point = &ends[0].point;
    for (i, end) in ends.iter().enumerate() {
        assert_eq!(end.point, point[point.len() - end.point.len()..]);
        for value in [claims[i], end.coefficient, end.scale, end.final_claim] {
            field(hash, value);
        }
    }
    let mut peak = 0;
    for (step, &challenge) in point.iter().enumerate() {
        field(hash, challenge);
        for (i, kernel) in bank.provers.iter_mut().enumerate() {
            let Some(round) = step.checked_sub(point.len() - kernel.num_rounds()) else {
                continue;
            };
            let bind = round.checked_sub(1).map(|r| ends[i].point[r]);
            let message = kernel.prove_round(bind, round, claims[i]).unwrap();
            let degree = kernel.degrees()[round];
            let coefficients = message.coefficients();
            assert!(coefficients.iter().skip(degree + 1).all(Zero::is_zero));
            if coefficients.get(degree).is_some_and(|x| !x.is_zero()) {
                peak = peak.max(degree);
            }
            let columns = &mut tables[i];
            let check = case.members[i].check();
            let rows = 1 << (kernel.num_rounds() - round - 1);
            let mut values = vec![F128::zero(); columns.len()];
            let mut samples = Vec::with_capacity(degree + 1);
            for sample in 0..=degree {
                let x = F128::from_raw(sample as u128);
                let mut sum = F128::zero();
                for row in 0..rows {
                    for (value, column) in values.iter_mut().zip(columns.iter()) {
                        let lo = column[2 * row];
                        *value = lo + x * (lo + column[2 * row + 1]);
                    }
                    sum += check.evaluate(&values).unwrap();
                }
                let relation = check.relation();
                assert_eq!(
                    message.evaluate(x),
                    sum,
                    "{relation:?} round {round} sample {sample}"
                );
                samples.push(sum);
                field(hash, sum);
            }
            samples::check(case, &case.members[i], &ends[i].point, round, &samples);
            for column in columns {
                for row in 0..rows {
                    let lo = column[2 * row];
                    column[row] = lo + challenge * (lo + column[2 * row + 1]);
                }
            }
            claims[i] = message.evaluate(challenge);
        }
    }
    for (i, kernel) in bank.provers.iter_mut().enumerate() {
        if let Some(last) = ends[i].point.last() {
            kernel.finish_rounds(*last).unwrap();
        }
        assert_eq!(claims[i], ends[i].final_claim);
    }
    if matches!(family.selector, Selector::Tiles(_))
        && (family.records > 0 || family.lowering.straddle_family().is_none())
    {
        let degrees = case.members.iter().flat_map(|m| m.check().degrees());
        assert_eq!(peak, degrees.max().unwrap());
    }
    let sender = &bank.provers[0];
    assert_eq!(sender.challenges().unwrap(), *point);
    let (lane, record) = point.split_at(family.lane_bits());
    let points = &case.draws.points;
    let reads = PortReads::compile(family, points, lane, Some(&case.draws.mirror)).unwrap();
    let fields = family.endpoint(&reads, points, lane).unwrap();
    let sizes = widths(family);
    let ones = committed(&case.fixture, &sizes);
    let mut values = Vec::new();
    let mut aliases = BTreeMap::new();
    for item in &fields {
        let mut value = F128::zero();
        for read in &item.reads {
            let low = sizes[read.segment] as usize - family.records;
            let weights: Vec<_> = read.weights.values().collect();
            for &index in &ones[read.segment] {
                let index = index as usize;
                let local = index % (1 << low);
                if let Some(&weight) = weights.get(local) {
                    value += weight * at(record, index >> low);
                }
            }
        }
        let mut opened = false;
        for (key, constant) in &item.functionals {
            let actual = value + *constant;
            assert_eq!(*aliases.entry(*key).or_insert(actual), actual, "{key:?}");
            if let Some(&table) = bank.opened.get(key) {
                opened = true;
                assert_eq!(sender.table_endpoint(table).unwrap(), actual, "{key:?}");
            }
        }
        assert!(opened);
        field(hash, value);
        values.push(value);
    }
    for (member, end) in case.members.iter().zip(ends) {
        for (key, &opened) in member.opened().zip(&end.output_claims) {
            assert_eq!(aliases.get(&key), Some(&opened), "{key:?}");
        }
    }
    PortEndpoint {
        fields,
        values,
        record: record.to_vec(),
    }
}

fn widths(family: &PortFamily) -> Vec<u32> {
    if matches!(family.selector, Selector::Flags) {
        return sponge_shape(&family.ram)
            .exponents()
            .into_iter()
            .map(|n| n - SPONGE_FLOOR as u32 + family.records as u32)
            .collect();
    }
    let mut sizes: Vec<_> = segment_variables(family).collect();
    sizes.sort_unstable_by_key(|&(segment, _)| segment);
    sizes
        .into_iter()
        .enumerate()
        .map(|(slot, (segment, width))| {
            assert_eq!(slot, segment);
            (family.records + width.unwrap()) as u32
        })
        .collect()
}

// Local indices of the one bits, independent of the endpoint read weights.
fn committed(fixture: &Fixture, widths: &[u32]) -> Vec<Vec<u64>> {
    let family = &fixture.family;
    let layout = &family.segments;
    let mut ones = vec![Vec::new(); widths.len()];
    for (g, data) in fixture.records.iter().enumerate() {
        let mut set = |segment: usize, local: usize| {
            let index = (g << (widths[segment] as usize - family.records)) + local;
            ones[segment].push(index as u64);
        };
        for &(source, word) in &layout.words {
            let range = word.first_lane..word.first_lane + (1 << word.lane_bits);
            for (lane, &value) in words(data, source)[range].iter().enumerate() {
                for bit in 0..64 {
                    if (value >> bit) & 1 != 0 {
                        set(word.segment, 64 * lane + bit);
                    }
                }
            }
        }
        if let (Some(start), Some(flag)) = (layout.flags, data.flavour) {
            set(start, flag);
        }
        let mut pointer = |shape: &PointerLayout, segments: &PointerSegments, value| {
            for encoded in shape.encoded_columns(value).unwrap() {
                let (chunk, local) = shape
                    .chunks()
                    .iter()
                    .zip(&segments.chunks)
                    .find(|(chunk, _)| chunk.columns.contains(&encoded))
                    .unwrap();
                let column = local.start + (encoded - chunk.columns.start);
                let block = segments
                    .blocks
                    .iter()
                    .find(|b| b.columns.contains(&column))
                    .unwrap();
                set(block.segment, column - block.columns.start);
            }
        };
        pointer(&family.cycle, &layout.cycle, data.cycle);
        for ((shape, segments), &base) in family.bases.iter().zip(&layout.bases).zip(&data.bases) {
            pointer(shape, segments, base);
        }
    }
    ones
}

fn place<'a>(
    fixtures: impl Iterator<Item = &'a Fixture> + Clone,
) -> (Placement, Vec<PortGeometry>) {
    let sizes: Vec<_> = fixtures.clone().map(|f| widths(&f.family)).collect();
    let layout = &fixtures.clone().next().unwrap().family.ram;
    let placement = Placement::new(layout, CYCLE_BITS, &sizes.concat()).unwrap();
    let mut rects = placement.rects().iter().copied();
    let geometry = fixtures
        .zip(sizes)
        .map(|(f, widths)| PortGeometry {
            id: f.id,
            family: f.family.clone(),
            rects: rects.by_ref().take(widths.len()).collect(),
        })
        .collect();
    assert!(rects.next().is_none());
    (placement, geometry)
}

fn tensors(cases: &[Case], endpoints: Vec<PortEndpoint>, hash: &mut Sha3_256, suite: HashSuite) {
    let (placement, geometry) = place(cases.iter().map(|c| &c.fixture));
    let claims = PortClaims::new(&geometry, endpoints.clone()).unwrap();
    let mut groups = [
        claims.keccak.iter(),
        claims.bigint.iter(),
        claims.straddle.iter(),
    ];
    for (i, end) in endpoints.iter().enumerate() {
        let fixture = &cases[i].fixture;
        let group = match (&fixture.source, &fixture.family.selector) {
            (Source::Crossing(_), _) => 2,
            (_, Selector::Tiles(_)) => 1,
            (_, Selector::Flags) => 0,
        };
        let ones = committed(fixture, &widths(&fixture.family));
        for (item, &value) in end.fields.iter().zip(&end.values) {
            let claim = groups[group].next().unwrap();
            claim.check(placement.log_rows()).unwrap();
            assert_eq!(claim.value, value);
            assert_eq!(claim.reads.len(), item.reads.len());
            let mut total = F128::zero();
            for (read, source) in claim.reads.iter().zip(&item.reads) {
                assert_eq!(read.rect, geometry[i].rects[source.segment]);
                assert_eq!(read.omitted, Vec::<usize>::new());
                hash.update((source.segment as u64).to_le_bytes());
                for window in &read.windows {
                    hash.update((window.variables() as u64).to_le_bytes());
                    for index in 0..1 << window.variables() {
                        field(hash, window.at_vertex(index));
                    }
                }
                for &index in &ones[source.segment] {
                    total += read.weight_at(index);
                }
            }
            assert_eq!(total, value, "{:?}", item.functionals);
        }
    }
    assert!(groups.iter_mut().all(|group| group.next().is_none()));
    sender::check(cases, geometry, &endpoints, &claims, suite);
}

// SHA3-256 over little-endian field encodings in replay order, then
// segment indices and window widths (u64 LE) and Boolean window values.
fn check_batch(cases: &[Case], suite: HashSuite) -> String {
    let actual = prove(cases, false);
    let expected = prove(cases, true);
    assert_eq!(actual.len(), expected.len());
    for (a, b) in actual.iter().zip(&expected) {
        assert_eq!(a.point, b.point);
        assert_eq!(a.final_claim, b.final_claim);
        assert_eq!(a.output_claims, b.output_claims);
        assert_eq!(a.weight(), b.weight());
    }
    let mut hash = Sha3_256::new();
    let mut ends = actual.as_slice();
    let endpoints: Vec<_> = cases
        .iter()
        .map(|case| {
            let family = ends.split_off(..case.members.len()).unwrap();
            replay(case, family, &mut hash)
        })
        .collect();
    assert!(ends.is_empty());
    tensors(cases, endpoints, &mut hash, suite);
    hex::encode(hash.finalize())
}

mod checks;
