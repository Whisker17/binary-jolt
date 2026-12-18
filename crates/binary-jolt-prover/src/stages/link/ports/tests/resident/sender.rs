use super::*;
use crate::test_programs::{program_fixture, Program};
use binary_jolt_arith::{PortBytecode, PortFixture};
use binary_jolt_verifier::stages::reduce::ports::{PortFamilies, VirtualView};
use binary_jolt_verifier::statement::CheckedInputs;
use common::constants::RAM_START_ADDRESS;
use std::sync::Arc;

fn admit(geometry: Vec<PortGeometry>, protected: bool) -> (PortFamilies, RamPortFields) {
    let (statement, pp, witness) = program_fixture(Program::CountingLoop, 6);
    let log_t = witness.trace_exponent().unwrap();
    let log_ram = witness.layout().log_K_ram() as u8;
    let pc = witness.final_pc();
    let mut checked =
        CheckedInputs::of_statement(pp.verifier(), &statement, log_t, log_ram, pc).unwrap();
    let mut records = Vec::new();
    let mut exponents = Vec::new();
    let mut crossings = Vec::new();
    let mut words = Vec::new();
    for g in &geometry {
        let family = &g.family;
        records.push(family.records);
        if let Some(kind) = family.lowering.straddle_family() {
            crossings.push((kind, family.records));
        } else {
            exponents.push((g.id, family.records as u8 + 1));
            for flavour in family.lowering.flavours().iter().filter(|f| f.active) {
                words.push(match flavour.call {
                    PortCall::Keccak(call) => call.word(),
                    PortCall::Bigint(call) => call.word(),
                });
            }
        }
    }
    if !words.is_empty() {
        let config = Configuration::RV64I
            .with(Addon::Xkeccak)
            .with(Addon::Xbigint);
        let fixture = PortFixture::new(config).unwrap();
        let layout = Layout::new_with_configuration(8, 6, 0, config).unwrap();
        let decoder = fixture.decoder();
        let source: Vec<_> = (0_u64..)
            .zip(words)
            .map(|(i, word)| {
                decoder
                    .decode_instruction(word, RAM_START_ADDRESS + 4 * i, false)
                    .unwrap()
            })
            .collect();
        let code = PortBytecode::preprocess(&source, &layout, fixture).unwrap();
        checked = checked.with_port_plan(&code, &exponents).unwrap();
    }
    checked = checked.with_straddle_plan(&crossings).unwrap();
    let plan = checked.port_plan();
    let dimensions = (CYCLE_BITS, RAM_BITS);
    let ports = PortFamilies::new(geometry, (plan, &records), protected, dimensions).unwrap();
    (ports, plan.fields(protected))
}

pub(super) fn check(
    cases: &[Case],
    geometry: Vec<PortGeometry>,
    expected: &[PortEndpoint],
    claims: &PortClaims,
    suite: HashSuite,
) {
    let points = &cases[0].draws.points;
    let protected = cases.iter().any(|case| case.parameters.mu.is_some());
    let (ports, fields) = admit(geometry, protected);
    let links: Vec<_> = cases
        .iter()
        .map(|case| case.link.as_ref().map(LateLink::family))
        .collect();
    let ports = ports
        .prepare_standalone_links(&links, points.r_3.is_some())
        .unwrap();
    let schedule = ports.schedule();
    let counts = expected.iter().map(|e| e.values.len());
    assert!(schedule.fields.iter().copied().eq(counts));
    let pushes: Vec<_> = cases.iter().map(Case::push).collect();
    let weights: Vec<_> = cases.iter().map(Case::weight).collect();
    let witnesses: Vec<_> = cases
        .iter()
        .enumerate()
        .map(|(i, case)| PortFamilyWitness {
            records: Arc::new(case.fixture.records.clone()),
            bound: FamilyBound {
                virtual_view: Some(VirtualView {
                    fold: case.draws.virtual_fold,
                    pushed: &weights[i],
                }),
                ..case.bound()
            },
            pushed: &pushes[i],
        })
        .collect();
    let mut actual = recorded_fixture(&seed(suite));
    let _ = prefix(cases.iter().map(|c| &c.fixture), &mut actual);
    let phase = parameter_groups(cases.iter().map(|c| &c.fixture.family), fields);
    let plan = PhaseTable::for_phases([phase]).unwrap();
    let mut vectors = VectorProver::for_statement(plan.planned_phases());
    let PreparedPorts { members, endpoints } = prepare_ports(
        &ports,
        &witnesses,
        &links,
        (points, fields),
        &mut actual,
        &mut vectors,
    )
    .unwrap()
    .unwrap();
    let _ = vectors.finish().unwrap();
    let targets = cases.iter().flat_map(|c| c.targets.iter().copied());
    assert!(members.iter().map(|m| m.input_claim()).eq(targets));
    let degrees = || schedule.members.iter().map(AsRef::as_ref);
    assert!(members.iter().map(|m| m.degrees()).eq(degrees()));
    let expected_members = cases.iter().flat_map(|case| &case.members);
    assert!(expected_members.map(|m| m.check().degrees()).eq(degrees()));
    let host = HostSchedule::standalone(&degrees().collect::<Vec<_>>()).unwrap();
    let mut tx = recorded_fixture(STANDALONE);
    let (_, outcomes) = prove_standalone(members, host.into_schedule(), &mut tx).unwrap();
    let mut rest = outcomes.as_slice();
    for (case, end) in cases.iter().zip(expected) {
        let family = rest.split_off(..case.members.len()).unwrap();
        assert_eq!(family[0].output_claims, end.values);
        let lanes = case.fixture.family.lane_bits();
        assert_eq!(&family[0].point[lanes..], end.record);
        assert!(family[1..]
            .iter()
            .all(|sibling| sibling.output_claims.is_empty()));
    }
    assert!(rest.is_empty());
    drop(outcomes);
    let (body, actual) = endpoints.finish(&ports, None).unwrap();
    assert!(body.fields.iter().eq(expected.iter().map(|e| &e.values)));
    assert_eq!(&actual, claims);
}

// keep: (c) census A, B and F fix the late schedule at full record heights, including F's singleton class
#[test]
fn census_inventories() {
    let a = &[405_945_u32, 167, 1_328, 166][..];
    let f = &[68_026, 28, 224, 28, 4_260, 2, 2, 1, 124_177, 11][..];
    for ([sponge_bits, load, store], classes, members, parameters) in [
        ([17, 21, 21], a, 44, 378),
        ([17, 21, 21], &[][..], 20, 154),
        ([14, 15, 16], f, 80, 656),
        // The generated no-class leaf has shorter record points than B.
        ([16, 10, 11], &[][..], 20, 132),
    ] {
        let mut fixtures = vec![sponge(8)];
        fixtures[0].family.records = sponge_bits;
        for (index, &live) in classes.iter().enumerate() {
            let mut x = class(index as u8, 8, 1);
            let m = live.next_power_of_two().ilog2() as usize;
            x.family.records = m;
            x.family.selector =
                Selector::Tiles(TileTable::one_class(index as u8, live, m).unwrap());
            fixtures.push(x);
        }
        let inputs: Vec<_> = fixtures
            .iter()
            .map(|fixture| {
                let mut draws = Draws::new(&fixture.family, 0x510e_527f);
                draws.points.r_3 = Some(draws.points.r_4.clone());
                virtual_links(fixture, &draws)
            })
            .collect();
        let mut links: Vec<_> = inputs.iter().map(|x| Some(x.family())).collect();
        for (kind, m) in Family::ALL.into_iter().zip([load, store]) {
            let mut z = crossing(kind, 1);
            z.family.records = m;
            z.family.selector = Selector::Tiles(tiles(kind, 1, m));
            fixtures.push(z);
            links.push(None);
        }
        let (_, geometry) = place(fixtures.iter());
        let (ports, _) = admit(geometry, true);
        let ports = ports
            .prepare_standalone_links(&links, !classes.is_empty())
            .unwrap();
        let schedule = ports.schedule();
        let fields = [175, 126].into_iter().cycle().take(classes.len());
        let expected = [117].into_iter().chain(fields).chain([58, 66]);
        assert_eq!(schedule.fields, expected.collect::<Vec<_>>());
        assert_eq!(schedule.members.len(), members);
        assert_eq!(schedule.mixing, members);
        assert_eq!(schedule.parameters, parameters);
    }
}
