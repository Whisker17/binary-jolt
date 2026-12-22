use super::carrier::{family_checks, family_ends};
use super::geometry::{
    port_schedule_with_links, port_schedule_with_links_cached, PortAdmission, PortPlanCache,
};
use super::parameter_groups;
use super::*;
use crate::bitz::bridge::ports::PortView;
use crate::grinding::{PhaseTable, VectorProver};
use crate::stages::hosted::{HostSchedule, HostedMember};
use crate::stages::link::pointer::PointerLayout;
use crate::stages::memory::read::ports::{RamPortFields, RamPortPlan};
use crate::stages::reduce::ports::tests::{
    at_layout, keccak_family, mirrors, mulmod, random_fields,
};
use crate::stages::reduce::ports::{
    FamilyLowering, PointerSegment, PointerSegments, PortError, PortFamily, PortPoints, PortReads,
    PortSegments, Selector, TileTable, WordSegment, WordSource,
};
use crate::stages::router::cycles::ports::PortLinks;
use crate::transcript::{recorded_fixture, RecordedTranscript};
use binary_jolt_arith::family::segments::Rect;
use binary_jolt_arith::keccak::KeccakPartition;
use binary_jolt_arith::{Addon, Configuration, Layout};
use jolt_field::{Zero, F128};
use jolt_transcript::{ScriptedTranscript, TranscriptEvent};
use std::sync::Arc;

mod claims;

/// A `MULMOD` class with `ν = 2` over the Keccak fixture's six-bit cycle and
/// 256-word RAM, `live` of `2^records` records.
fn mulmod_family(records: usize, live: usize) -> PortFamily {
    let lowering = FamilyLowering::new(&[mulmod()]).unwrap();
    let cycle = PointerLayout::new(6).unwrap();
    let base = PointerLayout::affine(8, 2).unwrap();
    let block = |segment, columns| PointerSegment { segment, columns };
    let segments = PortSegments {
        words: vec![(
            WordSource::Increment(2),
            WordSegment {
                segment: 0,
                first_lane: 0,
                lane_bits: 2,
            },
        )],
        flags: None,
        cycle: at_layout(&cycle, vec![block(1, 0..cycle.aux_columns())]),
        bases: (0..3)
            .map(|port| at_layout(&base, vec![block(2 + port, 0..base.aux_columns())]))
            .collect(),
    };
    let ram = Layout::new(1, 8, 0x7fff_8000).unwrap();
    PortFamily::new(
        lowering,
        records,
        Selector::Tiles(TileTable::one_class(0, live as u32, records).unwrap()),
        cycle,
        vec![base; 3],
        ram,
        segments,
    )
    .unwrap()
}

/// Keccak with `(ν, m_P) = (5, 3)` and `MULMOD` with `(2, 1)`, in key order.
fn mixed() -> Vec<PortGeometry> {
    [
        (
            RamPortPlan::keccak_family(KeccakPartition::Sponge),
            keccak_family(&KeccakPartition::Sponge.flavours()),
        ),
        (1536, mulmod_family(1, 2)),
    ]
    .map(|(id, family)| PortGeometry {
        id,
        family,
        rects: Vec::new(),
    })
    .into()
}

fn fields(families: &[PortGeometry], protected: bool) -> RamPortFields {
    let count =
        |f: fn(&FamilyLowering) -> bool| families.iter().filter(|g| f(&g.family.lowering)).count();
    let writers = count(FamilyLowering::writes);
    RamPortFields {
        virtual_readers: families.len(),
        read_writers: if protected { writers } else { 0 },
        value_writers: writers,
    }
}

fn points(seed: u128) -> PortPoints {
    let mut random = random_fields(seed);
    let mut take = |n| random.by_ref().take(n).collect::<Vec<_>>();
    PortPoints {
        straddle: None,
        a_ram: take(8),
        r_bit: take(6),
        r_4: take(6),
        r_5: take(6),
        r_3: None,
    }
}

fn transcript() -> ScriptedTranscript<RecordedTranscript, F128> {
    ScriptedTranscript::new(recorded_fixture(b"rf-ports"))
}

fn draws(families: &[PortGeometry], fields: RamPortFields) -> Vec<FamilyDraws> {
    let groups = parameter_groups(families.iter().map(|g| &g.family), fields);
    let mut vectors =
        VectorProver::for_statement(PhaseTable::for_phases([groups]).unwrap().planned_phases());
    let families = families.iter().map(|g| &g.family);
    draw_parameters(families, fields, &mut transcript(), &mut vectors).unwrap()
}

/// One transcript event: an absorb, a squeeze
/// of this many bytes, or a draw of this many fields.
#[derive(Debug, PartialEq, Eq)]
enum Step {
    Absorb,
    Squeeze(usize),
    Draw(usize),
}

// keep: (c) the late draws follow `draw_parameters` for a mixed key, and the plan counts
// parameters and mixing apart
#[test]
fn late_draws_follow_the_section_7_inventory_for_a_mixed_key() {
    let families = mixed();
    let fields = fields(&families, true);
    let mut transcript = transcript();
    let groups = parameter_groups(families.iter().map(|g| &g.family), fields);
    let mut vectors =
        VectorProver::for_statement(PhaseTable::for_phases([groups]).unwrap().planned_phases());
    let geometry = families.iter().map(|g| &g.family);
    let _draws = draw_parameters(geometry, fields, &mut transcript, &mut vectors).unwrap();
    let steps: Vec<_> = (transcript.events().iter())
        .map(|event| match event {
            TranscriptEvent::Absorb(_) => Step::Absorb,
            TranscriptEvent::Squeeze(bytes) => Step::Squeeze(*bytes),
            TranscriptEvent::Challenges(values) => Step::Draw(values.len()),
        })
        .collect();
    // Sponge: μ, μ′, τ over 3 record bits, η for 2 ports, and two base draws.
    // MULMOD: μ, μ′, τ over 1 record bit, η, and three base draws.
    let expected = [
        Step::Absorb,
        Step::Squeeze(size_of::<u64>()),
        Step::Draw(1),
        Step::Draw(1),
        Step::Draw(3),
        Step::Draw(2),
        Step::Draw(4),
        Step::Draw(4),
        Step::Draw(1),
        Step::Draw(1),
        Step::Draw(1),
        Step::Draw(3),
        Step::Draw(4),
        Step::Draw(4),
        Step::Draw(4),
    ];
    assert_eq!(steps, expected);
    // Each grouped mirror block represents the family's base draws.
    let groups = draws::parameter_groups(families.iter().map(|g| &g.family), fields);
    let lengths = groups
        .groups
        .iter()
        .map(|group| Step::Draw(group.kind.len()));
    assert!(lengths.eq([2, 3, 2, 8, 2, 1, 3, 12].map(Step::Draw)));
    let schedule = port_schedule_with_links(&families, fields, &PortLinks::default())
        .unwrap()
        .schedule;
    #[cfg(feature = "test-utils")]
    {
        use crate::grinding::phase;
        use crate::stages::hosted::HostSchedule;
        let contributions = families
            .iter()
            .map(|family| PortContribution::project(family, fields, &PortLinks::default()).unwrap())
            .collect::<Vec<_>>();
        let widths = contributions
            .iter()
            .map(|part| part.widths.as_slice())
            .collect::<Vec<_>>();
        let merged = HostSchedule::standalone(&widths).unwrap();
        assert_eq!(merged.degrees(), schedule.widths().unwrap());
        assert_eq!(
            contributions
                .iter()
                .map(|part| part.fields)
                .collect::<Vec<_>>(),
            schedule.fields
        );
        assert_eq!(
            contributions.iter().map(|part| part.members).sum::<usize>(),
            schedule.mixing
        );
        assert_eq!(
            contributions
                .iter()
                .map(|part| part.parameters)
                .sum::<usize>(),
            schedule.parameters
        );
        assert_eq!(
            contributions.iter().map(|part| part.loss).max(),
            Some(phase::loss(&groups.groups))
        );
    }
    assert_eq!(
        schedule.parameters,
        (1 + 1 + 3 + 2 + 8) + (1 + 1 + 1 + 3 + 12)
    );
    assert_eq!(schedule.mixing, 4 + 4);
}

// keep: (c) a (5,3) and a (2,1) family merge with windows aligned at their ends under the
// member degree bounds
#[test]
fn unequal_record_windows_align_at_their_ends() {
    let families = mixed();
    let fields = fields(&families, true);
    let draws = draws(&families, fields);
    let points = points(1);
    for (geometry, draws) in families.iter().zip(&draws) {
        let family = &geometry.family;
        let (nu, m) = (family.lane_bits(), family.records);
        let lane = vec![F128::zero(); nu];
        let reads = PortReads::compile(family, &points, &lane, Some(&draws.mirror)).unwrap();
        let record_bound = family.cycle.chunks().len() + family.bases[0].chunks().len() + 2;
        for member in family_members(family, &reads, draws, F128::zero(), fields).unwrap() {
            let degrees = member.check().degrees();
            let lanes = degrees.len() - m;
            assert!(lanes == 0 || lanes == nu, "window ν+m_P or m_P");
            assert!(degrees[..lanes].iter().all(|&d| d <= 3));
            assert!(degrees[lanes..].iter().all(|&d| d <= record_bound));
        }
    }
    // Sponge's 5 lane rounds run alone at degree 3. Its 3 record rounds reach
    // d_ptr + d_a + 2 = 6 in access and write; MULMOD's 2 lane rounds (degree
    // 2) overlap Keccak's first two record rounds and its one record round
    // (degree 6) is the last.
    let members = port_schedule_with_links(&families, fields, &PortLinks::default())
        .unwrap()
        .schedule
        .members;
    let members = members.iter().map(|degrees| &**degrees).collect::<Vec<_>>();
    let rounds = HostSchedule::standalone(&members).unwrap();
    assert_eq!(rounds.degrees(), [3, 3, 3, 3, 3, 6, 6, 6]);
}

// keep: (c) only a family's first member outputs its sent fields, so each field list is absorbed once
#[test]
fn each_family_field_list_is_sent_once() {
    let families = mixed();
    let fields = fields(&families, true);
    let draws = draws(&families, fields);
    let points = points(2);
    let PortAdmission {
        schedule,
        endpoints,
        plans,
    } = port_schedule_with_links(&families, fields, &PortLinks::default()).unwrap();
    let mut random = random_fields(3);
    let values: Vec<Vec<F128>> = (schedule.fields.iter())
        .map(|&count| random.by_ref().take(count).collect())
        .collect();
    let pushed = |_: usize, _: PortView, _: &[F128]| Ok(F128::zero());
    let inputs: Vec<_> = draws
        .iter()
        .map(|draws| FamilyInput {
            draws,
            bound: FamilyBound {
                link: None,
                access: Some(F128::zero()),
                written: Some(F128::zero()),
                protected: Some(F128::zero()),
                residual: Some(F128::zero()),
                virtual_view: Some(VirtualView {
                    fold: F128::zero(),
                    pushed: &pushed,
                }),
            },
        })
        .collect();
    let ends = family_ends(&families, &points, &values, &endpoints, true);
    let checks = family_checks(&inputs, fields, &ends, &plans).unwrap();
    let outputs: Vec<_> = checks.iter().map(|check| check.output_claims()).collect();
    let empty: &[F128] = &[];
    let expected = [
        values[0].as_slice(),
        empty,
        empty,
        empty,
        values[1].as_slice(),
        empty,
        empty,
        empty,
    ];
    assert_eq!(outputs, expected);
}

// keep: (d) the admitted schedule includes the early-linked members and the class's two r_3 digits
#[test]
fn linked_schedule_counts_address_members_and_class_cycle_fields() {
    let families = mixed();
    let configuration = Configuration::RV64I
        .with(Addon::Xkeccak)
        .with(Addon::Xbigint);
    let exponents = [(513, 4), (1536, 2)];
    let plan = RamPortPlan::of_configuration(configuration, &exponents).unwrap();
    let links = PortLinks::new(&plan, &exponents).unwrap();
    let fields = plan.fields(true);
    let plain = port_schedule_with_links(&families, fields, &PortLinks::default())
        .unwrap()
        .schedule;
    let schedule = port_schedule_with_links(&families, fields, &links)
        .unwrap()
        .schedule;

    assert_eq!(schedule.mixing, plain.mixing + 3);
    assert_eq!(schedule.fields, [plain.fields[0], plain.fields[1] + 2]);
}

// keep: (e) verification rejects missing or misordered admitted members and off-shape draws
#[test]
fn malformed_member_plan_rejects_before_batch() {
    let families = mixed();
    let families = &families[..1];
    let fields = fields(families, true);
    let draws = draws(families, fields);
    let PortAdmission {
        schedule,
        endpoints,
        mut plans,
    } = port_schedule_with_links(families, fields, &PortLinks::default()).unwrap();
    let pushed = |_: usize, _: PortView, _: &[F128]| Ok(F128::zero());
    let inputs = [FamilyInput {
        draws: &draws[0],
        bound: FamilyBound {
            access: Some(F128::zero()),
            written: Some(F128::zero()),
            protected: Some(F128::zero()),
            residual: Some(F128::zero()),
            virtual_view: Some(VirtualView {
                fold: F128::zero(),
                pushed: &pushed,
            }),
            ..FamilyBound::default()
        },
    }];
    let points = points(4);
    let values = [vec![F128::zero(); schedule.fields[0]]];
    let ends = family_ends(families, &points, &values, &endpoints, true);
    let check = |plans: &[_]| family_checks(&inputs, fields, &ends, plans).map(|_| ());
    check(&plans).unwrap();
    assert!(check(&[]).is_err());

    let member = Arc::get_mut(&mut plans[0]).unwrap().members.pop().unwrap();
    assert!(check(&plans).is_err());
    Arc::get_mut(&mut plans[0]).unwrap().members.push(member);

    let relation = plans[0].members[0].relation;
    Arc::get_mut(&mut plans[0]).unwrap().members[0].relation = plans[0].members[1].relation;
    assert!(check(&plans).is_err());
    Arc::get_mut(&mut plans[0]).unwrap().members[0].relation = relation;

    let mut incomplete = draws[0].clone();
    let _ = incomplete.eta.pop();
    let incomplete = [FamilyInput {
        draws: &incomplete,
        bound: inputs[0].bound,
    }];
    assert!(family_checks(&incomplete, fields, &ends, &plans).is_err());
}

// keep: (d) the flat port index preserves first-use numbering, term order and degrees across the port routes.
#[test]
fn indexed_plan_matches_first_use_across_port_routes() {
    use super::super::reads::ReadPlan;
    use super::members::plan_members;
    use sha3::{Digest, Sha3_256};

    let mut inventory = Sha3_256::new();
    for family in port_plan_fixtures() {
        for protected in [false, true] {
            let fields = RamPortFields {
                read_writers: usize::from(protected),
                ..RamPortFields::default()
            };
            let linked = matches!(family.selector, Selector::Tiles(_));
            let indexed = ReadPlan::new(&family, linked).unwrap();
            let mut first_use = ReadPlan::new(&family, linked).unwrap();
            first_use.legacy = true;
            let members = |reads: &ReadPlan| {
                let mut members = plan_members(&family, reads, fields).unwrap();
                if family.lowering.straddle_family().is_none() {
                    let terms = family.lowering.active().map(|(flag, port, _)| {
                        let selector = if linked {
                            LinkSelector::Live
                        } else {
                            LinkSelector::Flag(flag)
                        };
                        (port, selector)
                    });
                    members.push(family.plan_link_addr(reads, terms).unwrap());
                    if linked {
                        members.push(family.plan_link_weights(reads).unwrap());
                    }
                }
                members
            };
            let expected = members(&first_use);
            let actual = members(&indexed);
            assert_eq!(actual, expected, "{:?}", family.lowering);
            for plan in actual {
                let degrees = plan.degrees.clone();
                let factors: Vec<Vec<_>> = plan
                    .products()
                    .map(|(_, (left, right))| left.iter().chain(right).copied().collect())
                    .collect();
                inventory.update(format!(
                    "{:?}{:?}{degrees:?}{factors:?}\n",
                    plan.relation, plan.columns
                ));
                let check = plan.bind(&family, &[], |_| Ok(F128::zero())).unwrap();
                assert_eq!(check.check().degrees(), *degrees);
            }
        }
    }
    let digest: [u8; 32] = inventory.finalize().into();
    assert_eq!(digest, BASE_PORT_INVENTORY);
}

const BASE_PORT_INVENTORY: [u8; 32] = [
    86, 119, 238, 219, 176, 184, 126, 216, 173, 137, 106, 46, 47, 228, 75, 122, 155, 61, 153, 162,
    102, 9, 253, 57, 172, 152, 174, 69, 192, 14, 247, 152,
];

fn port_plan_fixtures() -> impl Iterator<Item = PortFamily> {
    use binary_jolt_arith::straddle::Family;
    use binary_jolt_isa::{BigintFlavour, PortCall};

    let keccak = KeccakPartition::ALL.into_iter().flat_map(|partition| {
        let [first, second] = partition.flavours();
        [
            keccak_family(&[first]),
            keccak_family(&[second]),
            keccak_family(&[first, second]),
        ]
    });
    let bigint = BigintFlavour::all().flat_map(|flavour| {
        [2, 3, 8].map(move |digits| {
            let base = PointerLayout::affine(16, digits).unwrap();
            let mut family = crate::stages::reduce::ports::tests::mulmod_family(base, &[]);
            family.lowering = FamilyLowering::new(&[PortCall::Bigint(flavour)]).unwrap();
            family.bases.truncate(family.lowering.ports());
            family.segments.bases.truncate(family.lowering.ports());
            family
        })
    });
    let straddle = Family::ALL.map(|kind| {
        super::super::straddle_family(
            kind,
            3,
            PointerLayout::affine(6, 3).unwrap(),
            PointerLayout::affine(8, 4).unwrap(),
            &Layout::new(1, 8, 0).unwrap(),
            TileTable::scalar_fixture(kind, 1, 8),
        )
        .unwrap()
    });
    keccak.chain(bigint).chain(straddle)
}

// keep: (e) admission and direct compilation reject a straddle layout moved off the relative RAM origin.
#[test]
fn straddle_admission_requires_zero_ram_origin() {
    use crate::stages::router::cycles::straddle::StraddleDraws;
    use binary_jolt_arith::family::segments::Rect;
    use binary_jolt_arith::straddle::Family;

    let kind = Family::StraddleStore;
    let plan = RamPortPlan::of_configuration(Configuration::RV64I, &[])
        .unwrap()
        .with_straddle(&[(kind, 3)])
        .unwrap();
    let family = super::super::straddle_family(
        kind,
        3,
        PointerLayout::affine(6, 3).unwrap(),
        PointerLayout::affine(8, 4).unwrap(),
        &Layout::new(1, 8, 0).unwrap(),
        TileTable::scalar_fixture(kind, 1, 8),
    )
    .unwrap();
    let mut rects = Vec::new();
    for (segment, bits) in segment_variables(&family) {
        let rect = Rect {
            column: 0,
            row: 0,
            log_columns: u32::try_from(bits.unwrap()).unwrap(),
            log_rows: 3,
        };
        rects.resize(rects.len().max(segment + 1), rect);
        rects[segment] = rect;
    }
    let mut geometry = PortGeometry {
        id: kind.ram_port_id(),
        family,
        rects,
    };
    let admit = |geometry| PortFamilies::new(vec![geometry], (&plan, &[3]), true, (6, 8));
    let mut points = points(4);
    let occupied = Family::ALL.map(|family| (family == kind).then_some(3));
    let straddle = StraddleDraws::draw(occupied, &mut transcript()).unwrap();
    points.straddle = Some(straddle.points(points.r_4.clone()));
    let lane = vec![F128::zero(); geometry.family.lane_bits()];
    let compile = |family: &PortFamily| PortReads::compile(family, &points, &lane, None);
    assert!(admit(geometry.clone()).is_ok());
    assert!(compile(&geometry.family).is_ok());
    geometry.family.ram = Layout::new(1, 8, 0x8000).unwrap();
    assert!(matches!(
        compile(&geometry.family),
        Err(PortError::Geometry(
            "a straddle link reads relative addresses"
        ))
    ));
    assert!(admit(geometry).is_err());
}

fn stacked_span_rects(family: &PortFamily, span_logs: &[u32]) -> (Vec<Rect>, u64) {
    let mut seg_bits = Vec::new();
    for (segment, bits) in segment_variables(family) {
        if segment >= seg_bits.len() {
            seg_bits.resize(segment + 1, 0);
        }
        seg_bits[segment] = bits.unwrap();
    }
    let mut rects = Vec::with_capacity(seg_bits.len() * span_logs.len());
    let mut row = 0u64;
    for bits in seg_bits {
        for &span_log in span_logs {
            let total = bits + span_log as usize;
            let log_cols = total.min(8) as u32;
            let log_rows = (total - log_cols as usize) as u32;
            let step = 1u64 << log_rows;
            row = row.next_multiple_of(step);
            rects.push(Rect {
                column: 0,
                row,
                log_columns: log_cols,
                log_rows,
            });
            row += step;
        }
    }
    (rects, row)
}

// keep: (c) compare deferred trace, weight and growth evaluations with materialized claims.
#[test]
fn deferred_port_evaluation_matches_materialized_terminal_plan() {
    check_deferred_terminal(&[3], 6);
    check_deferred_terminal(&[2, 1, 0], 6);
    check_deferred_terminal(&[2, 1, 0], 1);
}

fn check_deferred_terminal(span_logs: &[u32], log_t: usize) {
    use super::deferred::{evaluate_deferred_ports, DeferredPortFamily};
    use crate::stages::link::keccak::RoutedClaims;
    use crate::stages::reduce::cycles::family::terminal::{CycleTables, TerminalOutput};
    use crate::stages::reduce::cycles::family::{FamilyClaims, FamilyMember};
    use binary_jolt_arith::SHEET_COLUMNS;

    let family = keccak_family(&KeccakPartition::Sponge.flavours());
    let records = family.records;
    let (rects, row) = stacked_span_rects(&family, span_logs);
    let geometry = PortGeometry {
        id: RamPortPlan::keccak_family(KeccakPartition::Sponge),
        family,
        rects,
    };
    let pts = points(4);
    let lane: Vec<F128> = (0..geometry.family.lane_bits())
        .map(|i| F128::from_raw((i as u128 + 5) * 0x1001))
        .collect();
    let mirror = mirrors(&geometry.family, 0x53);
    let reads = PortReads::compile(&geometry.family, &pts, &lane, Some(&mirror)).unwrap();
    let plan = Arc::new(geometry.family.grouped(&reads.plan).unwrap());
    let sent: Vec<F128> = (0..plan.len())
        .map(|i| F128::from_raw((i as u128 + 11) * 0x3331))
        .collect();
    let (end, _) = geometry
        .family
        .endpoint_values_for_verifier(reads, &plan, &sent)
        .unwrap();
    let record: Vec<F128> = (0..records)
        .map(|i| F128::from_raw((i as u128 + 7) * 0x7719))
        .collect();
    let deferred = DeferredPortFamily::from_deferred(&geometry, end, sent, record).unwrap();
    let claims = deferred.materialize_claims().unwrap();

    let total_rows = row.next_power_of_two().max(1u64 << log_t);
    let log_sheets = (total_rows.trailing_zeros() as usize) - log_t;
    let mut deferred_claims = FamilyClaims::default();
    deferred_claims
        .extend_keccak(RoutedClaims {
            claims: Vec::new(),
            deferred_ports: vec![deferred.clone()],
            ram: Vec::new(),
        })
        .unwrap();

    let materialized_member =
        FamilyMember::draw(claims, log_t, log_sheets, log_sheets, &mut transcript()).unwrap();
    let deferred_member = FamilyMember::draw_admitted(
        deferred_claims,
        None,
        (log_t, log_sheets, log_sheets),
        &mut transcript(),
    )
    .unwrap();
    assert_eq!(
        deferred_member.input_claim(),
        materialized_member.input_claim()
    );

    let cycle: Vec<F128> = (0..log_t)
        .map(|i| F128::from_raw((i as u128 + 23) * 0x517c))
        .collect();
    let opened: Vec<F128> = (0..(SHEET_COLUMNS << log_sheets))
        .map(|i| F128::from_raw((i as u128 + 1) * 0x2545))
        .collect();
    assert_eq!(
        deferred_member.trace_terminal(&cycle, &opened).unwrap(),
        materialized_member.trace_terminal(&cycle, &opened).unwrap(),
    );
    assert_eq!(
        deferred_member.column_weights(&cycle).unwrap(),
        materialized_member.column_weights(&cycle).unwrap(),
    );
    assert_eq!(
        deferred_member.weight_at_cell(0, 0),
        materialized_member.weight_at_cell(0, 0),
    );

    let columns: Vec<_> = random_fields(31).take(SHEET_COLUMNS).collect();
    let sheets: Vec<_> = random_fields(41).take(1 << log_sheets).collect();
    let flattened: Vec<_> = sheets
        .iter()
        .flat_map(|&sheet| columns.iter().map(move |&col| col * sheet))
        .collect();
    let growth = evaluate_deferred_ports(
        &[deferred],
        materialized_member.gammas(),
        &cycle,
        &mut CycleTables::new(&cycle),
        &mut TerminalOutput::Growth {
            columns: &columns,
            sheets: &sheets,
        },
        log_t,
        log_sheets,
    )
    .unwrap();
    assert_eq!(
        growth,
        materialized_member
            .trace_terminal(&cycle, &flattened)
            .unwrap()
    );
}

// keep: (d) identical Xbigint pointer reads still bind distinct class selectors
#[test]
fn bigint_read_cache_preserves_linked_class_members() {
    use binary_jolt_isa::{BigintFlavour, PortCall};

    let families = [0, 2].map(|class| {
        let call = PortCall::Bigint(BigintFlavour::from_index(class).unwrap());
        let mut family = mulmod_family(1, 2);
        family.lowering = FamilyLowering::new(&[call]).unwrap();
        family.selector = Selector::Tiles(TileTable::one_class(class, 2, 1).unwrap());
        PortGeometry {
            id: RamPortPlan::family(call),
            family,
            rects: Vec::new(),
        }
    });
    let exponents = families.each_ref().map(|geometry| (geometry.id, 2));
    let configuration = Configuration::RV64I.with(Addon::Xbigint);
    let plan = RamPortPlan::of_configuration(configuration, &exponents).unwrap();
    let links = PortLinks::new(&plan, &exponents).unwrap();
    let fields = plan.fields(true);
    let cache = PortPlanCache::default();
    let cached = port_schedule_with_links_cached(&families, fields, &links, Some(&cache)).unwrap();
    let direct = port_schedule_with_links(&families, fields, &links).unwrap();
    assert!(Arc::ptr_eq(&cached.endpoints[0], &cached.endpoints[1]));
    assert_ne!(cached.plans[0], cached.plans[1]);
    assert_eq!(cached.plans, direct.plans);
    assert_eq!(cached.endpoints, direct.endpoints);
    assert_eq!(cached.schedule, direct.schedule);
}

// keep: (b) PortPlanCache hits across differing record widths recompute schedule.parameters from the current family
#[test]
fn port_plan_cache_recomputes_parameters_for_differing_record_widths() {
    let cache = PortPlanCache::default();
    let first = [PortGeometry {
        id: 1536,
        family: mulmod_family(1, 2),
        rects: Vec::new(),
    }];
    let second = [PortGeometry {
        id: 1536,
        family: mulmod_family(2, 3),
        rects: Vec::new(),
    }];
    let fields = fields(&first, true);
    let links = PortLinks::default();

    let first_admitted =
        port_schedule_with_links_cached(&first, fields, &links, Some(&cache)).unwrap();
    let cached = port_schedule_with_links_cached(&second, fields, &links, Some(&cache)).unwrap();
    let uncached = port_schedule_with_links(&second, fields, &links).unwrap();

    assert!(Arc::ptr_eq(&first_admitted.plans[0], &cached.plans[0]));
    assert_eq!(cached.schedule, uncached.schedule);
    assert_eq!(cached.schedule.parameters, 19);
}

// keep: (b) deferred suffix correction skips out-of-block zero columns when partial blocks share one segment
#[test]
fn deferred_suffix_correction_matches_materialized_with_shared_segment_blocks() {
    use super::deferred::DeferredPortFamily;
    use crate::stages::link::keccak::RoutedClaims;
    use crate::stages::reduce::cycles::family::{FamilyClaims, FamilyMember};
    use binary_jolt_arith::family::capacity::spans;
    use binary_jolt_arith::SHEET_COLUMNS;
    use jolt_field::One;

    let lowering = FamilyLowering::new(&[mulmod()]).unwrap();
    let cycle_layout = PointerLayout::new(6).unwrap();
    let base = PointerLayout::affine(8, 2).unwrap();
    let block = |segment, columns| PointerSegment { segment, columns };
    // Blocks 0..3 and 5..9 share segment 1; full chunks 0..8 and 8..16 place stored zero
    // columns at local 0 and 3, where local 3 is padding for block 0..3.
    let segments = PortSegments {
        words: vec![(
            WordSource::Increment(2),
            WordSegment {
                segment: 0,
                first_lane: 0,
                lane_bits: 2,
            },
        )],
        flags: None,
        cycle: PointerSegments {
            chunks: vec![0..8, 8..16],
            blocks: vec![
                block(1, 0..3),
                block(2, 3..5),
                block(1, 5..9),
                block(3, 9..16),
            ],
        },
        bases: (0..3)
            .map(|port| at_layout(&base, vec![block(4 + port, 0..base.aux_columns())]))
            .collect(),
    };
    let ram = Layout::new(1, 8, 0x7fff_8000).unwrap();
    let (records, capacity) = (2, 3u64);
    let family = PortFamily::new(
        lowering,
        records,
        Selector::Tiles(TileTable::with_capacity(0, capacity as u32, capacity as u32).unwrap()),
        cycle_layout,
        vec![base; 3],
        ram,
        segments,
    )
    .unwrap();
    let span_logs: Vec<u32> = spans(capacity).collect();
    let (rects, row) = stacked_span_rects(&family, &span_logs);
    let geometry = PortGeometry {
        id: 1536,
        family,
        rects,
    };
    let pts = points(9);
    let lane: Vec<F128> = (0..geometry.family.lane_bits())
        .map(|i| F128::from_raw((i as u128 + 3) * 0x1001))
        .collect();
    let mirror = mirrors(&geometry.family, 0x57);
    let reads = PortReads::compile(&geometry.family, &pts, &lane, Some(&mirror)).unwrap();
    let plan = Arc::new(geometry.family.grouped(&reads.plan).unwrap());
    let sent: Vec<F128> = (0..plan.len())
        .map(|i| F128::from_raw((i as u128 + 13) * 0x3331))
        .collect();
    let record = vec![F128::one(), F128::one()];
    let endpoint_fields = geometry.family.endpoint(&reads, &pts, &lane).unwrap();
    let materialized = tensor_claims(
        &geometry,
        PortEndpoint {
            fields: endpoint_fields,
            values: sent.clone(),
            record: record.clone(),
        },
    )
    .unwrap();
    let (end, _) = geometry
        .family
        .endpoint_values_for_verifier(reads, &plan, &sent)
        .unwrap();
    let deferred = DeferredPortFamily::from_deferred(&geometry, end, sent, record).unwrap();
    let materialized_values: Vec<F128> = materialized.iter().map(|c| c.value).collect();
    assert_eq!(deferred.values(), materialized_values.as_slice());

    let log_t = 6;
    let total_rows = row.next_power_of_two().max(1u64 << log_t);
    let log_sheets = (total_rows.trailing_zeros() as usize) - log_t;
    let mut deferred_claims = FamilyClaims::default();
    deferred_claims
        .extend_keccak(RoutedClaims {
            claims: Vec::new(),
            deferred_ports: vec![deferred],
            ram: Vec::new(),
        })
        .unwrap();
    let materialized_member = FamilyMember::draw(
        materialized,
        log_t,
        log_sheets,
        log_sheets,
        &mut transcript(),
    )
    .unwrap();
    let deferred_member = FamilyMember::draw_admitted(
        deferred_claims,
        None,
        (log_t, log_sheets, log_sheets),
        &mut transcript(),
    )
    .unwrap();
    assert_eq!(
        deferred_member.input_claim(),
        materialized_member.input_claim()
    );
    let cycle: Vec<F128> = (0..log_t)
        .map(|i| F128::from_raw((i as u128 + 17) * 0x517c))
        .collect();
    let opened: Vec<F128> = (0..(SHEET_COLUMNS << log_sheets))
        .map(|i| F128::from_raw((i as u128 + 1) * 0x2545))
        .collect();
    assert_eq!(
        deferred_member.trace_terminal(&cycle, &opened).unwrap(),
        materialized_member.trace_terminal(&cycle, &opened).unwrap(),
    );
    assert_eq!(
        deferred_member.column_weights(&cycle).unwrap(),
        materialized_member.column_weights(&cycle).unwrap(),
    );
}

// keep: (e) deferred port evaluation rejects cycle points whose length disagrees with log_t
#[test]
fn deferred_port_evaluator_rejects_mismatched_cycle_length() {
    use super::deferred::{evaluate_deferred_ports, DeferredPortFamily};
    use crate::stages::reduce::cycles::family::terminal::{CycleTables, TerminalOutput};
    use binary_jolt_arith::SHEET_COLUMNS;

    let family = mulmod_family(1, 2);
    let (rects, row) = stacked_span_rects(&family, &[family.records as u32]);
    let geometry = PortGeometry {
        id: 1536,
        family,
        rects,
    };
    let pts = points(11);
    let lane = vec![F128::zero(); geometry.family.lane_bits()];
    let mirror = mirrors(&geometry.family, 0x59);
    let reads = PortReads::compile(&geometry.family, &pts, &lane, Some(&mirror)).unwrap();
    let plan = Arc::new(geometry.family.grouped(&reads.plan).unwrap());
    let sent = vec![F128::zero(); plan.len()];
    let (end, _) = geometry
        .family
        .endpoint_values_for_verifier(reads, &plan, &sent)
        .unwrap();
    let deferred =
        DeferredPortFamily::from_deferred(&geometry, end, sent, vec![F128::zero()]).unwrap();
    let gammas = vec![F128::from_raw(1); deferred.claim_count()];
    let log_t = 6;
    let total_rows = row.next_power_of_two().max(1u64 << log_t);
    let log_sheets = (total_rows.trailing_zeros() as usize) - log_t;
    for bad_len in [log_t - 1, log_t + 1] {
        let cycle = vec![F128::zero(); bad_len];
        let mut tables = CycleTables::new(&cycle);
        let mut weights = vec![F128::zero(); SHEET_COLUMNS << log_sheets];
        assert!(evaluate_deferred_ports(
            std::slice::from_ref(&deferred),
            &gammas,
            &cycle,
            &mut tables,
            &mut TerminalOutput::Weights(&mut weights),
            log_t,
            log_sheets,
        )
        .is_err());
    }
}
