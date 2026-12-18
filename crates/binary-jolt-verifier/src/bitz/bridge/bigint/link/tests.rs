use super::super::{BigintCycleValues, RegisteredBigint};
use crate::bitz::bigint::pointer::BigintPointer;
use crate::bitz::bigint::{BigintClassPlacement, BigintPlacement, BigintPortTiles};
use crate::bitz::bridge::bigint::{record_phase, registration_phase};
use crate::bitz::bridge::bigint_record::BigintRecordReduction;
use crate::bitz::bridge::coverage::check_coverage;
use crate::grinding::{PhaseTable, VectorProver};
use crate::points::eq_index;
use crate::proof::RouterCycleValues;
use crate::stages::hosted::HostedMember;
use crate::stages::link::record::RecordRelation;
use crate::stages::reduce::ports::tests::{mulmod_family, random_fields, reference_base};
use crate::stages::reduce::ports::{
    CyclePoint, FamilyLink, Functional, Pointer, PortColumn, PortLink, PortPoints, PortReads,
};
use crate::stages::router::cycles::ports::tests::{f, router, INC};
use crate::stages::router::cycles::ports::{
    check_port_advice_coverage, ClassLink, ClassLinkValues, PortLinkValues, PortLinks, PortRegister,
};
use crate::transcript::recorded_fixture;
use binary_jolt_arith::family::segments::{Placement, Rect};
use binary_jolt_arith::integer::placement::RecordPlacement;
use binary_jolt_arith::{Addon, Configuration, Layout};
use binary_jolt_isa::BigintFlavour;
use jolt_field::{One, Zero, F128};

const LOG_T: usize = 4;
/// Every fixture record's call pointer.
const BASE: usize = 1;

/// One live record of class `ordinal` on a placed `log_T = 4` pointer; in
/// port mode it carries tiles, whose geometry the record reduction never reads.
fn class(ordinal: usize, ported: bool) -> BigintClassPlacement {
    let geometry = BigintPointer::geometry(LOG_T as u32).unwrap();
    let extents: Vec<_> = BigintPointer::blocks_for(&geometry)
        .map(|(_, width)| width)
        .collect();
    let rects = Placement::new(&Layout::new(4, 5, 0).unwrap(), LOG_T, &extents).unwrap();
    BigintClassPlacement {
        ordinal,
        live: 1,
        rects: Vec::new(),
        pointer: Some(BigintPointer::placed(geometry, rects.rects()).unwrap()),
        ports: ported.then(|| BigintPortTiles {
            bases: Vec::new(),
            delta: vec![Rect {
                column: 0,
                row: 0,
                log_columns: 0,
                log_rows: 0,
            }],
            writer: 1,
            words: 4,
            lane_bits: 2,
            capacity_log: 0,
        }),
    }
}

fn placement(classes: &[(usize, bool)]) -> BigintPlacement {
    let mut counts = [0; 10];
    for &(ordinal, _) in classes {
        counts[ordinal] = 1;
    }
    BigintPlacement {
        counts,
        classes: (classes.iter())
            .map(|&(ordinal, ported)| class(ordinal, ported))
            .collect(),
    }
}

fn prepared(placement: &BigintPlacement) -> (Vec<BigintRecordReduction>, BigintCycleValues) {
    let mut transcript = recorded_fixture(b"rf-class-coverage");
    let phases = PhaseTable::for_phases([
        registration_phase(placement),
        record_phase(placement).unwrap(),
    ])
    .unwrap();
    let mut vectors = VectorProver::for_statement(phases.planned_phases());
    let registered =
        RegisteredBigint::register(placement, &[], (&mut transcript, &mut vectors)).unwrap();
    let r_bit: Vec<_> = random_fields(0x31).take(6).collect();
    let r_3: Vec<_> = random_fields(0x32).take(LOG_T).collect();
    let phi = |offset: usize| eq_index(&r_3, BASE + offset).unwrap();
    let pushed = (registered.gathers().iter())
        .flat_map(|gather| &gather.weights)
        .map(|weight| weight.omega.evaluate(&[], &r_bit).unwrap() * phi(weight.offset))
        .collect();
    let coverage = vec![phi(0); placement.classes().len()];
    let cycle = BigintCycleValues {
        pushed,
        inc: None,
        lane: F128::zero(),
        owned_tag: None,
        coverage,
    };
    let reductions = registered.prepare(
        placement,
        &cycle,
        &r_bit,
        &r_3,
        (&mut transcript, &mut vectors),
    );
    (reductions.unwrap(), cycle)
}

/// Whether one record's check at its call pointer [`BASE`] closes.
fn closes(reduction: &BigintRecordReduction) -> bool {
    let indicators = reduction
        .pointer()
        .pointer()
        .indicators(BASE as u64)
        .unwrap();
    let raw = indicators
        .into_iter()
        .map(|bit| F128::from_raw(u128::from(bit)))
        .collect::<Vec<_>>();
    let values = reduction.outputs_from_indicators(&[], &raw).unwrap();
    let member = reduction.member(values).unwrap();
    member.expected_final_claim(&[]).unwrap() == member.input_claim()
}

// keep: (c) a port-mode record adds β_coverage·live·Φ_{r_3} at offset zero only, matching count_c = Φ_{r_3}(call)
#[test]
fn port_mode_adds_class_coverage_at_offset_zero_only() {
    let (reductions, _) = prepared(&placement(&[(0, true)]));
    assert_eq!(reductions[0].offset_weights().len(), 1);
    assert!(closes(&reductions[0]));
}

// keep: (e) A lane-only class cannot enter the record draw schedule or the bridge.
#[test]
fn reject_class_without_ports() {
    let classes = placement(&[(0, false)]);
    assert!(record_phase(&classes).is_err());
    let phases = PhaseTable::for_phases([registration_phase(&classes)]).unwrap();
    let mut vectors = VectorProver::for_statement(phases.planned_phases());
    assert!(RegisteredBigint::register(
        &classes,
        &[],
        (&mut recorded_fixture(b"missing-ports"), &mut vectors)
    )
    .is_err());
}

// keep: (e) Omitting a port contribution invalidates advice coverage.
#[test]
fn class_counts_close_the_shared_advice_coverage_equation() {
    let classes = placement(&[(0, true), (2, true)]);
    let (reductions, mut cycle) = prepared(&classes);
    assert!(reductions.iter().all(closes));
    assert_eq!(cycle.lane, F128::zero());

    let count_m = f(70);
    let r_3: Vec<_> = random_fields(0x32).take(LOG_T).collect();
    cycle.coverage[1] = eq_index(&r_3, BASE + 1).unwrap();
    let honest: RouterCycleValues = router(
        None,
        count_m + eq_index(&r_3, BASE).unwrap() + cycle.coverage[1],
    );
    let bridge = Some((&classes, &cycle));
    check_port_advice_coverage(&honest, count_m, bridge).unwrap();
    assert!(check_port_advice_coverage(&honest, count_m, None).is_err());
}

// keep: (b) the M table's coverage check adds the port-mode classes' count_c to count_M, so a key with both closes Advice(r_3) only with both
#[test]
fn m_coverage_adds_the_port_mode_class_counts() {
    let classes = placement(&[(0, true)]);
    let (_, cycle) = prepared(&classes);
    let layout =
        Layout::new_with_configuration(4, 5, 0, Configuration::RV64I.with(Addon::M)).unwrap();
    let counts = std::array::from_fn(|index| if index == 0 { 3 } else { 0 });
    let m_table = RecordPlacement::new(&layout, LOG_T as u32, &counts, &[]).unwrap();
    let count_m = f(70);
    let r_3: Vec<_> = random_fields(0x32).take(LOG_T).collect();
    let honest: RouterCycleValues = router(None, count_m + eq_index(&r_3, BASE).unwrap());
    let check = |bridge| {
        let mut transcript = recorded_fixture(b"rf-m-coverage");
        check_coverage(&m_table, &[count_m], (&honest, bridge), &mut transcript)
    };
    let _ = check(Some((&classes, &cycle))).unwrap();
    assert!(check(None).is_err());
}

// keep: (d) a class's outputs are w_c, then inc_link as owner or alias, then its registers
#[test]
fn class_link_absorbs_inc_link_after_w_c() {
    let link = ClassLink::new(BigintFlavour::from_index(0).unwrap(), 2).unwrap();
    let links = PortLinks {
        flags: Vec::new(),
        classes: vec![link.clone()],
    };
    let draws = links.draw(&mut recorded_fixture(b"rf-class-link")).unwrap();
    let owned = PortLinkValues {
        flags: Vec::new(),
        classes: vec![ClassLinkValues {
            z_link: f(40),
            weight: f(41),
        }],
        inc_link: Some(f(0x77)),
    };
    let aliased = PortLinkValues {
        inc_link: None,
        ..owned.clone()
    };
    for (values, native, inc) in [(owned, None, f(0x77)), (aliased, Some(INC), INC)] {
        let members = links.members(
            &draws,
            &values,
            &router(native, f(9)),
            LOG_T,
            &[F128::zero(); 6],
        );
        let registers = link.registers.iter().map(|&register| match register {
            PortRegister::Rs1 => f(1),
            PortRegister::Rs2 => f(2),
            PortRegister::RdPre => f(3),
        });
        let expected: Vec<_> = [f(41), inc].into_iter().chain(registers).collect();
        assert_eq!(members.unwrap()[0].output_claims(), expected);
    }
}

// keep: (c) LinkAddr_{B,c} targets the whole z_{link,c} and LinkWeights_{B,c} w_c, each a literal record sum over live records
#[test]
fn link_addr_takes_the_whole_class_link_target() {
    let family = mulmod_family(reference_base(), &[]);
    let mut random = random_fields(0x53);
    let mut take = |n| random.by_ref().take(n).collect::<Vec<_>>();
    let points = PortPoints {
        a_ram: take(family.ram.log_K_ram()),
        r_bit: take(6),
        r_4: take(family.cycle.bits()),
        r_5: take(family.cycle.bits()),
        r_3: Some(take(family.cycle.bits())),
        straddle: None,
    };
    let lane = vec![F128::zero(); family.lane_bits()];
    let reads = PortReads::compile(&family, &points, &lane, None).unwrap();
    let fields = family.fields(&reads).unwrap();
    let link_chunks = (fields.iter().flatten())
        .filter(|key| {
            matches!(
                key,
                Functional::Cycle {
                    point: CyclePoint::Link,
                    ..
                }
            )
        })
        .count();
    assert_eq!(link_chunks, family.cycle.chunks().len());

    let link = ClassLink::new(BigintFlavour::from_index(0).unwrap(), family.records).unwrap();
    let links = PortLinks {
        flags: Vec::new(),
        classes: vec![link.clone()],
    };
    let draw = links
        .draw(&mut recorded_fixture(b"rf-class-link"))
        .unwrap()
        .classes
        .remove(0);
    let port_link = PortLink::class(&link, &draw).unwrap();
    // Records 0..5 are live (cycle, three bases); 5..8 are padding.
    let records: [(usize, [usize; 3]); 8] = [
        (1, [0x25, 0x31, 0xf0]),
        (3, [0x25, 0x25, 0x40]),
        (5, [0x1000, 0x2000, 0x3000]),
        (7, [0x77, 0x88, 0x77]),
        (9, [0xfffff, 0, 0x12345]),
        (0, [0; 3]),
        (0, [0; 3]),
        (0, [0; 3]),
    ];
    let r_link = &draw.r_link;
    let lift = |word: u64| {
        (0..64)
            .filter(|bit| word >> bit & 1 == 1)
            .map(|bit| eq_index(&points.r_bit, bit).unwrap())
            .sum::<F128>()
    };
    let (mut z_link, mut w_c) = (F128::zero(), F128::zero());
    for (g, (cycle, bases)) in records.iter().enumerate().take(5) {
        let e = eq_index(r_link, g).unwrap();
        for (&alpha, &base) in draw.registers.iter().zip(bases) {
            z_link += e * alpha * lift(0x7fff_8000 + 8 * base as u64);
        }
        w_c += e * eq_index(points.r_3.as_ref().unwrap(), *cycle).unwrap();
    }
    let family_link = FamilyLink {
        link: &port_link,
        target: z_link,
        weight: Some(w_c),
    };
    let members = family.link_members(&reads, &points, &family_link).unwrap();
    let relations: Vec<_> = members
        .iter()
        .map(|(member, _)| member.check().relation())
        .collect();
    assert_eq!(
        relations,
        [RecordRelation::LinkAddr, RecordRelation::LinkWeights]
    );
    for (member, target) in &members {
        let mut sum = F128::zero();
        for (g, (cycle, bases)) in records.iter().enumerate() {
            let values: Vec<F128> = (member.columns().iter())
                .map(|column| match *column {
                    PortColumn::Equality => eq_index(r_link, g).unwrap(),
                    PortColumn::Tile { .. } if g < 5 => F128::one(),
                    PortColumn::Tile { .. } => F128::zero(),
                    PortColumn::Read(functional) => {
                        let aux = match functional.pointer() {
                            Some(Pointer::Base(port)) => family.bases[port].encode(bases[port]),
                            _ => family.cycle.encode(*cycle),
                        };
                        let read = reads.read(&family, functional).unwrap().unwrap();
                        read.evaluate(&aux.unwrap()).unwrap()
                    }
                    PortColumn::Mask { .. }
                    | PortColumn::JointTile { .. }
                    | PortColumn::TraceWeight
                    | PortColumn::Pushed { .. } => unreachable!("not a link column"),
                })
                .collect();
            sum += member.check().evaluate(&values).unwrap();
        }
        assert_eq!(sum, *target);
    }
}
