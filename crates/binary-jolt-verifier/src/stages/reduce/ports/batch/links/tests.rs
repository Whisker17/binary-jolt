use super::*;
use crate::points::eq_index;
use crate::proof::StandalonePortProof;
use crate::stages::link::keccak_port::link::late_link;
use crate::stages::link::pointer::PointerLayout;
use crate::stages::memory::read::ports::RamPortFields;
use crate::stages::reduce::ports::tests::{
    keccak_family, mulmod_family, random_fields, random_points, reference_base,
};
use crate::stages::reduce::ports::{verify_linked_batch, PortFamilies};
use crate::stages::router::cycles::ports::{ClassLinkDraw, FlagLinkDraw};
use crate::transcript::recorded_fixture;
use binary_jolt_arith::Layout;
use binary_jolt_isa::KeccakCall;
use jolt_field::Zero;

/// The byte address's lift at `r_bit`: the sum of the bit weights of `word`.
fn lift(word: u64, r_bit: &[F128]) -> F128 {
    (0..64)
        .filter(|bit| word >> bit & 1 != 0)
        .map(|bit| eq_index(r_bit, bit).unwrap())
        .sum()
}

/// `KeccakF` and `KeccakFXor` over two records, at `L = 0x7fff_86d8`, whose
/// nonzero low bits carry into the high word.
fn two_port_family() -> PortFamily {
    let fixture = keccak_family(&[KeccakCall::KeccakF, KeccakCall::KeccakFXor]);
    let ram = Layout::new(1, 8, 0x7fff_86d8).unwrap();
    PortFamily::new(
        fixture.lowering.clone(),
        1,
        fixture.selector,
        fixture.cycle.clone(),
        fixture.bases.clone(),
        ram,
        fixture.segments.clone(),
    )
    .unwrap()
}

fn flag_draw(ports: Vec<F128>, r_link: Vec<F128>) -> FlagLinkDraw {
    FlagLinkDraw {
        ports,
        keep: F128::zero(),
        lane: F128::zero(),
        code: F128::zero(),
        r_link,
    }
}

// keep: (c) LinkAddr's record sum over Keccak's link terms equals a written-in sum of weighted byte-address lifts
#[test]
fn link_addr_summand_matches_a_literal_record_sum() {
    let family = two_port_family();
    let points = random_points(&family, 0x51);
    let lane = vec![F128::zero(); family.lane_bits()];
    let reads = PortReads::compile(&family, &points, &lane, None).unwrap();
    let mut random = random_fields(0x77);
    let alpha: Vec<F128> = random.by_ref().take(2).collect();
    let draw = flag_draw(
        alpha.clone(),
        random.by_ref().take(family.records).collect(),
    );
    let member = family.link_addr(&reads, &points, &late_link(&family, &draw).unwrap());
    let member = member.unwrap();
    let r_call = &draw.r_link;

    // Record 0 is a KeccakF call (flag 0) with port 0 at word 0x25; record 1
    // is a KeccakFXor call (flag 1) with ports 0 and 1 at words 0x31 and 0xf0.
    // Record 0's unused port 1 holds word 0x77.
    let records = [([true, false], [0x25, 0x77]), ([false, true], [0x31, 0xf0])];
    let r_bit = &points.r_bit;
    let expected = eq_index(r_call, 0).unwrap() * alpha[0] * lift(0x7fff_8800, r_bit)
        + eq_index(r_call, 1).unwrap()
            * (alpha[0] * lift(0x7fff_8860, r_bit) + alpha[1] * lift(0x7fff_8e58, r_bit));
    let mut sum = F128::zero();
    for (g, (flags, bases)) in records.iter().enumerate() {
        let values: Vec<F128> = (member.columns().iter())
            .map(|column| match *column {
                PortColumn::Equality => Some(eq_index(r_call, g).unwrap()),
                PortColumn::Read(Functional::Flag(f)) => Some(F128::from_raw(u128::from(flags[f]))),
                PortColumn::Read(
                    functional
                    @ (Functional::Address { port, .. } | Functional::Carry { port, .. }),
                ) => {
                    let aux = family.bases[port].encode(bases[port]).unwrap();
                    let read = reads.read(&family, functional).unwrap().unwrap();
                    Some(read.evaluate(&aux).unwrap())
                }
                PortColumn::Mask { .. }
                | PortColumn::Tile { .. }
                | PortColumn::JointTile { .. }
                | PortColumn::TraceWeight
                | PortColumn::Pushed { .. }
                | PortColumn::Read(_) => None,
            })
            .collect::<Option<_>>()
            .unwrap();
        sum += member.check().evaluate(&values).unwrap();
    }
    assert_eq!(member.check().relation(), RecordRelation::LinkAddr);
    assert_eq!(sum, expected);
}

// keep: (a) an Xbigint class supplies LinkAddr's terms from its own ClassLinkDraw, one live-selected term per register
#[test]
fn a_class_link_draw_supplies_live_link_terms() {
    let family = mulmod_family(reference_base(), &[]);
    let points = random_points(&family, 0x52);
    let lane = vec![F128::zero(); family.lane_bits()];
    let reads = PortReads::compile(&family, &points, &lane, None).unwrap();
    let mut random = random_fields(0x78);
    let draw = ClassLinkDraw {
        registers: random.by_ref().take(3).collect(),
        inc: random.next().unwrap(),
        r_link: random.by_ref().take(2 + family.records).collect(),
    };
    let link = PortLink {
        record: draw.r_link[2..].to_vec(),
        terms: (draw.registers.iter().enumerate())
            .map(|(port, &coefficient)| LinkTerm {
                port,
                coefficient,
                selector: LinkSelector::Live,
            })
            .collect(),
    };
    let member = family.link_addr(&reads, &points, &link).unwrap();
    let tile = |column: &PortColumn| matches!(column, PortColumn::Tile { .. });
    assert!(member.columns().iter().any(tile));
    let flag = LinkTerm {
        selector: LinkSelector::Flag(0),
        ..link.terms[0]
    };
    let flagged = PortLink {
        terms: vec![flag],
        ..link.clone()
    };
    let error = family.link_addr(&reads, &points, &flagged).unwrap_err();
    assert!(
        error
            .to_string()
            .ends_with("a link selector the family does not commit"),
        "{error}"
    );
}

// keep: (b) a public address delta must preserve the scheduled degree of the final carry
#[test]
fn link_addr_degree_includes_high_carry_at_zero_bit_point() {
    let family = mulmod_family(PointerLayout::affine(20, 12).unwrap(), &[]);
    let lane = vec![F128::zero(); family.lane_bits()];
    let mut points = random_points(&family, 0x53);
    let link = PortLink {
        record: vec![F128::zero(); family.records],
        terms: vec![LinkTerm {
            port: 0,
            coefficient: F128::from_raw(1),
            selector: LinkSelector::Live,
        }],
    };
    let degrees = |points: &PortPoints| {
        let reads = PortReads::compile(&family, points, &lane, None).unwrap();
        family
            .link_addr(&reads, points, &link)
            .unwrap()
            .check()
            .degrees()
    };
    let sampled = degrees(&points);
    points.r_bit.fill(F128::zero());
    assert_eq!(degrees(&points), sampled);
}

// keep: (e) LinkAddr_P rejects a record point, selector or port outside the family, and the batch a link list of the wrong length
#[test]
fn link_addr_rejects_terms_outside_the_family_and_unmatched_link_lists() {
    let family = two_port_family();
    let points = random_points(&family, 0x51);
    let lane = vec![F128::zero(); family.lane_bits()];
    let reads = PortReads::compile(&family, &points, &lane, None).unwrap();
    let link = late_link(
        &family,
        &flag_draw(
            vec![F128::from_raw(1); 2],
            vec![F128::from_raw(1); family.records],
        ),
    );
    let link = link.unwrap();
    assert!(family.link_addr(&reads, &points, &link).is_ok());
    let rejection = |edit: &dyn Fn(&mut PortLink)| {
        let mut link = link.clone();
        edit(&mut link);
        family
            .link_addr(&reads, &points, &link)
            .unwrap_err()
            .to_string()
    };
    let short = rejection(&|link| link.record.clear());
    assert!(
        short.ends_with("a link point over the record coordinates"),
        "{short}"
    );
    let live = rejection(&|link| link.terms[0].selector = LinkSelector::Live);
    assert!(
        live.ends_with("a link selector the family does not commit"),
        "{live}"
    );
    let flag = rejection(&|link| link.terms[0].selector = LinkSelector::Flag(4));
    assert!(
        flag.ends_with("a link selector the family does not commit"),
        "{flag}"
    );
    let port = rejection(&|link| link.terms[0].port = 3);
    assert!(port.ends_with("a port outside the bases"), "{port}");

    let families = PortFamilies::default();
    let mut transcript = recorded_fixture(b"rf-link-addr");
    let proof = StandalonePortProof::default();
    let fields = RamPortFields::default();
    let links = [Some(FamilyLink {
        link: &link,
        target: F128::from_raw(1),
        weight: None,
    })];
    let error = verify_linked_batch(
        &families,
        &[],
        &links,
        &points,
        fields,
        &proof,
        &mut transcript,
    );
    let error = error.unwrap_err().to_string();
    assert!(
        error.ends_with("one input, link and field list per family"),
        "{error}"
    );
}

// keep: (d) cached address factors preserve first-use column numbering and term order
#[test]
fn indexed_link_matches_column_by_column_assembly() {
    let family = two_port_family();
    let points = random_points(&family, 0x51);
    let reads = PortReads::compile(
        &family,
        &points,
        &vec![F128::zero(); family.lane_bits()],
        None,
    )
    .unwrap();
    let draw = flag_draw(
        random_fields(0x77).take(2).collect(),
        vec![F128::zero(); family.records],
    );
    let link = late_link(&family, &draw).unwrap();
    let mut legacy = ReadPlan::new(&family, false).unwrap();
    legacy.legacy = true;
    let lift = WordLift::new(&points.r_bit).unwrap();
    let mut reference = Builder::new(&family, &legacy);
    let _ = reference.column(PortColumn::Equality);
    for (index, term) in link.terms.iter().enumerate() {
        let LinkSelector::Flag(flag) = term.selector else {
            unreachable!()
        };
        let prefix = [
            PortColumn::Equality,
            PortColumn::Read(Functional::Flag(flag)),
        ];
        let monomials = family.address_monomials(&legacy, term.port).unwrap();
        reference.term(
            Coefficient::Link {
                term: index,
                lift: Some(monomials.high),
            },
            &prefix,
        );
        for (lift, factors) in monomials.terms {
            let columns = monomials.factors[factors].iter().copied();
            reference.term(
                Coefficient::Link { term: index, lift },
                &prefix.into_iter().chain(columns).collect::<Vec<_>>(),
            );
        }
    }
    let expected = reference
        .finish(RecordRelation::LinkAddr, false)
        .unwrap()
        .bind(&family, &link.record, |recipe| {
            link_coefficient(recipe, &link, &lift)
        })
        .unwrap();
    let actual = family.link_addr(&reads, &points, &link).unwrap();
    assert_eq!(actual.columns, expected.columns);
    assert_eq!(actual.check.degrees(), expected.check.degrees());
    assert_eq!(actual.check.into_terms(), expected.check.into_terms());
}
