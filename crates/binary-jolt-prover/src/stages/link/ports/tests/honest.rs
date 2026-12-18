use super::*;

fn selected(family: &PortFamily, records: &[PortRecord], call: usize, flavour: usize) -> bool {
    match &family.selector {
        Selector::Flags => records[call].flavour == Some(flavour),
        Selector::Tiles(tiles) => tiles.selects(tiles.class(), call),
    }
}

/// A member's claimed sum from RAM semantics: integer addresses, the words
/// before and after each call, cycles and selectors.
pub(super) fn target(
    relation: RecordRelation,
    family: &PortFamily,
    records: &[PortRecord],
    after: After,
    draws: &Draws,
) -> F128 {
    let points = &draws.points;
    let mut sum = F128::zero();
    for (call, record) in records.iter().enumerate() {
        for (flavour, port, lowering) in family.lowering.active() {
            if !selected(family, records, call, flavour) {
                continue;
            }
            let base = record.bases[port];
            for lane in 0..lowering.words {
                let row = lane + (call << family.lane_bits());
                let address = base + lane;
                let at = |point: &[F128], index| eq_index(point, index).unwrap();
                let ram = at(&points.a_ram, address);
                let delta =
                    lift(before(address) ^ after(call, lane, address), &points.r_bit).unwrap();
                sum += if relation == RecordRelation::PortAccess {
                    draws.virtual_fold
                        * draws.pushed(port, row)
                        * ram
                        * at(&points.r_4, record.cycle)
                } else if relation == RecordRelation::PortWrite && lowering.increment.is_some() {
                    let cycles = at(&points.r_5, record.cycle)
                        + draws
                            .mu
                            .map_or(F128::zero(), |mu| mu * at(&points.r_4, record.cycle));
                    let residual = if lowering.output.is_some() {
                        draws.mu_prime * draws.pushed(port, row)
                    } else {
                        F128::zero()
                    };
                    delta * (ram * cycles + residual)
                } else {
                    F128::zero()
                };
            }
        }
    }
    sum
}

/// `Σ_g eq(g*, g)·cell(g)`: a committed column's value at the record point.
fn column(records: &[PortRecord], record: &[F128], cell: impl Fn(&PortRecord) -> F128) -> F128 {
    records
        .iter()
        .enumerate()
        .map(|(call, data)| eq_index(record, call).unwrap() * cell(data))
        .sum()
}

/// Each endpoint functional's value from the committed segments.
fn endpoint_values(
    family: &PortFamily,
    records: &[PortRecord],
    draws: &Draws,
    lane: &[F128],
    record: &[F128],
) -> Vec<(Functional, F128)> {
    let reads = PortReads::compile(family, &draws.points, lane, Some(&draws.mirror)).unwrap();
    let bit = |value: bool| if value { F128::one() } else { F128::zero() };
    let cell = |segment: usize, index: usize, data: &PortRecord| -> F128 {
        if let Some((source, _)) = family
            .segments
            .words
            .iter()
            .find(|(_, s)| s.segment == segment)
        {
            let words = data.words.iter().find(|(other, _)| other == source);
            let word = words
                .and_then(|(_, words)| words.get(index / 64))
                .copied()
                .unwrap_or(0);
            return bit(word >> (index % 64) & 1 == 1);
        }
        if family.segments.flags == Some(segment) {
            return bit(data.flavour == Some(index));
        }
        let pointers = std::iter::once((&family.cycle, &family.segments.cycle, data.cycle)).chain(
            (0..family.bases.len()).map(|port| {
                (
                    &family.bases[port],
                    &family.segments.bases[port],
                    data.bases[port],
                )
            }),
        );
        for (layout, committed, pointer) in pointers {
            if let Some(block) = (committed.blocks.iter()).find(|block| block.segment == segment) {
                let column = committed.layout_column(layout, block.columns.start + index);
                return column.map_or(F128::zero(), |column| {
                    layout.encode(pointer).unwrap()[column]
                });
            }
        }
        panic!("segment {segment} is not in the family");
    };
    family
        .endpoint(&reads, &draws.points, lane)
        .unwrap()
        .into_iter()
        .flat_map(|field| {
            let value = field.reads.iter().map(|read| {
                (read.weights.values().enumerate())
                    .map(|(index, weight)| {
                        weight * column(records, record, |data| cell(read.segment, index, data))
                    })
                    .sum::<F128>()
            });
            let linear = value.sum::<F128>();
            let functionals = field.functionals.into_iter();
            functionals.map(move |(key, constant)| (key, linear + constant))
        })
        .collect()
}

/// The window `(lane rounds, record rounds)` and per-round degrees of each
/// member, `d_ptr` and `d_a` the cycle and base chunk counts.
type Schedule = [(RecordRelation, (usize, usize), Vec<usize>)];

fn check_schedule(members: &[PortMember], expected: &Schedule) {
    let actual: Vec<_> = members
        .iter()
        .map(|member| {
            let geometry = member.check().geometry();
            let window = (geometry.slots(), geometry.calls());
            (member.check().relation(), window, member.check().degrees())
        })
        .collect();
    assert_eq!(actual, expected);
}

// keep: (c) honest tables sum to the RAM-semantics targets with and without protection, on the expected windows and degrees, and every opened read equals its endpoint functional
#[test]
fn port_members_match_direct_boolean_sums() {
    let rounds = |lanes: usize, lane: usize, records: usize, record: usize| {
        [vec![lane; lanes], vec![record; records]].concat()
    };
    // Keccak: ν = 5, m_P = 3, d_ptr = 2, d_a = 2.
    let keccak_schedule = vec![
        (
            RecordRelation::PortAccess,
            (5, 3),
            rounds(5, 3, 3, 2 + 2 + 2),
        ),
        (
            RecordRelation::PortWrite,
            (5, 3),
            rounds(5, 2, 3, 2 + 2 + 2),
        ),
        (RecordRelation::PortBounds, (0, 3), rounds(0, 0, 3, 2 + 2)),
        (RecordRelation::PortOneHot, (0, 3), rounds(0, 0, 3, 3)),
    ];
    // MULMOD: ν = 2, m_P = 2, d_ptr = 2, d_a = 5; four words fill the lane cube, so no mask.
    let mulmod_schedule = vec![
        (
            RecordRelation::PortAccess,
            (2, 2),
            rounds(2, 2, 2, 2 + 5 + 2),
        ),
        (
            RecordRelation::PortWrite,
            (2, 2),
            rounds(2, 2, 2, 2 + 5 + 2),
        ),
        (RecordRelation::PortBounds, (0, 2), rounds(0, 0, 2, 5 + 2)),
        (RecordRelation::PortOneHot, (0, 2), rounds(0, 0, 2, 3)),
    ];
    // Ten two-bit digits over a 20-bit RAM: the 25-word state crosses three head matrices.
    let narrow_schedule = vec![
        (
            RecordRelation::PortAccess,
            (5, 3),
            rounds(5, 3, 3, 2 + 10 + 2),
        ),
        (
            RecordRelation::PortWrite,
            (5, 3),
            rounds(5, 2, 3, 2 + 10 + 2),
        ),
        (RecordRelation::PortBounds, (0, 3), rounds(0, 0, 3, 10 + 1)),
        (RecordRelation::PortOneHot, (0, 3), rounds(0, 0, 3, 3)),
    ];
    let narrow = keccak_over(PointerLayout::affine(20, 10).unwrap());
    let fixtures = [
        (keccak(), keccak_schedule),
        (mulmod(), mulmod_schedule),
        (narrow, narrow_schedule),
    ];
    for ((family, records, after), schedule) in fixtures {
        for protected in [true, false] {
            let mut draws = Draws::new(&family, 0x3c6e_f372);
            if !protected {
                draws.mu = None;
            }
            let pushed = |port, _, row| draws.pushed(port, row);
            let witness = draws.witness(&family, &records, &pushed);
            let members = draws.members(&family);
            check_schedule(&members, &schedule);
            let provers = witness
                .family(&members.iter().collect::<Vec<_>>())
                .unwrap()
                .provers;
            let targets: Vec<_> = members
                .iter()
                .map(|member| target(member.check().relation(), &family, &records, after, &draws))
                .collect();
            let (outcomes, verdict) = prove_and_verify(&draws, &members, provers, &targets);
            verdict.unwrap();
            let point = &outcomes[0].point;
            let (lane, record) = point.split_at(point.len() - family.records);
            assert_eq!(lane.len(), family.lane_bits());
            let values = endpoint_values(&family, &records, &draws, lane, record);
            for (member, outcome) in members.iter().zip(&outcomes) {
                for (key, &claim) in member.opened().zip(&outcome.output_claims) {
                    let value = values.iter().find(|(other, _)| *other == key);
                    assert_eq!(value.map(|(_, value)| *value), Some(claim), "{key:?}");
                }
            }
        }
    }
}

// keep: (b) PortFamilyEngine::initial_sum retains the initial claim after finish_rounds clears cached round polynomials
#[test]
fn port_prover_retains_initial_claim_after_finish_rounds() {
    use crate::stages::hosted::HostedProver;
    use jolt_sumcheck::ProveRounds;

    let (family, records, _) = keccak();
    let draws = Draws::new(&family, 0x7711_3355);
    let pushed = |port, _, row| draws.pushed(port, row);
    let witness = draws.witness(&family, &records, &pushed);
    let members = draws.members(&family);
    let mut provers = witness
        .family(&members.iter().collect::<Vec<_>>())
        .unwrap()
        .provers;
    let initial: Vec<F128> = provers.iter().map(HostedProver::input_claim).collect();
    let rounds = provers[0].num_rounds();
    let mut prev: Vec<F128> = initial.clone();
    let mut bind = None;
    for round in 0..rounds {
        let r = F128::from_raw((round as u128) + 7);
        for (p, claim) in provers.iter_mut().zip(&mut prev) {
            let offset = rounds - p.num_rounds();
            if round >= offset {
                let local_bind = (round > offset).then_some(bind).flatten();
                let poly = p.prove_round(local_bind, round - offset, *claim).unwrap();
                *claim = poly.evaluate(r);
            }
        }
        bind = Some(r);
    }
    let last = bind.unwrap();
    for p in &mut provers {
        p.finish_rounds(last).unwrap();
    }
    let after: Vec<F128> = provers.iter().map(HostedProver::input_claim).collect();
    assert_eq!(after, initial);
}
