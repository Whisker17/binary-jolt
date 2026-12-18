use super::*;

fn fields(mut state: u128) -> impl Iterator<Item = F128> {
    std::iter::from_fn(move || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        Some(F128::from_raw(state))
    })
}

fn assert_padding_fields(family: &PortFamily, live: usize, capacity: usize, ports: usize) {
    let mut random = fields(0x700);
    let mut take = |n| random.by_ref().take(n).collect::<Vec<_>>();
    let Selector::Tiles(tiles) = &family.selector else {
        panic!("an Xbigint class selects its tiles")
    };
    assert_eq!(
        (tiles.live(), 1_usize << family.records),
        (live as u64, capacity)
    );
    let points = PortPoints {
        straddle: None,
        a_ram: take(family.ram.log_K_ram()),
        r_bit: take(6),
        r_4: take(family.cycle.bits()),
        r_5: take(family.cycle.bits()),
        r_3: None,
    };
    let lane = take(family.lane_bits());
    let mirror: Vec<_> = family
        .bases
        .iter()
        .map(|base| {
            MirrorCoefficients::split(base, &take(MirrorCoefficients::draws(base))).unwrap()
        })
        .collect();
    let reads = PortReads::compile(family, &points, &lane, Some(&mirror)).unwrap();
    let padding: Vec<_> = family
        .fields(&reads)
        .unwrap()
        .into_iter()
        .filter(|keys| {
            keys.iter()
                .any(|key| matches!(key, Functional::Padding { .. }))
        })
        .collect();
    let per_base = (0..ports).map(|port| vec![Functional::Padding { port }]);
    assert_eq!(padding, per_base.collect::<Vec<_>>());
    let sent = family.endpoint(&reads, &points, &lane).unwrap();
    for port in 0..ports {
        let field = sent
            .iter()
            .find(|field| field.functionals[0].0 == Functional::Padding { port })
            .unwrap();
        let segments: Vec<_> = field.reads.iter().map(|read| read.segment).collect();
        assert_eq!(
            segments,
            (5 + 20 * port..25 + 20 * port).collect::<Vec<_>>()
        );
    }
}

// keep: (b) each padded Xbigint class sends one field per base over its segments in order
#[test]
fn xbigint_port_endpoint_sends_one_padding_field_per_base() {
    let key = Key::new(10);
    let standalone = key
        .place(key.ported(&[(word(MULMOD), 4)]), &[(MULMOD, 5)])
        .unwrap()
        .with_xbigint_port_families(Vec::new(), false)
        .unwrap();
    let [mulmod] = standalone.port_families().families() else {
        panic!("one live class");
    };
    assert_padding_fields(&mulmod.family, 5, 8, 3);

    let placed = key.ported(&[(word(MULMOD), 4), (word(INVMOD), 3)]);
    let mixed = key
        .place(placed, &[(MULMOD, 5), (INVMOD, 3)])
        .unwrap()
        .with_xbigint_port_families(Vec::new(), false)
        .unwrap();
    let [mulmod, invmod] = mixed.port_families().families() else {
        panic!("two live classes");
    };
    assert_padding_fields(&mulmod.family, 5, 8, 3);
    assert_padding_fields(&invmod.family, 3, 4, 2);
}

#[cfg(feature = "test-utils")]
use std::error::Error;

// keep: (c) record projection shares one pushed group across occupied classes with explicit or key-derived ports
#[cfg(feature = "test-utils")]
#[test]
#[expect(
    clippy::panic_in_result_fn,
    reason = "the test asserts both port plan sources"
)]
fn bigint_record_projection_matches_port_products() -> Result<(), Box<dyn Error>> {
    use crate::bitz::bridge::bigint::record_phase;
    use crate::grinding::PhaseTable;
    use crate::test_utils::grind_audit::projection::{
        project_joint, visit_scheduled, CountRule, DomainSlice, PricedEvent, ProjectionSink,
        StateId, Window,
    };

    #[derive(Default)]
    struct Runs(Vec<Vec<PricedEvent>>);
    impl ProjectionSink for Runs {
        fn edge(&mut self, _from: StateId, _to: StateId, run: &[PricedEvent]) {
            self.0.push(run.to_vec());
        }
        fn accept(&mut self, _end: StateId) {}
    }

    let key = Key::new(10);
    let domain = DomainSlice::registration(&key.row, 10, 7, CountRule::LeastLive)?;
    for explicit in [false, true] {
        let mut geometries = Vec::new();
        let mut expected = Vec::new();
        for a in [0u64, 1, 2, 4] {
            for b in [0u64, 1, 2, 4] {
                if a + b > 7 {
                    continue;
                }
                let counts = [(MULMOD, a), (INVMOD, b)]
                    .into_iter()
                    .filter(|&(_, live)| live != 0)
                    .collect::<Vec<_>>();
                if counts.is_empty() {
                    expected.push(Vec::new());
                    continue;
                }
                let checked = if explicit {
                    let ports = key.ported(
                        &counts
                            .iter()
                            .map(|&(class, count)| (word(class), 1 + count.ilog2() as u8))
                            .collect::<Vec<_>>(),
                    );
                    key.place(ports, &counts)?
                } else {
                    key.checked().with_key_bigint_schedule(
                        header(&counts),
                        BigintSchedule::Plan,
                        &key.row,
                    )?
                };
                let placement = checked
                    .families()
                    .bigint_placement()
                    .ok_or("missing bigint placement")?;
                assert!(placement
                    .classes()
                    .iter()
                    .all(|class| class.ports().is_some()));
                geometries.extend_from_slice(placement.classes());
                let table = PhaseTable::for_phases([record_phase(placement)?])?;
                let mut events = Vec::new();
                visit_scheduled(&table, |event| events.push(event));
                expected.push(events);
            }
        }
        let mut projected = Runs::default();
        let stats = project_joint(&domain, Window::BigintRecord(&geometries), &mut projected)?;
        assert_eq!(stats.accepted, projected.0.len());
        assert!(expected.iter().all(|run| projected.0.contains(run)));
        assert!(projected.0.iter().all(|run| expected.contains(run)));
    }
    Ok(())
}
