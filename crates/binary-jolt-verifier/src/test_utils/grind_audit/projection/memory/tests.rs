use super::*;
use crate::key::FamilyEntry;
use binary_jolt_arith::layout::LOG_ROW_WORDS;
use binary_jolt_arith::{
    integer::MOpcode, straddle::Family as StraddleFamily, Addon, Configuration, FamilyKind,
};

// keep: (c) retained Keccak, binary and straddle members match placed events in all M states
#[test]
#[expect(
    clippy::panic_in_result_fn,
    reason = "compares projected and placed memory events"
)]
fn retained_memory_geometry_matches_placement() -> Result<(), Box<dyn Error>> {
    let configuration = Configuration::RV64I
        .with(Addon::M)
        .with(Addon::Xkeccak)
        .with(Addon::Xgf128)
        .with(Addon::Zbc)
        .with(Addon::Zicclsm);
    let layout = Layout::new_with_configuration(5, 11, 0, configuration)?;
    let families = FamilyEntry::of(configuration);
    let mut memory = FixedMemory::new(12, Role::Single, true);
    let mut actual = Default::default();
    let mut read = Vec::new();
    let mut bytecode = Vec::new();
    for (slots, occupied) in [
        ([None, None], false),
        ([Some(9), None], true),
        ([None, Some(9)], false),
        ([Some(9), Some(10)], true),
    ] {
        let exponents = FamilyEntry::exponent_slots(&families)
            .map(|(entry, slot)| {
                if entry.kind == FamilyKind::Keccak.code() {
                    slots
                        .get(slot)
                        .copied()
                        .flatten()
                        .map_or(0, |height| height as u8 + 1)
                } else if occupied
                    && (entry.kind == FamilyKind::GfMultiply.code()
                        || entry.kind == FamilyKind::CarrylessMultiply.code()
                        || StraddleFamily::ALL
                            .into_iter()
                            .any(|family| family.kind() == entry.kind))
                {
                    entry.n_min() + 1
                } else {
                    0
                }
            })
            .collect::<Vec<_>>();
        let base = FamilyDescriptor::new(&layout, 12, &families, &exponents)?;
        for count in 0..=2 {
            let counts = MOpcode::ALL.map(|op| if op == MOpcode::MUL { count } else { 0 });
            let descriptor = base.clone().with_integer_counts(&counts)?;
            memory.visit(&descriptor, &mut actual)?;
            let layout = descriptor.layout();
            let shape = RetainedMemory::new(
                12,
                layout,
                slots,
                descriptor.straddle_records(),
                &shapes(&descriptor)?,
            )?;
            let projection = shape.on_bytecode(&mut memory, layout, &mut read)?;
            let mut widths = projection.widths.clone();
            let integer = descriptor
                .integer_placement()
                .and_then(|p| p.pointer())
                .map(|pointer| -> Result<_, Box<dyn Error>> {
                    let digits = pointer.widths().len();
                    Ok(IntegerRecord {
                        rounds: count.ilog2() as usize,
                        degree: RecordRelation::new(digits)?.masked_degree(),
                        fields: PointerCertificate::reads_for_pointer(pointer),
                    })
                })
                .transpose()?;
            if let Some(integer) = integer {
                HostSchedule::merge_widths(
                    &mut widths,
                    [vec![integer.degree; integer.rounds].as_slice()],
                )?;
            }
            projection.visit_run(Front::default(), integer, &widths, &mut bytecode)?;
            let [actual_read, actual_bytecode] = &actual;
            assert_eq!([&read, &bytecode], [actual_read, actual_bytecode]);
        }
    }
    Ok(())
}

// keep: (d) cached memory ingress keeps the verifier order for scalar and positive-rank M records
#[test]
#[expect(clippy::panic_in_result_fn, reason = "compares complete hosted runs")]
fn fixed_memory_matches_occupied_m_records() -> Result<(), Box<dyn Error>> {
    let configuration = Configuration::RV64I
        .with(Addon::M)
        .with(Addon::Xgf128)
        .with(Addon::Zbc);
    let layout = Layout::new_with_configuration(5, 11, 0, configuration)?;
    let families = FamilyEntry::of(configuration);
    let exponents = FamilyEntry::exponent_entries(&families)
        .map(|entry| match FamilyKind::from_code(entry.kind) {
            Some(FamilyKind::GfMultiply) => 5,
            Some(FamilyKind::CarrylessMultiply) => 3,
            _ => 0,
        })
        .collect::<Vec<_>>();
    let base = FamilyDescriptor::new(&layout, 10, &families, &exponents)?;
    let role = Role::First;
    let mut projector = FixedMemory::new(10, role, true);
    let mut runs = Default::default();
    for count in [1, 2] {
        let counts = MOpcode::ALL.map(|op| if op == MOpcode::MUL { count } else { 0 });
        let descriptor = base.clone().with_integer_counts(&counts)?;
        let (_, _, ports) = descriptor.staged_ports()?;
        let hosting = Hosting::of_descriptor(&descriptor)?.with_port_schedule(ports.schedule());
        assert_eq!(
            hosting.members(RoundBatch::Bytecode).count(),
            Hosting::of_descriptor(&base)?
                .with_port_schedule(ports.schedule())
                .members(RoundBatch::Bytecode)
                .count()
                + 1
        );
        let table = PhaseTable::for_statement(
            10,
            descriptor.layout(),
            Some(LOG_ROW_WORDS),
            true,
            role,
            &hosting,
        )?;
        let mut concrete = Vec::new();
        super::super::visit_scheduled(&table, |event| concrete.push(event));
        projector.visit(&descriptor, &mut runs)?;
        let [read, bytecode] = &runs;
        assert!(read
            .iter()
            .any(|event| event.site == EventSite::Phase(Some(PhaseSite::RamProtect))));
        let rounds = concrete.iter().filter(|event| {
            matches!(
                event.site,
                EventSite::Rounds {
                    batch: RoundBatch::Bytecode,
                    ..
                }
            )
        });
        assert!(bytecode
            .iter()
            .filter(|event| matches!(event.site, EventSite::Rounds { .. }))
            .eq(rounds));
        let plan = MemoryProjection::for_placement(&base, role, ports.schedule(), true)?;
        let (class_bounds, _) = plan.compile_envelope(
            &DomainSlice {
                axes: Vec::new(),
                available_cycles: count + 2,
            },
            &[],
        )?;
        let pointer = descriptor
            .integer_placement()
            .and_then(|placement| placement.pointer())
            .ok_or("missing M pointer")?;
        let digits = pointer.widths().len();
        let mut framing = Default::default();
        let _ = plan.bytecode_framing(pointer, &mut framing)?;
        let [absent, prefix] = &framing;
        assert!(bytecode
            .iter()
            .filter(|event| matches!(event.site, EventSite::Phase(_)))
            .eq(prefix));
        assert!(absent
            .iter()
            .map(|event| event.price)
            .eq(prefix.iter().map(|event| event.price)));
        let integer = IntegerRecord {
            rounds: count.ilog2() as usize,
            degree: RecordRelation::new(digits)?.masked_degree(),
            fields: PointerCertificate::reads_for_pointer(pointer),
        };
        let projected_inventory = |events: &[PricedEvent]| {
            events.iter().fold(EventInventory::default(), |sum, event| {
                sum.then(event.inventory)
            })
        };
        let choices = [(Some(integer), count), (None, count + 1)];
        let mut paths = 0;
        plan.visit_choices(&class_bounds, 2, choices, |events, tail| {
            paths += 1;
            assert_eq!(
                projected_inventory(events).then(tail),
                projected_inventory(bytecode)
            );
            assert!(events
                .iter()
                .map(|event| (&event.price, event.site))
                .eq(bytecode.iter().map(|event| (&event.price, event.site))));
        })?;
        assert_eq!(paths, 1);
        for batch in [RoundBatch::Read, RoundBatch::Value] {
            assert!(hosting.members(batch).next().is_none());
        }
    }
    Ok(())
}
