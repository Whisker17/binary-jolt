#[test]
#[expect(clippy::unwrap_used, reason = "synthetic census fixtures")]
fn ethblock_bigint_tallies_one_call_of_each_class_and_rejects_unmatched_records() {
    use super::super::{Census, RowInfo};
    use super::{name, WINDOW_LOG_T};
    use binary_jolt_isa::{BigintFlavour, PortCall, PortCounts, PortCycle, SourceTraceRow};
    use binary_jolt_tracer::{SourceChunk, SourceChunkSink};
    use jolt_program::execution::ExecutionDimensions;
    use jolt_riscv::{RamAccess, RegisterState};

    let census = |flavours: &[BigintFlavour]| Census {
        stack: Default::default(),
        instructions: flavours
            .iter()
            .map(|&flavour| RowInfo {
                bigint: Some(flavour),
                ..RowInfo::default()
            })
            .collect(),
        expanded: 0,
        final_pc: None,
        bigint: Default::default(),
    };
    let row = |index: usize, pc, next_pc| {
        let registers = RegisterState::default();
        SourceTraceRow::new(index as u32, pc, next_pc, registers, RamAccess::NoOp)
    };
    let chunk = |flavours: &[BigintFlavour]| {
        let mut rows = Vec::new();
        let mut ports = Vec::new();
        for (index, &flavour) in flavours.iter().enumerate() {
            let pc = 0x1000 + 4 * index as u64;
            ports.push(PortCycle {
                cycle: rows.len(),
                call: PortCall::Bigint(flavour),
                ports: Vec::new(),
            });
            rows.push(row(index, pc, pc + 4));
        }
        (
            SourceChunk {
                ordinal: 0,
                first_cycle: 0,
                rows,
                second_words: Vec::new(),
                gf_pairs: Vec::new(),
            },
            ports,
        )
    };
    let push = |census: &mut Census, (rows, ports)| {
        census.push_with_ports(rows, ports, PortCounts::default())
    };

    let flavours: Vec<_> = BigintFlavour::all().collect();
    let mut tally = census(&flavours);
    push(&mut tally, chunk(&flavours)).unwrap();
    let expanded = tally.expanded;
    let tally = tally
        .finish(ExecutionDimensions {
            trace_length: expanded,
            ..ExecutionDimensions::default()
        })
        .unwrap();
    assert_eq!(expanded, flavours.len());
    assert_eq!(tally.stack.work.cycles, flavours.len() as u64);
    assert_eq!(tally.stack.work.keccak, 0);
    let report = tally
        .bigint
        .report(expanded, &[1 << 18; BigintFlavour::COUNT]);
    assert_eq!(report["calls"], flavours.len());
    for &flavour in &flavours {
        let class = &report["classes"][name(flavour)];
        assert_eq!(class["calls"], 1);
        assert_eq!(class["expanded_rows"], 1);
        assert_eq!(
            report["innermost_targets"]["outside_targets"][name(flavour)],
            1
        );
    }
    for (window, log_t) in report["windows"]
        .as_array()
        .unwrap()
        .iter()
        .zip(WINDOW_LOG_T)
    {
        assert_eq!(window["log_t"], log_t);
        assert_eq!(window["windows"], 1);
        assert_eq!(window["max_records"], flavours.len());
    }

    let mulmod = BigintFlavour::from_slot(0, false).unwrap();
    let invmod = BigintFlavour::from_slot(0, true).unwrap();
    let mut wrong_flavour = chunk(&[mulmod]);
    wrong_flavour.1[0].call = PortCall::Bigint(invmod);
    assert!(push(&mut census(&[mulmod]), wrong_flavour).is_err());
    let mut missing = chunk(&[mulmod]);
    missing.1.clear();
    assert!(push(&mut census(&[mulmod]), missing).is_err());
    let mut extra = chunk(&[mulmod]);
    let mut stray = extra.1[0].clone();
    stray.cycle = extra.0.rows.len();
    extra.1.push(stray);
    assert!(push(&mut census(&[mulmod]), extra).is_err());
}

#[test]
#[expect(clippy::unwrap_used, reason = "synthetic census fixtures")]
fn ethblock_bigint_call_falls_through_onto_a_target_entry_in_its_caller() {
    use super::super::{Census, RowInfo, Scope, TARGETS};
    use binary_jolt_isa::{BigintFlavour, PortCall, PortCounts, PortCycle, SourceTraceRow};
    use binary_jolt_tracer::{SourceChunk, SourceChunkSink};
    use jolt_riscv::{RamAccess, RegisterState};

    // The second call row starts the second target's symbol.
    let mulmod = BigintFlavour::from_slot(0, false).unwrap();
    let mut census = Census {
        stack: Default::default(),
        instructions: [Scope::Target(0), Scope::Target(1)]
            .map(|scope| RowInfo {
                entry: Some(scope),
                bigint: Some(mulmod),
                ..RowInfo::default()
            })
            .into(),
        expanded: 0,
        final_pc: None,
        bigint: Default::default(),
    };
    census
        .push_with_ports(
            SourceChunk {
                ordinal: 0,
                first_cycle: 0,
                rows: (0..2)
                    .map(|index| {
                        let pc = 0x1000 + 4 * u64::from(index);
                        let registers = RegisterState::default();
                        SourceTraceRow::new(index, pc, pc + 4, registers, RamAccess::NoOp)
                    })
                    .collect(),
                second_words: Vec::new(),
                gf_pairs: Vec::new(),
            },
            (0..2)
                .map(|cycle| PortCycle {
                    cycle,
                    call: PortCall::Bigint(mulmod),
                    ports: Vec::new(),
                })
                .collect(),
            PortCounts::default(),
        )
        .unwrap();
    let report = census
        .bigint
        .report(census.expanded, &[1 << 18; BigintFlavour::COUNT]);
    let targets = report["innermost_targets"].as_object().unwrap();
    assert_eq!(targets.keys().collect::<Vec<_>>(), [TARGETS[0].0]);
    assert_eq!(targets[TARGETS[0].0]["slot0_mulmod"], 2);
}

#[test]
#[expect(clippy::unwrap_used, reason = "fixed assigned flavour and records")]
fn ethblock_bigint_counts_innermost_targets_and_nominal_windows() {
    use super::super::TARGETS;
    use super::BigintCensus;
    use binary_jolt_isa::BigintFlavour;
    use serde_json::json;

    let mut census = BigintCensus::default();
    let flavour = BigintFlavour::from_slot(1, true).unwrap();
    census.record(flavour, 3 << 23, Some(0)).unwrap();
    census.record(flavour, (3 << 23) + 1, Some(0)).unwrap();
    census.record(flavour, 1 << 26, None).unwrap();
    let report = census.report((1 << 26) + 1, &[1; BigintFlavour::COUNT]);
    let targets = &report["innermost_targets"];
    assert_eq!(targets[TARGETS[0].0]["slot1_invmod"], 2);
    assert_eq!(targets["outside_targets"]["slot1_invmod"], 1);
    let t23 = &report["windows"][0];
    assert_eq!(t23["windows"], 9);
    assert_eq!(t23["windows_with_calls"], 2);
    assert_eq!(t23["max_records"], 2);
    assert_eq!(t23["max_window"], 3);
    assert_eq!(t23["windows_over_record_domain"], 1);
    assert_eq!(report["windows"][3]["records_per_window"], json!([2, 1]));
    let report = census.report(1 << 28, &[1; BigintFlavour::COUNT]);
    assert_eq!(
        report["windows"][3]["records_per_window"],
        json!([2, 1, 0, 0])
    );
    // Two classes in one window each stay within a one-record domain.
    let mut mixed = BigintCensus::default();
    mixed.record(flavour, 0, None).unwrap();
    let other = BigintFlavour::from_slot(0, false).unwrap();
    mixed.record(other, 1, None).unwrap();
    let report = mixed.report(2, &[1; BigintFlavour::COUNT]);
    assert_eq!(report["windows"][0]["max_records"], 2);
    assert_eq!(report["windows"][0]["windows_over_record_domain"], 0);
}
