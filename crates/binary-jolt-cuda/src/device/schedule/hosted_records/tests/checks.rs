use super::*;

// keep: (b) A single call has only a batch coefficient and terminal outputs.
#[test]
fn singleton_links_and_indicators_match_the_cpu_recorder() {
    for (name, make) in SINGLETONS {
        let case = Case::host(make);
        let (run, mut transcript, log) = fake_run(&case);
        case.check(&run, &mut transcript, name);
        assert_eq!(case.program.batch_point(&run).unwrap(), []);
        assert!(log
            .iter()
            .all(|op| matches!(*op, "endpoint" | "indicators" | "collect")));
    }
}

// keep: (d) each Zbc class has one sending record member, including scalar tables
#[test]
fn zbc_hosted_records_match_the_cpu_recorder() {
    for (name, make) in ZBC_CASES {
        let case = Case::host(make);
        let (run, mut transcript, log) = fake_run(&case);
        case.check(&run, &mut transcript, name);
        if case.image().rounds() == 0 {
            assert_ne!(run.records.computed, [] as [F128; 0], "{name}");
            assert!(log.iter().all(|&launch| launch == "endpoint"));
        }
    }
}

// keep: (c) device rounds, outputs and outcome replay the CPU hosted recorder bit for bit
#[test]
fn hosted_records_match_the_cpu_recorder() {
    for (name, make) in MEMBERS {
        let case = Case::host(make);
        let (run, mut transcript, log) = fake_run(&case);
        case.check(&run, &mut transcript, name);
        let image = case.image();
        let folds = (image.jobs.iter().take(image.rounds() - 1))
            .filter(|jobs| jobs.count > 0)
            .count();
        // Each output claim is its own absorb, so its own launch; the first
        // also binds the last round or sums the indicators.
        let outputs = image.outputs().len();
        let terminal = outputs + usize::from(outputs > 0);
        assert_eq!(
            log.len(),
            folds + 2 * image.rounds() + terminal,
            "{name}: {log:?}"
        );
        assert!(
            image.width > 4 && image.views.len() == image.rounds() + 1,
            "{name}"
        );
        // The same graph also holds one interpreter node before the first
        // producer op, two per round around its grind and one after each
        // output, plus one grind node per round.
        let spans = &case.program.schedule.spans;
        let count = |grind: bool| {
            (spans.iter())
                .filter(|span| match span.step {
                    Step::Interpret(_) => !grind,
                    Step::Grind(_) => grind,
                    Step::Produce { .. } => false,
                })
                .count()
        };
        let rounds = image.rounds();
        assert_eq!(
            (count(false), count(true)),
            (1 + 2 * rounds + outputs, rounds),
            "{name}: interpreter and grind nodes"
        );
    }
}

/// A change to a schedule's ops.
type Edit = Box<dyn FnOnce(&mut Vec<Op>)>;

/// `schedule` with `edit` applied to its ops and the batch claim `claim`.
fn rebuilt(schedule: &Schedule, edit: impl FnOnce(&mut Vec<Op>), claim: BatchClaim) -> Schedule {
    let (fields, digests, nonces) = schedule.slot_counts();
    let mut ops = schedule.ops().to_vec();
    edit(&mut ops);
    let mut builder = Schedule::builder(fields, digests, nonces);
    for op in ops {
        builder.push(op).unwrap();
    }
    builder.build(Some(claim)).unwrap()
}

// keep: (e) a schedule that disagrees with the member's rounds or ops is refused
#[test]
fn record_plans_refuse_mismatched_schedules() {
    let case = Case::host(MEMBERS[0].1);
    let (image, plan) = (case.image(), case.plan());
    let mut degrees = image.degrees().to_vec();
    degrees[2] -= 1;
    let lower = standalone_schedule(&degrees, image.outputs().len()).unwrap();
    assert!(RecordPlan::new(&lower, image).is_err());
    degrees[2] += 2;
    let higher = standalone_schedule(&degrees, image.outputs().len()).unwrap();
    assert!(RecordPlan::new(&higher, image).is_err());
    let fewer = standalone_schedule(image.degrees(), image.outputs().len() - 1).unwrap();
    assert!(RecordPlan::new(&fewer, image).is_err());
    let more = standalone_schedule(image.degrees(), image.outputs().len() + 1).unwrap();
    assert!(RecordPlan::new(&more, image).is_err());
    let (round, terminal) = (plan.steps()[0], plan.steps()[plan.steps().len() - 1]);
    let ops = case.schedule.ops();
    assert_eq!(
        plan.step_for(round.0, ops[terminal.0]),
        Err(Failure::TableShape)
    );
    assert_eq!(plan.step_for(round.0 + 1, ops[round.0]), Err(Failure::Sink));
    let member = Link::new(0x01, 5, Vec::new());
    let spec = member.device_spec().unwrap();
    degrees[2] -= 2;
    let error = RecordImage::lower(&spec, &degrees).unwrap_err();
    assert!(
        matches!(error, HostedRecordError::Degree { round: 2, .. }),
        "{error:?}"
    );
}

// keep: (e) the batching slot, the non-producer ops and the output arity are bound
#[test]
fn record_plans_refuse_noncanonical_batches() {
    let case = Case::host(MEMBERS[0].1);
    let image = case.image();
    let schedule = &case.schedule;
    let claim = schedule.batch_claim().unwrap();
    let first_round = (schedule.ops().iter())
        .position(|op| matches!(op, Op::AbsorbRound { .. }))
        .unwrap();
    let slots = schedule.slot_counts().0;
    let input = schedule.ops().iter().position(|op| {
        matches!(
            op,
            Op::Absorb {
                source: FieldSource::Slots,
                ..
            }
        )
    });
    let edits: [(&str, Edit, BatchClaim); 6] = [
        (
            "coefficient slot",
            Box::new(|_| {}),
            BatchClaim {
                coefficients: claim.inputs,
                ..claim
            },
        ),
        (
            "query indices before the first round",
            Box::new(move |ops| {
                let indices = Op::SqueezeIndices {
                    count: 1,
                    bits: 8,
                    into: slots - 1,
                };
                ops.insert(first_round, indices);
            }),
            claim,
        ),
        (
            "extra absorb",
            Box::new(move |ops| ops.insert(first_round, Op::AbsorbWord(7))),
            claim,
        ),
        (
            "input claim channel",
            Box::new(move |ops| {
                if let Some(Op::Absorb { channel, .. }) = ops.get_mut(input.unwrap()) {
                    *channel = match channel {
                        Channel::Public => Channel::Private,
                        Channel::Private => Channel::Public,
                    };
                }
            }),
            claim,
        ),
        (
            "round encoding",
            Box::new(move |ops| {
                if let Some(Op::AbsorbRound { encoding, .. }) = ops.get_mut(first_round) {
                    *encoding = RoundEncoding::PublicWords { prefix: 1 };
                }
            }),
            claim,
        ),
        (
            "second input absorb",
            Box::new(move |ops| {
                let absorb = ops[input.unwrap()];
                ops.insert(first_round, absorb);
            }),
            claim,
        ),
    ];
    for (name, edit, claim) in edits {
        let changed = rebuilt(schedule, edit, claim);
        assert_ne!(&changed, schedule, "{name}");
        assert!(RecordPlan::new(&changed, image).is_err(), "{name}");
        let lowered =
            RecordImage::lower(&(MEMBERS[0].1)().device_spec().unwrap(), image.degrees()).unwrap();
        let program = RecordProgram::new(&mut host_shape(), lowered, changed, 0..=0);
        assert!(program.is_err(), "{name}");
    }
    let unchanged = rebuilt(schedule, |_| {}, claim);
    assert!(RecordPlan::new(&unchanged, image).is_ok());
}

// keep: (e) a schedule without output claims ends at its last binding draw
#[test]
fn record_plans_refuse_a_draw_after_the_last_round_without_outputs() {
    let case = Case::host(MEMBERS[2].1);
    let image = case.image();
    assert!(image.outputs().is_empty());
    let schedule = &case.schedule;
    let claim = schedule.batch_claim().unwrap();
    let draw = *schedule.ops().last().unwrap();
    assert!(matches!(draw, Op::Squeeze { .. }));
    let changed = rebuilt(schedule, |ops| ops.push(draw), claim);
    assert!(RecordPlan::new(&changed, image).is_err());
    let lowered =
        RecordImage::lower(&(MEMBERS[2].1)().device_spec().unwrap(), image.degrees()).unwrap();
    let program = RecordProgram::new(&mut host_shape(), lowered, changed, 0..=0);
    assert!(program.is_err());
}

// keep: (e) the terminal reads only a receipt of exactly the program's arity
#[test]
fn record_terminals_refuse_receipts_of_another_arity() {
    for (name, make) in [MEMBERS[2], MEMBERS[3]] {
        let case = Case::host(make);
        let (run, _, _) = fake_run(&case);
        assert!(case.program.terminal(&run).is_ok(), "{name}");
        let edits: [fn(&mut Run); 6] = [
            |run| run.records.squeezed.push(ZERO),
            |run| {
                let _ = run.records.squeezed.pop();
            },
            |run| run.records.computed.push(ZERO),
            |run| {
                let _ = run.records.nonces.pop();
            },
            |run| run.records.digests.push([0; 32]),
            |run| {
                let last = run.records.rounds.last().unwrap().clone();
                run.records.rounds.push(last);
            },
        ];
        for (k, edit) in edits.into_iter().enumerate() {
            let mut changed = run.clone();
            edit(&mut changed);
            assert_eq!(
                case.program.terminal(&changed).err(),
                Some(HostedRecordError::Run),
                "{name}: edit {k}"
            );
            assert!(
                case.program.batch_point(&changed).is_err(),
                "{name}: edit {k}"
            );
        }
    }
}

// keep: (e) unleased, overlapping or read-only tables and foreign plans are refused before a launch
#[test]
fn record_cores_refuse_unleased_or_overlapping_tables() {
    let case = Case::host(MEMBERS[3].1);
    let driver = Driver::default();
    let regions = case.regions(&driver);
    let mut overlapping = regions;
    overlapping.scratch.address = regions.levels.address + size_of::<F128>();
    let mut read_only = regions;
    read_only.levels.read_only = true;
    for refused in [overlapping, read_only] {
        assert!(RecordCore::new(case.plan(), case.image(), refused).is_err());
    }
    let (keccak, sha3) = (Case::host(MEMBERS[0].1), Case::host(MEMBERS[1].1));
    assert_eq!(keccak.image().rounds(), sha3.image().rounds());
    let foreign = sha3.regions(&driver);
    assert!(RecordCore::new(keccak.plan(), sha3.image(), foreign).is_err());
    let core = RecordCore::new(case.plan(), case.image(), regions).unwrap();
    let (index, _) = case.plan().steps()[0];
    for omitted in regions.all() {
        let step = Fake {
            index,
            op: case.schedule.ops()[index],
            draws: driver.alloc(&[ZERO]),
            drawn: 1,
            out: driver.alloc(&[ZERO; 16]),
            omitted: Some(omitted),
        };
        assert_eq!(core.enqueue(&step, &driver).err(), Some(Failure::Sink));
    }
    assert_eq!(driver.log.take(), Vec::<&str>::new());
}

// keep: (c) an indexed prefix whose lookup is longer than its domain replays the CPU recorder
#[test]
fn indexed_lookups_longer_than_their_domain_lower() {
    let make: Make = || {
        let lookup = vec![field(60), field(61), field(62)];
        let indexed = SharedRecordTable::indexed(1, vec![2, 0], lookup, vec![ZERO]).unwrap();
        let dense = SharedRecordTable::new(2, fields(63, 3), vec![field(64)]).unwrap();
        let terms = vec![
            ProductTerm {
                coefficient: field(65),
                factors: vec![0, 1],
            },
            ProductTerm {
                coefficient: field(66),
                factors: vec![0, 0, 1],
            },
        ];
        let variables = vec![vec![false, true], vec![true; 2]];
        Box::new(Link::from_tables(
            2,
            vec![indexed, dense],
            variables,
            terms,
            vec![0, 1],
        ))
    };
    let case = Case::host(make);
    let (run, mut transcript, _) = fake_run(&case);
    case.check(&run, &mut transcript, "indexed lookup");
}

// keep: (e) a full column counts in every round's degree, so narrower declared widths are refused
#[test]
fn full_columns_vary_in_every_round() {
    let (a, b) = (field(70), field(71));
    let column = ColumnTable {
        values: vec![a, b, a, b],
        variables: vec![true, false],
    };
    let term = ProductTerm {
        coefficient: field(72),
        factors: vec![0, 0],
    };
    let kernel = RecordKernel::new(2, vec![column], vec![term]).unwrap();
    let spec = HostedDeviceSpec::KeccakLink(KeccakLinkSpec {
        partition: None,
        kernel: &kernel,
        outputs: &[0],
        check: None,
    });
    let error = RecordImage::lower(&spec, &[2, 1]).unwrap_err();
    assert_eq!(
        error,
        HostedRecordError::Degree {
            round: 1,
            needed: 2,
            degree: 1
        }
    );
    assert!(RecordImage::lower(&spec, &[2, 2]).is_ok());
}

// keep: (e) indicator geometry is checked before multiplication or narrowing
#[test]
fn bigint_geometry_is_checked_before_lowering() {
    let member = Bigint::new(5, 70);
    let (tables, products) = member.products.device_view();
    let spec = |words_per_record, indicator_count| {
        HostedDeviceSpec::BigintRecord(BigintRecordSpec {
            tables,
            products,
            indicators: &member.bank,
            indicator_count,
            words_per_record,
            reduction: None,
        })
    };
    let refused = [
        (usize::MAX, 70),
        (usize::MAX / 32, 70),
        (1 << 32, 70),
        (2, 1 << 32),
        (1, 70),
        (3, 70),
    ];
    for (words, count) in refused {
        assert!(
            matches!(
                RecordImage::lower(&spec(words, count), &member.degrees),
                Err(HostedRecordError::Shape(_))
            ),
            "{words} words, {count} indicators"
        );
    }
    assert!(RecordImage::lower(&spec(2, 70), &member.degrees).is_ok());
}

// keep: (e) metadata is bounded in words, and in bytes only when it holds index bytes
#[test]
fn metadata_spans_past_four_gib_fit_without_index_bytes() {
    // A header, then the bank of 2^26 records of eight `u64` words each, at two
    // metadata words per `u64`: 4 GiB in 2^30 words.
    let words = (1 << 12) + 2 * (8 << 26);
    assert!(check_span(words, 0).is_ok());
    assert!(check_span(words, 1).is_err());
    // The last byte offset of an image with index bytes.
    assert!(check_span((1 << 30) - 1, 3).is_ok());
    assert!(check_span((1 << 30) - 1, 4).is_err());
    // The largest padded word count, for every image.
    let last = (u32::MAX - 3) as usize;
    assert!(check_span(last, 0).is_ok());
    assert!(check_span(last + 1, 0).is_err());
    assert!(check_span(usize::MAX, 0).is_err());
}

// keep: (e) a round may fold more than 65,535 leaves; the launch strides its grid rows
#[test]
fn fold_lists_exceed_one_grid_row_per_job() {
    const TABLES: usize = 1 << 16;
    let tables = (0..TABLES as u64).map(|t| fields(t, 4)).collect();
    let term = DenseTerm {
        coefficient: field(80),
        factors: vec![0, TABLES - 1],
    };
    let products = DenseProducts::<3>::new(tables, vec![term], 2).unwrap();
    let (tables, products) = products.device_view();
    let bank = vec![1u64; 4];
    let spec = HostedDeviceSpec::BigintRecord(BigintRecordSpec {
        tables,
        products,
        indicators: &bank,
        indicator_count: 1,
        words_per_record: 1,
        reduction: None,
    });
    let image = RecordImage::lower(&spec, &[2, 2]).unwrap();
    assert_eq!(image.jobs[0].count as usize, TABLES);
    let schedule = standalone_schedule(&[2, 2], 1).unwrap();
    let plan = RecordPlan::new(&schedule, &image).unwrap();
    let driver = Driver::default();
    let [_, _, levels, scratch] = image.fields();
    let regions = RecordRegions {
        inputs: driver.alloc(&image.inputs),
        meta: driver.alloc(&image.meta),
        levels: driver.alloc(&vec![ZERO; levels]),
        scratch: driver.alloc(&vec![ZERO; scratch]),
    };
    let core = RecordCore::new(&plan, &image, regions).unwrap();
    let (index, step) = plan.steps()[1];
    assert_eq!(
        step,
        RecordStep::Round {
            round: 1,
            degree: 2
        }
    );
    let fake = Fake {
        index,
        op: schedule.ops()[index],
        draws: driver.alloc(&[field(81), field(82)]),
        drawn: 2,
        out: driver.alloc(&[ZERO; 16]),
        omitted: None,
    };
    let (status, width) = core.enqueue(&fake, &driver).unwrap();
    assert_eq!((status, width), (SUCCESS, 2));
    assert_eq!(driver.log.take(), ["fold", "round", "reply"]);
}

#[cfg(feature = "cuda")]
mod device {
    use super::*;
    use crate::device::schedule::TailMode;
    use crate::device::{Device, DeviceTelemetry};
    use binary_jolt_transcript::schedule::EndState;

    // keep: (d) native Zbc rounds and endpoints reproduce the CPU prover transcript
    #[test]
    #[ignore = "device suite: cargo nextest run --run-ignored only -p binary-jolt-cuda (5090 rental)"]
    fn native_zbc_hosted_records_match_the_cpu_recorder() {
        for (name, make) in ZBC_CASES {
            let mut shape = host_shape();
            let case = Case::new(make, &mut shape);
            let device = Device::new(0, &shape).unwrap();
            let ctx = device.begin().unwrap();
            let producer = HostedRecords::new(&ctx, &case.program).unwrap();
            let start = EndState::capture(&tape()).unwrap();
            let (host, mut transcript, _) = fake_run(&case);
            let run = producer.run(&start, &case.values, TailMode::Graph).unwrap();
            assert_eq!(run, host, "{name}");
            case.check(&run, &mut transcript, name);
        }
    }

    // keep: (c) the CUDA kernels replay the CPU hosted recorder in one graph launch
    #[test]
    #[ignore = "device suite: cargo nextest run --run-ignored only -p binary-jolt-cuda (5090 rental)"]
    fn hosted_records_match_the_cpu_recorder_on_device() {
        for (name, make) in MEMBERS.into_iter().chain(SINGLETONS) {
            let mut shape = host_shape();
            let case = Case::new(make, &mut shape);
            let device = Device::new(0, &shape).unwrap();
            let ctx = device.begin().unwrap();
            let producer = HostedRecords::new(&ctx, &case.program).unwrap();
            assert_eq!(producer.launches(TailMode::Graph).unwrap(), 1, "{name}");
            let start = EndState::capture(&tape()).unwrap();
            let (host, mut transcript, _) = fake_run(&case);
            let records = |run: &Run| (run.records.squeezed.clone(), run.records.computed.clone());
            // Telemetry counts one launch per graph launch and one graph node
            // per launcher call made while the tail is captured. Hosted record
            // rounds and outputs are external to the schedule, so
            // `SchedulePlan::external` gives no graph key and each run
            // captures the same launcher calls again before its one launch.
            let before = DeviceTelemetry::now();
            let run = producer.run(&start, &case.values, TailMode::Graph).unwrap();
            let cold = DeviceTelemetry::now().since(before);
            assert_eq!(run.records.rounds, host.records.rounds, "{name}");
            assert_eq!(records(&run), records(&host), "{name}");
            assert_eq!(run.end_state, host.end_state, "{name}: end state");
            assert_eq!(cold.launches, 1, "{name}: launches");
            assert!(cold.graph_nodes >= 1, "{name}: {}", cold.graph_nodes);
            case.check(&run, &mut transcript, name);
            let before_warm = DeviceTelemetry::now();
            let warm_run = producer.run(&start, &case.values, TailMode::Graph).unwrap();
            let warm = DeviceTelemetry::now().since(before_warm);
            assert_eq!(warm_run.records.rounds, host.records.rounds, "{name}: warm");
            assert_eq!(records(&warm_run), records(&host), "{name}: warm");
            assert_eq!(warm_run.end_state, host.end_state, "{name}: warm end state");
            assert_eq!(warm.launches, 1, "{name}: warm launches");
            assert!(warm.graph_nodes >= 1, "{name}: warm {}", warm.graph_nodes);
            assert_eq!(
                warm.graph_nodes, cold.graph_nodes,
                "{name}: warm graph nodes"
            );
        }
    }
}

// keep: (a) Lowering refuses occupied Keccak links before inspecting the device kernel.
#[test]
fn occupied_keccak_links_are_refused_before_lowering() {
    let column = ColumnTable {
        values: vec![ZERO, ZERO],
        variables: vec![true],
    };
    let kernel = RecordKernel::new(1, vec![column], vec![]).unwrap();
    for (partition, short, sponge) in [
        (KeccakPartition::Short, true, false),
        (KeccakPartition::Sponge, false, true),
    ] {
        let spec = HostedDeviceSpec::KeccakLink(KeccakLinkSpec {
            partition: Some(partition),
            kernel: &kernel,
            outputs: &[],
            check: None,
        });
        assert_eq!(
            RecordImage::lower(&spec, &[]).unwrap_err(),
            HostedRecordError::Capability(CapabilityMiss::KeccakLink { short, sponge }),
        );
    }
}

// keep: (b) Declared hosted record arena caps match RecordImage::lower_strict across every verifier record family (Keccak sponge/short and binary, all senders and non-senders).
#[test]
fn declared_hosted_record_caps_cover_every_verifier_record_family() {
    use super::projection::HostedRecordProjectionPlan;
    use crate::device::schedule::bytecode::projection::{Family, Group};
    use binary_jolt_arith::family::binary::{CarrylessRecord, GfRecord};
    use binary_jolt_arith::{Addon, Configuration, FamilyKind, Layout};
    use binary_jolt_prover::stages::link::binary::{gf, BinaryRecordTable};
    use binary_jolt_prover::stages::link::keccak::port_link::link_provers;
    use binary_jolt_verifier::bitz::bridge::weights::Omega;
    use binary_jolt_verifier::grinding::{PhaseNonces, PhaseTable, VectorVerifier};
    use binary_jolt_verifier::hosting::Hosting;
    use binary_jolt_verifier::key::FamilyEntry;
    use binary_jolt_verifier::stages::link::binary as verifier_binary;
    use binary_jolt_verifier::stages::link::binary::gf::RecordReduction;
    use binary_jolt_verifier::stages::link::keccak_port::link::EarlyLink;
    use binary_jolt_verifier::stages::link::keccak_port::KeccakPortRecord;
    use binary_jolt_verifier::stages::link::pointer::MirrorCoefficients;
    use binary_jolt_verifier::stages::router::cycles::ports::FlagLinkDraw;
    use binary_jolt_verifier::statement::FamilyDescriptor;

    let configuration = Configuration::RV64I
        .with(Addon::Xkeccak)
        .with(Addon::Zbc)
        .with(Addon::Xgf128);
    let entries = FamilyEntry::of(configuration);
    let r_bit = fields(3, 6);

    for (log_t, exponent) in [(10_usize, 1_u8), (12, 4), (12, 10), (26, 10), (26, 12)] {
        let layout = Layout::new_with_configuration(8, 12, 0, configuration).unwrap();
        let exponents: Vec<u8> = FamilyEntry::exponent_slots(&entries)
            .map(|(entry, _)| exponent.max(entry.n_min() + 1))
            .collect();
        let descriptor = FamilyDescriptor::new(&layout, log_t, &entries, &exponents).unwrap();
        let (_, links, ports) = descriptor.staged_ports().unwrap();
        let hosting = Hosting::for_staged_descriptor(&descriptor).unwrap();
        let groups = Group::for_descriptor(&descriptor, &hosting, &ports, &links).unwrap();
        let r_3 = fields(4, log_t);
        let r_5 = fields(5, log_t);

        let mut saw_sponge = false;
        let mut saw_short = false;
        let mut saw_cl = false;
        let mut saw_gf = false;
        let mut plan_shape = Shape::new(log_t as u32, 1, Vec::new());

        for group in &groups {
            match group.family {
                Family::Keccak(partition) => {
                    saw_sponge |= partition == KeccakPartition::Sponge;
                    saw_short |= partition == KeccakPartition::Short;
                    let declared =
                        HostedRecordProjectionPlan::member_caps(group, &descriptor).unwrap();
                    let _ =
                        HostedRecordProjectionPlan::declare(&mut plan_shape, group, &descriptor, 0)
                            .unwrap();
                    let shape = &descriptor
                        .keccak_ports()
                        .iter()
                        .find(|t| t.shape.partition() == partition)
                        .unwrap()
                        .shape;
                    let rounds = shape.record_bits();
                    let domain = 1_usize << rounds;
                    let segments = shape.cycle_segments();
                    let cycle_layout = shape.cycle_layout();
                    let block_cycles: Vec<usize> = segments
                        .blocks
                        .iter()
                        .map(|block| {
                            let cell = block.columns.start;
                            let (committed, chunk) = segments
                                .chunks
                                .iter()
                                .zip(cycle_layout.chunks())
                                .find(|(committed, _)| committed.contains(&cell))
                                .unwrap();
                            let digit = cell - committed.start + cycle_layout.first_digit();
                            digit << chunk.bits.start
                        })
                        .collect();
                    // Unused flags and untouched padding blocks can prune terms even at full live.
                    for (live, full) in [(1_usize, false), (domain, false), (domain, true)] {
                        let records: Vec<KeccakPortRecord> = (0..live)
                            .map(|i| KeccakPortRecord {
                                s12: [i as u64 + 1; 32],
                                flags: [i % 2 == 0, i % 2 == 1],
                                cycle: if full {
                                    block_cycles
                                        .get(i)
                                        .copied()
                                        .unwrap_or((i + 1) & ((1_usize << log_t) - 1))
                                } else {
                                    (i + 1) & ((1_usize << log_t) - 1)
                                },
                                bases: [(i + 1) & 0xfff, (i + 2) & 0xfff, (i + 3) & 0xfff],
                                increment: [i as u64 + 7; 25],
                            })
                            .collect();
                        let draw = FlagLinkDraw {
                            ports: fields(6, 3),
                            keep: field(7),
                            lane: field(8),
                            code: field(9),
                            r_link: fields(10, rounds),
                        };
                        let link = EarlyLink {
                            draw: &draw,
                            z_link: field(11),
                            weights: &[field(12), field(13)],
                            count: field(14),
                            r_bit: &r_bit,
                            r_3: &r_3,
                        };
                        let mut transcript = tape();
                        let phases = PhaseTable::for_phases([shape.record_phase()]).unwrap();
                        let mut vectors = VectorVerifier::planned(
                            PhaseNonces::default(),
                            phases.planned_phases(),
                        );
                        let (_, members) = link_provers(
                            shape,
                            &records,
                            &link,
                            field(15),
                            (&mut transcript, &mut vectors),
                        )
                        .unwrap();
                        assert_eq!(members.len(), declared.len());
                        for (index, (member, &caps)) in members.iter().zip(&declared).enumerate() {
                            let spec = member.device_spec().unwrap();
                            let image =
                                RecordImage::lower_strict(&spec, &group.degrees[index]).unwrap();
                            let actual = image.caps();
                            assert!(
                                caps.fits(actual),
                                "Keccak({partition:?}) log_t={log_t} exp={exponent} live={live} full={full} member={index}: actual {actual:?} exceeds declared {caps:?}",
                            );
                            let link_spec = match &spec {
                                HostedDeviceSpec::KeccakLink(link_spec) => Some(link_spec),
                                _ => None,
                            };
                            let link_spec = link_spec.unwrap();
                            let template_terms = link_spec.check.unwrap().0.check().terms();
                            let active_terms = link_spec.kernel.device_terms();
                            let full_words: usize = template_terms
                                .iter()
                                .map(|term| TERM_WORDS + term.factors.len())
                                .sum();
                            let active_words: usize = active_terms
                                .iter()
                                .map(|term| TERM_WORDS + term.factors.len())
                                .sum();
                            let full_aligned = full_words.next_multiple_of(JOB_WORDS);
                            let active_aligned = active_words.next_multiple_of(JOB_WORDS);
                            let pruned_meta = (full_aligned - active_aligned) / 4;
                            assert_eq!(
                                (actual.meta + pruned_meta, actual.scratch),
                                (caps.meta, caps.scratch),
                                "Keccak({partition:?}) log_t={log_t} exp={exponent} live={live} full={full} member={index}: meta/scratch mismatch after term pruning",
                            );
                            if live == domain {
                                let pruned_terms = template_terms.len() - active_terms.len();
                                assert_eq!(
                                    (actual.inputs + pruned_terms, actual.levels),
                                    (caps.inputs, caps.levels),
                                    "Keccak({partition:?}) log_t={log_t} exp={exponent} full={full} member={index}: full-live inputs/levels mismatch",
                                );
                            }
                            if full {
                                assert_eq!(
                                    actual, caps,
                                    "Keccak({partition:?}) log_t={log_t} exp={exponent} member={index}: full-support caps should be exact"
                                );
                            }
                        }
                    }
                }
                Family::Binary { kind } => {
                    saw_cl |= kind == FamilyKind::CarrylessMultiply.code();
                    saw_gf |= kind == FamilyKind::GfMultiply.code();
                    let declared =
                        HostedRecordProjectionPlan::member_caps(group, &descriptor).unwrap();
                    let _ =
                        HostedRecordProjectionPlan::declare(&mut plan_shape, group, &descriptor, 0)
                            .unwrap();
                    assert_eq!(declared.len(), 1);
                    let (entry_index, shape) = verifier_binary::shapes(&descriptor)
                        .unwrap()
                        .into_iter()
                        .enumerate()
                        .find(|(_, s)| s.kind() == kind)
                        .unwrap();
                    let rounds = shape.rounds();
                    let domain = 1_usize << rounds;
                    let rects = descriptor.binary()[entry_index].rects.clone();
                    let table = if shape.is_gf() {
                        let records: Vec<GfRecord> = (0..domain)
                            .map(|i| {
                                GfRecord::new(
                                    (i as u64) & ((1_u64 << log_t) - 1),
                                    (i % 3) as u8,
                                    [u128::from(i as u64 + 1), u128::from(i as u64 + 3)],
                                    11,
                                )
                                .unwrap()
                            })
                            .collect();
                        BinaryRecordTable::gf(&records, &shape).unwrap()
                    } else {
                        let records: Vec<CarrylessRecord> = (0..domain)
                            .map(|i| {
                                CarrylessRecord::new(
                                    (i as u64) & ((1_u64 << log_t) - 1),
                                    (i % 3) as u8,
                                    i as u64 + 1,
                                    i as u64 + 3,
                                )
                                .unwrap()
                            })
                            .collect();
                        BinaryRecordTable::carryless(&records, &shape).unwrap()
                    };
                    let mirror = fields(16, MirrorCoefficients::draws(shape.pointer()));
                    let reduction = RecordReduction::new(
                        shape.clone(),
                        rects.clone(),
                        domain,
                        (&r_bit, &r_3, &r_5),
                        (Omega::default(), field(17), field(18)),
                        ZERO,
                        fields(19, rounds),
                        &mirror,
                    )
                    .unwrap();
                    let member = gf::member(&reduction, &table).unwrap();
                    let spec = member.device_spec().unwrap();
                    let image = RecordImage::lower_strict(&spec, &group.degrees[0]).unwrap();
                    let actual = image.caps();
                    assert!(
                        declared[0].fits(actual),
                        "Binary({kind}) log_t={log_t} exp={exponent}: actual {actual:?} exceeds declared {:?}",
                        declared[0],
                    );
                    assert_eq!(
                        (actual.meta, actual.scratch),
                        (declared[0].meta, declared[0].scratch),
                        "Binary({kind}) log_t={log_t} exp={exponent}: meta/scratch should be exact",
                    );

                    let bits = [ZERO; 6];
                    let zero = vec![ZERO; log_t];
                    let zero_mirror = vec![ZERO; mirror.len()];
                    let fused_reduction = RecordReduction::new(
                        shape.clone(),
                        rects,
                        domain,
                        (&bits, &zero, &zero),
                        (Omega::default(), ZERO, ZERO),
                        ZERO,
                        vec![ZERO; rounds],
                        &zero_mirror,
                    )
                    .unwrap();
                    let fused = gf::member(&fused_reduction, &table).unwrap();
                    let spec = fused.device_spec().unwrap();
                    let image = RecordImage::lower_strict(&spec, &group.degrees[0]).unwrap();
                    assert!(declared[0].fits(image.caps()));
                    assert_eq!(image.caps().meta, declared[0].meta);
                }
                _ => {}
            }
        }
        assert!(saw_sponge && saw_short && saw_cl && saw_gf);
    }
}
