use super::*;
use crate::admission::descriptor::rows::RV64IM_ZICCLSM_XKECCAK;
use crate::admission::descriptor::{rows, DomainError, RegistrationDescriptor};
use crate::admission::Admission;
use crate::admission::DescriptorPolicy;
use crate::advice::CheckedAdvisedExecution;
use crate::bitz::bigint::BigintHeader;
use crate::hash_suite::HashSuite;
use crate::program::PublicProgram;
use crate::statement::bigint::BigintSchedule;
use crate::whir::WhirBits;
use binary_jolt_arith::family::work::WorkScope;
use binary_jolt_arith::integer::MOpcode;

fn node_fixture(
    row: &RegistrationDescriptor,
) -> (Statement, VerifierPreprocessing<FixtureScheme<true>>, u8) {
    let configuration = row.fields().configuration;
    let statement = heap_statement();
    let log_K_ram = configuration.min_log_ram();
    let lowest_address = statement.device.memory_layout.get_lowest_address();
    let layout =
        Layout::new_with_configuration(4, log_K_ram, lowest_address, configuration).unwrap();
    let source = decode_instruction(0x6f, RAM_START_ADDRESS, false, RV64IMAC_JOLT).unwrap();
    let bytecode = Bytecode::preprocess(&[source], &layout).unwrap();
    let metadata = ProgramMetadata {
        profile: StaticProfile::new(configuration),
        pc_base: bytecode.pc_base(),
        entry_pc: bytecode.pc_base(),
        geometry: StaticGeometry::configured(configuration, 4, 2).unwrap(),
        extent: bytecode.extent(),
        lowest_address,
        image_start: 4,
        families: FamilyEntry::of(configuration),
        pad_index: None,
    };
    let admission = Admission::admit(DescriptorPolicy::experimental(), &row.encode()).unwrap();
    let key = ProgramKey::<FixtureScheme<true>>::new_descriptor(
        &(),
        row.digest(),
        [0; 32],
        metadata,
        EmptyWire,
        &admission,
    )
    .unwrap();
    let preprocessing = VerifierPreprocessing::committed(key, (), &admission);
    (statement, preprocessing, u8::try_from(log_K_ram).unwrap())
}

// keep: (c) admission reuses matching M geometry while checking each statement
#[test]
fn admission_reuses_distinct_integer_placements() {
    let row = rows::advice_fixture(Configuration::from_mask(25).unwrap()).unwrap();
    let (statement, preprocessing, log_K_ram) = node_fixture(&row);
    let counts = MOpcode::ALL.map(|op| u64::from(op == MOpcode::MUL));
    let work = WorkScope::new();
    let admit = |family_exponents: &[u8], final_pc| {
        CheckedInputs::of_registered_integer_header(
            &preprocessing,
            &statement,
            IntegerHeader {
                log_T: TraceExponent::literal::<16>(),
                log_K_ram,
                native: family_exponents.into(),
                final_pc,
                counts: &counts,
            },
            &row,
            IntegerPreparation::Plan,
        )
        .map(|checked| checked.families().digest(HashSuite::Sha3_256))
    };
    let left = [10, 0, 12, 0];
    let right = [9, 0, 11, 0];
    let left_digest = admit(&left, RAM_START_ADDRESS).unwrap();
    let after_left = work.unified_layout_searches();
    assert!(after_left > 0);
    let right_digest = admit(&right, RAM_START_ADDRESS).unwrap();
    let after_right = work.unified_layout_searches();
    assert!(after_right > after_left);
    assert_ne!(left_digest, right_digest);
    assert_eq!(admit(&left, RAM_START_ADDRESS).unwrap(), left_digest);
    assert_eq!(admit(&right, RAM_START_ADDRESS).unwrap(), right_digest);
    assert_eq!(work.unified_layout_searches(), after_right);
    assert!(admit(&left, u64::MAX).is_err());
}

// keep: (e) rebinding a reservation must preserve the counts required by host replay
#[test]
fn node_rebinding_checks_replayed_counts() {
    let row = rows::node().unwrap();
    let (statement, verifier, ram) = node_fixture(&row);
    let trace = TraceExponent::literal::<24>();
    let counts = |n| BigintHeader {
        counts: Default::default(),
        integer_counts: MOpcode::ALL.map(|op| if op == MOpcode::MUL { n } else { 0 }),
    };
    let verifier =
        verifier.with_required_scoped_node_counts(counts(3).integer_counts, 1 << trace.get());
    let records = |n| Flags::default().entries(&counts(n), &counts(4)).unwrap();
    let checked = CheckedInputs::of_record_header(
        &verifier,
        &statement,
        trace,
        ram,
        records(3),
        RAM_START_ADDRESS,
        true,
    )
    .unwrap();
    assert!(matches!(
        checked.with_record_entries(records(2)),
        Err(BinaryJoltVerifierError::InvalidHeader(
            DomainError::Context("canonical node shape")
        ))
    ));
}

// keep: (d) native and full scoped Node cache hits preserve uncached geometry and schedules
#[test]
fn node_populations_and_occupied_families_match_uncached_admission() {
    use binary_jolt_arith::FamilyKind;

    let row = rows::node().unwrap();
    assert_eq!(row.fields().configuration.mask(), 63);
    let (statement, preprocessing, ram) = node_fixture(&row);
    let log_T = TraceExponent::literal::<24>();
    let exponents = |configuration, gf| {
        FamilyEntry::of(configuration)
            .iter()
            .flat_map(|family| {
                let exponent = if family.kind == FamilyKind::Keccak.code() {
                    17
                } else if family.kind == FamilyKind::GfMultiply.code() {
                    gf
                } else {
                    0
                };
                std::iter::once(exponent)
                    .chain((family.kind == FamilyKind::Keccak.code()).then_some(0))
            })
            .collect::<Vec<_>>()
    };
    let left = exponents(row.fields().configuration, 20);
    let right = exponents(row.fields().configuration, 21);
    let base = rows::advice_fixture(Configuration::from_mask(25).unwrap()).unwrap();
    let (_, baseline, _) = node_fixture(&base);
    let exponents_for_base = |gf| exponents(base.fields().configuration, gf);
    let header = |live| BigintHeader {
        counts: Default::default(),
        integer_counts: MOpcode::ALL.map(|op| if op == MOpcode::MUL { live } else { 0 }),
    };
    let cached = |exponents, live| {
        CheckedInputs::of_bigint_single(
            &preprocessing,
            &statement,
            (log_T, ram),
            exponents,
            RAM_START_ADDRESS,
            &row,
            header(live),
        )
        .unwrap()
    };
    let work = WorkScope::new();
    for (exponents, live, search) in [
        (&left, 1, true),
        (&left, 3, false),
        (&right, 1, true),
        (&left, 1, false),
    ] {
        let before = work.retained_layout_searches();
        let actual = cached(exponents, live);
        assert_eq!(work.retained_layout_searches() > before, search);
        let [placed, bound] = actual.shape_record_counts().unwrap();
        assert_eq!(placed, header(live));
        assert_eq!(bound, header(live));
        let families = actual.families();
        assert_eq!(families.binary().len(), 1);
        assert_eq!(
            families.binary().first().unwrap().kind,
            FamilyKind::GfMultiply.code()
        );
        assert_eq!(families.keccak_ports().len(), 1);
        assert_eq!(families.straddle_records(), [None, None]);
        assert_eq!(families.bigint_placement().unwrap().classes(), []);
        assert_eq!(actual.port_families().families().len(), 1);
        let reference = CheckedInputs::of_integer_header(
            &baseline,
            &statement,
            log_T,
            ram,
            &exponents_for_base(if exponents == &left { 20 } else { 21 }),
            RAM_START_ADDRESS,
            &header(live).integer_counts,
        )
        .unwrap();
        assert_eq!(
            families.placement().rects(),
            reference.families().placement().rects()
        );
        assert_eq!(actual.hosting().unwrap(), reference.hosting().unwrap());
        let layout = &actual.bigint_arithmetic().unwrap().layout;
        assert!(layout.matches_m_counts(&header(live).integer_counts));
        assert!(!layout.is_bigint());
        let expected = CheckedInputs::of_unported_header_with_registration(
            &preprocessing,
            &statement,
            log_T,
            ram,
            exponents.as_slice().into(),
            RAM_START_ADDRESS,
            Some(&row),
        )
        .unwrap()
        .with_key_bigint_schedule(header(live), BigintSchedule::Plan, &row)
        .unwrap();
        assert_eq!(actual.families(), expected.families());
        assert_eq!(actual.layout(), expected.layout());
        assert_eq!(actual.port_plan(), expected.port_plan());
        assert_eq!(actual.port_links(), expected.port_links());
        assert_eq!(actual.port_families(), expected.port_families());
        let arithmetic = |inputs: &CheckedInputs<'_, _>| {
            let shape = inputs.bigint_arithmetic().unwrap();
            (shape.plan.clone(), shape.layout.clone())
        };
        assert_eq!(arithmetic(&actual), arithmetic(&expected));
    }
}

#[cfg(feature = "test-utils")]
fn catalogue_fixture(
    row: &RegistrationDescriptor,
) -> (Statement, VerifierPreprocessing<WhirBits>, u8) {
    use crate::admission::descriptor::TEST_CONTINUATIONS;
    use crate::whir::params::{ParameterSet, Schedule};

    let fields = row.fields();
    let configuration = fields.configuration;
    let log_K_ram = u8::try_from(fields.sizes.ram_bits.trailing_zeros()).unwrap();
    let statement = statement(MemoryConfig {
        max_input_size: 0,
        max_trusted_advice_size: 0,
        max_untrusted_advice_size: 8,
        heap_size: 8 << log_K_ram,
        max_output_size: 16,
        stack_size: 8,
        program_size: Some(8),
    });
    let lowest_address = statement.device.memory_layout.get_lowest_address();
    let log_K_bytecode = if configuration.zicclsm() { 11 } else { 4 };
    let layout = Layout::new_with_configuration(
        log_K_bytecode,
        usize::from(log_K_ram),
        lowest_address,
        configuration,
    )
    .unwrap();
    let source = decode_instruction(0x6f, RAM_START_ADDRESS, false, RV64IMAC_JOLT).unwrap();
    let bytecode = Bytecode::preprocess(&[source], &layout).unwrap();
    let policy = if row.uses_joint_continuation_budget() {
        TEST_CONTINUATIONS
    } else {
        DescriptorPolicy::experimental()
    };
    let admission = Admission::admit(policy, &row.encode()).unwrap();
    let preprocessing = if fields.program_modes == 1 {
        let program = PublicProgram::new(&bytecode, vec![], bytecode.pc_base()).unwrap();
        VerifierPreprocessing::public(program, (), &admission)
            .with_descriptor(row.digest())
            .unwrap()
    } else {
        let image_start = statement
            .device
            .memory_layout
            .remapped_word_address(RAM_START_ADDRESS)
            .unwrap();
        let metadata = ProgramMetadata {
            profile: StaticProfile::new(configuration),
            pc_base: bytecode.pc_base(),
            entry_pc: bytecode.pc_base(),
            geometry: StaticGeometry::configured(configuration, log_K_bytecode, 2).unwrap(),
            extent: bytecode.extent(),
            lowest_address,
            image_start,
            families: FamilyEntry::of(configuration),
            pad_index: None,
        };
        let samples = Schedule::static_table(metadata.geometry)
            .unwrap()
            .commit_samples();
        let commitment = WhirCommitment {
            parameters: ParameterSet::UNPREFIXED,
            root: [0; 32],
            samples: vec![F128::zero(); samples],
        };
        let key = ProgramKey::new_descriptor(
            &(),
            row.digest(),
            [0; 32],
            metadata,
            commitment,
            &admission,
        )
        .unwrap();
        VerifierPreprocessing::committed(key, (), &admission)
    };
    (statement, preprocessing, log_K_ram)
}

// keep: (e) empty Xbigint plans cannot admit the M-only route in either cache order
#[test]
fn joint_bigint_shape_cannot_admit_integer_header() {
    let row = rows::scoped_eth_block(Configuration::ALL_ON.with(Addon::Xbigint)).unwrap();
    let (statement, preprocessing, ram) = catalogue_fixture(&row);
    let trace = (16..=24_u64)
        .find(|exponent| row.fields().sizes.trace_bits & (1 << exponent) != 0)
        .unwrap();
    let log_T = TraceExponent::try_from(trace).unwrap();
    let exponents = vec![
        0;
        FamilyEntry::exponent_entries(&preprocessing.program().metadata().families)
            .count()
    ];
    let header = BigintHeader {
        counts: Default::default(),
        integer_counts: Default::default(),
    };
    let reject_integer = || {
        let error = CheckedInputs::of_integer_header(
            &preprocessing,
            &statement,
            log_T,
            ram,
            &exponents,
            RAM_START_ADDRESS,
            &header.integer_counts,
        )
        .err();
        assert!(
            matches!(
                error,
                Some(BinaryJoltVerifierError::ProofDecode(
                    ProofDecodeError::ProofShape
                ))
            ),
            "{error:?}"
        );
    };
    reject_integer();
    for _ in 0..2 {
        assert!(CheckedInputs::of_bigint_single(
            &preprocessing,
            &statement,
            (log_T, ram),
            &exponents,
            RAM_START_ADDRESS,
            &row,
            header,
        )
        .is_ok());
        reject_integer();
    }
}

// keep: (b) invalid joint declarations and cache hits skip placement
#[test]
fn joint_integer_hit_skips_placement_and_miss_keeps_error_order() {
    use binary_jolt_arith::FamilyKind;

    let row = rows::continuation_advice_benchmark(RV64IM_ZICCLSM_XKECCAK).unwrap();
    let (statement, preprocessing, ram) = catalogue_fixture(&row);
    let log_T = TraceExponent::literal::<16>();
    let families = &preprocessing.program().metadata().families;
    let admit = |keccak, muls| {
        let exponents: Vec<_> = FamilyEntry::exponent_slots(families)
            .map(|(entry, slot)| {
                u8::from(entry.kind == FamilyKind::Keccak.code() && slot == 0) * keccak
            })
            .collect();
        CheckedInputs::of_integer_header(
            &preprocessing,
            &statement,
            log_T,
            ram,
            &exponents,
            RAM_START_ADDRESS,
            &MOpcode::ALL.map(|opcode| u64::from(opcode == MOpcode::MUL) * muls),
        )
    };
    let reject_invalid = || {
        let work = WorkScope::new();
        assert!(matches!(
            admit(33, 1),
            Err(BinaryJoltVerifierError::InvalidHeader(
                DomainError::Declarations
            ))
        ));
        assert!(matches!(
            admit(17, u64::MAX),
            Err(BinaryJoltVerifierError::ProofDecode(
                ProofDecodeError::Dimensions
            ))
        ));
        assert_eq!(work.retained_layout_searches(), 0);
        assert_eq!(work.unified_layout_searches(), 0);
    };
    reject_invalid();
    let work = WorkScope::new();
    let searches = || {
        (
            work.retained_layout_searches(),
            work.unified_layout_searches(),
        )
    };
    let cold = admit(16, 1).unwrap();
    assert_eq!(searches(), (1, 1));
    assert_eq!(admit(16, 1).unwrap().families(), cold.families());
    assert_eq!(searches(), (1, 1));
    reject_invalid();
}

// keep: (b) typed M-only admission rejects oversized family exponents
#[test]
fn joint_integer_rejects_oversized_family_exponents() {
    let row = rows::continuation_advice_benchmark(RV64IM_ZICCLSM_XKECCAK).unwrap();
    let (statement, preprocessing, ram) = catalogue_fixture(&row);
    let log_T = TraceExponent::literal::<16>();
    let exponents = [0; 1024];
    assert!(matches!(
        CheckedInputs::of_integer_header(
            &preprocessing,
            &statement, log_T,
            ram,
            &exponents,
            RAM_START_ADDRESS,
            &[0; MOpcode::ALL.len()],
        ),
        Err(BinaryJoltVerifierError::FamilyExponentCount { families, exponents: 1024 })
            if families == FamilyEntry::exponent_entries(&preprocessing.program().metadata().families).count()
    ));
}

// keep: (d) registered shape hits reproduce placement, ports and BitZ for bounded headers
#[cfg(feature = "test-utils")]
#[test]
fn catalogue_shape_cache_matches_uncached_admission() {
    use binary_jolt_arith::FamilyKind;
    use std::sync::Arc;

    let mut state = 0x3456_789a_bcde_f012_u64;
    let mut random = || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        state
    };
    let catalogue: Vec<_> = HashSuite::ALL
        .into_iter()
        .flat_map(|suite| rows::catalogue_for_suite(suite.id()).unwrap())
        .collect();
    for (name, row) in &catalogue {
        let (statement, preprocessing, ram) = catalogue_fixture(row);
        let fields = row.fields();
        let configuration = fields.configuration;
        let metadata = preprocessing.program().metadata();
        let trace_exponents: Vec<u64> = (16..=24)
            .filter(|exponent| fields.sizes.trace_bits & (1 << exponent) != 0)
            .collect();
        for case in 0..5 {
            let context = || {
                format!(
                    "{name}, suite {}, mask {}, mode {}, case {case}",
                    fields.hash_suite,
                    configuration.mask(),
                    fields.program_modes
                )
            };
            let trace = trace_exponents
                .get((random() % trace_exponents.len() as u64) as usize)
                .copied()
                .unwrap();
            let log_T = TraceExponent::try_from(trace).unwrap();
            let present = if case == 0 { 0 } else { 1 + random() % 24 };
            let exponents = FamilyEntry::exponent_slots(&metadata.families)
                .map(|(entry, slot)| match entry.kind {
                    kind if kind == FamilyKind::Keccak.code() && slot == 0 && case != 0 => 16,
                    kind if kind == FamilyKind::GfMultiply.code()
                        || kind == FamilyKind::CarrylessMultiply.code() =>
                    {
                        if case == 0 {
                            0
                        } else {
                            1 + (random() % 4) as u8
                        }
                    }
                    _ => 0,
                })
                .collect::<Vec<_>>();
            let header = BigintHeader {
                counts: std::array::from_fn(|index| {
                    if configuration.xbigint() && index == 0 {
                        present
                    } else {
                        0
                    }
                }),
                integer_counts: MOpcode::ALL.map(|opcode| {
                    if configuration.m() && opcode == MOpcode::MUL {
                        present
                    } else {
                        0
                    }
                }),
            };
            let native = || {
                CheckedInputs::of_unported_header_with_registration(
                    &preprocessing,
                    &statement,
                    log_T,
                    ram,
                    exponents.as_slice().into(),
                    RAM_START_ADDRESS,
                    Some(row),
                )
            };
            let admit = || {
                if configuration.xbigint() {
                    CheckedInputs::of_bigint_single(
                        &preprocessing,
                        &statement,
                        (log_T, ram),
                        &exponents,
                        RAM_START_ADDRESS,
                        row,
                        header,
                    )
                } else if configuration.m() {
                    CheckedInputs::of_integer_header(
                        &preprocessing,
                        &statement,
                        log_T,
                        ram,
                        &exponents,
                        RAM_START_ADDRESS,
                        &header.integer_counts,
                    )
                } else {
                    CheckedInputs::of_header(
                        &preprocessing,
                        &statement,
                        log_T,
                        ram,
                        &exponents,
                        RAM_START_ADDRESS,
                    )
                }
            };
            let expected = if configuration.xbigint() {
                native().and_then(|native| {
                    native.with_key_bigint_schedule(header, BigintSchedule::Plan, row)
                })
            } else if configuration.m() {
                native().and_then(|native| {
                    native.0.with_admitted_integer_counts(
                        &header.integer_counts,
                        Some(row),
                        IntegerPreparation::Plan,
                    )
                })
            } else {
                native().and_then(UnportedInputs::with_key_port_families)
            };
            let cold = admit();
            assert!(
                expected.is_ok(),
                "{}: {:?}",
                context(),
                expected.as_ref().err()
            );
            assert!(cold.is_ok(), "{}: {:?}", context(), cold.as_ref().err());
            let expected = expected.unwrap();
            let cold = cold.unwrap();
            if case == 1 {
                assert_declarations_before_squeeze(&cold, row, &exponents, header, None);
            }
            let hit = admit().unwrap();
            for actual in [&cold, &hit] {
                assert_eq!(actual.families(), expected.families(), "{}", context());
                assert_eq!(actual.port_plan(), expected.port_plan(), "{}", context());
                assert_eq!(actual.port_links(), expected.port_links(), "{}", context());
                assert_eq!(
                    actual.port_families(),
                    expected.port_families(),
                    "{}",
                    context()
                );
                let arithmetic = |checked: &CheckedInputs<'_, _>| {
                    checked
                        .bigint_arithmetic()
                        .or_else(|| {
                            checked
                                .integer
                                .as_deref()
                                .and_then(PreparedInteger::arithmetic)
                        })
                        .map(|shape| (shape.plan.clone(), shape.layout.clone()))
                };
                assert_eq!(arithmetic(actual), arithmetic(&expected), "{}", context());
            }
            if configuration.xbigint() || configuration.m() {
                assert!(Arc::ptr_eq(
                    cold.family_terminal.as_ref().unwrap(),
                    hit.family_terminal.as_ref().unwrap()
                ));
            }
        }
    }
}

// keep: (e) rejects invalid headers before native geometry construction
#[test]
fn descriptor_header_admission_precedes_native_layout_and_retired_m_placement() {
    let configuration = rv64im();
    let row = rows::fixture(configuration, 1).unwrap();
    let statement = heap_statement();
    let log_T = TraceExponent::literal::<5>();
    let lowest = statement.device.memory_layout.get_lowest_address();
    let log_ram = u8::try_from(configuration.min_log_ram()).unwrap();
    let layout =
        Layout::new_with_configuration(4, usize::from(log_ram), lowest, configuration).unwrap();
    let source = decode_instruction(0x6f, RAM_START_ADDRESS, false, RV64IMAC_JOLT).unwrap();
    let bytecode = Bytecode::preprocess(&[source], &layout).unwrap();
    let program = PublicProgram::new(&bytecode, vec![], bytecode.pc_base()).unwrap();
    {
        let admission = Admission::admit(DescriptorPolicy::experimental(), &row.encode()).unwrap();
        let preprocessing = VerifierPreprocessing::<WhirBits>::public(program, (), &admission)
            .with_descriptor(row.digest())
            .unwrap();
        let assert_rejected = |log_T, ram, exponents: &[u8], expected| {
            assert!(matches!(
                CheckedInputs::of_integer_header(
                    &preprocessing, &statement, log_T, ram, exponents, RAM_START_ADDRESS, &[0; 13],
                ),
                Err(BinaryJoltVerifierError::Descriptor(actual)) if actual == expected
            ));
        };
        assert!(matches!(
            CheckedInputs::of_integer_header(
                &preprocessing,
                &statement,
                log_T,
                log_ram,
                &[1],
                RAM_START_ADDRESS,
                &[0; 13],
            ),
            Err(BinaryJoltVerifierError::FamilyExponent {
                family: 0,
                exponent: 1
            })
        ));
        assert_rejected(log_T, 0, &[1], DomainError::Dimension("RAM"));
        let log_T = TraceExponent::literal::<29>();
        assert_rejected(log_T, log_ram, &[1], DomainError::Dimension("trace"));
    };
}

// keep: (e) rejects count headers exceeding compiler caps
#[test]
fn canonical_compiler_caps_and_live_count_limits_are_enforced() {
    let configuration = rv64im();
    let row = rows::fixture(configuration, 1).unwrap();
    let mut fields = row.fields().clone();
    fields.caps.tiles = 0;
    let narrowed = RegistrationDescriptor::new(fields).unwrap();
    let statement = heap_statement();
    let log_T = TraceExponent::literal::<10>();
    let lowest = statement.device.memory_layout.get_lowest_address();
    let log_ram = u8::try_from(configuration.min_log_ram()).unwrap();
    let layout =
        Layout::new_with_configuration(4, usize::from(log_ram), lowest, configuration).unwrap();
    let source = decode_instruction(0x6f, RAM_START_ADDRESS, false, RV64IMAC_JOLT).unwrap();
    let bytecode = Bytecode::preprocess(&[source], &layout).unwrap();
    let program = PublicProgram::new(&bytecode, vec![], bytecode.pc_base()).unwrap();
    {
        let admission = Admission::admit(DescriptorPolicy::experimental(), &row.encode()).unwrap();
        let preprocessing = VerifierPreprocessing::<WhirBits>::public(program, (), &admission)
            .with_descriptor(row.digest())
            .unwrap();
        let admit = |counts: &[u64; 13]| {
            CheckedInputs::of_integer_header(
                &preprocessing,
                &statement,
                log_T,
                log_ram,
                &[0],
                RAM_START_ADDRESS,
                counts,
            )
        };
        assert!(admit(&[0; 13]).is_ok());
        let one_mul = MOpcode::ALL.map(|opcode| u64::from(opcode == MOpcode::MUL));
        assert!(admit(&one_mul).is_ok());
        let admit_narrowed = |counts: &[u64; 13]| {
            CheckedInputs::of_registered_integer_header(
                &preprocessing,
                &statement,
                IntegerHeader {
                    log_T,
                    log_K_ram: log_ram,
                    native: [0].as_slice().into(),
                    final_pc: RAM_START_ADDRESS,
                    counts,
                },
                &narrowed,
                IntegerPreparation::Plan,
            )
        };
        assert!(admit_narrowed(&[0; 13]).is_ok());
        assert!(matches!(
            admit_narrowed(&one_mul),
            Err(BinaryJoltVerifierError::InvalidHeader(
                DomainError::Resource("tiles")
            ))
        ));
        let excess = one_mul.map(|count| count * ((1 << log_T.get()) + 1));
        assert!(matches!(
            admit(&excess),
            Err(BinaryJoltVerifierError::InvalidHeader(
                DomainError::Resource("live cycles")
            ))
        ));
    };
}

// keep: (e) the writer requires an admitted RAM exponent
#[test]
fn fallible_native_writer_rejects_invalid_ram_dimensions() {
    let statement = small_statement();
    let preprocessing = preprocess(&statement, vec![(8, 0x6f)]);
    let mut proof = fixture_header();
    proof.log_K_ram = 0;

    assert!(matches!(
        proof.checked(&preprocessing, &statement),
        Err(BinaryJoltVerifierError::Descriptor(DomainError::Dimension(
            "RAM"
        )))
    ));
}

// keep: (d) exercise the proof preamble for each catalogue route with live declarations
#[cfg(feature = "test-utils")]
pub(crate) fn assert_declarations_before_squeeze(
    checked: &CheckedInputs<'_, WhirBits>,
    row: &RegistrationDescriptor,
    exponents: &[u8],
    header: BigintHeader,
    continuation: Option<&CheckedAdvisedExecution>,
) {
    use crate::{
        admission::descriptor::Route,
        advice::{AdviceIdentity, AdviceRegion},
        continuation::Continuation,
        statement::records::Flags,
        transcript::{Identity, ProtocolTag, RecordedTranscript},
        verifier::fixture_trace_commitment,
    };
    use binary_jolt_arith::FamilyKind;
    use jolt_transcript::TranscriptEvent;

    let statement = checked.statement();
    let m = &statement.device.memory_layout;
    let config = row.fields().configuration;
    let placed = config.m() || config.xbigint();
    let set = u8::try_from(row.fields().parameter_set).unwrap();
    let single =
        (continuation.is_none() && placed && row.route() != Some(Route::Single)).then(|| {
            let region = AdviceRegion::new(m, 8).unwrap();
            let identity = AdviceIdentity::new(
                region,
                WhirCommitment {
                    parameters: region.parameters().unwrap(),
                    root: [0x23; 32],
                    samples: vec![F128::zero(); region.schedule().unwrap().commit_samples()],
                },
            )
            .unwrap();
            CheckedAdvisedExecution::new(checked, row, 1, set, identity, false).unwrap()
        });
    let common = continuation.or(single.as_ref());
    let (transcript, _) = fixture_trace_commitment::<RecordedTranscript>(checked, common);
    let identity = Identity::from_preprocessing(checked.preprocessing(), set);
    assert_eq!(transcript.script().session_id, identity.session_id(false));
    let mut instance = Vec::new();
    for word in [
        u64::from(checked.trace_exponent().get()),
        checked.log_K_bytecode() as u64,
        checked.log_K_ram() as u64,
        m.get_lowest_address(),
        checked.entry_pc(),
        m.program_size,
        m.max_trusted_advice_size,
        m.trusted_advice_start,
        m.trusted_advice_end,
        m.max_untrusted_advice_size,
        m.untrusted_advice_start,
        m.untrusted_advice_end,
        m.max_input_size,
        m.max_output_size,
        m.input_start,
        m.input_end,
        m.output_start,
        m.output_end,
        m.stack_size,
        m.stack_end,
        m.heap_size,
        m.heap_end,
        m.io_end,
        0,
        0,
        0, // Empty inputs, empty outputs, no panic.
    ] {
        instance.extend(word.to_le_bytes());
    }
    instance.extend(checked.preprocessing().program().binding_digest());
    instance.extend(RAM_START_ADDRESS.to_le_bytes());
    if let Some(Continuation::First {
        pc_in: _,
        t_c,
        pc_out,
        r_out,
        snapshot_out,
    }) = &statement.continuation
    {
        instance.extend(ProtocolTag::Continuation.bytes());
        for word in [1, 0, *t_c, *pc_out]
            .into_iter()
            .chain(r_out.iter().copied())
        {
            instance.extend(word.to_le_bytes());
        }
        instance.extend(snapshot_out.root());
        for sample in snapshot_out.samples().into_iter().flatten() {
            instance.extend(sample.to_raw().to_le_bytes());
        }
        instance.extend(u64::from(snapshot_out.n()).to_le_bytes());
    }
    if !placed {
        instance.extend(row.digest().0);
    }
    let families = &checked.preprocessing().program().metadata().families;
    let capacities = header;
    let records =
        Flags::from_slots(FamilyEntry::exponent_entries(families).zip(exponents.iter().copied()))
            .unwrap()
            .entries(&header, &capacities)
            .unwrap();
    instance.extend((records.iter().len() as u64).to_le_bytes());
    for entry in &records {
        let word = u64::from(entry.ty().id()) | (u64::from(entry.capacity()) << 8);
        instance.extend(word.to_le_bytes());
        if let Some(count) = entry.count() {
            instance.extend(u64::from(count).to_le_bytes());
        }
    }
    assert_eq!(transcript.script().instance, instance);

    let padded = |bytes: &[u8]| {
        let mut encoded = (bytes.len() as u64).to_le_bytes().to_vec();
        encoded.extend(bytes);
        encoded.resize(encoded.len().next_multiple_of(8), 0);
        encoded
    };
    let mut events = transcript.events().iter();
    let mut absorb = |bytes: &[u8]| {
        assert!(matches!(events.next(), Some(TranscriptEvent::Absorb(actual)) if actual == bytes));
    };
    if placed {
        let families = checked.families();
        absorb(&row.digest().0);
        absorb(&padded(b"binary-jolt/p7-placement/v1"));
        let words = families.words();
        let mut counts = Vec::new();
        if config.m() {
            counts.extend([0x5037, header.integer_counts.len() as u64]);
            counts.extend(capacities.integer_counts);
        }
        if config.xbigint() {
            counts.extend([
                u64::from(FamilyKind::Bigint.code()),
                header.counts.len() as u64,
            ]);
            counts.extend(capacities.counts);
        }
        assert!(words.windows(counts.len()).any(|slice| slice == counts));
        let mut preimage = b"binary-jolt/family-descriptor/v1".to_vec();
        preimage.extend(words.into_iter().flat_map(u64::to_le_bytes));
        absorb(&row.hash_suite().digest(&preimage));
        absorb(&padded(
            families
                .bitz_version()
                .protocol(families.has_integer_records()),
        ));
    }
    if let Some(advice) = common {
        let region = advice.identity().region();
        let mut bytes = vec![1, 2, 1, 3, region.log_words()];
        for value in [
            region.start_word(),
            region.capacity_bytes(),
            region.byte_length(),
        ] {
            bytes.extend(value.to_le_bytes());
        }
        BitsWire::write(advice.identity().commitment(), &mut bytes);
        absorb(advice.digest());
        absorb(&padded(&bytes));
    }
    absorb(&[0x41; 32]);
    assert!(matches!(
        events.next(),
        Some(TranscriptEvent::Challenges(_))
    ));
}
