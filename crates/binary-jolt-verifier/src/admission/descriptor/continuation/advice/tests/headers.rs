use super::*;

// keep: (e) joint entry points reject the same malformed headers in their own order
#[test]
fn k1_keccak_advised_and_pinned_header_bounds() {
    use crate::statement::RegisteredRecords;
    use binary_jolt_arith::family::work::WorkScope;

    let row = rows::scoped_eth_block(Configuration::ALL_ON.with(Addon::Xbigint)).unwrap();
    for (log_t, byte, invalid_header) in [
        (25, 27, DomainError::Resource("live cycles")),
        (26, 28, DomainError::Resource("Keccak records")),
        (26, 34, DomainError::Declarations),
    ] {
        let (preprocessing, mut statement, ram) = header_fixture_for(&row, false);
        let log_T = TraceExponent::try_from(log_t).unwrap();
        set_role(&mut statement, log_T, ram, Role::First);
        let families = &preprocessing.program().metadata().families;
        let exponents = keccak_exponents(families, byte);
        let live = counts(&[(MOpcode::MUL, 1)]);
        let is_exponent = |result| {
            matches!(result, Err(BinaryJoltVerifierError::FamilyExponent { family, exponent })
            if exponent == byte && FamilyEntry::exponent_entries(families).nth(family).is_some_and(|entry| entry.kind == FamilyKind::Keccak.code()))
        };
        let work = WorkScope::new();
        assert!(is_exponent(
            CheckedInputs::preflight_registered_class_header(
                &row,
                &preprocessing,
                &statement,
                (log_T, ram),
                &exponents,
                RegisteredRecords::Online(&live),
                RAM_START_ADDRESS,
            )
            .map(drop)
        ));
        let admit = |records| {
            CheckedInputs::admit_registered_header(
                &preprocessing,
                &statement,
                (log_T, ram),
                &exponents,
                records,
                None,
                Some(&row),
            )
            .map(drop)
        };
        for records in [
            RegisteredRecords::Online(&live),
            RegisteredRecords::Pinned {
                counts: &live,
                rounded_shared_log_records: None,
            },
        ] {
            assert!(matches!(
                admit(records),
                Err(BinaryJoltVerifierError::InvalidHeader(error)) if error == invalid_header
            ));
        }
        assert_eq!(work.retained_layout_searches(), 0);
    }
}

// keep: (a) the Node accepts the protocol minimum Keccak record exponent
#[test]
fn node_accepts_minimum_keccak_records_at_t23() {
    let row = rows::node().unwrap();
    let (preprocessing, statement, ram) = header_fixture_for(&row, false);
    let log_T = TraceExponent::literal::<23>();
    let exponents = keccak_exponents(&preprocessing.program().metadata().families, 16);
    let shape = CheckedInputs::admit_header(
        &preprocessing,
        &statement,
        log_T,
        ram,
        &exponents,
        RAM_START_ADDRESS,
        Some(&row),
    )
    .unwrap();
    assert_eq!(
        shape.keccak_ports().first().unwrap().shape.record_bits(),
        15
    );
}

#[test]
fn xbigint_advice_admits_scoped_t26_ram26_continuation() {
    let row = continuation_advice_benchmark(MIXED_CONFIGURATION).unwrap();
    {
        let (preprocessing, mut statement, ram) = header_fixture_for(&row, true);
        let log_T = TraceExponent::try_from(u64::from(TRACE_MAX + 1)).unwrap();
        assert!(check_context(&preprocessing, &statement, log_T).is_err());
        let log_T = TraceExponent::literal::<26>();
        check_context(&preprocessing, &statement, log_T).unwrap();
        set_role(&mut statement, log_T, ram, Role::First);
        let header = bigint_header(1 << 20);
        let exponents = vec![0; row.fields().configuration.family_slots().count()];
        let checked = CheckedInputs::of_untrusted_advice_header(
            &preprocessing,
            &statement,
            log_T,
            ram,
            &exponents,
            RAM_START_ADDRESS,
        )
        .unwrap()
        .with_bigint_counts(header)
        .unwrap();
        assert_eq!(checked.role(), Role::First);
        assert_eq!(checked.families().registration_digest(), Some(row.digest()));
        check_trace_context(&checked, u8::try_from(row.fields().parameter_set).unwrap()).unwrap();
        assert!(matches!(
            check_trace_context(&checked, 1),
            Err(AdviceError::TraceParameterSet {
                expected: 5,
                actual: 1
            })
        ));
    }
}

#[test]
fn xbigint_advice_rejects_records_over_the_per_class_cap() {
    let row = continuation_advice_benchmark(MIXED_CONFIGURATION).unwrap();
    {
        let (preprocessing, mut statement, ram) = header_fixture_for(&row, true);
        let log_T = TraceExponent::literal::<25>();
        set_role(&mut statement, log_T, ram, Role::First);
        let class = IntegerClass::bigint_arithmetic(0).unwrap();
        let cap = row
            .fields()
            .record_domains
            .iter()
            .find(|domain| {
                domain.key.component_slot == INTEGER_SLOT
                    && usize::from(domain.key.class_id) == class.class_id()
            })
            .unwrap()
            .max_real_records;
        let header = bigint_header(cap + 1);
        let exponents = vec![0; row.fields().configuration.family_slots().count()];
        let checked = CheckedInputs::of_untrusted_advice_header(
            &preprocessing,
            &statement,
            log_T,
            ram,
            &exponents,
            RAM_START_ADDRESS,
        )
        .unwrap();
        assert!(matches!(
            checked.with_bigint_counts(header),
            Err(BinaryJoltVerifierError::InvalidHeader(
                DomainError::Resource("bigint records")
            ))
        ));
    };
}

pub(super) fn bigint_header(count: u64) -> BigintHeader {
    BigintHeader {
        counts: std::array::from_fn(|class| if class == 0 { count } else { 0 }),
        integer_counts: [0; MOpcode::ALL.len()],
    }
}

// keep: (e) pinned admission rejects a wrong shared bucket and counts over the joint cycle budget
#[cfg(feature = "test-utils")]
#[test]
fn pinned_registered_header_checks_the_shared_record_bucket() {
    use crate::statement::RegisteredRecords;

    let row = continuation_advice_benchmark(RV64IM_ZICCLSM_XKECCAK).unwrap();
    let (preprocessing, mut statement, ram) = header_fixture_for(&row, false);
    let log_T = TraceExponent::literal::<10>();
    set_role(&mut statement, log_T, ram, Role::First);
    let exponents: Vec<_> = keccak_exponents(
        &preprocessing.program().metadata().families,
        KeccakRecordShape::MIN_RECORDS as u8 + 1,
    );
    let live = counts(&[(MOpcode::MUL, 1)]);
    let admit = |counts, rounded_shared_log_records| {
        CheckedInputs::admit_registered_header(
            &preprocessing,
            &statement,
            (log_T, ram),
            &exponents,
            RegisteredRecords::Pinned {
                counts,
                rounded_shared_log_records,
            },
            None,
            Some(&row),
        )
    };
    let online = CheckedInputs::of_integer_header(
        &preprocessing,
        &statement,
        log_T,
        ram,
        &exponents,
        RAM_START_ADDRESS,
        &live,
    )
    .unwrap();
    let rounded = online
        .prepared_integer()
        .unwrap()
        .plan()
        .and_then(|plan| plan.shared_log_records());
    assert_ne!(rounded, Some(1));
    assert!(admit(&live, rounded).is_ok());
    assert!(matches!(
        admit(&live, Some(1)),
        Err(BinaryJoltVerifierError::InvalidHeader(
            DomainError::Resource("shared record bucket")
        ))
    ));
    let over_budget = counts(&[(MOpcode::MUL, 1 << log_T.get())]);
    assert!(matches!(
        admit(&over_budget, rounded),
        Err(BinaryJoltVerifierError::InvalidHeader(
            DomainError::Resource("live cycles")
        ))
    ));
}

// keep: (d) the pinned continuation uses the same hosting as online admission
#[cfg(feature = "test-utils")]
#[test]
fn pinned_m_first_accepts_the_bound_recipe() {
    use crate as binary_jolt_verifier;
    use crate::{
        hosting::Hosting,
        statement::{IntegerHeader, PinnedIntegerRecipe, PinnedIntegerShape},
    };

    #[expect(
        clippy::unreadable_literal,
        reason = "verbatim generated geometry export"
    )]
    static IMAGE: PinnedContinuationGeometry<'static> = include!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/fixtures/hosting-first.in"
    ));
    let generated_source = include_str!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/fixtures/hosting-first.in"
    ))
    .trim_end();
    let row = continuation_advice_benchmark(RV64IM_ZICCLSM_XKECCAK).unwrap();
    {
        let (preprocessing, mut statement, ram) = header_fixture_for(&row, false);
        let log_T = TraceExponent::literal::<6>();
        set_role(&mut statement, log_T, ram, Role::First);
        let exponents = vec![0; row.fields().configuration.family_slots().count()];
        let counts = counts(&[(MOpcode::MUL, 1)]);
        let online = || {
            CheckedInputs::of_integer_header(
                &preprocessing,
                &statement,
                log_T,
                ram,
                &exponents,
                RAM_START_ADDRESS,
                &counts,
            )
        };
        let planned = online().unwrap();
        let arithmetic = planned
            .prepared_integer()
            .unwrap()
            .pin_arithmetic()
            .unwrap();
        let shape = PinnedIntegerShape {
            key: *preprocessing.key().unwrap().digest(),
            descriptor: row.digest().0,
            version: BitzVersion::DESCRIPTOR_VERSION,
            log_T: log_T.get(),
            log_K_ram: ram,
            family_exponents: &exponents,
            counts,
            bigint: None,
            rounded_shared_log_records: arithmetic.plan.shared_log_records(),
        };
        assert_eq!(
            (IMAGE.integer.hosting)(),
            Hosting::of_descriptor(planned.families())
                .unwrap()
                .round_geometry()
        );
        let check_export = |checked: &CheckedInputs<'_, WhirBits>| {
            assert_eq!(
                PinnedIntegerRecipe::continuation_geometry_source(checked, &exponents, &row)
                    .unwrap()
                    .as_deref(),
                Some(generated_source)
            );
        };
        check_export(&planned);
        {
            let pin = |shape, geometry| {
                let header = IntegerHeader {
                    log_T,
                    log_K_ram: ram,
                    native: exponents.as_slice().into(),
                    final_pc: RAM_START_ADDRESS,
                    counts: &counts,
                };
                let recipe = PinnedIntegerRecipe::from_continuation_image(
                    shape,
                    Role::First,
                    0,
                    geometry,
                    Some((*arithmetic).clone()),
                )
                .unwrap();
                CheckedInputs::of_pinned_integer_header(
                    &preprocessing,
                    &statement,
                    header,
                    &row,
                    recipe,
                )
            };
            for geometry in [None, Some(&IMAGE)] {
                let pinned = pin(shape, geometry).unwrap();
                assert_eq!(pinned.hosting().unwrap(), planned.hosting().unwrap());
                check_export(&pinned);
                assert_eq!(
                    pinned.families().digest(HashSuite::Sha3_256),
                    planned.families().digest(HashSuite::Sha3_256)
                );
                assert_eq!(
                    pinned.prepared_integer().unwrap().layout(),
                    planned.prepared_integer().unwrap().layout()
                );
            }
            let mismatched = PinnedIntegerShape {
                rounded_shared_log_records: Some(1),
                ..shape
            };
            assert!(matches!(
                pin(mismatched, Some(&IMAGE)),
                Err(BinaryJoltVerifierError::InvalidHeader(
                    DomainError::Resource("shared record bucket")
                ))
            ));
        }
    };
}

#[cfg(feature = "test-utils")]
#[test]
fn pinned_xbigint_first_accepts_the_bound_recipe() {
    use crate::{
        error::ProofDecodeError,
        statement::{IntegerHeader, PinnedIntegerRecipe, PinnedIntegerShape},
    };

    let row = continuation_advice_benchmark(MIXED_CONFIGURATION).unwrap();
    {
        let (preprocessing, mut statement, ram) = header_fixture_for(&row, false);
        let log_T = TraceExponent::literal::<6>();
        set_role(&mut statement, log_T, ram, Role::First);
        let exponents = vec![0; row.fields().configuration.family_slots().count()];
        let checked = || {
            CheckedInputs::of_untrusted_advice_header(
                &preprocessing,
                &statement,
                log_T,
                ram,
                &exponents,
                RAM_START_ADDRESS,
            )
            .unwrap()
        };
        let header = bigint_header(1);
        let planned = checked().with_bigint_counts(header).unwrap();
        let recipe = PinnedIntegerRecipe::from_continuation_image(
            PinnedIntegerShape {
                key: *preprocessing.key().unwrap().digest(),
                descriptor: row.digest().0,
                version: BitzVersion::DESCRIPTOR_VERSION,
                log_T: log_T.get(),
                log_K_ram: ram,
                family_exponents: &exponents,
                counts: header.integer_counts,
                bigint: Some(&header.counts),
                rounded_shared_log_records: None,
            },
            Role::First,
            0,
            None,
            Some(planned.bigint_arithmetic().unwrap().pin()),
        )
        .unwrap();
        assert_eq!(
            recipe.arithmetic().map(|shape| shape.plan.layout.log_N),
            Some(11)
        );
        assert!(checked().with_bigint_counts(bigint_header(2)).is_ok());
        {
            let integer = IntegerHeader {
                log_T,
                log_K_ram: ram,
                native: exponents.as_slice().into(),
                final_pc: RAM_START_ADDRESS,
                counts: &header.integer_counts,
            };
            let pinned = || Some((&recipe, &integer));
            let accepted = checked()
                .with_key_bigint_schedule(header, pinned(), &row)
                .unwrap();
            assert_eq!(
                accepted.families().digest(HashSuite::Sha3_256),
                planned.families().digest(HashSuite::Sha3_256)
            );
            assert!(matches!(
                checked().with_key_bigint_schedule(bigint_header(2), pinned(), &row),
                Err(BinaryJoltVerifierError::ProofDecode(
                    ProofDecodeError::ProofShape
                ))
            ));
        }
    };
}

#[test]
fn xbigint_advice_rejects_a_forged_count_exceeding_the_chunk_rows() {
    let row = continuation_advice_benchmark(MIXED_CONFIGURATION).unwrap();
    {
        let (preprocessing, mut statement, ram) = header_fixture_for(&row, false);
        let log_T = TraceExponent::literal::<6>();
        set_role(&mut statement, log_T, ram, Role::First);
        let exponents = vec![0; row.fields().configuration.family_slots().count()];
        let checked = CheckedInputs::of_untrusted_advice_header(
            &preprocessing,
            &statement,
            log_T,
            ram,
            &exponents,
            RAM_START_ADDRESS,
        )
        .unwrap();
        let forged = bigint_header((1 << log_T.get()) + 1);
        assert!(matches!(
            checked.with_bigint_counts(forged),
            Err(BinaryJoltVerifierError::InvalidHeader(
                DomainError::Resource("live cycles")
            ))
        ));
    };
}
