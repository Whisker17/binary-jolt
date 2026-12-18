use crate::format::FormatError;
use crate::whir::params::DEFAULT_SET_ID;

use super::*;
use crate::admission::descriptor::{envelope::REGISTERED_PREFIX_BYTES, DomainError};

// keep: (d) family-free selectors reconstruct the registered balanced widths
#[test]
fn family_free_layout_uses_selected_widths() {
    use binary_jolt_arith::family::planner::{compile, Shape};

    let base = Layout::new(18, 19, 0).unwrap();
    let shape = Shape {
        trace_bits: 1,
        bytecode_bits: 18,
        ram_bits: 19,
        families: Vec::new(),
        fixed: Vec::new(),
    };
    let layout = compile(&shape, 5, 5, &[])
        .unwrap()
        .native
        .layout(&base)
        .unwrap();
    let expected = Layout::from_admitted_widths(
        18,
        19,
        0,
        base.configuration(),
        &[4, 4, 4, 3, 3],
        &[4, 4, 4, 4, 3],
    )
    .unwrap();
    assert_eq!(layout, expected);
}

#[cfg(feature = "test-utils")]
#[test]
fn uncertified_native_continuation_requires_the_experimental_policy() {
    use crate::snapshot::SnapshotIdentity;
    use binary_jolt_arith::integer::MOpcode;

    let mut statement = heap_statement();
    let log_T = TraceExponent::literal::<5>();
    let preprocessing = preprocess(&statement, vec![(4, 0x6f)]);
    statement.continuation = Some(Continuation::First {
        pc_in: RAM_START_ADDRESS,
        t_c: 32,
        pc_out: RAM_START_ADDRESS,
        r_out: vec![0; 32],
        snapshot_out: SnapshotIdentity::new(5, [0; 32], None).unwrap(),
    });
    assert!(matches!(
        CheckedInputs::of_header(&preprocessing, &statement, log_T, 5, &[], RAM_START_ADDRESS),
        Err(BinaryJoltVerifierError::ContinuationUncertified)
    ));
    let preprocessing = preprocess_under(
        statement.device.memory_layout.get_lowest_address(),
        &[(4, 0x6f)],
        &Admission::chunk_fixture::<FixtureScheme>(Configuration::RV64I, ProgramMode::Committed),
    );
    let checked =
        CheckedInputs::of_header(&preprocessing, &statement, log_T, 5, &[], RAM_START_ADDRESS)
            .unwrap();
    let counts = [0; MOpcode::ALL.len()];
    assert!(matches!(
        checked.with_integer_counts(&counts),
        Err(BinaryJoltVerifierError::ProofDecode(
            ProofDecodeError::ProofShape
        ))
    ));
    assert!(matches!(
        CheckedInputs::of_integer_header(
            &preprocessing,
            &statement,
            log_T,
            5,
            &[],
            RAM_START_ADDRESS,
            &counts,
        ),
        Err(BinaryJoltVerifierError::ProofDecode(
            ProofDecodeError::ProofShape
        ))
    ));
}

#[test]
fn family_exponents_are_checked_after_registration_and_before_the_layout() {
    let statement = heap_statement();
    let log_T = TraceExponent::literal::<18>();
    let configuration = Configuration::RV64I.with(Addon::Xgf128).with(Addon::Zbc);
    let log_K_ram = u8::try_from(configuration.min_log_ram()).unwrap();
    let at =
        |preprocessing: &VerifierPreprocessing<FixtureScheme>, log_K_ram: u8, exponents: &[u8]| {
            CheckedInputs::of_header(
                preprocessing,
                &statement,
                log_T,
                log_K_ram,
                exponents,
                RAM_START_ADDRESS,
            )
            .map(|checked| checked.families().exponents())
        };
    let full = keyed(configuration, FamilyEntry::of(configuration), &statement);
    assert_eq!(at(&full, log_K_ram, &[0, 0]).unwrap(), [0, 0]);
    let checked =
        CheckedInputs::of_statement(&full, &statement, log_T, log_K_ram, RAM_START_ADDRESS)
            .unwrap();
    assert_eq!(checked.families().exponents(), [0, 0]);
    assert_eq!(checked.families().placement().committed_sheets(), 1);
    assert_eq!(checked.families().placement().rects(), []);
    for (exponents, family, exponent) in [
        (&[34, 0][..], 0, 34),
        (&[0, 34][..], 1, 34),
        (&[u8::MAX, 1][..], 0, u8::MAX),
    ] {
        assert!(matches!(
            at(&full, 0, exponents),
            Err(BinaryJoltVerifierError::Descriptor(DomainError::Dimension(
                "RAM"
            )))
        ));
        assert!(
            matches!(
                at(&full, log_K_ram, exponents),
                Err(BinaryJoltVerifierError::FamilyExponent { family: f, exponent: e })
                    if f == family && e == exponent
            ),
            "{exponents:?}"
        );
    }
    for exponents in [&[][..], &[0][..], &[0, 0, 0][..]] {
        assert!(matches!(
            at(&full, log_K_ram, exponents),
            Err(BinaryJoltVerifierError::FamilyExponentCount { families: 2, exponents: e })
                if e == exponents.len()
        ));
    }
    // A key whose families stop at n_max = 18 refuses e_P = 20 = 1 + 19.
    let small = keyed(
        configuration,
        vec![
            FamilyEntry { kind: 1, n_max: 18 },
            FamilyEntry { kind: 4, n_max: 18 },
        ],
        &statement,
    );
    assert!(matches!(
        at(&small, log_K_ram, &[19, 20]),
        Err(BinaryJoltVerifierError::FamilyExponent {
            family: 1,
            exponent: 20
        })
    ));
    for preprocessing in [&full, &small] {
        assert!(matches!(
            at(preprocessing, log_K_ram, &[19, 19]),
            Err(BinaryJoltVerifierError::InvalidHeader(
                DomainError::Resource("live cycles")
            ))
        ));
        assert_eq!(at(preprocessing, log_K_ram, &[19, 0]).unwrap(), [19, 0]);
        for e in [1, 18] {
            assert_eq!(at(preprocessing, log_K_ram, &[e, e]).unwrap(), [e, e]);
        }
    }
    let m_entries = FamilyEntry::of(rv64im());
    let m_layout = Layout::new_with_configuration(4, 5, 0, rv64im()).unwrap();
    assert!(FamilyDescriptor::new(&m_layout, 1, &m_entries, &[0]).is_ok());
    for exponent in [1, 2, 3] {
        assert!(at(&full, log_K_ram, &[exponent, exponent]).is_ok());
        assert!(matches!(
            FamilyDescriptor::new(&m_layout, 1, &m_entries, &[exponent]),
            Err(BinaryJoltVerifierError::FamilyExponent { family: 0, exponent: e })
                if e == exponent
        ));
        assert!(matches!(
            FamilyDescriptor::check_retained_families(
                &m_entries,
                [exponent].as_slice().into(),
                false
            ),
            Err(BinaryJoltVerifierError::ProofDecode(
                ProofDecodeError::Format(FormatError::UnsupportedPolicy)
            ))
        ));
    }
    // rv64i has no families and admits only the empty list.
    let rv64i = keyed(Configuration::RV64I, Vec::new(), &statement);
    assert_eq!(at(&rv64i, log_K_ram, &[]).unwrap(), [] as [u8; 0]);
    assert!(matches!(
        at(&rv64i, log_K_ram, &[0]),
        Err(BinaryJoltVerifierError::FamilyExponentCount {
            families: 0,
            exponents: 1
        })
    ));
}

#[test]
fn a_family_needing_more_than_2_32_committed_rows_is_refused() {
    let configuration = Configuration::RV64I.with(Addon::Zbc);
    let statement = heap_statement();
    let log_T = TraceExponent::literal::<LOG_T_MAX>();
    let preprocessing = keyed(configuration, FamilyEntry::of(configuration), &statement);
    let log_K_ram = u8::try_from(configuration.min_log_ram()).unwrap();
    assert!(matches!(
        CheckedInputs::of_header(
            &preprocessing,
            &statement,
            log_T,
            log_K_ram,
            &[33],
            RAM_START_ADDRESS
        ),
        Err(BinaryJoltVerifierError::Descriptor(DomainError::Dimension(
            "trace"
        )))
    ));
    let layout =
        Layout::new_with_configuration(4, usize::from(log_K_ram), 0, configuration).unwrap();
    let single = FamilyDescriptor::new(
        &layout,
        usize::from(LOG_T_MAX),
        &FamilyEntry::of(configuration),
        &[33],
    )
    .unwrap();
    assert_eq!(single.placement().log_rows(), 32);

    // One compact table now fits. Both tables and the trace exceed the row limit.
    let both = configuration.with(Addon::Xgf128);
    let layout = Layout::new_with_configuration(4, both.min_log_ram(), 0, both).unwrap();
    assert!(matches!(
        FamilyDescriptor::new(
            &layout,
            usize::from(LOG_T_MAX),
            &FamilyEntry::of(both),
            &[33, 33]
        ),
        Err(BinaryJoltVerifierError::RowExponentTooLarge { log_rows: 33 })
    ));
}

#[test]
fn binary_families_use_the_shared_reference_pointer() {
    for (addons, exponents, bc, groups) in [
        (vec![Addon::Zbc], vec![18], 5, vec![2]),
        (vec![Addon::Xgf128], vec![18], 5, vec![2]),
        (vec![Addon::Zbc, Addon::Xgf128], vec![18, 18], 5, vec![2, 2]),
    ] {
        let configuration = addons
            .into_iter()
            .fold(Configuration::RV64I, Configuration::with);
        let layout = Layout::new_with_configuration(20, 20, 0, configuration).unwrap();
        let entries = FamilyEntry::of(configuration);
        let descriptor = FamilyDescriptor::new(&layout, 22, &entries, &exponents).unwrap();
        let pointer = descriptor.binary_pointer().unwrap();
        assert_eq!(pointer.chunks().len(), 5);
        assert_eq!(pointer.aux_exponent(), 7);
        assert_eq!(descriptor.placement().committed_sheets(), 1);
        assert_eq!(
            descriptor
                .binary()
                .iter()
                .map(|family| family.rects.len())
                .collect::<Vec<_>>(),
            groups
        );
        assert_eq!(descriptor.layout().bytecode_ra().len(), bc);
        assert_eq!(descriptor.layout().ram_ra().len(), 5);
    }
}

#[test]
fn binary_capacity_selects_the_specified_trace_layout_and_rectangles() {
    for addon in [Addon::Zbc, Addon::Xgf128] {
        let expected = [
            Rect {
                column: 224,
                row: 0,
                log_columns: 5,
                log_rows: 21,
            },
            Rect {
                column: 224,
                row: 2_097_152,
                log_columns: 5,
                log_rows: 21,
            },
        ];
        let configuration = Configuration::RV64I.with(addon);
        let layout = Layout::new_with_configuration(20, 20, 0, configuration).unwrap();
        let descriptor =
            FamilyDescriptor::new(&layout, 22, &FamilyEntry::of(configuration), &[21]).unwrap();
        assert_eq!(
            (
                descriptor.binary_pointer().unwrap().chunks().len(),
                descriptor.layout().bytecode_ra().len(),
                descriptor.layout().ram_ra().len(),
                descriptor.placement().rects(),
                descriptor.placement().committed_sheets(),
            ),
            (7, 6, 5, expected.as_slice(), 1),
            "{addon:?}"
        );
    }
    let configuration = Configuration::RV64I.with(Addon::Zbc).with(Addon::Xgf128);
    let layout = Layout::new_with_configuration(20, 20, 0, configuration).unwrap();
    let entries = FamilyEntry::of(configuration);
    let both = FamilyDescriptor::new(&layout, 22, &entries, &[21, 21]).unwrap();
    assert_eq!(both.placement().committed_sheets(), 1);
}

// keep: (d) the retained node-child header has the same committed layout as before pruning
#[test]
fn retained_node_children_use_the_canonical_port_layout() {
    let configuration = Configuration::RV64I
        .with(Addon::M)
        .with(Addon::Xgf128)
        .with(Addon::Xkeccak);
    let layout = Layout::new_with_configuration(20, 23, 0, configuration).unwrap();
    let entries = FamilyEntry::of(configuration);
    for exponents in [[18, 0, 12, 0], [17, 0, 11, 0]] {
        let descriptor = FamilyDescriptor::new(&layout, 24, &entries, &exponents).unwrap();
        assert_eq!(descriptor.placement().committed_sheets(), 1);
        assert_eq!(descriptor.layout().bytecode_ra().len(), 5);
        assert_eq!(descriptor.layout().ram_ra().len(), 6);
    }
}

// keep: (d) the epoch-4 descriptor encoding and both digest paths match the golden value
#[test]
fn the_descriptor_words_and_digest_bind_every_field() {
    let layout = Layout::new_with_configuration(20, 20, 0, rv64im()).unwrap();
    let entries = FamilyEntry::of(rv64im());
    let empty = FamilyDescriptor::new(&layout, 22, &entries, &[0]).unwrap();
    assert_eq!(empty.words(), [1, 3, 32, 0, 22, 0, 0]);
    let mut hash = SuiteHasher::new(HashSuite::Sha3_256);
    hash.update(b"binary-jolt/family-descriptor/v1");
    for word in [1_u64, 3, 32, 0, 22, 0, 0] {
        hash.update(word.to_le_bytes());
    }
    let golden = [
        0xb8, 0x59, 0x34, 0x47, 0xf6, 0x41, 0x43, 0x97, 0x29, 0x26, 0xc7, 0xbc, 0x7f, 0x3f, 0x9c,
        0xce, 0xf0, 0x05, 0x3f, 0x95, 0x81, 0x5d, 0x7b, 0xc4, 0x1a, 0xc3, 0xea, 0x33, 0xd4, 0x74,
        0x41, 0x53,
    ];
    assert_eq!(hash.finalize(), golden);
    assert_eq!(empty.digest(HashSuite::Sha3_256), golden);
    assert_ne!(
        empty.digest(HashSuite::Keccak256),
        empty.digest(HashSuite::Sha3_256)
    );
    assert!(FamilyDescriptor::new(&layout, 22, &[], &[])
        .unwrap()
        .is_empty());

    let configuration = Configuration::RV64I.with(Addon::Zbc);
    let binary = Layout::new_with_configuration(20, 20, 0, configuration).unwrap();
    let binary_entries = FamilyEntry::of(configuration);
    let digests = [
        empty,
        FamilyDescriptor::new(&layout, 23, &entries, &[0]).unwrap(),
        FamilyDescriptor::new(&layout, 22, &m_entries(31), &[0]).unwrap(),
        FamilyDescriptor::new(&binary, 22, &binary_entries, &[18]).unwrap(),
        FamilyDescriptor::new(&binary, 22, &binary_entries, &[19]).unwrap(),
    ]
    .map(|descriptor| descriptor.digest(HashSuite::Sha3_256));
    let distinct: BTreeSet<_> = digests.iter().collect();
    assert_eq!(distinct.len(), digests.len());
}

// keep: (d) the mask-63 placement digest rejects the old descriptor preimage
#[test]
fn mask_63_placement_digest_excludes_legacy_owner_word() {
    let configuration = Configuration::ALL_ON.with(Addon::Xbigint);
    let layout = Layout::new_with_configuration(20, 20, 0, configuration).unwrap();
    let entries = FamilyEntry::of(configuration);
    let descriptor = FamilyDescriptor::new(&layout, 22, &entries, &[0; 8]).unwrap();
    let mut hash = SuiteHasher::new(HashSuite::Sha3_256);
    hash.update(b"binary-jolt/family-descriptor/v1");
    for word in [
        7_u64, 1, 32, 0, 2, 32, 0, 0, 3, 32, 0, 4, 32, 0, 6, 32, 0, 9, 32, 0, 10, 32, 0, 22, 0, 0,
        0,
    ] {
        hash.update(word.to_le_bytes());
    }
    assert_ne!(descriptor.digest(HashSuite::Sha3_256), hash.finalize());
}

// keep: (d) absent families add no entries to the statement
#[test]
fn the_commit_instance_omits_absent_families() {
    use crate::transcript::statement_instance;
    use jolt_transcript::Encoding;
    let statement = heap_statement();
    let configuration = Configuration::RV64I.with(Addon::Xgf128).with(Addon::Zbc);
    let log_K_ram = u8::try_from(configuration.min_log_ram()).unwrap();
    let rv64i = keyed(Configuration::RV64I, Vec::new(), &statement);
    let m = keyed(configuration, FamilyEntry::of(configuration), &statement);
    let instance = |preprocessing| {
        let checked = CheckedInputs::of_statement(
            preprocessing,
            &statement,
            TraceExponent::literal::<1>(),
            log_K_ram,
            RAM_START_ADDRESS,
        )
        .unwrap();
        let bytes = statement_instance(&checked)
            .unwrap()
            .encode()
            .as_ref()
            .to_vec();
        (bytes, checked.families().exponents())
    };
    let (plain, _) = instance(&rv64i);
    let (with, exponents) = instance(&m);
    assert_eq!(exponents, [0, 0]);
    assert_eq!(with.len(), plain.len());
    assert_eq!(with[plain.len() - 8..], [0; 8]);
    let registration = plain.len() - 40..plain.len() - 8;
    assert_eq!(
        plain[registration.clone()],
        rv64i.admission().selected_row().digest().0
    );
    assert_eq!(
        with[registration.clone()],
        m.admission().selected_row().digest().0
    );
    let key = registration.start - 8 - 32..registration.start - 8;
    assert_eq!(plain[key.clone()], *rv64i.program().key().unwrap().digest());
    assert_eq!(with[key.clone()], *m.program().key().unwrap().digest());
    for (i, (a, b)) in plain.iter().zip(&with).enumerate() {
        if !key.contains(&i) && !registration.contains(&i) {
            assert_eq!(a, b, "instance byte {i}");
        }
    }
}

// keep: (d) the registered preamble binds the raw digest in specification order
#[cfg(feature = "test-utils")]
#[test]
fn registered_native_preamble_places_the_digest_before_records() {
    use crate::admission::DescriptorPolicy;
    use crate::admission::{descriptor::rows, Admission};
    use crate::program::{ProgramMode, PublicProgram};
    use crate::transcript::{preamble, statement_instance, BinaryJoltVerifierTranscript, Identity};
    use crate::whir::WhirBits;
    use binary_jolt_transcript::StockKeccakInspection;
    use jolt_transcript::Encoding;

    let statement = heap_statement();
    let log_T = TraceExponent::literal::<5>();
    let memory = &statement.device.memory_layout;
    let lowest = memory.get_lowest_address();
    let image_start = memory.remapped_word_address(RAM_START_ADDRESS).unwrap();
    let source = decode_instruction(0x6f, RAM_START_ADDRESS, false, RV64IMAC_JOLT).unwrap();
    let cases: [(Configuration, &[u8]); 2] = [
        (Configuration::RV64I, &[]),
        (Configuration::RV64I.with(Addon::Xgf128), &[1]),
    ];
    for (configuration, exponents) in cases {
        let log_K_ram = configuration.min_log_ram() as u8;
        let layout =
            Layout::new_with_configuration(4, usize::from(log_K_ram), lowest, configuration)
                .unwrap();
        let bytecode = Bytecode::preprocess(std::slice::from_ref(&source), &layout).unwrap();
        let program =
            PublicProgram::new(&bytecode, vec![(image_start, 0x6f)], bytecode.pc_base()).unwrap();
        let digest = *program.digest();
        let row = rows::fixture(configuration, 1).unwrap();
        {
            let admission =
                Admission::admit(DescriptorPolicy::experimental(), &row.encode()).unwrap();
            let preprocessing = VerifierPreprocessing::<WhirBits>::public(program, (), &admission)
                .with_descriptor(row.digest())
                .unwrap();
            let checked = CheckedInputs::of_header(
                &preprocessing,
                &statement,
                log_T,
                log_K_ram,
                exponents,
                RAM_START_ADDRESS,
            )
            .unwrap();
            let mut expected = Vec::new();
            for word in [
                5,
                4,
                u64::from(log_K_ram),
                lowest,
                RAM_START_ADDRESS,
                memory.program_size,
                memory.max_trusted_advice_size,
                memory.trusted_advice_start,
                memory.trusted_advice_end,
                memory.max_untrusted_advice_size,
                memory.untrusted_advice_start,
                memory.untrusted_advice_end,
                memory.max_input_size,
                memory.max_output_size,
                memory.input_start,
                memory.input_end,
                memory.output_start,
                memory.output_end,
                memory.stack_size,
                memory.stack_end,
                memory.heap_size,
                memory.heap_end,
                memory.io_end,
                0, // Empty public input.
                0, // Empty public output.
                0, // Panic flag.
            ] {
                expected.extend_from_slice(&word.to_le_bytes());
            }
            expected.extend_from_slice(&digest);
            expected.extend_from_slice(&RAM_START_ADDRESS.to_le_bytes());
            expected.extend_from_slice(&row.digest().0);
            expected.extend_from_slice(&(exponents.len() as u64).to_le_bytes());
            if !exponents.is_empty() {
                expected.extend_from_slice(&256u64.to_le_bytes()); // GF class 0, capacity one.
                expected.extend_from_slice(&1u64.to_le_bytes()); // One live record.
            }

            let instance = statement_instance(&checked).unwrap();
            assert_eq!(instance.encode().as_ref(), expected.as_slice());
            let identity = Identity::new(configuration, ProgramMode::Public, 1);
            let mut reference = StockKeccakInspection::new(&identity.session_id(false));
            reference.absorb(&expected);
            let mut challenge = [0; 16];
            reference.squeeze(&mut challenge);
            let mut transcript = preamble::<_, BinaryJoltVerifierTranscript>(&checked, 1).unwrap();
            let actual: F128 = transcript.challenge().unwrap();
            assert_eq!(actual.to_raw().to_le_bytes(), challenge);
        };
    }
}

// keep: (d) record IDs and capacities survive stream framing
#[test]
fn the_proof_header_carries_sparse_record_capacities() {
    use crate::bitz::bigint::BigintHeader;
    use crate::proof::{inspect, write_header};
    let shape = committed_shape();
    let rv64i = fixture_bytes(shape);
    let (statement, preprocessing) = fixture_context(shape, Configuration::RV64I);
    assert_eq!(
        inspect(&rv64i, &preprocessing, &statement)
            .unwrap()
            .exponents(),
        &[] as &[u8]
    );
    let configuration = Configuration::RV64I.with(Addon::Xgf128).with(Addon::Zbc);
    let (statement, preprocessing) = fixture_context(shape, configuration);
    let native = Layout::new_with_configuration(1, 5, 0, configuration).unwrap();
    let descriptor =
        FamilyDescriptor::new(&native, 9, &FamilyEntry::of(configuration), &[7, 9]).unwrap();
    let _hosting = Hosting::of_descriptor(&descriptor).unwrap();
    let checked = CheckedInputs::of_header(
        &preprocessing,
        &statement,
        TraceExponent::literal::<9>(),
        5,
        &[7, 9],
        RAM_START_ADDRESS,
    )
    .unwrap();
    let mut bytes = Vec::new();
    write_header(
        &checked,
        None,
        &BigintHeader {
            counts: Default::default(),
            integer_counts: Default::default(),
        },
        |_, _, span| bytes.extend_from_slice(span),
    )
    .unwrap();
    assert_eq!(
        bytes[REGISTERED_PREFIX_BYTES + 2..REGISTERED_PREFIX_BYTES + 21],
        [2, 0, 64, 0, 0, 0, 64, 0, 0, 0, 3, 0, 1, 0, 0, 0, 1, 0, 0]
    );
    assert_eq!(
        inspect(&bytes, &preprocessing, &statement)
            .unwrap()
            .exponents(),
        &[7, 9]
    );
    assert!(inspect(
        &bytes[..REGISTERED_PREFIX_BYTES + 3],
        &preprocessing,
        &statement
    )
    .is_err());
    bytes[REGISTERED_PREFIX_BYTES] = 1;
    assert!(inspect(&bytes, &preprocessing, &statement).is_err());
}

// keep: (d) freeze the statement, placement and first dependent draw for S8
#[test]
fn record_placement_vectors() {
    use crate::bitz::placement::commit_preamble;
    use crate::transcript::BinaryJoltVerifierTranscript;
    use binary_jolt_arith::family::capacity::{RecordEntries, RecordEntry, RecordType};
    let statement = heap_statement();
    for (configuration, id, capacity, count) in [
        (
            Configuration::RV64I.with(Addon::Xgf128).with(Addon::Zbc),
            3,
            4,
            Some(4),
        ),
        (Configuration::RV64I.with(Addon::Xkeccak), 1, 1, None),
        (rv64im(), 6, 3, Some(3)),
    ] {
        let preprocessing = keyed(configuration, FamilyEntry::of(configuration), &statement);
        let entry = RecordEntry::new(RecordType::from_id(id).unwrap(), capacity, count).unwrap();
        let checked = CheckedInputs::of_record_header(
            &preprocessing,
            &statement,
            TraceExponent::literal::<10>(),
            configuration.min_log_ram() as u8,
            RecordEntries::new([entry]).unwrap(),
            RAM_START_ADDRESS,
            false,
        )
        .unwrap();
        let descriptor = checked.families();
        let mut transcript =
            commit_preamble::<_, BinaryJoltVerifierTranscript>(&checked, DEFAULT_SET_ID).unwrap();
        let draw: F128 = transcript.challenge().unwrap();
        let (statement_words, placement, sha3, keccak, first): (&[u64], &[u64], _, _, u128) =
            match id {
                3 => (
                    &[1, 1027, 4],
                    &[
                        2, 1, 32, 0, 4, 32, 4, 10, 0, 2, 128, 0, 7, 1, 128, 2, 7, 1, 1, 4, 4, 2, 2,
                        5, 5, 1, 4, 1, 5,
                    ],
                    [
                        52, 53, 113, 160, 149, 25, 185, 174, 31, 38, 81, 12, 168, 118, 196, 28,
                        209, 45, 60, 64, 169, 232, 48, 251, 25, 185, 165, 37, 112, 217, 0, 88,
                    ],
                    [
                        45, 222, 199, 246, 168, 136, 192, 222, 53, 127, 166, 112, 33, 201, 48, 174,
                        177, 91, 134, 175, 164, 168, 15, 91, 125, 178, 10, 238, 214, 222, 5, 27,
                    ],
                    130_669_951_511_223_244_073_702_301_984_408_476_388,
                ),
                1 => (
                    &[1, 257],
                    &[
                        1, 2, 32, 1, 0, 10, 0, 25, 128, 0, 7, 3, 128, 8, 7, 2, 128, 14, 6, 0, 128,
                        15, 5, 0, 128, 16, 4, 0, 128, 20, 3, 0, 128, 24, 2, 0, 128, 28, 1, 0, 128,
                        17, 4, 0, 128, 21, 3, 0, 128, 25, 2, 0, 128, 29, 1, 0, 128, 33, 0, 0, 128,
                        18, 4, 0, 128, 22, 3, 0, 128, 26, 2, 0, 128, 30, 1, 0, 128, 34, 0, 0, 128,
                        19, 4, 0, 128, 23, 3, 0, 128, 27, 2, 0, 128, 31, 1, 0, 128, 35, 0, 0, 128,
                        32, 1, 0, 128, 12, 7, 1,
                    ],
                    [
                        92, 211, 68, 50, 64, 172, 161, 157, 18, 122, 183, 58, 216, 47, 107, 142,
                        132, 78, 64, 1, 17, 162, 23, 191, 72, 157, 152, 150, 52, 209, 220, 225,
                    ],
                    [
                        9, 109, 26, 65, 44, 231, 42, 210, 100, 229, 175, 93, 122, 15, 255, 139, 4,
                        171, 248, 242, 1, 234, 220, 141, 45, 195, 180, 114, 251, 252, 216, 131,
                    ],
                    188_840_101_256_398_022_157_167_852_445_440_982_010,
                ),
                6 => (
                    &[1, 774, 3],
                    &[
                        1, 3, 32, 0, 10, 0, 6, 128, 0, 7, 1, 128, 2, 7, 0, 128, 3, 6, 0, 128, 4, 5,
                        0, 128, 5, 4, 0, 128, 6, 3, 0, 20535, 13, 3, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
                        0, 0,
                    ],
                    [
                        223, 157, 79, 15, 226, 96, 46, 111, 22, 21, 24, 236, 10, 238, 57, 173, 129,
                        89, 147, 232, 185, 97, 139, 150, 158, 52, 120, 92, 171, 212, 240, 114,
                    ],
                    [
                        247, 94, 3, 11, 22, 35, 214, 55, 107, 248, 173, 117, 106, 68, 132, 90, 198,
                        150, 201, 82, 253, 56, 176, 110, 202, 94, 109, 221, 192, 143, 220, 118,
                    ],
                    131_312_497_044_459_547_696_957_731_418_737_298_458,
                ),
                _ => unreachable!(),
            };
        assert!(checked
            .records()
            .unwrap()
            .statement_words()
            .eq(statement_words.iter().copied()));
        assert_eq!(descriptor.words(), placement);
        assert_eq!(descriptor.digest(HashSuite::Sha3_256), sha3);
        assert_eq!(descriptor.digest(HashSuite::Keccak256), keccak);
        assert_eq!(draw.to_raw(), first);
    }
}

// keep: (b) a cache hit moves MULH when the preceding live MUL prefix grows
#[cfg(feature = "test-utils")]
#[test]
fn stream_rebinds_the_live_integer_prefix() {
    use crate::bitz::placement::commit_preamble;
    use crate::proof::inspect_checked;
    use crate::transcript::BinaryJoltVerifierTranscript;
    use binary_jolt_arith::{family::work::WorkScope, integer::MOpcode};

    let statement = heap_statement();
    let config = rv64im();
    let preprocessing = keyed(config, FamilyEntry::of(config), &statement);
    let work = WorkScope::new();
    let admit = |live| {
        let mut wire = Vec::new();
        ProofKind::Integer.write(&mut wire);
        wire.extend(preprocessing.descriptor_digest().unwrap().0);
        wire.extend([
            10,
            config.min_log_ram() as u8,
            2,
            6,
            4,
            0,
            0,
            0,
            live,
            0,
            0,
            0,
            7,
            1,
            0,
            0,
            0,
            1,
            0,
            0,
            0,
        ]);
        wire.extend(RAM_START_ADDRESS.to_le_bytes());
        wire.resize(wire.len().next_multiple_of(8), 0);
        inspect_checked(&wire, &preprocessing, &statement)
    };
    let inspect = |live| {
        let checked = admit(live).unwrap();
        let families = checked.families();
        let placement = families.integer_placement().unwrap();
        let rank = placement
            .window(MOpcode::MULH, 0, 0)
            .unwrap()
            .next()
            .unwrap()
            .global_start;
        assert_eq!(rank, u64::from(live));
        let mut transcript =
            commit_preamble::<_, BinaryJoltVerifierTranscript>(&checked, DEFAULT_SET_ID).unwrap();
        let draw: F128 = transcript.challenge().unwrap();
        (families.digest(HashSuite::Sha3_256), draw)
    };
    use binary_jolt_arith::family::capacity::{RecordEntries, RecordEntry, RecordType};
    let checked = admit(3).unwrap();
    let original = checked.records().unwrap().clone();
    let checked = checked.with_record_entries(original).unwrap();
    let changed = RecordEntry::new(RecordType::M(MOpcode::MUL), 3, Some(3)).unwrap();
    let other = *checked.records().unwrap().iter().nth(1).unwrap();
    assert!(checked
        .with_record_entries(RecordEntries::new([changed, other]).unwrap())
        .is_err());
    let (left, first) = inspect(3);
    let searches = work.unified_layout_searches();
    let (right, second) = inspect(4);
    assert_eq!(left, right);
    assert_ne!(first, second);
    assert!(admit(5).is_err());
    assert_eq!(searches, work.unified_layout_searches());
}

// keep: (b) an inspection before attaching M counts must not freeze an empty statement
#[test]
fn provisional_records_do_not_change_integer_headers() {
    use crate::{bitz::bigint::BigintHeader, proof::write_header};
    let config = rv64im();
    let statement = heap_statement();
    let preprocessing = keyed(config, FamilyEntry::of(config), &statement);
    let produce = |early| {
        let inputs = || {
            CheckedInputs::of_statement(
                &preprocessing,
                &statement,
                TraceExponent::literal::<10>(),
                config.min_log_ram() as u8,
                RAM_START_ADDRESS,
            )
            .unwrap()
        };
        let base = inputs();
        if early {
            assert_eq!(base.records().unwrap().iter().len(), 0);
        }
        let mut counts = BigintHeader {
            integer_counts: [0; 13],
            counts: Default::default(),
        };
        counts.integer_counts[0] = 1;
        if early {
            let explicit = inputs().with_record_entries(Default::default()).unwrap();
            let descriptor = explicit
                .families()
                .clone()
                .with_integer_counts(&counts.integer_counts)
                .unwrap();
            assert!(descriptor
                .records()
                .unwrap()
                .statement_words()
                .eq([1, 262, 1]));
        }
        let checked = base.with_integer_counts(&counts.integer_counts).unwrap();
        let mut wire = Vec::new();
        write_header(&checked, None, &counts, |_, _, bytes| {
            wire.extend_from_slice(bytes);
        })
        .unwrap();
        let words = checked
            .records()
            .unwrap()
            .statement_words()
            .collect::<Vec<_>>();
        assert_eq!(words, [1, 262, 1]);
        (wire, words)
    };
    assert_eq!(produce(true), produce(false));
}

// keep: (b) a reserved MUL block stays allocated on a cold admission and a cache hit
#[cfg(feature = "test-utils")]
#[test]
fn reserved_mul_survives_empty_and_singleton_rebinds() {
    use crate::proof::inspect_checked;
    use binary_jolt_arith::family::work::WorkScope;
    let config = rv64im();
    let statement = heap_statement();
    for first in [0u8, 1] {
        let preprocessing = keyed(config, FamilyEntry::of(config), &statement);
        let work = WorkScope::new();
        let admit = |count| {
            let mut wire = Vec::new();
            ProofKind::Integer.write(&mut wire);
            wire.extend(preprocessing.descriptor_digest().unwrap().0);
            wire.extend([10, config.min_log_ram() as u8, 1, 6]);
            wire.extend(16u32.to_le_bytes());
            wire.extend(u32::from(count).to_le_bytes());
            wire.extend(RAM_START_ADDRESS.to_le_bytes());
            wire.resize(wire.len().next_multiple_of(8), 0);
            let checked = inspect_checked(&wire, &preprocessing, &statement).unwrap();
            let prepared = checked.prepared_integer().unwrap();
            assert_eq!(prepared.shape().counts[0], u64::from(count));
            let (_, block) = prepared.layout().unwrap().m_blocks().next().unwrap();
            assert_eq!((block.log_capacity, block.records), (4, u64::from(count)));
            let fresh = PreparedInteger::new(checked.families()).unwrap();
            assert_eq!(fresh.layout(), prepared.layout());
            assert_eq!(fresh.plan(), prepared.plan());
            let placement = checked.families().integer_placement().unwrap();
            assert_eq!(placement.live(), u64::from(count));
            assert_eq!(placement.capacities()[0], 16);
            (
                prepared.plan().unwrap().committed_bits,
                checked.families().words(),
            )
        };
        let cold = admit(first);
        let searches = work.unified_layout_searches();
        assert_eq!(cold, admit(1 - first));
        assert_eq!(searches, work.unified_layout_searches());
    }
}
