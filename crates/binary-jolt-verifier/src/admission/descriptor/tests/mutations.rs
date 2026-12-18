use super::*;

// keep: (e) every layer rejects mutations of a canonical registration's resources
#[cfg(feature = "test-utils")]
#[test]
fn canonical_catalogue_rejects_field_mutations() {
    use crate::program::Program;

    for (name, row) in HashSuite::ALL
        .into_iter()
        .flat_map(|suite| rows::catalogue_for_suite(suite.id()).unwrap())
    {
        let original = row.fields();
        let mask = original.configuration.mask();
        // Overlaps in the exported domains: the benchmark extends nine fixture
        // configurations, and Union extends the mask-25 advice fixture.
        let listed = (name, mask) != ("advice-fixture", 0);
        assert_eq!(
            TEST_CONTINUATIONS.admit(&row.encode()).is_ok(),
            listed,
            "{name} {mask}"
        );
        let extended = name == "fixture" && matches!(mask, 0 | 1 | 3 | 12 | 13 | 17 | 19 | 25 | 31);
        let exact = matches!(
            name,
            "continuation-advice-benchmark" | "scoped-eth-block" | "node"
        );
        let node = name == "node";
        if matches!(name, "scoped-eth-block" | "node" | "fixture") {
            let mutations: [fn(&mut StatementCaps); 5] = [
                |caps| caps.chunk_count_max = 0,
                |caps| caps.chunk_count_max += 1,
                |caps| caps.advice_bytes_max += 1,
                |caps| caps.public_io_words_max += 1,
                |caps| caps.snapshot_bits_max += 1,
            ];
            for mutate in mutations {
                let mut invalid = original.clone();
                invalid.statement_caps = StatementCaps::MAX;
                mutate(&mut invalid.statement_caps);
                let result = DescriptorPolicy::release().admit(&invalid.encode());
                assert!(matches!(
                    result,
                    Err(AdmissionError::Descriptor(DomainError::Restriction(_)))
                ));
            }
        }
        let exercise = |preprocessing: &VerifierPreprocessing<WhirBits>| {
            let check = |fields: DescriptorFields, accepted: bool| {
                let changed = RegistrationDescriptor::from_fields_unchecked(fields.clone());
                assert_ne!(changed.digest(), row.digest(), "{name}");
                let decoded = RegistrationDescriptor::decode(&changed.encode());
                assert_eq!(decoded, RegistrationDescriptor::new(fields));
                let result = TEST_CONTINUATIONS.admit(&changed.encode());
                assert_eq!(
                    result.as_ref().ok().map(AdmittedDescriptor::descriptor),
                    accepted.then_some(&changed),
                    "{name} {mask}: {changed:?}, {result:?}"
                );
                let admission = preprocessing.admission();
                let candidate = match preprocessing.program() {
                    Program::Public(program) => {
                        VerifierPreprocessing::public(program.clone(), (), admission)
                    }
                    Program::Committed(key) => {
                        VerifierPreprocessing::committed(key.clone(), (), admission)
                    }
                };
                assert_eq!(
                    candidate.with_descriptor(changed.digest()).err(),
                    Some(DomainError::NotAdmitted),
                    "{name}"
                );
            };
            type Mask = fn(&mut SizeMasks) -> &mut u64;
            let masks: [(Mask, u32); 6] = [
                (
                    |m| &mut m.trace_bits,
                    if extended || (name, mask) == ("advice-fixture", 25) {
                        26
                    } else {
                        0
                    },
                ),
                (
                    |m| &mut m.ram_bits,
                    if extended && mask == 19 { 26 } else { 0 },
                ),
                (|m| &mut m.bytecode_bits, 0),
                (
                    |m| &mut m.image_bits,
                    if extended && mask == 19 { 22 } else { 0 },
                ),
                (|m| &mut m.static_row_bits, 0),
                (|m| &mut m.committed_row_bits, if extended { 32 } else { 0 }),
            ];
            for (field, expansion) in masks {
                for bit in 0..u64::BITS {
                    let mut changed = original.clone();
                    let before = *field(&mut changed.sizes);
                    *field(&mut changed.sizes) ^= 1 << bit;
                    let accepted = if before & (1 << bit) == 0 {
                        bit >= before.bit_width() && bit <= expansion
                    } else {
                        let trace = changed.sizes.trace_bits != original.sizes.trace_bits;
                        let committed =
                            changed.sizes.committed_row_bits != original.sizes.committed_row_bits;
                        let breaks_native_limit = !original.configuration.m()
                            && (trace && bit == 1 || committed && bit == before.ilog2());
                        listed && !(breaks_native_limit || exact && trace && bit == before.ilog2())
                    };
                    check(changed, accepted);
                }
            }
            let change = |mutate: fn(&mut DescriptorFields), accepted| {
                let mut changed = original.clone();
                mutate(&mut changed);
                check(changed, accepted);
            };
            change(|f| f.native_policy.digit_width_max -= 1, listed);
            change(|f| f.native_policy.digit_count_max -= 1, listed);
            change(|f| f.native_policy.digit_width_max += 1, false);
            change(|f| f.native_policy.digit_count_max += 1, false);
            change(|f| f.native_policy.native_sheets_max <<= 1, false);
            change(|f| f.caps.tiles -= 1, listed);
            change(|f| f.caps.expanded_coefficients -= 1, listed);
            change(|f| f.caps.pointer_read_entries -= 1, listed);
            change(|f| f.caps.tiles += 1, false);
            change(|f| f.caps.expanded_coefficients += 1, false);
            change(|f| f.caps.pointer_read_entries += 1, false);
            change(|f| f.statement_caps.chunk_count_max -= 1, listed && !node);
            change(|f| f.statement_caps.advice_bytes_max -= 1, listed);
            change(|f| f.statement_caps.public_io_words_max -= 1, listed);
            change(|f| f.statement_caps.snapshot_bits_max -= 1, listed);
            change(|f| f.statement_caps.chunk_count_max += 1, false);
            change(|f| f.statement_caps.advice_bytes_max += 1, false);
            change(|f| f.statement_caps.public_io_words_max += 1, false);
            change(|f| f.statement_caps.snapshot_bits_max += 1, false);
            change(
                |f| f.program_modes ^= 3,
                matches!(
                    name,
                    "fixture" | "benchmark" | "integer-continuation-benchmark"
                ),
            );
            change(
                |f| f.hash_suite ^= 3,
                listed && !matches!(name, "continuation-advice-benchmark" | "node"),
            );
            change(|f| f.parameter_set += 1, false);
            change(|f| f.commitment_backend += 1, false);
            change(
                |f| f.configuration = Configuration::from_mask(f.configuration.mask() ^ 1).unwrap(),
                false,
            );
            for index in 0..original.record_domains.len() {
                let mut changed = original.clone();
                let _removed = changed.record_domains.remove(index);
                check(changed, false);
                for bit in 0..u64::BITS {
                    let mut changed = original.clone();
                    let domain = &mut changed.record_domains[index];
                    domain.present_log_rows ^= 1 << bit;
                    check(changed, false);
                }
                let mutate = |edit: fn(&mut RecordDomain), accepted| {
                    let mut changed = original.clone();
                    edit(&mut changed.record_domains[index]);
                    check(changed, accepted);
                };
                mutate(
                    |d| d.allow_absent = false,
                    !exact && !row.permits_chunk_roles(),
                );
                mutate(|d| d.key_log_rows_max -= 1, false);
                mutate(|d| d.key_log_rows_max += 1, false);
                mutate(|d| d.max_real_records -= 1, !exact);
                mutate(|d| d.max_real_records += 1, false);
                mutate(|d| d.key.class_id += 1, false);
                mutate(|d| d.key.component_slot += 1, false);
            }
        };
        let preprocessing = catalogue_preprocessing(&row, None)
            .with_descriptor(row.digest())
            .unwrap();
        assert_eq!(preprocessing.integer_registration(), Ok(Some(&row)));
        exercise(&preprocessing);
    }
}

// keep: (e) rejects noncanonical and oversized descriptors
#[test]
fn canonical_decoder_rejects_malleable_and_unbounded_encodings() {
    let descriptor = rows::fixture(Configuration::RV64I.with(Addon::M), 1).unwrap();
    let bytes = descriptor.encode();
    for end in 0..bytes.len() {
        assert!(
            RegistrationDescriptor::decode(&bytes[..end]).is_err(),
            "prefix {end}"
        );
    }
    let mut trailing = bytes.clone();
    trailing.push(0);
    assert_eq!(
        RegistrationDescriptor::decode(&trailing),
        Err(DomainError::TrailingBytes)
    );
    assert_eq!(
        RegistrationDescriptor::decode(&vec![0; MAX_DESCRIPTOR_BYTES + 1]),
        Err(DomainError::DescriptorLength)
    );
    let count_offset = 21 + 6 * 8;
    // The former M, opening-policy and sumcheck references have no wire slots.
    for version in [4_u8, 5, 6, 7, 8] {
        let mut legacy = bytes.clone();
        drop(legacy.splice(
            21..21,
            [0, 0, 0, 1, version, 0, 0, 0, 0, 0, 1, 2, 0, 0, 1, 1, 0, 0],
        ));
        assert!(RegistrationDescriptor::decode(&legacy).is_err());
    }
    for (offset, value) in [
        (0, 2),
        (2, 2),
        (6, 3),
        (8, 3),
        (10, 2),
        (12, 0),
        (19, 1),
        (20, 4),
        (count_offset, 68),
        (count_offset + 4, 255),
        (count_offset + 22, 2),
    ] {
        let mut invalid = bytes.clone();
        invalid[offset] = value;
        assert!(
            RegistrationDescriptor::decode(&invalid).is_err(),
            "offset {offset}"
        );
    }
    let mut fields = descriptor.fields().clone();
    fields.record_domains.swap(0, 1);
    assert_eq!(
        RegistrationDescriptor::new(fields),
        Err(DomainError::RecordDomains)
    );
    let mut fields = descriptor.fields().clone();
    fields.record_domains[1] = fields.record_domains[0].clone();
    assert_eq!(
        RegistrationDescriptor::new(fields),
        Err(DomainError::RecordDomains)
    );
}

const RETIRED_SCOPE_ONE_COMMITTED_HEX: &str = concat!(
    "02000004000000010001000100400000000000000002000000010600010200010200000001020001",
    "020001010000feffff1f00000000e0ffffff01000000feffff0100000000fcffff0700000000fcff",
    "ff0300000000feffff3f000000001c00030000ffffff000000000017000080000000000001030100",
    "ffffff000000000017000080000000000001030200ffffff00000000001700008000000000000103",
    "0300ffffff000000000017000080000000000001030400ffffff0000000000170000800000000000",
    "01030500ffffff000000000017000080000000000001030600ffffff000000000017000080000000",
    "000001030700ffffff000000000017000080000000000001030800ffffff00000000001700008000",
    "0000000001030900ffffff000000000017000080000000000001030a00ffffff0000000000170000",
    "80000000000001030b00ffffff000000000017000080000000000001030c00ffffff000000000017",
    "000080000000000001030d00ffff07000000000012000004000000000001030e00ffff0700000000",
    "0012000004000000000001030f00ffff07000000000012000004000000000001031000ffff070000",
    "00000012000004000000000001031100ffff07000000000012000004000000000001031200ffff07",
    "000000000012000004000000000001031300ffff07000000000012000004000000000001031400ff",
    "ff07000000000012000004000000000001031500ffff070000000000120000040000000000010316",
    "00ffff0700000000001200000400000000000104000000feff1f000000001c000000100000000001",
    "050000ffffff1f000000001c000000100000000001050100ffffff1f000000001c00000010000000",
    "0001060000ffffff1f000000001c000000100000000001070000ffffff1f000000001c0000001000",
    "00000001050c01000000000000000000010000000000000000000000000000000001000000000000",
    "0000000000000000100000000000000000000000000001000080001f000010000000400000000002",
    "00000000000000080000000006000000010000000000000100001000000000000000000200000000",
    "00244c4d000000000040000000000101f1010201",
);
const RETIRED_SCOPE_ONE_COMMITTED_DIGEST_HEX: &str =
    "c4649490a590003ca621b2ba8175660ba2f75555cd3c0ca017c58a97307fd2c9";
const RETIRED_SCOPE_ONE_PUBLIC_DIGEST_HEX: &str =
    "0496fc275453ed0d0f5b75c249ba7b9e771e02a8a1068e7d7f9dc9c05d68ee05";

// keep: (e) rejects the removed scope-1 continuation byte and its retired digests at admission
#[test]
fn continuation_scope_one_is_refused() {
    let fixture = rows::fixture(Configuration::RV64I.with(Addon::M), 1).unwrap();
    let block = rows::scoped_eth_block(Configuration::ALL_ON.with(Addon::Xbigint)).unwrap();
    for row in [&fixture, &block] {
        let mut bytes = row.encode();
        *bytes.last_mut().unwrap() = 1;
        assert_eq!(
            RegistrationDescriptor::decode(&bytes),
            Err(DomainError::Unknown("continuation scope"))
        );
    }
    let committed = unhex(RETIRED_SCOPE_ONE_COMMITTED_HEX);
    let mut public = committed.clone();
    public[21] = 1;
    let caller = Admission::admit(DescriptorPolicy::experimental(), &fixture.encode()).unwrap();
    for (bytes, expected_digest) in [
        (committed, RETIRED_SCOPE_ONE_COMMITTED_DIGEST_HEX),
        (public, RETIRED_SCOPE_ONE_PUBLIC_DIGEST_HEX),
    ] {
        assert_eq!(
            RegistrationDescriptor::decode(&bytes),
            Err(DomainError::SchemaVersion)
        );
        let mut current_schema = bytes.clone();
        current_schema[..2].copy_from_slice(&SCHEMA_VERSION.to_le_bytes());
        assert_eq!(
            RegistrationDescriptor::decode(&current_schema),
            Err(DomainError::Format(FormatError::WrongEpoch {
                expected: FORMAT_EPOCH,
                received: 1024
            }))
        );
        let mut hash = Sha3_256::new();
        hash.update(b"binary-jolt/registration-descriptor/v1\0");
        hash.update((bytes.len() as u32).to_le_bytes());
        hash.update(&bytes);
        let digest = DescriptorDigest(hash.finalize().into());
        assert_eq!(digest.0.as_slice(), unhex(expected_digest));
        assert_eq!(caller.resolve_row(&digest), Err(DomainError::NotAdmitted));
    }
}

// keep: (e) rejects independently supplied foreign descriptors before parsing their bodies
#[test]
fn canonical_catalogue_cross_epoch_rejects_descriptor_before_payload() {
    let row = rows::test_fixtures().unwrap().remove(0);
    let bytes = row.encode();
    assert_eq!(RegistrationDescriptor::decode(&bytes), Ok(row.clone()));

    let foreign = FORMAT_EPOCH ^ 0x0102_0304;
    let wrong_epoch = DomainError::Format(FormatError::WrongEpoch {
        expected: FORMAT_EPOCH,
        received: foreign,
    });
    let mut prefix = bytes[..6].to_vec();
    prefix[2..6].copy_from_slice(&foreign.to_le_bytes());
    for length in [
        prefix.len(),
        128,
        MAX_DESCRIPTOR_BYTES,
        MAX_DESCRIPTOR_BYTES + 1,
    ] {
        let mut wire = prefix.clone();
        wire.resize(length, u8::MAX);
        assert_eq!(
            RegistrationDescriptor::decode(&wire),
            Err(wrong_epoch.clone())
        );
        assert_eq!(
            RegistrationDescriptor::decode(&wire),
            Err(wrong_epoch.clone())
        );
    }
    let mut oversized = bytes;
    oversized.resize(MAX_DESCRIPTOR_BYTES + 1, u8::MAX);
    assert_eq!(
        RegistrationDescriptor::decode(&oversized),
        Err(DomainError::DescriptorLength)
    );
    assert_eq!(
        RegistrationDescriptor::decode(&oversized),
        Err(DomainError::DescriptorLength)
    );
    let mut fields = row.fields().clone();
    fields.format_epoch = foreign;
    fields.record_domains.clear();
    assert_eq!(RegistrationDescriptor::new(fields), Err(wrong_epoch));
}

// keep: (c) descriptor digest changes when a bound field changes
#[test]
fn every_encoded_field_binds_the_digest() {
    let row = rows::fixture(Configuration::RV64I.with(Addon::M), 1).unwrap();
    let mut fields = row.fields().clone();
    fields.sizes.ram_bits &= !(1 << 5);
    fields.record_domains[0].present_log_rows = 3;
    fields.record_domains[0].max_real_records = 1;
    let descriptor = RegistrationDescriptor::from_fields_unchecked(fields);
    let mutations: &[fn(&mut DescriptorFields)] = &[
        |fields| {
            fields.hash_suite = match fields.hash_suite {
                SHA3_HASH_SUITE => KECCAK_HASH_SUITE,
                _ => SHA3_HASH_SUITE,
            }
        },
        |fields| {
            fields.configuration = fields.configuration.with(Addon::Zicclsm);
        },
        |fields| fields.program_modes = 3,
        |fields| fields.sizes.trace_bits &= !(1 << 7),
        |fields| fields.sizes.ram_bits &= !(1 << 6),
        |fields| fields.sizes.bytecode_bits &= !(1 << 1),
        |fields| fields.sizes.image_bits &= !(1 << 2),
        |fields| fields.sizes.static_row_bits &= !(1 << 2),
        |fields| fields.sizes.committed_row_bits &= !(1 << 1),
        |fields| fields.record_domains[0].present_log_rows = 1,
        |fields| fields.record_domains[0].key_log_rows_max -= 1,
        |fields| fields.record_domains[0].max_real_records += 1,
        |fields| fields.record_domains[0].allow_absent = false,
        |fields| fields.native_policy.digit_width_max -= 1,
        |fields| fields.native_policy.digit_count_max -= 1,
        |fields| fields.caps.tiles -= 1,
        |fields| fields.caps.expanded_coefficients -= 1,
        |fields| fields.statement_caps.chunk_count_max -= 1,
        |fields| fields.statement_caps.advice_bytes_max -= 1,
        |fields| fields.statement_caps.public_io_words_max -= 1,
        |fields| fields.statement_caps.snapshot_bits_max -= 1,
        |fields| fields.caps.pointer_read_entries -= 1,
    ];
    let mut digests = BTreeSet::from([descriptor.digest()]);
    for mutate in mutations {
        let mut fields = descriptor.fields().clone();
        mutate(&mut fields);
        assert!(digests.insert(fields.digest()));
    }
    let block = rows::scoped_eth_block(Configuration::ALL_ON.with(Addon::Xbigint)).unwrap();
    let mut fields = block.fields().clone();
    fields.continuation_scope = ContinuationScope::SingleOnly;
    assert_ne!(fields.digest(), block.digest());
    assert_eq!(
        TEST_CONTINUATIONS.admit(&fields.encode()),
        Err(AdmissionError::RouteUndefined)
    );
}

// keep: (e) rejects fixture dimensions beyond their allowed ceilings
#[test]
fn seed_rows_cover_all_m_feature_masks() {
    let production = [rows::scoped_eth_block(Configuration::ALL_ON.with(Addon::Xbigint)).unwrap()];
    let fixtures = rows::test_fixtures().unwrap();
    assert_ne!(fixtures.len(), 0);
    let mut digests = BTreeSet::new();
    for descriptor in production.iter().chain(&fixtures) {
        assert!(digests.insert(descriptor.digest()));
    }
    for descriptor in fixtures {
        let fields = descriptor.fields();
        assert!(matches!(fields.program_modes, 1 | 2));
        assert_eq!(
            fields
                .record_domains
                .iter()
                .map(|domain| domain.key)
                .collect::<Vec<_>>(),
            record_keys(fields.configuration).unwrap()
        );
        let mut invalid = fields.clone();
        invalid.sizes.trace_bits |= 1 << 31;
        assert_eq!(
            TEST_CONTINUATIONS.admit(&invalid.encode()),
            Err(AdmissionError::RouteUndefined)
        );
        let mut invalid = fields.clone();
        invalid.sizes.committed_row_bits |= 1 << 33;
        assert!(RegistrationDescriptor::new(invalid).is_err());
    }
}

// keep: (e) rejects foreign and pending descriptor digests
#[test]
#[cfg(feature = "test-utils")]
fn digest_resolution_requires_exact_row_and_never_admits_production() {
    let fixtures = rows::test_fixtures().unwrap();
    let production = [rows::scoped_eth_block(Configuration::ALL_ON.with(Addon::Xbigint)).unwrap()];
    for descriptor in &fixtures {
        assert_eq!(
            Admission::admit(TEST_CONTINUATIONS, &production[0].encode())
                .unwrap()
                .resolve_row(&descriptor.digest()),
            Err(DomainError::NotAdmitted)
        );
        let admission =
            Admission::admit(DescriptorPolicy::experimental(), &descriptor.encode()).unwrap();
        assert_eq!(admission.resolve_row(&descriptor.digest()), Ok(descriptor));
        for foreign in fixtures
            .iter()
            .chain(&production)
            .filter(|foreign| foreign.digest() != descriptor.digest())
        {
            assert_eq!(
                admission.resolve_row(&foreign.digest()),
                Err(DomainError::NotAdmitted)
            );
        }
        assert_eq!(
            admission.resolve_row(&DescriptorDigest([0; 32])),
            Err(DomainError::NotAdmitted)
        );
    }
}
