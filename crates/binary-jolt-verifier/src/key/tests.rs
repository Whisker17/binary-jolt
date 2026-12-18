use super::*;
#[cfg(feature = "test-utils")]
use crate::admission::descriptor::rows;
use crate::admission::descriptor::{envelope::REGISTERED_PREFIX_BYTES as BODY_OFFSET, DomainError};
use crate::admission::{Admission, DescriptorPolicy};
use crate::format::{FormatError, PREFIX_BYTES};
use crate::statement::tests::{EmptyWire, FixtureScheme};
use binary_jolt_arith::{Addon, FamilyKind, FAMILIES};
use binary_jolt_transcript::LANE_RATE_BYTES;
use std::io::Error as IoError;

fn fixture(configuration: Configuration) -> Admission {
    Admission::fixture::<FixtureScheme>(configuration, ProgramMode::Committed)
}

fn decode(
    configuration: Configuration,
    bytes: &[u8],
) -> Result<ProgramKey<FixtureScheme>, KeyError<IoError>> {
    let admission = fixture(configuration);
    ProgramKey::from_bytes_descriptor(&(), admission.selected_row().digest(), bytes, &admission)
}

fn fixture_key(metadata: ProgramMetadata) -> Result<ProgramKey<FixtureScheme>, KeyError<IoError>> {
    let admission = fixture(metadata.profile.configuration());
    ProgramKey::new_descriptor(
        &(),
        admission.selected_row().digest(),
        [0; 32],
        metadata,
        EmptyWire,
        &admission,
    )
}

fn metadata() -> ProgramMetadata {
    ProgramMetadata {
        pad_index: None,
        profile: StaticProfile::RV64I,
        pc_base: 16,
        entry_pc: 16,
        geometry: StaticGeometry::new(1, 2).unwrap(),
        extent: 1,
        lowest_address: 0,
        image_start: 2,
        families: Vec::new(),
    }
}

fn configured_metadata(
    configuration: Configuration,
    bytecode_bits: usize,
    image_bits: usize,
) -> ProgramMetadata {
    ProgramMetadata {
        profile: StaticProfile::new(configuration),
        geometry: StaticGeometry::configured(configuration, bytecode_bits, image_bits).unwrap(),
        families: FamilyEntry::of(configuration),
        ..metadata()
    }
}

// keep: (e) no profile admits either reserved family in its program key.
#[test]
fn kinds_7_and_8_are_declared_but_not_admitted() {
    for (kind, code) in [(FamilyKind::Rmw, 7), (FamilyKind::Trap, 8)] {
        assert_eq!(FamilyKind::from_code(code), Some(kind));
        assert!(FAMILIES
            .iter()
            .any(|spec| spec.kind == kind && spec.addon.is_none()));
    }
    for mask in 0..64 {
        let configuration = Configuration::from_mask(mask).unwrap();
        let admitted = configured_metadata(configuration, 1, 2);
        admitted.validate().unwrap();
        for kind in [7, 8] {
            assert!(
                !configuration.families().any(|code| code == kind),
                "mask {mask}"
            );
            let mut key = admitted.clone();
            let index = key.families.partition_point(|entry| entry.kind < kind);
            key.families.insert(
                index,
                FamilyEntry {
                    kind,
                    n_max: MAX_FAMILY_EXPONENT,
                },
            );
            assert!(
                matches!(key.validate(), Err(KeyError::Families)),
                "mask {mask}, kind {kind}"
            );
        }
    }
}

#[cfg(feature = "test-utils")]
#[test]
fn production_integer_key_routes_return_typed_pending_before_metadata_or_static_payload() {
    let mut checked = 0;
    for configuration in Configuration::ALL
        .into_iter()
        .filter(|configuration| configuration.m())
    {
        let metadata = configured_metadata(configuration, 1, 2);
        let requested = DescriptorDigest([0xff; 32]);
        let mut bytes = Vec::new();
        KeyKind::Registered.write(&mut bytes);
        bytes.extend(requested.0);
        let fixture = rows::fixture(configuration, 2).unwrap();
        let native = rows::fixture(Configuration::RV64I.with(Addon::Xgf128), 2).unwrap();
        for admission in [
            Admission::admit(DescriptorPolicy::release(), &fixture.encode()).unwrap(),
            Admission::admit(DescriptorPolicy::experimental(), &fixture.encode()).unwrap(),
            Admission::admit(DescriptorPolicy::experimental(), &native.encode()).unwrap(),
        ] {
            assert!(matches!(
                ProgramKey::<FixtureScheme>::check_descriptor_context(
                    requested, &metadata, &admission
                ),
                Err(KeyError::Descriptor(DomainError::NotAdmitted))
            ));
            assert!(matches!(
                ProgramKey::<FixtureScheme>::new_descriptor(
                    &(),
                    requested,
                    [7; 32],
                    metadata.clone(),
                    EmptyWire,
                    &admission,
                ),
                Err(KeyError::Descriptor(DomainError::NotAdmitted))
            ));
            assert!(matches!(
                ProgramKey::<FixtureScheme>::from_bytes_descriptor(
                    &(),
                    requested,
                    &bytes,
                    &admission
                ),
                Err(KeyError::Descriptor(DomainError::NotAdmitted))
            ));
            let mut retired = bytes.clone();
            retired[PREFIX_BYTES - 1] = 1;
            assert!(matches!(
                ProgramKey::<FixtureScheme>::from_bytes_descriptor(
                    &(),
                    requested,
                    &retired,
                    &admission
                ),
                Err(KeyError::Format(FormatError::UnknownKind(1)))
            ));
        }
        checked += 1;
    }
    assert_eq!(checked, 16);
}

// keep: (e) unknown and retired key kinds are refused before descriptor admission
#[test]
fn unknown_key_kind_is_rejected() {
    for id in 0..=u8::MAX {
        let mut header = b"BJKY".to_vec();
        header.extend(FORMAT_EPOCH.to_le_bytes());
        header.push(id);
        let kind = KeyKind::inspect(&header).map(|(kind, _)| kind);
        match id {
            2 => assert_eq!(kind, Ok(KeyKind::Registered)),
            _ => assert_eq!(kind, Err(FormatError::UnknownKind(id))),
        }
    }
    let mut unknown = b"BJKY".to_vec();
    unknown.extend(FORMAT_EPOCH.to_le_bytes());
    unknown.push(3);
    unknown.extend([0x6a; 32]);
    unknown.extend([7; 32]);
    for word in [9_u64, 16, 1, 1, 0, 2, 2, 16] {
        unknown.extend(word.to_le_bytes());
    }
    unknown.extend([1, 1, 0, 32]);
    let configuration = Configuration::RV64I.with(Addon::Xgf128);
    assert!(matches!(
        ProgramKey::<FixtureScheme>::from_bytes_descriptor(
            &(),
            DescriptorDigest([0x6a; 32]),
            &unknown,
            &fixture(configuration),
        ),
        Err(KeyError::Format(FormatError::UnknownKind(3)))
    ));
}

#[test]
fn key_decoders_report_truncated_current_headers() {
    let mut header = Vec::new();
    KeyKind::Registered.write(&mut header);
    header.extend([0; 32]);
    let read = |bytes: &[u8]| decode(Configuration::RV64I, bytes);
    for length in 0..header.len() {
        assert!(matches!(
            read(&header[..length]),
            Err(KeyError::Format(FormatError::Truncated))
        ));
    }
    assert!(matches!(
        read(&[6; 33]),
        Err(KeyError::Format(FormatError::WrongMagic))
    ));
    assert!(matches!(
        read(include_bytes!("../../tests/fixtures/pre-epoch-key.bin")),
        Err(KeyError::Format(FormatError::WrongMagic))
    ));
}

// keep: (e) every public key reader rejects a foreign epoch before static replay
#[test]
fn cross_epoch_key_readers_reject_before_metadata() {
    let mut header = Vec::new();
    KeyKind::Registered.write(&mut header);
    header[4..8].copy_from_slice(&0x0102_0304_u32.to_le_bytes());
    header.extend([0xff; 32]);
    let result = decode(Configuration::RV64I, &header);
    assert!(matches!(
        result,
        Err(KeyError::Format(FormatError::WrongEpoch {
            expected: FORMAT_EPOCH,
            received: 0x0102_0304
        }))
    ));
}

#[test]
fn pad_keys_admit_only_supported_expansion_configurations() {
    let gf = Configuration::RV64I.with(Addon::Xgf128);
    let with_expansion = [
        gf,
        gf.with(Addon::M),
        gf.with(Addon::Zicclsm),
        gf.with(Addon::M).with(Addon::Zicclsm),
        gf.with(Addon::M).with(Addon::Zbc),
        gf.with(Addon::M).with(Addon::Zbc).with(Addon::Zicclsm),
    ];
    // A v2 Zicclsm key has no expansion rows of its own (no capture ROM).
    let m_zbc = Configuration::RV64I.with(Addon::M).with(Addon::Zbc);
    let keccak = [
        Configuration::RV64I,
        Configuration::RV64I.with(Addon::M),
        m_zbc,
        Configuration::RV64I.with(Addon::Zicclsm),
        Configuration::RV64I.with(Addon::M).with(Addon::Zicclsm),
        m_zbc.with(Addon::Zicclsm),
    ]
    .into_iter()
    .chain(with_expansion)
    .map(|configuration| configuration.with(Addon::Xkeccak));
    let admitted = with_expansion.into_iter().chain(keccak).collect::<Vec<_>>();
    for configuration in Configuration::ALL {
        let metadata = ProgramMetadata {
            profile: StaticProfile::new(configuration),
            geometry: StaticGeometry::configured(configuration, 11, 2).unwrap(),
            families: FamilyEntry::of(configuration),
            pad_index: Some(1),
            ..metadata()
        };
        let validation = metadata.validate();
        if admitted.contains(&configuration) {
            validation.unwrap();
        } else {
            assert_eq!(validation, Err(KeyError::PadPredecessor), "{configuration}");
        }
        let admission =
            Admission::chunk_fixture::<FixtureScheme>(configuration, ProgramMode::Committed);
        let digest = admission.selected_row().digest();
        let key = ProgramKey::<FixtureScheme>::new_descriptor(
            &(),
            digest,
            [0; 32],
            metadata,
            EmptyWire,
            &admission,
        );
        let list = configuration
            .families()
            .map(|kind| (kind, 32))
            .collect::<Vec<_>>();
        let mut bytes = configured_bytes(&admission, 11, &list);
        bytes.extend(b"binary-jolt/key-continuation/v1\0");
        bytes.extend(1_u64.to_le_bytes());
        let decoded =
            ProgramKey::<FixtureScheme>::from_bytes_descriptor(&(), digest, &bytes, &admission);
        if admitted.contains(&configuration) {
            let key = key.unwrap();
            assert_eq!(key.to_bytes(), bytes);
            let decoded = decoded.unwrap();
            assert_eq!(decoded.to_bytes(), bytes);
            assert_eq!(decoded.digest(), key.digest());
        } else {
            assert!(
                matches!(key, Err(KeyError::PadPredecessor)),
                "{configuration}"
            );
            assert!(
                matches!(decoded, Err(KeyError::PadPredecessor)),
                "{configuration}"
            );
        }
    }
}

#[test]
fn pad_extension_identity_vectors_and_decode_failures() {
    use crate::whir::{wire::WhirCommitment, WhirBits};
    let configuration = Configuration::RV64I
        .with(Addon::Xgf128)
        .with(Addon::Zicclsm);
    let mut metadata = configured_metadata(configuration, 11, 2);
    let root = WhirCommitment {
        parameters: Default::default(),
        root: [19; 32],
        samples: vec![],
    };
    let admission = Admission::chunk_fixture::<WhirBits>(configuration, ProgramMode::Committed);
    let digest = admission.selected_row().digest();
    let plain = ProgramKey::<WhirBits>::new_descriptor(
        &(),
        digest,
        [7; 32],
        metadata.clone(),
        root.clone(),
        &admission,
    )
    .unwrap();
    metadata.pad_index = Some(1);
    let padded =
        ProgramKey::<WhirBits>::new_descriptor(&(), digest, [7; 32], metadata, root, &admission)
            .unwrap();
    // Independent wire vector: eight LE words, the family list GfMultiply 1,
    // StraddleLoad 9 and StraddleStore 10 at n_max 32, root, then the literal
    // extension. The static payload is identical in both.
    let mut bytes = Vec::new();
    KeyKind::Registered.write(&mut bytes);
    bytes.extend(digest.0);
    bytes.extend([7; 32]);
    for word in [11_u64, 16, 11, 1, 0, 2, 2, 16] {
        bytes.extend(word.to_le_bytes());
    }
    bytes.extend([3, 1, 0, 32, 9, 0, 32, 10, 0, 32]);
    bytes.extend([19; 32]);
    let extension = b"binary-jolt/key-continuation/v1\0\x01\0\0\0\0\0\0\0";
    assert_eq!(plain.to_bytes(), bytes);
    sha3_fixtures::check_pad_extension(plain.digest(), padded.digest());
    assert_ne!(plain.digest(), padded.digest());
    bytes.extend(extension);
    assert_eq!(padded.to_bytes(), bytes);
    let decoded =
        ProgramKey::<WhirBits>::from_bytes_descriptor(&(), digest, &bytes, &admission).unwrap();
    assert_eq!(decoded.to_bytes(), bytes);
    assert_eq!(decoded.digest(), padded.digest());
    for missing in 1..40 {
        assert!(
            matches!(
                ProgramKey::<WhirBits>::from_bytes_descriptor(
                    &(),
                    digest,
                    &bytes[..bytes.len() - missing],
                    &admission,
                ),
                Err(KeyError::StaticKeyLength)
            ),
            "truncated by {missing}"
        );
    }
    bytes.extend(extension);
    assert!(matches!(
        ProgramKey::<WhirBits>::from_bytes_descriptor(&(), digest, &bytes, &admission),
        Err(KeyError::StaticKeyLength)
    ));
}

#[test]
fn a_family_entry_admits_empty_and_exponents_up_to_one_past_n_max() {
    for n_max in [0, 1, 18, MAX_FAMILY_EXPONENT] {
        for kind in [1, 4] {
            let entry = FamilyEntry { kind, n_max };
            let admitted: Vec<u8> = (0..=u8::MAX).filter(|&e| entry.admits(e)).collect();
            assert_eq!(
                admitted,
                (0..=n_max + 1).collect::<Vec<_>>(),
                "kind {kind} n_max {n_max}"
            );
            assert!(!entry.admits(n_max + 2));
        }
    }
    let keccak = FamilyEntry { kind: 2, n_max: 10 };
    assert!(keccak.admits(0));
    assert!(!keccak.admits(9));
    assert!(keccak.admits(10));

    for kind in [3, 6] {
        let class_counted = FamilyEntry { kind, n_max: 10 };
        assert!(class_counted.admits(0));
        assert!(!class_counted.admits(1));
    }

    let wide = FamilyEntry {
        kind: 1,
        n_max: u8::MAX,
    };
    assert!(wide.admits(u8::MAX));
}

#[test]
fn native_static_key_is_root_only_and_binds_the_new_domains() {
    use crate::whir::{wire::WhirCommitment, WhirBits};
    let admission = Admission::fixture::<WhirBits>(Configuration::RV64I, ProgramMode::Committed);
    let digest = admission.selected_row().digest();
    let key = ProgramKey::<WhirBits>::new_descriptor(
        &(),
        digest,
        [7; 32],
        metadata(),
        WhirCommitment {
            parameters: Default::default(),
            root: [19; 32],
            samples: vec![],
        },
        &admission,
    )
    .unwrap();
    let bytes = key.to_bytes();
    assert_eq!(bytes.len(), BODY_OFFSET + 96 + 32);
    let decoded =
        ProgramKey::<WhirBits>::from_bytes_descriptor(&(), digest, &bytes, &admission).unwrap();
    assert_eq!(decoded.to_bytes(), bytes);
    assert_eq!(decoded.digest(), key.digest());
    assert_eq!(decoded.static_state().sample_point(), []);
    for extra in [16, 24, 32 * 24] {
        let mut legacy = bytes.clone();
        legacy.extend(std::iter::repeat_n(0, extra));
        assert!(matches!(
            ProgramKey::<WhirBits>::from_bytes_descriptor(&(), digest, &legacy, &admission),
            Err(KeyError::StaticKeyLength)
        ));
    }
    let mut hash = SuiteHasher::new(HashSuite::Sha3_256);
    hash.update(b"binary-jolt/static-key-digest/registration-descriptor/v1");
    hash.update(FORMAT_EPOCH.to_le_bytes());
    hash.update([ENVELOPE_VERSION]);
    hash.update(&bytes[PREFIX_BYTES..]);
    assert_eq!(*key.digest(), hash.finalize());
    sha3_fixtures::check_static_key(key.digest());
    // Static construction is checked against the exact session/instance vectors
    // in transcript::session::tests; key replay must remain commit-only.
    let transcript: BinaryJoltVerifierTranscript<'static> =
        static_transcript_descriptor(digest, &[7; 32], &metadata(), &admission).unwrap();
    let state = binary_jolt_transcript::inspect_verifier_lane(&transcript);
    assert_eq!(state.squeeze_pos, LANE_RATE_BYTES);
    assert_eq!(state.absorb_pos, 32 + 8 + 32 + 8 * 8 + 32 - LANE_RATE_BYTES);
}

#[test]
fn decoding_checks_every_metadata_boundary_before_static_payload() {
    let bytes = fixture_key(metadata()).unwrap().to_bytes();
    for length in BODY_OFFSET..BODY_OFFSET + 96 {
        assert!(matches!(
            decode(Configuration::RV64I, &bytes[..length]),
            Err(KeyError::HeaderLength)
        ));
    }
    let malformed = |offset: usize, word: u64| {
        let mut bytes = bytes.clone();
        bytes[BODY_OFFSET + offset..BODY_OFFSET + offset + 8].copy_from_slice(&word.to_le_bytes());
        // A bad payload must not hide an earlier metadata error.
        bytes.push(1);
        bytes
    };
    for profile in [0, 2, u64::MAX] {
        assert!(matches!(
            decode(Configuration::RV64I, &malformed(32, profile)),
            Err(KeyError::Profile)
        ));
    }
    for b in [0, 25, u64::MAX] {
        assert!(matches!(
            decode(Configuration::RV64I, &malformed(48, b)),
            Err(KeyError::BytecodeDimension)
        ));
    }
    for m in [1, 27, u64::MAX] {
        assert!(matches!(
            decode(Configuration::RV64I, &malformed(80, m)),
            Err(KeyError::ImageDimension)
        ));
    }
    assert!(matches!(
        decode(Configuration::RV64I, &malformed(40, 17)),
        Err(KeyError::PcAlignment)
    ));
    assert!(matches!(
        decode(Configuration::RV64I, &malformed(56, 3)),
        Err(KeyError::Extent)
    ));
    assert!(matches!(
        decode(Configuration::RV64I, &malformed(40, u64::MAX - 3)),
        Err(KeyError::BaseOverflow)
    ));
    let mut trailing = bytes.clone();
    trailing.push(0);
    assert!(matches!(
        decode(Configuration::RV64I, &trailing),
        Err(KeyError::StaticKeyLength)
    ));
    let boundary = fixture_key(ProgramMetadata {
        pc_base: u64::MAX - 7,
        extent: 2,
        ..metadata()
    })
    .unwrap();
    assert!(decode(Configuration::RV64I, &boundary.to_bytes()).is_ok());
}

fn integer_metadata_boundaries(configuration: Configuration) {
    let metadata = configured_metadata(configuration, 4, 2);
    metadata.validate().unwrap();
    for bits in [0_u64, 25, u64::MAX] {
        assert_eq!(
            StaticGeometry::configured(
                configuration,
                usize::try_from(bits).unwrap_or(usize::MAX),
                2
            ),
            Err(KeyError::BytecodeDimension)
        );
    }
    for bits in [1_u64, 27, u64::MAX] {
        assert_eq!(
            StaticGeometry::configured(
                configuration,
                4,
                usize::try_from(bits).unwrap_or(usize::MAX)
            ),
            Err(KeyError::ImageDimension)
        );
    }
    for (pc_base, extent, expected) in [
        (17, 1, Err(KeyError::PcAlignment)),
        (16, 17, Err(KeyError::Extent)),
        (u64::MAX - 59, 1, Err(KeyError::BaseOverflow)),
        (u64::MAX - 63, 1, Ok(())),
    ] {
        let mut boundary = metadata.clone();
        boundary.pc_base = pc_base;
        boundary.extent = extent;
        assert_eq!(boundary.validate(), expected);
    }
}

#[test]
fn configured_decoding_checks_every_metadata_boundary_before_static_payload() {
    use binary_jolt_arith::Addon;
    let base = Configuration::RV64I;
    for (configuration, kinds) in [
        (base.with(Addon::M), &[3u16][..]),
        (base.with(Addon::Zicclsm), &[9, 10][..]),
        (base.with(Addon::Zbc), &[4][..]),
        (base.with(Addon::Xgf128), &[1][..]),
        (base.with(Addon::Zbc).with(Addon::Xgf128), &[1, 4][..]),
    ] {
        let list: Vec<_> = kinds.iter().map(|&kind| (kind, 32)).collect();
        let bytes = configured_bytes(&fixture(configuration), 4, &list);
        if configuration.m() {
            integer_metadata_boundaries(configuration);
        }
        assert_eq!(read(configuration, &bytes), Ok(()), "{configuration}");
        for length in BODY_OFFSET..BODY_OFFSET + 96 {
            assert_eq!(
                read(configuration, &bytes[..length]),
                failure(KeyError::HeaderLength),
                "{configuration} {length}"
            );
        }
        let malformed = |offset: usize, word: u64| {
            let mut bytes = bytes.clone();
            bytes[BODY_OFFSET + offset..BODY_OFFSET + offset + 8]
                .copy_from_slice(&word.to_le_bytes());
            // A bad payload must not hide an earlier metadata error.
            bytes.push(1);
            bytes
        };
        for (offset, words, expected) in [
            (48, &[0, 25, u64::MAX][..], KeyError::BytecodeDimension),
            (80, &[1, 27, u64::MAX][..], KeyError::ImageDimension),
            (40, &[17][..], KeyError::PcAlignment),
            (88, &[17][..], KeyError::PcAlignment),
            (56, &[17][..], KeyError::Extent),
            (40, &[u64::MAX - 59][..], KeyError::BaseOverflow),
        ] {
            let expected = failure(expected);
            for &word in words {
                assert_eq!(
                    read(configuration, &malformed(offset, word)),
                    expected.clone(),
                    "{configuration} offset {offset} word {word}"
                );
            }
        }
        // `pc_base + 4·2^b = 2^64` at b = 4 is admitted.
        let mut boundary = bytes.clone();
        boundary[BODY_OFFSET + 40..BODY_OFFSET + 48]
            .copy_from_slice(&(u64::MAX - 63).to_le_bytes());
        assert_eq!(read(configuration, &boundary), Ok(()), "{configuration}");
        let mut trailing = bytes;
        trailing.push(0);
        assert_eq!(
            read(configuration, &trailing),
            failure(KeyError::StaticKeyLength),
            "{configuration}"
        );
    }
}

/// Hand-assembled key bytes: a zero program digest, the eight words with
/// `pc_base = 16`, `extent = 1`, `L = 0`, `image_start = 2`, `m = 2`, `entry_pc = 16`, then
/// the count byte and three bytes per listed `(kind, n_max)`.
fn configured_bytes(admission: &Admission, b: u64, list: &[(u16, u8)]) -> Vec<u8> {
    let row = admission.selected_row();
    let mut bytes = Vec::new();
    KeyKind::Registered.write(&mut bytes);
    bytes.extend(row.digest().0);
    bytes.extend([0; 32]);
    for word in [
        1 + u64::from(row.fields().configuration.mask()),
        16,
        b,
        1,
        0,
        2,
        2,
        16,
    ] {
        bytes.extend(word.to_le_bytes());
    }
    bytes.push(list.len() as u8);
    for &(kind, n_max) in list {
        bytes.extend(kind.to_le_bytes());
        bytes.push(n_max);
    }
    bytes
}

/// Decodes with the fixture scheme, naming a failure by its variant; every
/// expected failure precedes the scheme's own errors.
fn read(configuration: Configuration, bytes: &[u8]) -> Result<(), String> {
    decode(configuration, bytes)
        .map(|_| ())
        .map_err(|error| format!("{error:?}"))
}
fn failure(error: KeyError) -> Result<(), String> {
    Err(format!("{error:?}"))
}

#[test]
fn configured_keys_check_profile_dimension_and_family_list() {
    use binary_jolt_arith::Addon;
    let zbc = Configuration::RV64I.with(Addon::Zbc);
    let zbc_xgf128 = zbc.with(Addon::Xgf128);
    let zicclsm = Configuration::RV64I.with(Addon::Zicclsm);
    let pair = [(1, 32), (4, 32)];
    // The profile word is 1 + mask: 13 for rv64i_zbc_xgf128 and 3 for
    // rv64i_zicclsm, whose family list is StraddleLoad 9 and StraddleStore 10.
    let bytes = configured_bytes(&fixture(zbc_xgf128), 4, &pair);
    assert_eq!(
        bytes[BODY_OFFSET + 32..BODY_OFFSET + 40],
        13u64.to_le_bytes()
    );
    assert_eq!(bytes[BODY_OFFSET + 96..], [2, 1, 0, 32, 4, 0, 32]);
    let key = decode(zbc_xgf128, &bytes).unwrap();
    assert_eq!(key.to_bytes(), bytes);
    assert_eq!(key.metadata().profile, StaticProfile::new(zbc_xgf128));
    assert_eq!(
        key.metadata().families,
        pair.map(|(kind, n_max)| FamilyEntry { kind, n_max })
    );
    let straddles = configured_bytes(&fixture(zicclsm), 4, &[(9, 32), (10, 32)]);
    assert_eq!(
        (straddles[BODY_OFFSET + 32], &straddles[BODY_OFFSET + 96..]),
        (3, &[2, 9, 0, 32, 10, 0, 32][..])
    );
    let other = decode(zicclsm, &straddles).unwrap();
    assert_eq!(other.to_bytes(), straddles);
    assert_ne!(other.digest(), key.digest());
    for word in [1, 3, 12, 14, 33] {
        let mut wrong = bytes.clone();
        wrong[BODY_OFFSET + 32..BODY_OFFSET + 40].copy_from_slice(&u64::to_le_bytes(word));
        assert_eq!(
            read(zbc_xgf128, &wrong),
            failure(KeyError::Profile),
            "{word}"
        );
    }
    let rv64i = fixture_key(metadata()).unwrap().to_bytes();
    assert_eq!(
        read(zbc, &rv64i),
        failure(KeyError::Descriptor(DomainError::Context(
            "key registration"
        )))
    );
    assert_eq!(
        read(Configuration::RV64I.with(Addon::M), &rv64i),
        failure(KeyError::Descriptor(DomainError::Context(
            "key registration"
        )))
    );
    // The static schedule's extra row variable caps b at 24.
    let mut fields = fixture(zbc).selected_row().fields().clone();
    fields.sizes.bytecode_bits |= 1 << 24;
    let wide = RegistrationDescriptor::new(fields).unwrap();
    let admission = Admission::admit(DescriptorPolicy::experimental(), &wide.encode()).unwrap();
    let wide_key = configured_bytes(&admission, 24, &[(4, 32)]);
    let decoded = ProgramKey::<FixtureScheme>::from_bytes_descriptor(
        &(),
        wide.digest(),
        &wide_key,
        &admission,
    )
    .unwrap();
    assert_eq!(decoded.to_bytes(), wide_key);
    assert_eq!(
        read(zbc, &configured_bytes(&fixture(zbc), 25, &[(4, 32)])),
        failure(KeyError::BytecodeDimension)
    );
    // Every strict prefix that ends inside the list, count byte included.
    for length in BODY_OFFSET + 96..bytes.len() {
        assert_eq!(
            read(zbc_xgf128, &bytes[..length]),
            failure(KeyError::HeaderLength)
        );
    }
    let mut trailing = bytes.clone();
    trailing.push(0);
    assert_eq!(
        read(zbc_xgf128, &trailing),
        failure(KeyError::StaticKeyLength)
    );
    let all_m = Configuration::RV64I.with(Addon::M).with(Addon::Zbc);
    for (configuration, list) in [
        (all_m, &[(3, 32), (3, 32), (4, 32), (5, 32)][..]),
        (all_m, &[(4, 32), (3, 32), (5, 32)][..]),
        (all_m, &[(0, 32), (3, 32), (4, 32), (5, 32)][..]),
        (all_m, &[(3, 32), (4, 32), (5, 32), (6, 32)][..]),
        (all_m, &[(3, 32), (4, 33)][..]),
        (all_m, &[(5, 32), (4, 32)][..]),
        (zbc_xgf128, &[(1, 32)][..]),
        (zbc_xgf128, &[(4, 32)][..]),
        (zbc_xgf128, &[(1, 32), (4, 32), (5, 32)][..]),
        (zbc_xgf128, &[][..]),
        (zicclsm, &[][..]),
        (zicclsm, &[(9, 32)][..]),
    ] {
        let bytes = configured_bytes(&fixture(configuration), 4, list);
        let result = read(configuration, &bytes);
        assert_eq!(
            result,
            failure(KeyError::Families),
            "{configuration} {list:?}"
        );
    }
    let list = [(3, 32), (4, 0)];
    let bytes = configured_bytes(&fixture(all_m), 4, &list);
    let (families, rest) = read_families(&bytes[BODY_OFFSET + 96..], all_m).unwrap();
    assert_eq!(rest, [] as [u8; 0]);
    let mut metadata = configured_metadata(all_m, 4, 2);
    metadata.families = families;
    metadata.validate().unwrap();
}

#[test]
fn pad_geometry_reserves_no_block_for_port_calls() {
    let bigint = Configuration::RV64I.with(Addon::Xbigint);
    for configuration in [bigint, bigint.with(Addon::Xkeccak)] {
        let mut metadata = configured_metadata(configuration, 11, 2);
        metadata.extent = 2;
        metadata.pad_index = Some(2);
        metadata.validate().unwrap();
        metadata.pad_index = Some(3);
        assert_eq!(metadata.validate(), Err(KeyError::PadPredecessor));
    }
}

#[test]
fn pad_geometry_puts_the_pad_at_extent() {
    let gf = Configuration::RV64I.with(Addon::Xgf128);
    for configuration in [
        gf,
        gf.with(Addon::M),
        gf.with(Addon::Zicclsm),
        gf.with(Addon::M).with(Addon::Zicclsm),
    ] {
        let mut metadata = metadata();
        metadata.profile = StaticProfile::new(configuration);
        metadata.families = FamilyEntry::of(configuration);
        metadata.geometry = StaticGeometry::configured(configuration, 11, 2).unwrap();
        metadata.extent = 2;
        metadata.pad_index = Some(2);
        metadata.validate().unwrap();
        for index in [0, 1, 3, 4, 5, u64::MAX] {
            metadata.pad_index = Some(index);
            assert!(matches!(metadata.validate(), Err(KeyError::PadPredecessor)));
        }
        metadata.extent = 2047;
        metadata.pad_index = Some(2047);
        metadata.validate().unwrap();
        metadata.extent = 2048;
        metadata.pad_index = Some(2048);
        assert!(matches!(metadata.validate(), Err(KeyError::PadPredecessor)));
        metadata.extent = 2;
        metadata.pad_index = Some(2);
        metadata.pc_base = u64::MAX - 3;
        assert!(matches!(metadata.validate(), Err(KeyError::PadPredecessor)));
    }
}

mod sha3_fixtures {
    fn decode(hex: &str) -> [u8; 32] {
        std::array::from_fn(|i| u8::from_str_radix(hex.get(2 * i..2 * i + 2).unwrap(), 16).unwrap())
    }

    // Python SHA3-256 with the committed rv64i_zicclsm_xgf128 chunk fixture digest.
    pub(super) fn check_pad_extension(plain: &[u8; 32], padded: &[u8; 32]) {
        assert_eq!(
            *plain,
            decode("36337101e3109afeef3742656309ed7bd7336f780af992fd0935f9f47410a9bc")
        );
        assert_eq!(
            *padded,
            decode("a6283fc9e35f1b038fa3375088387adf27adcd1394cf802b7eee064df29c5d53")
        );
    }

    // Python SHA3-256 with the committed RV64I fixture digest.
    pub(super) fn check_static_key(digest: &[u8; 32]) {
        assert_eq!(
            *digest,
            decode("a153238308e12e55d5b9bc013f7432b84499e7930bd2f6ee92f5aa6d0b3563ac")
        );
    }
}
