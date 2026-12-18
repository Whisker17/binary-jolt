#[cfg(feature = "test-utils")]
use super::derive_from_bytecode_descriptor;
use super::{derive_program_key, ProgramKeyError, ProgramSource, ProverStatic, StaticBytecode};
use crate::commitment::transparent::TransparentBits;
#[cfg(feature = "test-utils")]
use crate::prover::ProverPreprocessing;
use binary_jolt_arith::{Addon, Bytecode, Configuration, Layout, LayoutError};
use binary_jolt_isa::decode_instruction;
use binary_jolt_kernels::residency::CpuResidency;
use binary_jolt_verifier::admission::descriptor::envelope::REGISTERED_PREFIX_BYTES;
#[cfg(feature = "test-utils")]
use binary_jolt_verifier::admission::descriptor::rows;
use binary_jolt_verifier::admission::descriptor::DomainError;
use binary_jolt_verifier::admission::Admission;
use binary_jolt_verifier::admission::DescriptorPolicy;
use binary_jolt_verifier::key::{KeyError, ProgramKey};
use binary_jolt_verifier::program::ProgramMode;
use binary_jolt_verifier::program::{describe, ProgramError};
use binary_jolt_verifier::whir::{error::WhirError, WhirBits};
use common::constants::RAM_START_ADDRESS;
use jolt_riscv::SourceInstruction;
#[cfg(feature = "test-utils")]
use std::sync::Arc;

fn instructions(words: &[u32], pc: u64, configuration: Configuration) -> Vec<SourceInstruction> {
    words
        .iter()
        .enumerate()
        .map(|(index, word)| {
            decode_instruction(
                *word,
                pc + 4 * index as u64,
                false,
                &configuration.source_profile(),
            )
            .unwrap()
        })
        .collect()
}
#[cfg(not(target_os = "zkvm"))]
const PORT_CALL_WORDS: [u32; 14] = [
    0xc200_000b,
    0xc200_100b,
    0xc200_200b,
    0xc200_300b,
    0xc400_000b,
    0xc400_100b,
    0xc400_200b,
    0xc400_300b,
    0xc400_400b,
    0xc400_500b,
    0xc400_600b,
    0xc400_700b,
    0xc600_000b,
    0xc600_100b,
];

// keep: (d) literal port-call words keep their registered row encoding
#[cfg(all(feature = "test-utils", not(target_os = "zkvm")))]
#[test]
fn port_call_words_keep_registered_rows() {
    use binary_jolt_arith::{BytecodeRow, MemoryCall, Variant};

    let configuration = Configuration::RV64I
        .with(Addon::Xkeccak)
        .with(Addon::Xbigint);
    let source = instructions(&PORT_CALL_WORDS, RAM_START_ADDRESS, configuration);
    let layout = Layout::new_with_configuration(8, 6, 0, configuration).unwrap();
    let code = Bytecode::preprocess(&source, &layout).unwrap();
    let (calls, padding) = code.rows().split_at(PORT_CALL_WORDS.len());
    for (index, (&word, row)) in PORT_CALL_WORDS.iter().zip(calls).enumerate() {
        let pc = RAM_START_ADDRESS + 4 * index as u64;
        let immediate = if index < 4 {
            512 + index
        } else {
            768 + index - 4
        };
        let call = row.call.unwrap();
        let decoded_word = match call {
            MemoryCall::Keccak(flavour) => flavour.word(),
            MemoryCall::Bigint(flavour) => flavour.word(),
        };
        assert_eq!(decoded_word, word);
        assert_eq!(
            *row,
            BytecodeRow {
                variant: Some(Variant::ADVICE),
                call: Some(call),
                rs1: 10,
                rs2: 11,
                rd: 12,
                pc,
                imm: immediate as u64,
                fall_through_pc: pc + 4,
                pc_plus_imm: pc,
                ..BytecodeRow::default()
            }
        );
    }
    assert!(padding.iter().all(|row| *row == BytecodeRow::default()));
}

pub(crate) fn counting_loop() -> (Vec<SourceInstruction>, Vec<(u64, u64)>, Layout) {
    let words = [
        0x0000_0117,
        0xff81_0113,
        0x0000_0093,
        0x0030_0193,
        0x0010_8093,
        0xfe30_cee3,
        0x0010_0213,
        0x0041_3023,
        0x0000_006f,
    ];
    let instructions = instructions(&words, RAM_START_ADDRESS, Configuration::RV64I);
    let image = words
        .chunks(2)
        .enumerate()
        .map(|(index, pair)| {
            (
                4 + index as u64,
                u64::from(pair[0]) | (u64::from(pair.get(1).copied().unwrap_or(0)) << 32),
            )
        })
        .collect();
    (
        instructions,
        image,
        Layout::new(4, 5, RAM_START_ADDRESS - 32).unwrap(),
    )
}

#[test]
fn configured_static_bytecode_offers_its_own_view_to_a_device() {
    let instructions = instructions(&[0x0020_81b3], 0, Configuration::RV64I);
    let native = Layout::new_with_configuration(11, 6, 0, Configuration::RV64I).unwrap();
    let native =
        StaticBytecode::new(Bytecode::preprocess(&instructions, &native).unwrap()).unwrap();
    let native_view = native.view().unwrap();
    assert!(native.has_view(native_view));
    assert_eq!(native_view.configuration(), Configuration::RV64I);
    for configuration in Configuration::ALL
        .into_iter()
        .filter(|&configuration| configuration != Configuration::RV64I)
    {
        let layout = Layout::new_with_configuration(11, 6, 0, configuration).unwrap();
        let bytecode =
            StaticBytecode::new(Bytecode::preprocess(&instructions, &layout).unwrap()).unwrap();
        let view = bytecode.view().unwrap();
        assert!(!bytecode.has_view(native_view));
        assert!(bytecode.has_view(view));
        assert_eq!(view.configuration(), configuration);
        assert_eq!(view.rows(), bytecode.bytecode().rows().len());
        let mirror = view.mirror::<CpuResidency>(&()).unwrap();
        assert_eq!(mirror.configuration(), configuration);
        assert_eq!(mirror.rows(), bytecode.bytecode().rows().len());
    }
}

// keep: (e) oversized bytecode fails before a key can allocate its static table
#[test]
fn bytecode_beyond_the_scheduled_static_rows_cannot_construct_a_layout() {
    assert!(matches!(
        Layout::new(25, 5, 0),
        Err(LayoutError::LogSizeOutOfRange {
            name: "log_K_bytecode",
            log_size: 25
        })
    ));
}

#[test]
fn source_admission_reports_absent_family_before_zero_destination() {
    let instructions = instructions(&[0x0220_c033], 0, Configuration::RV64I.with(Addon::M));
    let layout = Layout::new(1, 5, 0).unwrap();
    let source = ProgramSource {
        instructions: &instructions,
        entry_pc: 0,
        image: &[],
        layout: &layout,
    };
    assert!(matches!(
        derive_program_key::<TransparentBits>(
            &(),
            &source,
            &Admission::fixture::<TransparentBits>(
                source.layout.configuration(),
                ProgramMode::Committed
            )
        ),
        Err(ProgramKeyError::AbsentFamily { family: 3 })
    ));
}

/// The counting loop under a configuration, at `b` and the configuration's
/// least RAM exponent.
fn configured_source(
    configuration: Configuration,
    b: usize,
) -> (Vec<SourceInstruction>, Vec<(u64, u64)>, Layout) {
    let (instructions, image, layout) = counting_loop();
    let layout = Layout::new_with_configuration(
        b,
        configuration.min_log_ram(),
        layout.lowest_address(),
        configuration,
    )
    .unwrap();
    (instructions, image, layout)
}

fn derive_test_key(
    source: &ProgramSource<'_>,
) -> Result<(ProgramKey<WhirBits>, ProverStatic<WhirBits>), ProgramKeyError<WhirError>> {
    let admission =
        Admission::fixture::<WhirBits>(source.layout.configuration(), ProgramMode::Committed);
    derive_program_key::<WhirBits>(&(), source, &admission)
}

fn decode_test_key(
    configuration: Configuration,
    bytes: &[u8],
) -> Result<ProgramKey<WhirBits>, KeyError<WhirError>> {
    let admission = Admission::fixture::<WhirBits>(configuration, ProgramMode::Committed);
    ProgramKey::<WhirBits>::from_bytes_descriptor(
        &(),
        admission.selected_row().digest(),
        bytes,
        &admission,
    )
}

#[cfg(feature = "test-utils")]
#[test]
fn descriptor_preprocessing_checks_cached_key_against_source() {
    let configuration = Configuration::RV64I.with(Addon::M);
    let (instructions, image, layout) = configured_source(configuration, 4);
    let bytecode = Arc::new(Bytecode::preprocess(&instructions, &layout).unwrap());
    let row = rows::fixture(configuration, 2).unwrap();
    let descriptor = row.digest();
    let admission = Admission::admit(DescriptorPolicy::experimental(), &row.encode()).unwrap();
    let (key, _) = derive_from_bytecode_descriptor::<WhirBits>(
        &(),
        Arc::clone(&bytecode),
        image.clone(),
        descriptor,
        &admission,
        RAM_START_ADDRESS,
    )
    .unwrap();
    let bytes = key.to_bytes();
    let decode = || {
        ProgramKey::<WhirBits>::from_bytes_descriptor(&(), descriptor, &bytes, &admission).unwrap()
    };
    let preprocessed = ProverPreprocessing::from_descriptor_key(
        Arc::clone(&bytecode),
        image.clone(),
        (),
        decode(),
        &admission,
        RAM_START_ADDRESS,
    )
    .unwrap();
    assert_eq!(preprocessed.verifier().key().unwrap().to_bytes(), bytes);
    assert_eq!(preprocessed.image(), image);
    assert!(preprocessed.statics().state.is_some());

    let mut other_image = image.clone();
    other_image[0].1 ^= 1;
    assert!(matches!(
        ProverPreprocessing::from_descriptor_key(
            Arc::clone(&bytecode),
            other_image.clone(),
            (),
            decode(),
            &admission,
            RAM_START_ADDRESS
        ),
        Err(ProgramKeyError::CachedProgram)
    ));

    let (other_key, _) = derive_from_bytecode_descriptor::<WhirBits>(
        &(),
        Arc::clone(&bytecode),
        other_image,
        descriptor,
        &admission,
        RAM_START_ADDRESS,
    )
    .unwrap();
    let wrong_commitment = ProgramKey::<WhirBits>::new_descriptor(
        &(),
        descriptor,
        *key.program_digest(),
        key.metadata().clone(),
        other_key.static_key().clone(),
        &admission,
    )
    .unwrap();
    assert!(matches!(
        ProverPreprocessing::from_descriptor_key(
            bytecode,
            image,
            (),
            wrong_commitment,
            &admission,
            RAM_START_ADDRESS
        ),
        Err(ProgramKeyError::CachedCommitment)
    ));
}

#[test]
fn configured_keys_are_deterministic_and_round_trip_under_each_test_configuration() {
    let base = Configuration::RV64I;
    for (configuration, b, profile, kinds) in [
        (base.with(Addon::M), 4, 2_u64, &[3_u16][..]),
        (base.with(Addon::Zicclsm), 4, 3, &[9, 10][..]),
        (base.with(Addon::Zbc), 4, 5, &[4][..]),
        (base.with(Addon::Xgf128), 4, 9, &[1][..]),
        (
            base.with(Addon::Zbc).with(Addon::Xgf128),
            4,
            13,
            &[1, 4][..],
        ),
    ] {
        let (instructions, image, layout) = configured_source(configuration, b);
        let source = ProgramSource {
            instructions: &instructions,
            entry_pc: RAM_START_ADDRESS,
            image: &image,
            layout: &layout,
        };
        let bytecode = Bytecode::preprocess(&instructions, &layout).unwrap();
        let description = describe(&bytecode, &image, RAM_START_ADDRESS).unwrap();
        assert_eq!(description.metadata.profile.word(), profile);
        assert_eq!(
            description
                .metadata
                .families
                .iter()
                .map(|entry| entry.kind)
                .collect::<Vec<_>>(),
            kinds
        );
        let (key, _) = derive_test_key(&source).unwrap();
        let bytes = key.to_bytes();
        assert_eq!(derive_test_key(&source).unwrap().0.to_bytes(), bytes);
        let prefix = REGISTERED_PREFIX_BYTES;
        assert_eq!(
            bytes[prefix + 32..prefix + 40],
            profile.to_le_bytes(),
            "{configuration}"
        );
        let mut list = vec![u8::try_from(kinds.len()).unwrap()];
        for kind in kinds {
            list.extend(kind.to_le_bytes());
            list.push(32);
        }
        assert_eq!(
            bytes[prefix + 96..prefix + 96 + list.len()],
            list,
            "{configuration}"
        );
        let decoded = decode_test_key(configuration, &bytes).unwrap();
        assert_eq!(decoded.to_bytes(), bytes);
        assert_eq!(decoded.digest(), key.digest());
        assert!(matches!(
            decode_test_key(Configuration::RV64I, &bytes),
            Err(KeyError::Descriptor(DomainError::Context(
                "key registration"
            )))
        ));
    }
}

#[test]
fn malformed_program_images_are_rejected() {
    let decoded = instructions(&[0x0000_006f], RAM_START_ADDRESS, Configuration::RV64I);
    let layout = Layout::new(1, 5, RAM_START_ADDRESS - 16).unwrap();
    let invalid = |image| {
        derive_program_key::<TransparentBits>(
            &(),
            &ProgramSource {
                instructions: &decoded,
                entry_pc: RAM_START_ADDRESS,
                image,
                layout: &layout,
            },
            &Admission::fixture::<TransparentBits>(layout.configuration(), ProgramMode::Committed),
        )
        .err()
        .unwrap()
    };
    for image in [&[(2, 1), (2, 2)][..], &[(3, 1), (2, 2)][..]] {
        assert!(matches!(
            invalid(image),
            ProgramKeyError::Program(ProgramError::ImageOrder)
        ));
    }
    assert!(matches!(
        invalid(&[(2, 0)]),
        ProgramKeyError::Program(ProgramError::ImageZero)
    ));
    // 8*index fits u64; adding the lowest address reaches exactly 2^64.
    let overflow_image = [(0x1fff_ffff_f000_0002, 1)];
    assert!(matches!(
        invalid(&overflow_image),
        ProgramKeyError::Program(ProgramError::ImageAddressOverflow)
    ));
    assert!(matches!(
        invalid(&[(2, 1), ((1_u64 << 26) + 2, 1)]),
        ProgramKeyError::Program(ProgramError::Key(KeyError::ImageDimension))
    ));
    let high_layout = Layout::new(1, 5, RAM_START_ADDRESS + 8).unwrap();
    let source = ProgramSource {
        instructions: &decoded,
        entry_pc: RAM_START_ADDRESS,
        image: &[],
        layout: &high_layout,
    };
    assert!(matches!(
        derive_program_key::<TransparentBits>(
            &(),
            &source,
            &Admission::fixture::<TransparentBits>(
                source.layout.configuration(),
                ProgramMode::Committed
            )
        ),
        Err(ProgramKeyError::Program(ProgramError::ImageStart))
    ));
}

pub(crate) mod sha3_fixtures {
    use super::*;
    use crate::commitment::BitsCommitmentProver;
    use binary_jolt_verifier::format::KeyKind;
    use binary_jolt_verifier::key::{ProgramMetadata, StaticProfile};
    #[cfg(feature = "test-utils")]
    use jolt_field::CanonicalBytes;
    use std::collections::BTreeMap;

    fn decode_hex(value: &str) -> Vec<u8> {
        hex::decode(value.trim()).unwrap()
    }

    fn transparent_key(source: &ProgramSource<'_>) -> ProgramKey<TransparentBits> {
        let admission = Admission::fixture::<TransparentBits>(
            source.layout.configuration(),
            ProgramMode::Committed,
        );
        derive_program_key::<TransparentBits>(&(), source, &admission)
            .unwrap()
            .0
    }

    #[test]
    fn canonical_program_digest_literals_and_cache_identity() {
        let pc = RAM_START_ADDRESS;
        let canonical = instructions(&[0x0000_006f], pc, Configuration::RV64I);
        let base = pc - 16;
        let image = [(2, 0x6f)];
        let mut cache = BTreeMap::new();
        for (b, lowest, relative) in [(1, base, 2), (3, base, 2), (1, base - 8, 3)] {
            let layout = Layout::new(b, 5, lowest).unwrap();
            let entries = [(relative, 0x6f)];
            let source = ProgramSource {
                instructions: &canonical,
                entry_pc: RAM_START_ADDRESS,
                image: &entries,
                layout: &layout,
            };
            let key = transparent_key(&source);
            assert_eq!(
                key.program_digest().as_slice(),
                decode_hex(PROGRAM_DIGESTS[0])
            );
            assert_eq!(key.metadata().geometry.log_K_bytecode(), b);
            assert_eq!(key.metadata().lowest_address, lowest);
            assert!(cache.insert(*key.digest(), key).is_none());
        }
        assert_eq!(cache.len(), 3);
        for (b, lowest, relative) in [(1, base, 2), (3, base, 2), (1, base - 8, 3)] {
            let selected = cache
                .values()
                .filter(|key| {
                    key.program_digest().as_slice() == decode_hex(PROGRAM_DIGESTS[0])
                        && key.metadata().profile == StaticProfile::RV64I
                        && key.metadata().pc_base == pc
                        && key.metadata().geometry.log_K_bytecode() == b
                        && key.metadata().extent == 1
                        && key.metadata().lowest_address == lowest
                        && key.metadata().image_start == relative
                        && key.metadata().geometry.log_image_words() == 2
                })
                .count();
            assert_eq!(selected, 1);
        }
        let layout = Layout::new(1, 5, base).unwrap();
        for (words, entries, literal) in [
            (&[0xff81_3083, 0xfe20_bc23][..], &[][..], PROGRAM_DIGESTS[1]),
            (&[0x4040_d113][..], &[][..], PROGRAM_DIGESTS[2]),
            (&[0x0010_0073][..], &[][..], PROGRAM_DIGESTS[3]),
            (
                &[0x0000_006f][..],
                &[(3, 0x0123_4567_89ab_cdef)][..],
                PROGRAM_DIGESTS[4],
            ),
        ] {
            let decoded = instructions(words, pc, Configuration::RV64I);
            let source = ProgramSource {
                instructions: &decoded,
                entry_pc: RAM_START_ADDRESS,
                image: entries,
                layout: &layout,
            };
            let key = transparent_key(&source);
            assert_eq!(key.program_digest().as_slice(), decode_hex(literal));
        }
        let moved = instructions(&[0x0000_006f], pc + 4, Configuration::RV64I);
        let source = ProgramSource {
            instructions: &moved,
            entry_pc: pc + 4,
            image: &image,
            layout: &layout,
        };
        let key = transparent_key(&source);
        assert_ne!(
            key.program_digest().as_slice(),
            decode_hex(PROGRAM_DIGESTS[0])
        );
        let shifted_image = [(3, 0x6f)];
        let source = ProgramSource {
            instructions: &canonical,
            entry_pc: RAM_START_ADDRESS,
            image: &shifted_image,
            layout: &layout,
        };
        let key = transparent_key(&source);
        assert_ne!(
            key.program_digest().as_slice(),
            decode_hex(PROGRAM_DIGESTS[0])
        );
    }

    fn check_key_vector<S: BitsCommitmentProver<ProverSetup = (), VerifierSetup = ()>>(
        bytes: &str,
        digest: &str,
    ) {
        let (instructions, image, layout) = counting_loop();
        let source = ProgramSource {
            instructions: &instructions,
            entry_pc: RAM_START_ADDRESS,
            image: &image,
            layout: &layout,
        };
        let admission = Admission::fixture::<S>(Configuration::RV64I, ProgramMode::Committed);
        let decode = |bytes: &[u8]| {
            ProgramKey::<S>::from_bytes_descriptor(
                &(),
                admission.selected_row().digest(),
                bytes,
                &admission,
            )
        };
        let (first, _) = derive_program_key::<S>(&(), &source, &admission).unwrap();
        let (second, _) = derive_program_key::<S>(&(), &source, &admission).unwrap();
        assert_eq!(first.to_bytes(), second.to_bytes());
        assert_eq!(first.to_bytes(), decode_hex(bytes));
        assert_eq!(first.digest().as_slice(), decode_hex(digest));
        let decoded = decode(&first.to_bytes()).unwrap();
        assert_eq!(decoded.to_bytes(), first.to_bytes());
        let bytes = first.to_bytes();
        for end in 0..bytes.len() {
            assert!(decode(&bytes[..end]).is_err());
        }
        assert!(matches!(
            decode(&bytes[..bytes.len() - 1]),
            Err(KeyError::StaticKeyLength)
        ));
        let mut extended = bytes;
        extended.push(0);
        assert!(matches!(decode(&extended), Err(KeyError::StaticKeyLength)));
        // An untrusted digest is parseable; parsing alone does not authenticate the program.
        let mut untrusted = first.to_bytes();
        untrusted[REGISTERED_PREFIX_BYTES] ^= 1;
        assert!(decode(&untrusted).is_ok());
    }

    #[test]
    fn counting_loop_literal_keys_and_determinism() {
        let whir_key = WHIR_KEY;
        check_key_vector::<WhirBits>(whir_key, WHIR_DIGEST);
        check_key_vector::<TransparentBits>(TRANSPARENT_KEY, TRANSPARENT_DIGEST);
        #[cfg(feature = "test-utils")]
        {
            let bytes = decode_hex(whir_key);
            let key = decode_test_key(Configuration::RV64I, &bytes).unwrap();
            let sample = key
                .static_state()
                .sample_point()
                .iter()
                .flat_map(|point| {
                    let mut bytes = [0u8; 16];
                    point.to_bytes_le(&mut bytes);
                    bytes
                })
                .collect::<Vec<_>>();
            assert_eq!(sample, decode_hex(WHIR_Z0));
        }
    }

    fn configured_key(configuration: Configuration, b: usize) -> ProgramKey<WhirBits> {
        let (instructions, image, layout) = configured_source(configuration, b);
        derive_test_key(&ProgramSource {
            instructions: &instructions,
            entry_pc: RAM_START_ADDRESS,
            image: &image,
            layout: &layout,
        })
        .unwrap()
        .0
    }

    const CONFIGURED_LOOP_DIGEST: &str =
        "9a0fa956edef16565a5b184233b9ed33b9d17f3311d9a4e40c908fa0d4c4d6d0";
    const PAIR_LOOP_DIGEST: &str =
        "5a6877c77882170a9982448028118d72fe2ebbdf69b748c39c542bb312a3655b";

    #[test]
    fn configured_counting_loop_keys_are_literals() {
        let zicclsm = Configuration::RV64I.with(Addon::Zicclsm);
        let zbc_xgf128 = Configuration::RV64I.with(Addon::Zbc).with(Addon::Xgf128);
        for (configuration, b, profile, program, families, root, digest) in [
            (
                zicclsm,
                4,
                3u64,
                CONFIGURED_LOOP_DIGEST,
                "02 090020 0a0020",
                "2fc1f348de50703b32fd89a161a52658cd5cd4bb6fc85107176cc4efea353115",
                "1f2c8df5b37a4e24e3ad9594fc340b9104b1d2778b5cc053d4eef85d983c6e0d",
            ),
            (
                zbc_xgf128,
                4,
                13,
                PAIR_LOOP_DIGEST,
                "02 010020 040020",
                "1d9854bec6bf93fd9f9f39f1a5ca2475d1d71dca768673e4fb27ae8c0d70db9c",
                "5a6e963d1ce9aa402131346c82e226fb2602d3320c72dec91a7feab9e5eb9868",
            ),
        ] {
            let key = configured_key(configuration, b);
            let mut expected = Vec::new();
            KeyKind::Registered.write(&mut expected);
            expected.extend(key.descriptor_digest().0);
            expected.extend(decode_hex(program));
            for word in [
                profile,
                RAM_START_ADDRESS,
                b as u64,
                9,
                RAM_START_ADDRESS - 32,
                4,
                3,
                RAM_START_ADDRESS,
            ] {
                expected.extend(word.to_le_bytes());
            }
            expected.extend(decode_hex(&families.replace(' ', "")));
            // The WHIR root is a regression literal of this implementation.
            expected.extend(decode_hex(root));
            assert_eq!(key.to_bytes(), expected, "{configuration}");
            // The selected digest of the key label and these bytes, independently checked.
            assert_eq!(key.digest().as_slice(), decode_hex(digest));
            let decoded = decode_test_key(configuration, &key.to_bytes()).unwrap();
            assert_eq!(decoded.to_bytes(), expected);
            assert_eq!(decoded.digest(), key.digest());
            assert_eq!(decoded.metadata(), key.metadata());
        }
        let configuration = Configuration::RV64I.with(Addon::Xkeccak);
        let (instructions, image, layout) = configured_source(configuration, 4);
        let (key, _) = derive_test_key(&ProgramSource {
            instructions: &instructions,
            entry_pc: RAM_START_ADDRESS,
            image: &image,
            layout: &layout,
        })
        .unwrap();
        assert_eq!(key.metadata().profile.configuration(), configuration);
        assert_eq!(
            key.metadata().geometry.table().log_rows,
            key.metadata().geometry.log_K_bytecode() + 1
        );
        let decoded = decode_test_key(configuration, &key.to_bytes()).unwrap();
        assert_eq!(decoded.digest(), key.digest());
    }

    #[test]
    fn configured_program_digests_are_literals() {
        let base = Configuration::RV64I;
        let pc = RAM_START_ADDRESS;
        // These programs have only RV64I instructions, so their hashed rows are
        // those of `rv64i`. generate_key_vectors.py reconstructs the input
        // under the v1-configured and v1-pair labels. With P = RAM_START_ADDRESS the rows are: (P, 38, 0, 0, 0, 0)
        // with image (2, 0x6f); (P, 18, 0, 2, 1, -8) and (P + 4, 25, 0, 1, 2, -8);
        // (P, 11, 0, 1, 2, 4); (P, 37, 0, 0, 0, 0); and (P, 38, 0, 0, 0, 0) with
        // image (3, 0x0123456789abcdef).
        let configured = [
            "3cf53f8131a9ba20e301978da2914fd11fb469e1037f9cba269bf379010538d6",
            "266f7bf2ba66a9342f76366e313bc36b9733d5d98bbdee50304841211dd36ee6",
            "7c86a06ce2f62dd46d493e81c72fb0c5b5b00b40eeb6fcdbcdcd76ef06f94399",
            "a8c35f7ca3f85cd087f5cd199055846f168677cbb09a626348faad1ed5d1e96b",
            "d30b32d165f2cfd2307a0c0575b68d0ca064ac0cd7d07d10fe5dec4fde3bb1de",
        ];
        let pair = [
            "e60a1c2264dfdead31334f7bb67fcaa8248061e3e77a3eaefe7b62df1d639077",
            "29c9d30af9712c43483b646eb0effd9feac1cfeda4e1fa1783c98637f55ad96f",
            "ff4234fe6fee6d27e9f4102ab701429a32dc5aaf440634d0f307a42c377bd455",
            "9db8bd5530f9bf368c9f6629ae0c9cb16384e9f212b60230eb3b102acef2756a",
            "dd8b5e28c486fb7c1f82ccb5259c478381249aa2aa4abf23d5e3ee3a02dfab98",
        ];
        for (configuration, b) in [
            (base.with(Addon::M), 1),
            (base.with(Addon::Zicclsm), 11),
            (base.with(Addon::Zbc), 1),
            (base.with(Addon::Xgf128), 1),
            (base.with(Addon::Zbc).with(Addon::Xgf128), 1),
        ] {
            let literals = if configuration.xgf128() {
                pair
            } else {
                configured
            };
            let layout = Layout::new_with_configuration(
                b,
                configuration.min_log_ram(),
                pc - 16,
                configuration,
            )
            .unwrap();
            let digest = |words: &[u32],
                          at: u64,
                          image: &[(u64, u64)]|
             -> Result<Vec<u8>, ProgramKeyError> {
                let decoded = instructions(words, at, configuration);
                let bytecode = Bytecode::preprocess(&decoded, &layout)?;
                describe(&bytecode, image, at)
                    .map(|description| description.program_digest.to_vec())
                    .map_err(ProgramKeyError::Program)
            };
            for (words, image, literal) in [
                (&[0x0000_006f][..], &[(2, 0x6f)][..], literals[0]),
                (&[0xff81_3083, 0xfe20_bc23][..], &[][..], literals[1]),
                (&[0x4040_d113][..], &[][..], literals[2]),
                (&[0x0010_0073][..], &[][..], literals[3]),
                (
                    &[0x0000_006f][..],
                    &[(3, 0x0123_4567_89ab_cdef)][..],
                    literals[4],
                ),
            ] {
                assert_eq!(
                    digest(words, pc, image).unwrap(),
                    decode_hex(literal),
                    "{configuration} {words:x?}"
                );
            }
            let canonical = decode_hex(literals[0]);
            assert_ne!(
                digest(&[0x0000_006f], pc + 4, &[(2, 0x6f)]).unwrap(),
                canonical
            );
            assert_ne!(digest(&[0x0000_006f], pc, &[(3, 0x6f)]).unwrap(), canonical);
            // 8*index fits u64; adding the lowest address reaches exactly 2^64.
            assert!(matches!(
                digest(&[0x0000_006f], pc, &[(0x1fff_ffff_f000_0002, 1)]),
                Err(ProgramKeyError::Program(ProgramError::ImageAddressOverflow))
            ));
        }
    }

    #[test]
    fn configured_keys_follow_the_cache_contract_under_each_test_configuration() {
        let base = Configuration::RV64I;
        let configured = decode_hex(CONFIGURED_LOOP_DIGEST);
        let pair = decode_hex(PAIR_LOOP_DIGEST);
        let program_of = |configuration: Configuration| {
            if configuration.xgf128() {
                pair.as_slice()
            } else {
                configured.as_slice()
            }
        };
        let lowest = RAM_START_ADDRESS - 32;
        let mut cache = BTreeMap::new();
        let mut requests = Vec::new();
        for (configuration, b, profile) in [
            (base.with(Addon::M), 4, 2_u64),
            (base.with(Addon::Zicclsm), 11, 3),
            (base.with(Addon::Zbc), 4, 5),
            (base.with(Addon::Xgf128), 4, 9),
            (base.with(Addon::Zbc).with(Addon::Xgf128), 4, 13),
        ] {
            let program = program_of(configuration);
            for (b, lowest, shift) in [(b, lowest, 0), (b + 1, lowest, 0), (b, lowest - 8, 1)] {
                let (instructions, image, _) = counting_loop();
                let image: Vec<_> = image
                    .into_iter()
                    .map(|(index, word)| (index + shift, word))
                    .collect();
                let layout = Layout::new_with_configuration(
                    b,
                    configuration.min_log_ram(),
                    lowest,
                    configuration,
                )
                .unwrap();
                let source = ProgramSource {
                    instructions: &instructions,
                    entry_pc: RAM_START_ADDRESS,
                    image: &image,
                    layout: &layout,
                };
                let bytecode = Bytecode::preprocess(&instructions, &layout).unwrap();
                let description = describe(&bytecode, &image, RAM_START_ADDRESS).unwrap();
                assert_eq!(
                    description.program_digest.as_slice(),
                    program,
                    "{configuration}"
                );
                assert_eq!(description.metadata.profile.word(), profile);
                let (key, _) = derive_test_key(&source).unwrap();
                assert_eq!(key.program_digest().as_slice(), program, "{configuration}");
                let prefix = REGISTERED_PREFIX_BYTES;
                let bytes = key.to_bytes();
                assert_eq!(bytes[prefix + 32..prefix + 40], profile.to_le_bytes());
                for index in [prefix, bytes.len() - 1] {
                    let mut untrusted = bytes.clone();
                    untrusted[index] ^= 1;
                    assert!(
                        decode_test_key(configuration, &untrusted).is_ok(),
                        "{configuration} byte {index}"
                    );
                }
                assert!(
                    cache.insert(*key.digest(), key).is_none(),
                    "{configuration}"
                );
                requests.push((configuration, b, lowest, 4 + shift));
            }
        }
        assert_eq!(cache.len(), 15);
        for (configuration, b, lowest, image_start) in requests {
            let matches = |metadata: &ProgramMetadata, digest: &[u8]| {
                digest == program_of(configuration)
                    && metadata.profile == StaticProfile::new(configuration)
                    && metadata.pc_base == RAM_START_ADDRESS
                    && metadata.geometry.log_K_bytecode() == b
                    && metadata.extent == 9
                    && metadata.lowest_address == lowest
                    && metadata.image_start == image_start
                    && metadata.geometry.log_image_words() == 3
            };
            let selected: Vec<_> = cache
                .values()
                .filter(|key| matches(key.metadata(), key.program_digest()))
                .collect();
            assert_eq!(selected.len(), 1, "{configuration} b={b} L={lowest:#x}");
            assert_eq!(
                selected[0].metadata().profile.configuration(),
                configuration
            );
        }
    }

    const PROGRAM_DIGESTS: [&str; 5] = [
        "624bc58437303670507251101e3dac1a35acdd233def24a8cc07ce8d79072eaf",
        "16daa4e1a35c2ca28f700c071d877c483060146fd5a992bea3db2153fee97227",
        "56163ee119de37c1575fc4388186352b9998495eb2f81d0718acfe7ae1630d41",
        "34943147835d61be301cf4adaee5c1a84b6ec75d53cfdea2c2244337ce3ae525",
        "59ab38ed62044c5ccc284e7540e4bb81f5c8399d9924343ee42b1ce859805d62",
    ];

    pub(crate) const WHIR_KEY: &str = "424a4b5901000000027577f70c29f977844dfb4c8d70fc0c0a7e61248a9c6b8041c0923c04579673398ffa1530bec8af295f67c4831f3c5d1a33b7d5331f0e0f635f70ea34e9fa77320100000000000000000000800000000004000000000000000900000000000000e0ffff7f000000000400000000000000030000000000000000000080000000002fc1f348de50703b32fd89a161a52658cd5cd4bb6fc85107176cc4efea353115";

    pub(crate) const WHIR_DIGEST: &str =
        "ae57ba1c28264ebc6c4789a6a63408d5fcebe9c841dca4aa896fe3dae9e3b17d";

    #[cfg(feature = "test-utils")]
    const WHIR_Z0: &str = "";

    const TRANSPARENT_KEY: &str = "424a4b5901000000027433887e89504082faafec882f531056968b8a2d516144387c1ece1619291d8c8ffa1530bec8af295f67c4831f3c5d1a33b7d5331f0e0f635f70ea34e9fa77320100000000000000000000800000000004000000000000000900000000000000e0ffff7f0000000004000000000000000300000000000000000000800000000000000000040000000000000000100000000000000000000000180000000000000100000000400000000000000010000000e0ffffff4700000018000000000000010000000000000000000000000800000000000000800000001800000000000001000000000000000000000000200000000c000000c00000001800000000000001000000002000000000000000080000000400000000010000180000000000000000001000200000004000000000000000f0ffffff07010000180000000000000100000000000000000000000040000000040000008001000018000000000000000000020000000000200000004000000080000000c2010000180000000000000000000040000000000000000000000000000000000002000018000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000017010000130181ff930000009301300093801000e3ce30fe13021000233041006f0000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000";

    const TRANSPARENT_DIGEST: &str =
        "599789367fc0779e30aab41cf9ed287ef857265900a8d5aff57bc7ff5c76b30f";
}

// keep: (d) the committed fixture matches the public table and its private encoding cannot replace the registered key payload
#[cfg(not(target_os = "zkvm"))]
#[test]
fn port_call_fixture_commits_checked_static_rows() {
    use super::port_fixture::PortStaticCommitment;
    use binary_jolt_arith::{
        BitsRow, LoweringInstruction, MemoryFamily, PortBytecode, PortFixture,
    };
    use binary_jolt_verifier::commitment::StaticWire;
    use binary_jolt_verifier::program::PortProgram;

    let configuration = Configuration::RV64I
        .with(Addon::Xkeccak)
        .with(Addon::Xbigint);
    let fixture = PortFixture::new(configuration).unwrap();
    let layout = Layout::new_with_configuration(8, 6, 0, configuration).unwrap();
    let mut source = Vec::new();
    let mut typed = Vec::new();
    for (index, word) in PORT_CALL_WORDS.into_iter().enumerate() {
        let pc = RAM_START_ADDRESS + 4 * index as u64;
        source.push(
            fixture
                .decoder()
                .decode_instruction(word, pc, false)
                .unwrap(),
        );
        let (family, flavour) = if index < 4 {
            (MemoryFamily::Keccak, index)
        } else {
            (MemoryFamily::Bigint, index - 4)
        };
        typed.push(LoweringInstruction::Call {
            pc,
            family,
            flavour: flavour as u8,
        });
    }
    let bytecode = PortBytecode::preprocess(&source, &layout, fixture).unwrap();
    let image = [(3, 0xaaaa), (8, 0xbbbb)];
    let public = PortProgram::new(&bytecode, &image).unwrap();
    let mut expected = vec![BitsRow::default(); 1 << public.geometry().table().log_rows];
    let (text, image_face) = expected.split_at_mut(bytecode.rows().len());
    public.encode_bytecode(text).unwrap();
    image_face[..2].copy_from_slice(&[[0xaaaa, 0, 0, 0], [0, 0xbbbb, 0, 0]]);

    let typed_code = PortBytecode::preprocess_descriptors(&typed, &layout, fixture).unwrap();
    let candidate = PortProgram::new(&typed_code, &image).unwrap();
    assert_eq!(candidate.program_digest(), public.program_digest());
    let committed = PortStaticCommitment::commit(&candidate).unwrap();
    assert_eq!(
        committed,
        PortStaticCommitment::from_rows(&public, &expected).unwrap()
    );
    expected[bytecode.rows().len()][0] ^= 1;
    assert_ne!(
        committed,
        PortStaticCommitment::from_rows(&public, &expected).unwrap()
    );

    let admission = Admission::fixture::<TransparentBits>(configuration, ProgramMode::Committed);
    let (key, _) = derive_program_key::<TransparentBits>(
        &(),
        &ProgramSource {
            instructions: &source,
            entry_pc: RAM_START_ADDRESS,
            image: &image,
            layout: &layout,
        },
        &admission,
    )
    .unwrap();
    assert_eq!(key.program_digest(), public.program_digest());
    let bytes = key.to_bytes();
    assert_eq!(
        ProgramKey::<TransparentBits>::from_bytes_descriptor(
            &(),
            key.descriptor_digest(),
            &bytes,
            &admission
        )
        .unwrap()
        .digest(),
        key.digest()
    );
    let mut key_payload = Vec::new();
    key.static_key().write(&mut key_payload);
    let mut envelope = bytes.strip_suffix(key_payload.as_slice()).unwrap().to_vec();
    committed.write(&mut envelope);
    assert!(matches!(
        ProgramKey::<TransparentBits>::from_bytes_descriptor(
            &(),
            key.descriptor_digest(),
            &envelope,
            &admission
        ),
        Err(KeyError::StaticKeyLength)
    ));
}
