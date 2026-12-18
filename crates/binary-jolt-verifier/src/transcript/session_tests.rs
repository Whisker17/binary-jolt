#![expect(
    clippy::indexing_slicing,
    clippy::unwrap_used,
    reason = "independent literal transcript and wire vectors"
)]

use super::*;
use crate::{
    advice::AdviceRegion,
    continuation::{self, Continuation, Role},
    format::FORMAT_EPOCH,
    snapshot::{SnapshotContext, SnapshotError, SnapshotIdentity, SnapshotRequest},
    whir::params::{ParameterSet, Schedule},
};
use binary_jolt_arith::Configuration;
use binary_jolt_transcript::sumcheck::append_scheduled_round;
use binary_jolt_transcript::{
    inspect_prover_lane, inspect_verifier_lane, prepare_public_grind, StockKeccakInspection,
    LANE_RATE_BYTES,
};
use common::jolt_device::MemoryConfig;
use jolt_field::F128;
use jolt_transcript::ProverTranscript;
use jolt_transcript::{Encoding, FieldTranscript, Transcript};
use std::collections::BTreeSet;

#[cfg(feature = "test-utils")]
#[path = "advised.rs"]
mod advised;

fn fixture() -> (Session, [u8; 32], Vec<u8>) {
    let identity = Identity::new(Configuration::RV64I, ProgramMode::Committed, 3);
    let mut instance = PayloadBuffer::new();
    instance.push(&Word::new(0x0123_4567_89ab_cdef, u64::MAX).unwrap());
    instance.push(&PaddedBytes::new(&[2, 3, 5, 7, 11], 5).unwrap());
    instance.push(&Digest256(std::array::from_fn(|i| (7 * i + 3) as u8)));
    let bytes = instance.encode().as_ref().to_vec();
    (
        Session::new(identity, false, instance),
        identity.session_id(false),
        bytes,
    )
}

// keep: (e) transcript payloads reject out-of-range values and widths
#[test]
fn payload_shapes_ranges_and_tag_uniqueness_are_checked() {
    for (i, tag) in ProtocolTag::ALL.iter().enumerate() {
        let encoded = tag.encode();
        assert_eq!(encoded.as_ref().len(), 32);
        for other in ProtocolTag::ALL.iter().skip(i + 1) {
            assert_ne!(encoded.as_ref(), other.encode().as_ref());
        }
    }
    assert!(Word::new(2, 1).is_err());
    assert!(PaddedBytes::new(&[1, 2, 3], 2).is_err());
    assert!(Fields128::new(&[F128::from_raw(7)], 2).is_err());
    assert_eq!(
        Word::new(0x0123_4567_89ab_cdef, u64::MAX)
            .unwrap()
            .encode()
            .as_ref(),
        &[0xef, 0xcd, 0xab, 0x89, 0x67, 0x45, 0x23, 0x01]
    );
    let fields = [F128::from_raw(0x0102_0304_0506_0708_090a_0b0c_0d0e_0f10)];
    assert_eq!(
        Fields128::new(&fields, 1).unwrap().encode().as_ref(),
        &[0x10, 0x0f, 0x0e, 0x0d, 0x0c, 0x0b, 0x0a, 9, 8, 7, 6, 5, 4, 3, 2, 1]
    );
    assert_eq!(
        Fields128::new(&[], 0).unwrap().encode().as_ref(),
        [] as [u8; 0]
    );
    let integers = [0x0102_0304_0506_0708_090a_0b0c_0d0e_0f10];
    assert_eq!(
        Integers128::new(&integers, 1).unwrap().encode().as_ref(),
        &[0x10, 0x0f, 0x0e, 0x0d, 0x0c, 0x0b, 0x0a, 9, 8, 7, 6, 5, 4, 3, 2, 1]
    );
    assert_eq!(PaddedBytes::new(&[], 0).unwrap().encode().as_ref(), &[0; 8]);
    assert_eq!(
        PaddedBytes::new(&[2, 3, 5], 3).unwrap().encode().as_ref(),
        &[3, 0, 0, 0, 0, 0, 0, 0, 2, 3, 5, 0, 0, 0, 0, 0]
    );
}

fn reference_prefix(
    seed: &[u8; 32],
    instance: &[u8],
    absorbed: usize,
    squeezed: usize,
    fields: &[F128],
) -> StockKeccakInspection {
    let mut reference = StockKeccakInspection::new(seed);
    reference.absorb(instance);
    reference.squeeze(&mut [0; 16]);
    reference.absorb(&vec![0xa7; absorbed * 8]);
    reference.squeeze(&mut vec![0; squeezed * 8]);
    for field in fields {
        reference.absorb(&field.to_raw().to_le_bytes());
    }
    reference
}

// keep: (d) scheduled rounds agree with an independent Keccak transcript
#[test]
fn scheduled_round_full_state_vectors() {
    // Fixed-width ordinary, quotient-normalized and scalar-WHIR payloads retain zero tails.
    let first = F128::from_raw(0x729a_c481_852f_9b37_1305_a1e7_0248_9bdf);
    let second = F128::from_raw(0x9538_2047_abcd_ef01_7931_2048_0234_5678);
    let payloads = [
        (vec![first, second, F128::from_raw(0)], 2),
        (vec![first, F128::from_raw(0)], 1),
        (vec![], 0),
        (vec![second, F128::from_raw(0)], 1),
        (vec![second, F128::from_raw(0)], 4),
    ];
    for absorbed in 0..=LANE_RATE_BYTES / 8 {
        for squeezed in 0..=LANE_RATE_BYTES / 8 {
            for (fields, bits) in &payloads {
                let (session, seed, instance) = fixture();
                let mut prover = BinaryJoltTranscript::from_session(&session);
                let mut verifier = BinaryJoltVerifierTranscript::from_session(&session);
                let _: F128 = prover.challenge().unwrap();
                let _: F128 = verifier.challenge().unwrap();
                let prefix = vec![0xa7; absorbed * 8];
                prover.public_message_as(&prefix, |v| v.as_slice());
                verifier.public_message_as(&prefix, |v| v.as_slice());
                let () = prover.verifier_message_as(squeezed * 8, |_| ());
                let () = verifier.verifier_message_as(squeezed * 8, |_| ());
                append_scheduled_round(&mut prover, fields);
                append_scheduled_round(&mut verifier, fields);
                let mut reference = reference_prefix(&seed, &instance, absorbed, squeezed, fields);
                assert_eq!(inspect_prover_lane(&prover), reference.inspect());
                assert_eq!(inspect_verifier_lane(&verifier), reference.inspect());
                let before = inspect_prover_lane(&prover);
                absorb(&mut prover, &Fields128::new(&[], 0).unwrap());
                assert_eq!(before, inspect_prover_lane(&prover));
                let snapshot = prepare_public_grind(&prover).unwrap();
                assert_eq!(before, inspect_prover_lane(&prover));
                let nonce = snapshot.search(*bits).unwrap();
                let mut least = None;
                for candidate in 0..if *bits == 0 { 0 } else { 1u64 << (bits + 7) } {
                    let mut check_ref =
                        reference_prefix(&seed, &instance, absorbed, squeezed, fields);
                    check_ref.absorb(&candidate.to_le_bytes());
                    let mut check = [0; 8];
                    check_ref.squeeze(&mut check);
                    assert_eq!(snapshot.check_word(candidate), u64::from_le_bytes(check));
                    if u64::from_le_bytes(check) & ((1u64 << bits) - 1) == 0 {
                        least = Some(candidate);
                        break;
                    }
                }
                assert_eq!(least, nonce);
                assert_eq!(prover.public_grind(*bits).unwrap(), nonce);
                verifier.check_public_grind(*bits, nonce).unwrap();
                if let Some(nonce) = nonce {
                    reference.absorb(&nonce.to_le_bytes());
                    reference.squeeze(&mut [0; 8]);
                }
                assert_eq!(inspect_prover_lane(&prover), reference.inspect());
                assert_eq!(inspect_verifier_lane(&verifier), reference.inspect());
                let actual: F128 = prover.challenge().unwrap();
                assert_eq!(actual, verifier.challenge().unwrap());
                let mut expected = [0; 16];
                reference.squeeze(&mut expected);
                assert_eq!(actual.to_raw().to_le_bytes(), expected);
                assert_eq!(inspect_prover_lane(&prover), reference.inspect());
                absorb(&mut prover, &PaddedBytes::new(&[], 0).unwrap());
                reference.absorb(&[0; 8]);
                assert_eq!(inspect_prover_lane(&prover), reference.inspect());
                let bytes = PaddedBytes::new(&[2, 3, 5, 7, 11], 5)
                    .unwrap()
                    .encode()
                    .as_ref()
                    .to_vec();
                for part in bytes.chunks(8) {
                    prover.public_message_as(&part, |v| *v);
                    reference.absorb(part);
                }
                assert_eq!(inspect_prover_lane(&prover), reference.inspect());
            }
        }
    }
}

// keep: (e) admitted transcript identities have disjoint IDs and a unique preimage parse
#[test]
fn admitted_session_identifiers_are_pairwise_distinct_across_kinds() {
    assert_eq!(FORMAT_EPOCH, 1);
    let configurations: Vec<_> = (0..=u16::MAX).map_while(Configuration::from_mask).collect();
    assert_eq!(configurations.len(), 2 * Configuration::ALL.len());
    assert_eq!(
        &configurations[..Configuration::ALL.len()],
        &Configuration::ALL
    );
    assert!(configurations[Configuration::ALL.len()..]
        .iter()
        .all(|config| config.xbigint()));
    let parameters: Vec<_> = (0..=u8::MAX)
        .filter_map(|id| ParameterSet::trace(id).ok().map(ParameterSet::id))
        .collect();
    assert_eq!(parameters, [1, 2, 3, 4, 5, 6]);
    let modes = [ProgramMode::Public, ProgramMode::Committed];
    let mut identifiers = BTreeSet::from([*jolt_transcript::session_id().as_bytes()]);
    let mut preimages = BTreeSet::new();
    let mut check = |(bytes, id): (Vec<u8>, [u8; 32]), expected| {
        let parsed: Vec<_> = Identity::DOMAINS
            .iter()
            .filter_map(|domain| {
                let rest = bytes.strip_prefix(*domain)?;
                let (epoch, words) = rest.split_first_chunk::<4>()?;
                let (words, trailing) = words.as_chunks::<8>();
                let [suite, configuration, mode, parameter] = words else {
                    return None;
                };
                (u32::from_le_bytes(*epoch) == FORMAT_EPOCH && trailing.is_empty()).then_some([
                    u64::from_le_bytes(*suite),
                    u64::from_le_bytes(*configuration),
                    u64::from_le_bytes(*mode),
                    u64::from_le_bytes(*parameter),
                ])
            })
            .collect();
        assert_eq!(parsed, [expected], "{bytes:?}");
        assert!(
            preimages.insert(bytes.clone()),
            "duplicate identity preimage {bytes:?}"
        );
        assert!(
            identifiers.insert(id),
            "session identity collision for {bytes:?}"
        );
    };
    check(
        Identity::snapshot_vector(),
        [
            HashSuite::Sha3_256.session_word(),
            Configuration::RV64I.profile_word(),
            ProgramMode::Committed as u64,
            1,
        ],
    );
    for suite in HashSuite::ALL {
        for &configuration in &configurations {
            for mode in modes {
                for &parameter in &parameters {
                    let identity =
                        Identity::new(configuration, mode, parameter).with_hash_suite(suite);
                    for vector in identity.session_vectors() {
                        check(
                            vector,
                            [
                                suite.session_word(),
                                configuration.profile_word(),
                                mode as u64,
                                u64::from(parameter),
                            ],
                        );
                    }
                }
            }
        }
    }
    let layout = MemoryLayout::try_new(&MemoryConfig {
        max_input_size: 8,
        max_output_size: 8,
        max_trusted_advice_size: 0,
        max_untrusted_advice_size: 8,
        stack_size: 8,
        heap_size: 8,
        program_size: Some(32),
    })
    .unwrap();
    let advice = AdviceRegion::new(&layout, 8)
        .unwrap()
        .commit_session::<RecordedTranscript>()
        .unwrap();
    let advice_id = advice.script().session_id;
    assert_eq!(
        advice_id,
        Identity::new(Configuration::RV64I, ProgramMode::Committed, 3)
            .with_hash_suite(HashSuite::Sha3_256)
            .advice_commit_session_id()
    );
    assert!(identifiers.contains(&advice_id));
    assert_eq!(
        identifiers.len(),
        HashSuite::ALL.len() * configurations.len() * modes.len() * parameters.len() * 4 + 2
    );
}

/// The continuation block against literal bytes: each root is followed by its
/// samples when it has them, and both exponents come last. The predecessor's
/// snapshot here is Johnson (`n = 14`), the successor's exact (`n = 13`).
// keep: (d) continuation payloads bind roots to samples in wire order
#[test]
fn continuation_block_binds_each_root_with_its_samples() {
    let block = Continuation::Middle {
        pc_in: 0,
        c: 1,
        t_c: 32,
        pc_out: 0x104,
        r_in: vec![5, 5],
        r_out: vec![6, 6],
        snapshot_in: SnapshotIdentity::new(
            14,
            [1; 32],
            Some([F128::from_raw(3), F128::from_raw(4)]),
        )
        .unwrap(),
        snapshot_out: SnapshotIdentity::new(13, [2; 32], None).unwrap(),
    };
    let mut instance = PayloadBuffer::new();
    continuation_payload(&mut instance, &block).unwrap();
    let mut expected = Vec::new();
    expected.extend_from_slice(b"binary-jolt/continuation/v1\0\0\0\0\0");
    for word in [2_u64, 1, 32, 0x104, 5, 5, 6, 6] {
        expected.extend_from_slice(&word.to_le_bytes());
    }
    expected.extend_from_slice(&[1; 32]);
    expected.extend_from_slice(&3_u128.to_le_bytes());
    expected.extend_from_slice(&4_u128.to_le_bytes());
    expected.extend_from_slice(&[2; 32]);
    expected.extend_from_slice(&14_u64.to_le_bytes());
    expected.extend_from_slice(&13_u64.to_le_bytes());
    assert_eq!(instance.encode().as_ref(), expected.as_slice());

    // Snapshot exponents are the final two words. Try both possible widths
    // for the first identity against every ordered pair in the admitted range.
    let snapshots = |root, sample| {
        (5..=31).map(move |n| {
            let sample_count = Schedule::snapshot(usize::from(n) - 2)
                .unwrap()
                .commit_samples();
            let samples = (sample_count == 2).then(|| {
                assert!(matches!(
                    SnapshotIdentity::new(n, [root; 32], None),
                    Err(SnapshotError::Samples {
                        expected: 2,
                        actual: 0
                    })
                ));
                [F128::from_raw(sample); 2]
            });
            SnapshotIdentity::new(n, [root; 32], samples).unwrap()
        })
    };
    let mut mixed_widths = [0; 2];
    for snapshot_in in snapshots(1, 3) {
        for snapshot_out in snapshots(2, 4) {
            mixed_widths[0] +=
                usize::from(snapshot_in.samples().is_some() && snapshot_out.samples().is_none());
            mixed_widths[1] +=
                usize::from(snapshot_in.samples().is_none() && snapshot_out.samples().is_some());
            let block = Continuation::Middle {
                pc_in: 0,
                c: 1,
                t_c: 32,
                pc_out: 0x104,
                r_in: vec![5; Configuration::RV64I.register_count()],
                r_out: vec![6; Configuration::RV64I.register_count()],
                snapshot_in,
                snapshot_out,
            };
            let mut payload = PayloadBuffer::new();
            continuation_payload(&mut payload, &block).unwrap();
            let encoded = payload.encode();
            let bytes = encoded.as_ref();
            let header = 32;
            let words = 4 + 2 * Configuration::RV64I.register_count();
            assert_eq!(
                &bytes[header..header + 8],
                &u64::from(Role::Middle.wire_code()).to_le_bytes()
            );
            let (body, exponents) = bytes[header + 8 * words..]
                .split_last_chunk::<16>()
                .unwrap();
            let (n_in, n_out) = exponents.split_first_chunk::<8>().unwrap();
            let n_out: [u8; 8] = n_out.try_into().unwrap();
            let decode = |n: [u8; 8], bytes: &[u8]| {
                let n = u8::try_from(u64::from_le_bytes(n)).ok()?;
                let (root, suffix) = bytes.split_first_chunk::<32>()?;
                let samples = if suffix.is_empty() {
                    None
                } else {
                    let (samples, trailing) = suffix.as_chunks::<16>();
                    let [first, second] = samples else {
                        return None;
                    };
                    if !trailing.is_empty() {
                        return None;
                    }
                    Some([*first, *second].map(|word| F128::from_raw(u128::from_le_bytes(word))))
                };
                SnapshotIdentity::new(n, *root, samples).ok()
            };
            let parses: Vec<_> = [32, 64]
                .into_iter()
                .filter_map(|width| {
                    let (left, right) = body.split_at_checked(width)?;
                    Some((decode(*n_in, left)?, decode(n_out, right)?))
                })
                .collect();
            assert_eq!(parses, [(snapshot_in, snapshot_out)]);
        }
    }
    assert!(mixed_widths.into_iter().all(|count| count > 0));
}

// keep: (d) chunk seals match the reference transcript
#[test]
fn chunk_seal_is_the_next_32_byte_window() {
    let (session, seed, instance) = fixture();
    let mut prover = BinaryJoltTranscript::from_session(&session);
    let mut verifier = BinaryJoltVerifierTranscript::from_session(&session);
    let mut reference = StockKeccakInspection::new(&seed);
    reference.absorb(&instance);
    let mut expected = [0; 32];
    reference.squeeze(&mut expected);
    assert_eq!(continuation::seal(&mut prover).unwrap(), expected);
    assert_eq!(continuation::seal(&mut verifier).unwrap(), expected);
    assert_eq!(inspect_prover_lane(&prover), reference.inspect());
    assert_eq!(inspect_verifier_lane(&verifier), reference.inspect());
}

// keep: (d) snapshot certificates absorb fields in specification order
#[test]
fn certificate_preamble_matches_the_complete_ordered_word_inventory() {
    let identity = Identity::new(Configuration::RV64I, ProgramMode::Committed, 3);
    let context = SnapshotContext {
        identity,
        key_digest: [7; 32],
        cut: 1,
    };
    let requests: [SnapshotRequest; 2] = std::array::from_fn(|side| SnapshotRequest {
        chunk: side as u32,
        snapshot: SnapshotIdentity::new(5, [9; 32], None).unwrap(),
        row_point: (0..3)
            .map(|i| F128::from_raw(10 * side as u128 + i))
            .collect(),
        column_point: std::array::from_fn(|i| F128::from_raw(20 * side as u128 + i as u128)),
        columns: Box::new(std::array::from_fn(|i| {
            F128::from_raw(300 * side as u128 + i as u128)
        })),
    });
    let seals = [[11; 32], [13; 32]];
    let actual: BinaryJoltVerifierTranscript<'_> = context
        .transcript(&requests[0], &requests[1], &seals)
        .unwrap();
    // Key, cut, exponent, root, predecessor request, successor request,
    // predecessor seal, successor seal. No length prefixes.
    let mut bytes = Vec::new();
    bytes.extend_from_slice(&[7; 32]);
    bytes.extend_from_slice(&1_u64.to_le_bytes());
    bytes.extend_from_slice(&5_u64.to_le_bytes());
    bytes.extend_from_slice(&[9; 32]);
    for request in &requests {
        for field in request
            .row_point
            .iter()
            .chain(std::iter::once(&request.column_point[7]))
            .chain(request.columns.iter())
        {
            bytes.extend_from_slice(&field.to_raw().to_le_bytes());
        }
    }
    bytes.extend_from_slice(&seals[0]);
    bytes.extend_from_slice(&seals[1]);
    let mut reference = StockKeccakInspection::new(&identity.snapshot_certificate_session_id());
    reference.absorb(&bytes);
    assert_eq!(inspect_verifier_lane(&actual), reference.inspect());
}

// keep: (d) WHIR sessions begin directly with the first instance word.
#[test]
fn whir_instance_starts_with_geometry() {
    let mut instance = PayloadBuffer::new();
    instance.push(&Word::new(14, 31).unwrap());
    assert_eq!(instance.encode().as_ref(), 14_u64.to_le_bytes());
}

// keep: (d) Only the optional continuation and the advised digest have literal separators.
#[test]
fn continuation_tags_match_literal_padded_words() {
    for (tag, literal) in [
        (ProtocolTag::Continuation, "binary-jolt/continuation/v1"),
        (ProtocolTag::AdvisedExecution, "binary-jolt/advised-exec/v1"),
    ] {
        let encoded = tag.encode();
        let bytes = encoded.as_ref();
        assert_eq!(&bytes[..literal.len()], literal.as_bytes());
        assert!(bytes[literal.len()..].iter().all(|&byte| byte == 0));
    }
}

// keep: (d) The integer payload contains exactly the positional field words.
#[test]
fn integer_payload_has_no_label() {
    let values = [7_u128, 12];
    let payload = Integers128::new(&values, 2).unwrap();
    assert_eq!(
        payload.encode().as_ref(),
        values.map(u128::to_le_bytes).concat()
    );
}

mod sha3_fixtures {
    use super::*;
    use binary_jolt_transcript::LaneInspection;
    use serde_json::Value;
    use sha3::{Digest, Sha3_256};

    use jolt_transcript::VerifierTranscript;
    use spongefish::Transcript as _;
    use std::fmt::Write;

    fn hex(bytes: &[u8]) -> String {
        let mut result = String::with_capacity(bytes.len() * 2);
        for byte in bytes {
            write!(result, "{byte:02x}").unwrap();
        }
        result
    }
    fn decode<const N: usize>(text: &str) -> [u8; N] {
        assert_eq!(text.len(), 2 * N);
        std::array::from_fn(|i| {
            u8::from_str_radix(text.get(2 * i..2 * i + 2).unwrap(), 16).unwrap()
        })
    }

    fn vectors() -> Value {
        serde_json::from_str(include_str!("../../tests/vectors/session_vectors.json")).unwrap()
    }

    // keep: (d) session identities match the frozen configuration vectors
    #[test]
    fn identity_kats_cover_all_profiles_modes_parameter_sets_and_static_sessions() {
        let table = vectors();
        let expected = &table["0"];
        let mut grid = Vec::new();
        for static_key in [false, true] {
            for configuration in Configuration::ALL {
                for mode in [ProgramMode::Public, ProgramMode::Committed] {
                    for parameter in 1..=6 {
                        grid.extend_from_slice(
                            &Identity::new(configuration, mode, parameter).session_id(static_key),
                        );
                    }
                }
            }
        }
        assert_eq!(
            hex(&Sha3_256::digest(&grid)),
            expected["identity_grid_sha3"].as_str().unwrap()
        );
        let (session, seed, instance) = fixture();
        assert_eq!(hex(&seed), expected["proof_session"].as_str().unwrap());
        assert_eq!(
            hex(&Identity::new(Configuration::RV64I, ProgramMode::Committed, 1).session_id(true)),
            expected["static_session"].as_str().unwrap()
        );
        let prover = BinaryJoltTranscript::from_session(&session);
        let verifier = BinaryJoltVerifierTranscript::from_session(&session);
        let mut reference = StockKeccakInspection::new(&seed);
        reference.absorb(&instance);
        assert_eq!(inspect_prover_lane(&prover), reference.inspect());
        assert_eq!(inspect_verifier_lane(&verifier), reference.inspect());
        assert_eq!(inspect_prover_lane(&prover).squeeze_pos, LANE_RATE_BYTES);
    }

    fn assert_frozen_state(actual: LaneInspection, expected: &Value) {
        let bytes: Vec<_> = actual
            .lanes
            .iter()
            .flat_map(|lane| lane.to_le_bytes())
            .collect();
        assert_eq!(hex(&bytes), expected["lanes"].as_str().unwrap());
        assert_eq!(
            actual.absorb_pos as u64,
            expected["absorb_pos"].as_u64().unwrap()
        );
        assert_eq!(
            actual.squeeze_pos as u64,
            expected["squeeze_pos"].as_u64().unwrap()
        );
    }

    // keep: (d) scheduled rounds match the frozen transcript vectors
    #[test]
    fn frozen_scheduled_round_spec_vectors_match_spongefish_and_native() {
        let table = vectors();
        let (session, seed, instance) = fixture();
        for row in table["0"]["scheduled_rounds"].as_array().unwrap() {
            let fields: Vec<_> = row["fields"]
                .as_array()
                .unwrap()
                .iter()
                .map(|field| F128::from_raw(u128::from_le_bytes(decode(field.as_str().unwrap()))))
                .collect();
            let bits = u32::try_from(row["bits"].as_u64().unwrap()).unwrap();
            let absorbed = usize::try_from(row["absorbed_words"].as_u64().unwrap()).unwrap();
            let squeezed = usize::try_from(row["squeezed_words"].as_u64().unwrap()).unwrap();
            let mut prover = BinaryJoltTranscript::from_session(&session);
            let _: F128 = prover.challenge().unwrap();
            prover.public_message_as(&vec![0xa7; absorbed * 8], |v| v.as_slice());
            let () = prover.verifier_message_as(squeezed * 8, |_| ());
            assert_frozen_state(inspect_prover_lane(&prover), &row["before"]);
            append_scheduled_round(&mut prover, &fields);
            let mut reference = reference_prefix(&seed, &instance, absorbed, squeezed, &fields);
            assert_frozen_state(reference.inspect(), &row["round"]);
            assert_frozen_state(inspect_prover_lane(&prover), &row["round"]);
            let nonce = row["nonce"].as_u64();
            if let Some(nonce) = nonce {
                reference.absorb(&nonce.to_le_bytes());
                let mut check = [0; 8];
                reference.squeeze(&mut check);
                assert_eq!(hex(&check), row["check"].as_str().unwrap());
            }
            assert_eq!(prover.public_grind(bits).unwrap(), nonce);
            let actual: F128 = prover.challenge().unwrap();
            let mut expected = [0; 16];
            reference.squeeze(&mut expected);
            assert_eq!(hex(&expected), row["challenge"].as_str().unwrap());
            assert_eq!(actual.to_raw().to_le_bytes(), expected);
            assert_frozen_state(reference.inspect(), &row["final"]);
            assert_frozen_state(inspect_prover_lane(&prover), &row["final"]);
        }
    }

    // keep: (d) the frozen native response verifies against the SHA3 session
    #[test]
    fn frozen_sha3_native_proof_verifies() {
        let table = vectors();
        let (session, _, _) = fixture();
        let proof: [u8; 16] = decode(table["0"]["native_response_proof"].as_str().unwrap());
        let mut verifier = session.verifier_with_narg(&proof);
        let expected: F128 = verifier.challenge().unwrap();
        let supplied = VerifierTranscript::prover_message::<[u8; 16]>(&mut verifier).unwrap();
        verifier
            .check(|| supplied == expected.to_raw().to_le_bytes())
            .unwrap();
        verifier.check_eof().unwrap();
    }

    /// The canonical commit session and a certificate session against SHAKE128
    /// over literal preimages, computed with Python
    /// `hashlib.shake_128(domain + epoch.to_bytes(4, 'little') + b''.join(w.to_bytes(8, 'little') for w in words)).digest(32)`.
    /// The commit session's words are fixed at `[digest, profile=1 (RV64I),
    /// committed=1, parameter=1]` under `binary-jolt/snapshot/v1`; the
    /// certificate's are its execution's, here `[digest, 1, 1, 3]` under
    /// `binary-jolt/snapshot-cert/v1`. No domain padding.
    // keep: (d) snapshot session identities match independently hashed preimages
    #[test]
    fn snapshot_identity_literal_preimage_vectors() {
        let [commit, certificate] = [
            "6dc2a7a756cda6261f6b95175f417ee64c3f13c735dd8d1315e7f7000ebbda99",
            "73b6df46403460bf2990329e63a58db227143e720787373c134c06c276d0e4e4",
        ];
        assert_eq!(hex(&Identity::snapshot_commit_session_id()), commit);
        let identity = Identity::new(Configuration::RV64I, ProgramMode::Committed, 3);
        assert_eq!(
            hex(&identity.snapshot_certificate_session_id()),
            certificate
        );
    }
}

// keep: (e) a staged header omits integer declarations but its first draw must bind them
#[test]
fn staged_record_binding() {
    use crate::format::RecordBlock;
    use binary_jolt_arith::{
        family::capacity::{RecordEntry, RecordType},
        integer::MOpcode,
        keccak::KeccakPartition,
        Addon,
    };
    let identity = Identity::new(
        Configuration::RV64I.with(Addon::Xkeccak).with(Addon::M),
        ProgramMode::Committed,
        3,
    );
    let draw = |capacity, count| {
        let records = RecordEntries::new([
            RecordEntry::new(RecordType::Keccak(KeccakPartition::Sponge), 1, None).unwrap(),
            RecordEntry::new(RecordType::M(MOpcode::MUL), capacity, Some(count)).unwrap(),
        ])
        .unwrap();
        let mut wire = Vec::new();
        RecordBlock::Flags.write(&records, &mut wire);
        assert_eq!(wire, [1, 2, 1, 0, 0, 0]);
        assert_eq!(
            RecordBlock::Flags.read_bound(&wire, &records).unwrap(),
            &[] as &[u8]
        );
        wire[1] = 1;
        assert!(RecordBlock::Flags.read_bound(&wire, &records).is_err());
        assert!(RecordBlock::Flags.read_bound(&[0], &records).is_err());
        let mut instance = PayloadBuffer::new();
        instance.push_records(&records).unwrap();
        let words = [2, 0x102, 6 | (u64::from(capacity) << 8), u64::from(count)];
        assert_eq!(
            instance.encode().as_ref(),
            words.map(u64::to_le_bytes).as_flattened()
        );
        let mut transcript =
            BinaryJoltVerifierTranscript::from_session(&Session::new(identity, false, instance));
        let challenge: F128 = transcript.challenge().unwrap();
        challenge.to_raw()
    };
    let mut draws: BTreeSet<_> = [17, 18, 20, 32].map(|capacity| draw(capacity, 17)).into();
    assert_eq!(draws.len(), 4);
    assert!(draws.insert(draw(20, 18)));
}
