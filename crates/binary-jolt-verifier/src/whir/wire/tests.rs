use super::{
    Reader, WhirCommitment, WhirLevelMessage, WhirLevelProof, WhirOpeningProof, WhirOpeningSpan,
};
use crate::whir::{
    field::OpeningElement,
    fold::{FoldForm, RoundRecord},
    merkle::Leaves,
};
use crate::{
    commitment::{BitsGeometry, BitsWire, StaticGeometry},
    snapshot::SnapshotCertificate,
    whir::{
        error::{WhirError, WhirPart},
        params::{Level, LevelKind, ParameterSet, Queries, Schedule, TraceOpening},
    },
};
use jolt_field::CanonicalEncoding;
use std::fmt::Debug;

struct Random(u64);

impl Random {
    fn byte(&mut self) -> u8 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0 as u8
    }

    fn lane(&mut self) -> u64 {
        u64::from_le_bytes(std::array::from_fn(|_| self.byte()))
    }

    fn element(&mut self) -> OpeningElement {
        let bytes: [u8; 16] = std::array::from_fn(|_| self.byte());
        OpeningElement::from_bytes_le_checked(&bytes).unwrap()
    }

    fn record(&mut self, level: &Level) -> RoundRecord {
        match level.kind.fold_form() {
            FoldForm::Scalar => RoundRecord::Scalar([self.element(), self.element()]),
            FoldForm::Affine => RoundRecord::Affine(std::array::from_fn(|_| self.element())),
        }
    }

    fn proof(&mut self, schedule: &Schedule) -> WhirOpeningProof {
        let levels = schedule
            .levels()
            .iter()
            .enumerate()
            .map(|(i, level)| {
                let count = match level.queries {
                    Queries::All => 1 << level.d,
                    Queries::Count(queries) => (queries as usize).min(3),
                };
                let message = if i + 1 == schedule.levels().len() {
                    WhirLevelMessage::Final {
                        values: (0..1 << schedule.res()).map(|_| self.element()).collect(),
                        overflow: (0..level.overflow_len()).map(|_| self.element()).collect(),
                    }
                } else {
                    WhirLevelMessage::Intermediate {
                        root: std::array::from_fn(|_| self.byte()),
                        overflow: (0..level.overflow_len()).map(|_| self.element()).collect(),
                        values: (0..schedule.samples_after(i))
                            .map(|_| self.element())
                            .collect(),
                    }
                };
                WhirLevelProof {
                    round_nonces: level
                        .fold_grind_bits
                        .iter()
                        .map(|bits| bits.map(|_| 0))
                        .collect(),
                    batch_nonce: i
                        .checked_sub(1)
                        .and_then(|j| schedule.levels()[j].next_batch_grind_bits)
                        .map(|_| 0),
                    rounds: (0..level.k).map(|_| self.record(level)).collect(),
                    message,
                    nonce: level.grind_bits.map(|_| 0),
                    leaves: Leaves::new(
                        (0..count * level.leaf_bytes / 8)
                            .map(|_| self.lane())
                            .collect(),
                        level.leaf_bytes / 8,
                    )
                    .unwrap(),
                    digests: (0..if level.queries == Queries::All { 0 } else { 3 })
                        .map(|_| std::array::from_fn(|_| self.lane()))
                        .collect(),
                }
            })
            .collect();
        let closing_rounds = (0..schedule.res())
            .map(|_| [self.element(), self.element()])
            .collect();
        WhirOpeningProof {
            parameters: ParameterSet::UNPREFIXED,
            bridge_nonce: schedule.parameters().bridge_grind_bits.map(|_| 0),
            closing_nonces: schedule
                .parameters()
                .closing_grind_bits
                .iter()
                .map(|bits| bits.map(|_| 0))
                .collect(),
            levels,
            closing_rounds,
        }
    }

    fn commitment(&mut self, schedule: &Schedule) -> WhirCommitment {
        WhirCommitment {
            parameters: ParameterSet::UNPREFIXED,
            root: std::array::from_fn(|_| self.byte()),
            samples: (0..schedule.commit_samples())
                .map(|_| self.element())
                .collect(),
        }
    }
}

fn assert_complete_encoding<T: BitsWire + PartialEq + Debug>(value: &T, geometry: BitsGeometry) {
    let mut bytes = Vec::new();
    value.write(&mut bytes);
    assert_eq!(T::read(&bytes, geometry).as_ref(), Some(value));
    for length in 0..bytes.len() {
        assert!(
            T::read(&bytes[..length], geometry).is_none(),
            "prefix {length}"
        );
    }
    for extension in 0..=255 {
        bytes.push(extension);
        assert!(T::read(&bytes, geometry).is_none(), "extension {extension}");
        let _ = bytes.pop();
    }
}

// keep: (e) Commitment preparse rejects invalid geometry and framing
#[test]
fn commitment_preparse_checks_extreme_geometry_and_full_framing() {
    let mut random = Random(19);
    for log_rows in [20, 27] {
        let geometry = BitsGeometry { log_rows };
        for parameters in [ParameterSet::UNPREFIXED, ParameterSet::new(1).unwrap()] {
            let schedule = Schedule::public_trace(geometry, parameters).unwrap();
            let mut commitment = random.commitment(&schedule);
            commitment.parameters = parameters;
            let mut bytes = Vec::new();
            commitment.write(&mut bytes);
            assert_eq!(
                WhirCommitment::first_pass(&bytes, geometry, TraceOpening::Public),
                Some(parameters)
            );
            assert_eq!(WhirCommitment::read(&bytes, geometry), Some(commitment));
            bytes.push(0);
            assert_eq!(
                WhirCommitment::first_pass(&bytes, geometry, TraceOpening::Public),
                None
            );
            bytes.truncate(bytes.len() - 2);
            assert_eq!(
                WhirCommitment::first_pass(&bytes, geometry, TraceOpening::Public),
                None
            );
        }
    }
}

// keep: (e) Commitment decoding rejects the wrong sample count
#[test]
fn commitment_decoding_follows_the_opening_schedule_for_every_parameter_set() {
    let mut random = Random(0x2b7d_91c4_0e65_a3f8);
    // Compatible committed sources preserve the configured level-0
    // sample count: two at a Johnson level 0, none at an exact one.
    for (log_rows, kind, samples) in [(12, LevelKind::Johnson, 2), (6, LevelKind::Exact, 0)] {
        let geometry = BitsGeometry { log_rows };
        for id in 1..=6 {
            let parameters = ParameterSet::new(id).unwrap();
            let prefix = if id == 1 { 0 } else { 2 };
            let schedule = Schedule::public_trace(geometry, parameters).unwrap();
            assert_eq!(schedule.levels()[0].kind, kind, "set {id} at {log_rows}");
            let mut commitment = random.commitment(&schedule);
            commitment.parameters = parameters;
            assert_eq!(commitment.samples.len(), samples, "set {id} at {log_rows}");
            let mut bytes = Vec::new();
            commitment.write(&mut bytes);
            assert_eq!(bytes.len(), prefix + 32 + 16 * samples, "set {id}");
            let mut mismatched = commitment.clone();
            mismatched.samples = if samples == 0 {
                vec![random.element(), random.element()]
            } else {
                vec![]
            };
            let mut mismatched_bytes = Vec::new();
            mismatched.write(&mut mismatched_bytes);
            let committed = TraceOpening::Committed {
                statics: StaticGeometry::new(1, 22).unwrap(),
            };
            for opening in [committed, TraceOpening::Public] {
                assert_eq!(
                    WhirCommitment::first_pass(&bytes, geometry, opening),
                    Some(parameters),
                    "set {id} at {log_rows}"
                );
                assert_eq!(
                    WhirCommitment::read_for(&bytes, geometry, opening),
                    Some(commitment.clone()),
                    "set {id} at {log_rows}"
                );
                assert_eq!(
                    WhirCommitment::first_pass(&mismatched_bytes, geometry, opening),
                    None,
                    "set {id} at {log_rows}"
                );
                assert_eq!(
                    WhirCommitment::read_for(&mismatched_bytes, geometry, opening),
                    None,
                    "set {id} at {log_rows}"
                );
            }
        }
    }
}

// keep: (e) Root-only commitments reject alternate encodings
#[test]
fn root_only_commitments_reject_legacy_samples_and_wrong_parameter_prefixes() {
    let geometry = BitsGeometry { log_rows: 6 };
    for id in 1..=6 {
        let parameters = ParameterSet::new(id).unwrap();
        let value = WhirCommitment {
            parameters,
            root: [23; 32],
            samples: vec![],
        };
        let mut bytes = Vec::new();
        value.write(&mut bytes);
        assert_eq!(bytes.len(), if id == 1 { 32 } else { 34 });
        assert_eq!(WhirCommitment::read(&bytes, geometry), Some(value));
        bytes.extend_from_slice(&[0; 24]);
        assert!(WhirCommitment::read(&bytes, geometry).is_none());
    }
    for id in [0, 1, 11, u8::MAX] {
        let mut bytes = vec![0xff, id];
        bytes.extend_from_slice(&[23; 32]);
        assert!(WhirCommitment::read(&bytes, geometry).is_none());
    }
    let schedule = Schedule::public_trace(geometry, ParameterSet::UNPREFIXED).unwrap();
    let mut random = Random(0x562f_0143_411c_e291);
    let mut bytes = Vec::new();
    random.proof(&schedule).write(&mut bytes);
    // A legacy 24-byte element adds eight bytes at each symbol boundary.
    drop(bytes.splice(18..18, [0; 8]));
    assert!(WhirOpeningProof::read(&bytes, geometry).is_none());
}

/// Each auxiliary set round-trips its prefixed commitment and its selected
/// opening in public mode at its first, smallest Johnson and last rows, has
/// no row past the domain cap, and has no committed mode.
// keep: (e) Auxiliary parameter sets reject committed-mode openings
#[test]
fn auxiliary_sets_round_trip_in_public_mode_only() {
    let mut random = Random(0x7a0d_c3e1_5b29_4f86);
    let committed = TraceOpening::Committed {
        statics: StaticGeometry::new(1, 22).unwrap(),
    };
    for id in 7..=10 {
        let parameters = ParameterSet::new(id).unwrap();
        let last = 36 - usize::from(parameters.log_inverse_rate());
        for log_rows in [1, 6, 12, last] {
            let geometry = BitsGeometry { log_rows };
            let schedule = Schedule::public_trace(geometry, parameters).unwrap();
            let mut commitment = random.commitment(&schedule);
            commitment.parameters = parameters;
            let mut bytes = Vec::new();
            commitment.write(&mut bytes);
            assert_eq!(bytes[..2], [0xff, id], "set {id} at {log_rows}");
            let public = TraceOpening::Public;
            assert_eq!(
                WhirCommitment::read_for(&bytes, geometry, public),
                Some(commitment.clone()),
                "set {id} at {log_rows}"
            );
            assert_eq!(
                WhirCommitment::read_for(&bytes, geometry, committed),
                None,
                "set {id} at {log_rows}"
            );
            let mut proof = random.proof(&schedule);
            proof.parameters = parameters;
            assert_eq!(proof.validate(&schedule), Ok(()));
            let mut proof_bytes = Vec::new();
            proof.write(&mut proof_bytes);
            assert_eq!(
                WhirOpeningProof::read_with_parameters(&proof_bytes, geometry, parameters),
                Some(proof),
                "set {id} at {log_rows}"
            );
        }
        let beyond = BitsGeometry { log_rows: last + 1 };
        assert!(Schedule::public_trace(beyond, parameters).is_err());
    }
}

// keep: (e) Snapshot packets are bounded and word-sized for every admitted exponent
#[test]
fn snapshot_wire_is_canonical_at_every_admitted_exponent() {
    let mut random = Random(0x4e8b_26c1_749a_015d);
    for n in 5..=31 {
        let schedule = Schedule::snapshot(usize::from(n) - 2).unwrap();
        let mut opening = Vec::new();
        random
            .proof(&schedule)
            .write_snapshot(&mut opening, usize::from(n) - 2)
            .unwrap();
        let certificate = SnapshotCertificate { opening };
        let mut bytes = certificate.to_bytes(n).unwrap();
        let decoded = SnapshotCertificate::from_bytes(n, &bytes).unwrap();
        assert_eq!(decoded, certificate);
        assert_eq!(decoded.to_bytes(n).unwrap(), bytes);
        for length in (0..bytes.len()).filter(|n| *n == 0 || !n.is_multiple_of(8)) {
            assert!(SnapshotCertificate::from_bytes(n, &bytes[..length]).is_err());
        }
        for suffix in 0..=u8::MAX {
            bytes.push(suffix);
            assert!(SnapshotCertificate::from_bytes(n, &bytes).is_err());
            let _ = bytes.pop();
        }
        let cap = SnapshotCertificate::check_bytes(n, &bytes).unwrap() as usize;
        bytes.resize((cap / 8 + 1) * 8, 0);
        assert!(SnapshotCertificate::from_bytes(n, &bytes).is_err());
    }
    for n in (0..5).chain(32..=u8::MAX) {
        assert!(SnapshotCertificate::from_bytes(n, &[]).is_err());
    }
}

// keep: (e) WHIR codecs reject truncation and trailing bytes
#[test]
fn wire_roundtrips_prefixes_and_all_one_byte_extensions_t1_through_t14() {
    let mut random = Random(0x48e6_470d_2367_0b91);
    for log_rows in 1..=14 {
        let geometry = BitsGeometry { log_rows };
        let schedule = Schedule::public_trace(geometry, ParameterSet::UNPREFIXED).unwrap();
        let commitment = random.commitment(&schedule);
        let proof = random.proof(&schedule);
        assert_eq!(commitment.validate(&schedule), Ok(()));
        assert_eq!(proof.validate(&schedule), Ok(()));
        assert_complete_encoding(&commitment, geometry);
        assert_complete_encoding(&proof, geometry);
    }
}

// keep: (e) Borrowed opening parsing rejects truncation and trailing bytes
#[test]
fn borrowed_opening_prefix_excludes_trailing_bytes() {
    let mut random = Random(0xe701_4d94_3c39_0821);
    let geometry = BitsGeometry { log_rows: 20 };
    let schedule = Schedule::public_trace(geometry, ParameterSet::UNPREFIXED).unwrap();
    let proof = random.proof(&schedule);
    let mut bytes = Vec::new();
    proof.write(&mut bytes);
    let end = bytes.len();
    bytes.push(0);

    let span = WhirOpeningSpan::read_prefix(&bytes, &schedule).unwrap();
    assert_eq!(span.as_bytes(), &bytes[..end]);
    assert!(WhirOpeningProof::first_pass(&bytes, &schedule).is_none());
    assert!(WhirOpeningSpan::read_prefix(&bytes[..end - 1], &schedule).is_none());
}

// keep: (e) Oversized wire lengths fail before allocation
#[test]
fn wire_length_bounds_reject_in_the_allocation_free_pass() {
    let mut random = Random(0xe701_4d94_3c39_0821);
    for log_rows in [1, 6, 10, 11, 14, 18, 20] {
        let geometry = BitsGeometry { log_rows };
        let schedule = Schedule::public_trace(geometry, ParameterSet::UNPREFIXED).unwrap();
        let proof = random.proof(&schedule);
        let mut bytes = Vec::new();
        proof.write(&mut bytes);
        assert_eq!(WhirOpeningProof::first_pass(&bytes, &schedule), Some(()));
        let mut reader = Reader::new(&bytes);
        let _bridge = reader
            .optional_nonce(schedule.parameters().bridge_grind_bits)
            .unwrap();
        for (i, (level, value)) in schedule.levels().iter().zip(&proof.levels).enumerate() {
            let batch_bits = i
                .checked_sub(1)
                .and_then(|j| schedule.levels()[j].next_batch_grind_bits);
            let _batch = reader.optional_nonce(batch_bits).unwrap();
            for &bits in &level.fold_grind_bits {
                reader.skip(16 * level.kind.fold_form().slots()).unwrap();
                let _round = reader.optional_nonce(bits).unwrap();
            }
            reader
                .skip(if i + 1 == schedule.levels().len() {
                    16 * ((1 << schedule.res()) + level.overflow_len())
                } else {
                    32 + 16 * (level.overflow_len() + schedule.samples_after(i))
                })
                .unwrap();
            let _positions = reader.optional_nonce(level.grind_bits).unwrap();
            let count_offset = reader.offset;
            let count = value.leaves.len();
            let invalid = match level.queries {
                Queries::All => [0, (count - 1) as u32, (count + 1) as u32, u32::MAX],
                Queries::Count(queries) => [0, queries + 1, (1u32 << level.d) + 1, u32::MAX],
            };
            for length in invalid {
                let mut malformed = bytes.clone();
                malformed[count_offset..count_offset + 4].copy_from_slice(&length.to_le_bytes());
                assert_eq!(WhirOpeningProof::first_pass(&malformed, &schedule), None);
                assert!(WhirOpeningProof::read(&malformed, geometry).is_none());
                // The same invalid header is rejected without supplying its purported body.
                malformed.truncate(count_offset + 4);
                assert_eq!(WhirOpeningProof::first_pass(&malformed, &schedule), None);
            }
            reader.skip(4 + count * level.leaf_bytes).unwrap();
            let offset = reader.offset;
            let invalid = match level.queries {
                Queries::All => [1, u32::MAX],
                Queries::Count(_) => [(count * level.d + 1) as u32, u32::MAX],
            };
            for length in invalid {
                let mut malformed = bytes.clone();
                malformed[offset..offset + 4].copy_from_slice(&length.to_le_bytes());
                assert_eq!(WhirOpeningProof::first_pass(&malformed, &schedule), None);
                assert!(WhirOpeningProof::read(&malformed, geometry).is_none());
                malformed.truncate(offset + 4);
                assert_eq!(WhirOpeningProof::first_pass(&malformed, &schedule), None);
            }
            reader.skip(4 + 32 * value.digests.len()).unwrap();
        }
    }
}

// keep: (e) WHIR parsing admits only canonical encodings
#[test]
fn wire_accepted_mutations_and_random_strings_have_unique_encodings() {
    let mut random = Random(0x201d_e759_918b_530c);
    let geometry = BitsGeometry { log_rows: 6 };
    let schedule = Schedule::public_trace(geometry, ParameterSet::UNPREFIXED).unwrap();
    let mut bytes = Vec::new();
    random.proof(&schedule).write(&mut bytes);
    for position in 0..bytes.len() {
        for difference in 1..=u8::MAX {
            bytes[position] ^= difference;
            if let Some(decoded) = WhirOpeningProof::read(&bytes, geometry) {
                let mut canonical = Vec::new();
                decoded.write(&mut canonical);
                assert_eq!(canonical, bytes);
            }
            bytes[position] ^= difference;
        }
    }
    for trial in 0..10_000 {
        let length = (usize::from(random.byte()) << 4) | usize::from(random.byte());
        let bytes: Vec<u8> = (0..length).map(|_| random.byte()).collect();
        let geometry = BitsGeometry {
            log_rows: trial % 35,
        };
        if let Some(decoded) = WhirOpeningProof::read(&bytes, geometry) {
            let mut canonical = Vec::new();
            decoded.write(&mut canonical);
            assert_eq!(canonical, bytes);
        }
        if let Some(decoded) = WhirCommitment::read(&bytes, geometry) {
            let mut canonical = Vec::new();
            decoded.write(&mut canonical);
            assert_eq!(canonical, bytes);
        }
    }
}

// keep: (e) WHIR rejects partial nonce words and checks the bound before narrowing
#[test]
fn native_whir_rounds_have_no_wire_count_and_nonces_are_fixed_words() {
    let geometry = BitsGeometry { log_rows: 6 };
    let schedule = Schedule::public_trace(geometry, ParameterSet::UNPREFIXED).unwrap();
    let mut random = Random(0x17a9_9033_4eda_650b);
    let proof = random.proof(&schedule);
    let mut bytes = Vec::new();
    proof.write(&mut bytes);
    assert_eq!(&bytes[..8], &0_u64.to_le_bytes());
    let round_bytes: Vec<_> = proof.levels[0].rounds[0]
        .values()
        .iter()
        .flat_map(|value| value.to_raw().to_le_bytes())
        .collect();
    assert_eq!(&bytes[8..40], round_bytes);
    assert_eq!(WhirOpeningProof::read(&bytes, geometry), Some(proof));
    let reject = |bytes: &[u8]| {
        assert!(WhirOpeningProof::first_pass(bytes, &schedule).is_none());
        assert!(WhirOpeningProof::read(bytes, geometry).is_none());
    };
    let mut short_bridge = bytes.clone();
    drop(short_bridge.splice(..8, [0x80, 0]));
    reject(&short_bridge);
    for tail in 0..8 {
        reject(&bytes[..tail]);
        reject(&bytes[..bytes.len() - 8 + tail]);
    }
    let bound = schedule
        .parameters()
        .bridge_grind_bits
        .unwrap()
        .nonce_bound();
    bytes[..8].copy_from_slice(&(bound - 1).to_le_bytes());
    let decoded = WhirOpeningProof::read(&bytes, geometry).unwrap();
    assert_eq!(decoded.bridge_nonce.map(u64::from), Some(bound - 1));
    for invalid in [bound, 1_u64 << 32, u64::MAX] {
        bytes[..8].copy_from_slice(&invalid.to_le_bytes());
        reject(&bytes);
    }
}

// keep: (e) the same closing nonce is valid only when this trace runs last
#[test]
fn auxiliary_opening_moves_the_terminal_nonce_bound() {
    let geometry = BitsGeometry { log_rows: 6 };
    let set = ParameterSet::UNPREFIXED;
    let mut proof = Random(42).proof(&Schedule::public_trace(geometry, set).unwrap());
    *proof.closing_nonces.last_mut().unwrap() = Some(256);
    let mut bytes = Vec::new();
    proof.write(&mut bytes);
    assert_eq!(WhirOpeningProof::read(&bytes, geometry), Some(proof));
    let prefix = TraceOpening::BeforeAuxiliary;
    assert!(WhirOpeningProof::read_for(&bytes, geometry, set, prefix).is_none());
    let schedule = Schedule::nonterminal_trace(geometry, set).unwrap();
    assert!(WhirOpeningProof::first_pass(&bytes, &schedule).is_none());
}

// keep: (e) Opening decoding rejects alternate fixed-word encodings
#[test]
fn wire_fixed_words_are_little_endian_and_have_no_alternative_form() {
    let geometry = BitsGeometry { log_rows: 1 };
    let mut random = Random(0x17a9_9033_4eda_650b);
    let schedule = Schedule::public_trace(geometry, ParameterSet::UNPREFIXED).unwrap();
    let proof = random.proof(&schedule);
    let mut bytes = Vec::new();
    proof.write(&mut bytes);
    assert_eq!(&bytes[72..76], &[8, 0, 0, 0]);
    assert_eq!(&bytes[204..208], &[0, 0, 0, 0]);
    bytes[72..76].copy_from_slice(&[0, 0, 0, 8]);
    assert!(WhirOpeningProof::read(&bytes, geometry).is_none());
    bytes[72..76].copy_from_slice(&[8, 0, 0, 0]);
    bytes.insert(76, 0);
    assert!(WhirOpeningProof::read(&bytes, geometry).is_none());
}

// keep: (e) Malformed WHIR shapes report the first validation fault
#[test]
fn typed_wire_shapes_report_the_first_fault() {
    let mut random = Random(0x592a_b571_192e_0445);
    let schedule =
        Schedule::public_trace(BitsGeometry { log_rows: 6 }, ParameterSet::UNPREFIXED).unwrap();
    let mut commitment = random.commitment(&schedule);
    commitment.samples.push(random.element());
    assert_eq!(
        commitment.validate(&schedule),
        Err(WhirError::Shape {
            part: WhirPart::CommitSamples,
            expected: 0,
            actual: 1,
        })
    );
    let original = random.proof(&schedule);
    let mut proof = original.clone();
    proof.levels.clear();
    assert_eq!(
        proof.validate(&schedule),
        Err(WhirError::Shape {
            part: WhirPart::Levels,
            expected: 1,
            actual: 0,
        })
    );
    let mut proof = original.clone();
    let _ = proof.levels[0].rounds.pop();
    assert_eq!(
        proof.validate(&schedule),
        Err(WhirError::Shape {
            part: WhirPart::Rounds,
            expected: 4,
            actual: 3,
        })
    );
    let mut proof = original.clone();
    if let WhirLevelMessage::Final { values, .. } = &mut proof.levels[0].message {
        let _ = values.pop();
    }
    assert_eq!(
        proof.validate(&schedule),
        Err(WhirError::Shape {
            part: WhirPart::FinalValues,
            expected: 8,
            actual: 7,
        })
    );
    let mut proof = original.clone();
    let leaves = &proof.levels[0].leaves;
    proof.levels[0].leaves = Leaves::new(leaves.lanes()[..31 * leaves.len()].to_vec(), 31).unwrap();
    assert_eq!(
        proof.validate(&schedule),
        Err(WhirError::Shape {
            part: WhirPart::Leaves,
            expected: 256,
            actual: 248,
        })
    );
    let mut proof = original.clone();
    let _ = proof.closing_rounds.pop();
    assert_eq!(
        proof.validate(&schedule),
        Err(WhirError::Shape {
            part: WhirPart::Rounds,
            expected: 3,
            actual: 2,
        })
    );
    let mut proof = original;
    proof.levels[0].message = WhirLevelMessage::Intermediate {
        root: [0; 32],
        overflow: vec![],
        values: vec![],
    };
    assert_eq!(
        proof.validate(&schedule),
        Err(WhirError::Shape {
            part: WhirPart::Levels,
            expected: 1,
            actual: 0,
        })
    );
}

// keep: (e) Explicit-schedule decoding rejects a mismatched final fold
#[cfg(feature = "test-utils")]
#[test]
fn wire_explicit_last_fold_three_roundtrips() {
    let geometry = BitsGeometry { log_rows: 11 };
    let schedule = Schedule::from_levels(
        geometry,
        &[(5, 7, 8, Queries::All, None), (3, 4, 7, Queries::All, None)],
    )
    .unwrap();
    let mut random = Random(0x7311_27ab_09fa_6201);
    let commitment = random.commitment(&schedule);
    let proof = random.proof(&schedule);
    assert_eq!(proof.levels[1].leaves.width(), 16);
    assert_eq!(proof.validate(&schedule), Ok(()));
    let mut bytes = Vec::new();
    commitment.write(&mut bytes);
    assert_eq!(
        WhirCommitment::read_with_schedule(&bytes, &schedule),
        Some(commitment)
    );
    bytes.clear();
    proof.write_with_schedule(&mut bytes, Some(&schedule));
    assert_eq!(
        WhirOpeningProof::read_with_schedule(&bytes, &schedule),
        Some(proof)
    );
}

// keep: (e) Commitment decoding rejects an unselected parameter set
#[test]
fn admitted_commitment_set_rejects_a_recognized_alternate_before_its_schedule() {
    use crate::admission::descriptor::DomainError;
    use crate::error::ProofDecodeError;

    let geometry = BitsGeometry { log_rows: 6 };
    let opening = TraceOpening::Public;
    for id in 1..=6 {
        let commitment = WhirCommitment {
            parameters: ParameterSet::new(id).unwrap(),
            root: [23; 32],
            samples: vec![],
        };
        let mut bytes = Vec::new();
        commitment.write(&mut bytes);
        let expected = if id == 1 {
            Ok(())
        } else {
            Err(ProofDecodeError::Descriptor(DomainError::Context(
                "parameter set",
            )))
        };
        assert_eq!(
            WhirCommitment::check_admitted_parameter_set(&bytes, geometry, opening, 1),
            expected,
        );
        assert_eq!(
            WhirCommitment::read_for(&bytes, geometry, opening),
            Some(commitment)
        );
    }
}

// keep: (e) Nonce decoding enforces the class difficulty cap
#[test]
fn nonce_for_a_difficulty_above_the_class_maximum_is_rejected() {
    use crate::grinding::policy::DEFAULT_MAX_BITS;

    use crate::{grinding::GrindBits, native_nonce};

    let geometry = BitsGeometry { log_rows: 20 };
    let schedule = Schedule::new(geometry).unwrap();
    let mut random = Random(21);
    let mut proof = random.proof(&schedule);
    proof.parameters = ParameterSet::default();
    // This nonce is in range for a 21-bit site and outside the range of all
    // sites admitted by the default class.
    let nonce = 1u32 << (DEFAULT_MAX_BITS + 7);
    let mut bytes = Vec::new();
    proof.write_with_schedule(&mut bytes, Some(&schedule));
    assert_eq!(
        WhirOpeningProof::read_with_parameters(&bytes, geometry, ParameterSet::default()),
        Some(proof.clone())
    );
    let mut above_maximum = Vec::new();
    native_nonce::write(
        &mut above_maximum,
        GrindBits::new(DEFAULT_MAX_BITS + 1).unwrap(),
        nonce,
    )
    .unwrap();
    bytes[..8].copy_from_slice(&above_maximum);
    assert!(
        WhirOpeningProof::read_with_parameters(&bytes, geometry, ParameterSet::default()).is_none()
    );
    proof.bridge_nonce = Some(nonce);
    assert!(matches!(
        proof.validate(&schedule),
        Err(WhirError::NonceShape { .. })
    ));
}
