#![expect(
    clippy::unwrap_used,
    reason = "the epoch-3 refusal test decodes the checked-in block key"
)]

use super::*;

// keep: (d) the shared prefix writer emits the epoch in little-endian order
#[test]
fn writes_epoch_in_little_endian_order() {
    let mut bytes = Vec::new();
    write_prefix(&mut bytes, b"BJKY", 0x0102_0304, KeyKind::Registered as u8);
    assert_eq!(bytes, b"BJKY\x04\x03\x02\x01\x02");
}

// keep: (d) the proof and key kind bytes match the epoch grammar
#[test]
fn registered_kinds_keep_their_numbers() {
    for (id, kind) in [
        (2, ProofKind::RegisteredNative),
        (3, ProofKind::Integer),
        (4, ProofKind::Bigint),
        (5, ProofKind::StagedNative),
        (6, ProofKind::Arithmetic),
        (7, ProofKind::Advised),
    ] {
        let mut wire = b"BJPF".to_vec();
        wire.extend(FORMAT_EPOCH.to_le_bytes());
        wire.extend([id, 255]);
        assert_eq!(ProofKind::inspect(&wire), Ok((kind, [255].as_slice())));
        let mut actual = Vec::new();
        kind.write(&mut actual);
        actual.push(255);
        assert_eq!(actual, wire);
    }
    {
        let (id, kind) = (2, KeyKind::Registered);
        let mut wire = b"BJKY".to_vec();
        wire.extend(FORMAT_EPOCH.to_le_bytes());
        wire.extend([id, 255]);
        assert_eq!(KeyKind::inspect(&wire), Ok((kind, [255].as_slice())));
        let mut actual = Vec::new();
        kind.write(&mut actual);
        actual.push(255);
        assert_eq!(actual, wire);
    }
}

// keep: (e) an epoch-3 object must never enter an Epoch 1 body decoder
#[test]
fn epoch_three_objects_are_refused_at_the_prefix() {
    use crate::admission::descriptor::rows;
    use crate::admission::{descriptor::TEST_CONTINUATIONS, Admission};
    use crate::key::{KeyError, ProgramKey};
    use crate::whir::WhirBits;
    use binary_jolt_arith::{Addon, Configuration};

    let wrong_epoch = FormatError::WrongEpoch {
        expected: 1,
        received: 3,
    };
    let set_epoch_three = |wire: &mut [u8]| {
        for (byte, epoch) in wire.iter_mut().skip(4).zip(3u32.to_le_bytes()) {
            *byte = epoch;
        }
    };
    for kind in [
        ProofKind::RegisteredNative,
        ProofKind::Integer,
        ProofKind::Bigint,
        ProofKind::StagedNative,
        ProofKind::Arithmetic,
        ProofKind::Advised,
    ] {
        let mut prefix = Vec::new();
        kind.write(&mut prefix);
        assert_eq!(ProofKind::inspect(&prefix), Ok((kind, [].as_slice())));
        set_epoch_three(&mut prefix);
        assert_eq!(ProofKind::inspect(&prefix), Err(wrong_epoch));
    }
    {
        let kind = KeyKind::Registered;
        let mut prefix = Vec::new();
        kind.write(&mut prefix);
        assert_eq!(KeyKind::inspect(&prefix), Ok((kind, [].as_slice())));
        set_epoch_three(&mut prefix);
        assert_eq!(KeyKind::inspect(&prefix), Err(wrong_epoch));
    }

    let row = rows::scoped_eth_block(Configuration::ALL_ON.with(Addon::Xbigint)).unwrap();
    let admission = Admission::admit(TEST_CONTINUATIONS, &row.encode()).unwrap();
    let decode = |bytes: &[u8]| {
        ProgramKey::<WhirBits>::from_bytes_descriptor(&(), row.digest(), bytes, &admission)
    };
    let mut key = include_bytes!("statement/bigint/shapes/block-key.bin").to_vec();
    assert!(decode(&key).is_ok());
    set_epoch_three(&mut key);
    assert!(matches!(decode(&key), Err(KeyError::Format(error)) if error == wrong_epoch));
}

// keep: (e) epoch-4 proof and key bytes must fail before reading the record header
#[test]
fn epoch_four_objects_are_refused_at_the_prefix() {
    let wrong_epoch = FormatError::WrongEpoch {
        expected: 1,
        received: 4,
    };
    for id in 2..=7 {
        let mut proof = b"BJPF\x04\0\0\0".to_vec();
        proof.push(id);
        assert_eq!(ProofKind::inspect(&proof), Err(wrong_epoch));
    }
    assert_eq!(KeyKind::inspect(b"BJKY\x04\0\0\0\x02"), Err(wrong_epoch));
}

// keep: (e) an unknown kind cannot reach either body grammar
#[test]
fn unknown_kinds_are_rejected_before_the_body() {
    let [e0, e1, e2, e3] = FORMAT_EPOCH.to_le_bytes();
    for id in [0, 1, 8, 255] {
        let wire = [b'B', b'J', b'P', b'F', e0, e1, e2, e3, id];
        assert_eq!(
            ProofKind::RegisteredNative.read(&wire),
            Err(FormatError::UnknownKind(id))
        );
    }
    for id in [0, 1, 3, 255] {
        let wire = [b'B', b'J', b'K', b'Y', e0, e1, e2, e3, id];
        assert_eq!(
            KeyKind::Registered.read(&wire),
            Err(FormatError::UnknownKind(id))
        );
    }
}

// keep: (d) retained domain and epoch constants bind existing artifacts
#[test]
fn retained_domain_separations_are_unchanged() {
    use jolt_transcript::PROTOCOL_ID;

    let mut proof = Vec::new();
    ProofKind::RegisteredNative.write(&mut proof);
    assert_eq!(proof, b"BJPF\x01\0\0\0\x02");
    let mut key = Vec::new();
    KeyKind::Registered.write(&mut key);
    assert_eq!(key, b"BJKY\x01\0\0\0\x02");
    assert_eq!(&PROTOCOL_ID, b"a16z/jolt-transcript/v2/sha3\0\0\0\0");

    for (source, literal) in [
        (
            include_str!("../../binary-jolt-keccak/rv-census/envelope.rs"),
            "b\"KRVN0001\"",
        ),
        (
            include_str!("../../binary-jolt-keccak/rv-census/outer.rs"),
            "b\"KRVO0001\"",
        ),
        (
            include_str!("../../binary-jolt-keccak/rv-census/continuation/request.rs"),
            "b\"KRVC0001\"",
        ),
    ] {
        assert!(source.contains(literal), "{literal}");
    }
}

// keep: (d) the interval receipt encoder emits the wire version
#[test]
fn interval_receipt_starts_with_version_one() {
    use crate::join::group::{IntervalReceipt, NodeKind, Port};

    let receipt = IntervalReceipt {
        context: vec![0],
        start: 0,
        end: 1,
        kind: NodeKind::Group,
        left: Port::Genesis { entry_pc: 0 },
        right: Port::Completion { final_pc: 4 },
    };
    let encoded = receipt.to_bytes();
    assert!(matches!(encoded.as_deref(), Ok([1, ..])), "{encoded:?}");
}

// keep: (e) rejects a foreign epoch before the kind and payload lengths
#[test]
fn cross_epoch_precedes_kind_and_body() {
    for suffix in [&[][..], &[0xff, 0xff, 0xff, 0xff, 0xff]] {
        let mut bytes = b"BJPF\x04\x03\x02\x01".to_vec();
        bytes.extend_from_slice(suffix);
        assert_eq!(
            ProofKind::RegisteredNative.read(&bytes),
            Err(FormatError::WrongEpoch {
                expected: FORMAT_EPOCH,
                received: 0x0102_0304
            })
        );
    }
}

// keep: (d) global IDs fix the byte widths and distinguish a dead integer from absence
#[test]
fn record_block_round_trip() {
    use binary_jolt_arith::{Addon, Configuration};
    let families = FamilyEntry::of(Configuration::ALL_ON.with(Addon::Xbigint));
    let records = RecordEntries::new((0..68).map(|id| {
        let ty = RecordType::from_id(id).unwrap();
        RecordEntry::new(
            ty,
            if ty.has_count() && !ty.is_integer() {
                1
            } else {
                u32::MAX
            },
            ty.has_count().then_some(0),
        )
        .unwrap()
    }))
    .unwrap();
    for (block, count, size) in [(RecordBlock::All, 68, 605), (RecordBlock::Flags, 45, 398)] {
        let mut bytes = Vec::new();
        block.write(&records, &mut bytes);
        assert_eq!(block.encoded_len(&records), size);
        assert_eq!(bytes.len(), size);
        for n in 0..size {
            let cut = bytes.split_at(n).0;
            assert!(block.read(cut, &families).is_err());
            assert!(block.read_bound(cut, &records).is_err());
        }
        bytes.push(42);
        let (decoded, tail) = block.read(&bytes, &families).unwrap();
        assert_eq!(tail, [42]);
        assert_eq!(block.read_bound(&bytes, &records).unwrap(), tail);
        assert_eq!(decoded.iter().len(), count);
        assert!(decoded.iter().eq(records
            .iter()
            .filter(|entry| block == RecordBlock::All || !entry.ty().is_integer())));
        assert_eq!(block.read(&[0], &[]).unwrap().0, RecordEntries::default());
    }
}

// keep: (e) global order, configured families and local partition limits precede admission
#[test]
fn record_block_rejects_bad_declarations() {
    use binary_jolt_arith::{Addon, Configuration};
    let families = FamilyEntry::of(Configuration::RV64I.with(Addon::M).with(Addon::Xkeccak));
    let read = |bytes: &[u8]| {
        RecordBlock::All
            .read(bytes, &families)
            .map(|(entries, _)| entries)
    };
    for bad in [
        &[69][..],
        &[1, 68],
        &[1, 0, 1, 0, 0, 0],
        &[1, 1, 0, 0, 0, 0],
        &[1, 6, 17, 0, 0, 0, 18, 0, 0, 0],
        &[2, 2, 1, 0, 0, 0, 2, 1, 0, 0, 0],
        &[2, 2, 1, 0, 0, 0, 1, 1, 0, 0, 0],
    ] {
        assert!(read(bad).is_err(), "{bad:?}");
    }
    let integer = [1, 6, 20, 0, 0, 0, 17, 0, 0, 0];
    assert_eq!(
        read(&integer)
            .unwrap()
            .statement_words()
            .collect::<Vec<_>>(),
        [1, 0x1406, 17]
    );
    assert!(RecordBlock::Flags.read(&integer, &families).is_err());
    let key = [FamilyEntry {
        kind: RecordType::from_id(1).unwrap().family().code(),
        n_max: 1,
    }];
    for (short, sponge) in [(1, 2), (2, 1), (1, 3), (3, 1)] {
        let bytes = [2, 1, short, 0, 0, 0, 2, sponge, 0, 0, 0];
        assert_eq!(
            RecordBlock::All.read(&bytes, &key).is_ok(),
            short.max(sponge) <= 2
        );
    }
}
