// keep: (d) the sparse record block uses global IDs between RAM and final PC
#[test]
#[cfg(feature = "test-utils")]
fn one_record_block_sits_between_ram_and_final_pc() {
    use crate::proof::execution_header::RegisteredHeaderLayout;

    let configuration = Configuration::ALL_ON.with(Addon::Xbigint);
    let row = rows::scoped_eth_block(configuration).unwrap();
    assert!(row.uses_joint_continuation_budget());
    let exponents = vec![0; configuration.family_slots().count()];
    let trace = TraceExponent::literal::<4>();
    let final_pc = 0x8000_0018_u64;
    let mut counts = BigintHeader {
        counts: Default::default(),
        integer_counts: Default::default(),
    };
    counts.integer_counts[0] = 5;
    counts.integer_counts[12] = 1;
    counts.counts[9] = 3;
    let layout = RegisteredHeaderLayout::new(&row, trace);
    let mut bytes = envelope_prefix(4);
    bytes.extend(row.digest().0);
    bytes.push(trace.get());
    let ram = bytes.len();
    layout
        .write(&mut bytes, 6, &exponents, &counts, final_pc)
        .unwrap();
    assert_eq!(bytes[ram], 6);
    let block = [
        3, 6, 5, 0, 0, 0, 5, 0, 0, 0, 18, 1, 0, 0, 0, 1, 0, 0, 0, 28, 3, 0, 0, 0, 3, 0, 0, 0,
    ];
    let pc = ram + 1 + block.len();
    assert_eq!(bytes[ram + 1..pc], block);
    assert_eq!(&bytes[pc..], &final_pc.to_le_bytes());
    let mut cursor = Cursor {
        bytes: &bytes[ram..],
    };
    let decoded = layout.read(&mut cursor).unwrap();
    assert_eq!(decoded.exponents.as_ref(), exponents);
    assert_eq!(decoded.counts, counts);
    assert_eq!(decoded.final_pc, final_pc);
    assert_eq!(cursor.bytes, &[] as &[u8]);
}

// keep: (e) a mask-63 registered header refuses the old zero exponent cells
#[test]
#[cfg(feature = "test-utils")]
fn mask_63_header_rejects_legacy_zero_exponents() {
    use crate::proof::execution_header::RegisteredHeaderLayout;

    let configuration = Configuration::ALL_ON.with(Addon::Xbigint);
    let row = rows::scoped_eth_block(configuration).unwrap();
    let layout = RegisteredHeaderLayout::new(&row, TraceExponent::literal::<6>());
    let exponents = [2, 0, 0, 0, 2, 0, 6, 2];
    let counts = BigintHeader {
        counts: Default::default(),
        integer_counts: Default::default(),
    };
    let mut bytes = Vec::new();
    layout
        .write(&mut bytes, 6, &exponents, &counts, 0x8000_0000)
        .unwrap();
    let mut cursor = Cursor { bytes: &bytes };
    assert_eq!(
        layout.read(&mut cursor).unwrap().exponents.as_ref(),
        exponents
    );
    assert_eq!(cursor.bytes, &[] as &[u8]);
    let end = bytes.len() - size_of::<u64>();
    drop(bytes.splice(1..end, exponents));
    let mut cursor = Cursor { bytes: &bytes };
    assert!(layout.read(&mut cursor).is_err());
}

// keep: (e) malformed count blocks stop before count-based planning and commitment decode
#[test]
fn registered_count_header_rejects_before_commitment_decode() {
    use crate::{
        admission::descriptor::{envelope::REGISTERED_PREFIX_BYTES, DomainError},
        proof::{class_header::tests::malformed_blocks, header_probe},
    };

    let run = |read: &EnvelopeReader<'_>, wire: &[u8]| {
        let ((result, heap), entries) =
            header_probe::observe(|| allocation_watch::watch(|| read(wire)));
        (result, heap, entries.count_geometry, entries.scheme)
    };
    let mut seed = 0x30e0_1260_u64;
    for_each_envelope(|kind, mut valid, read| {
        if kind == 7 {
            valid[PREFIX_BYTES] = 0;
            let (result, heap, geometry, commitment) = run(read, &valid);
            assert!(matches!(
                result,
                Err(BinaryJoltVerifierError::Advice(AdviceError::Encoding))
            ));
            assert_eq!((heap, geometry, commitment), (0, 0, 0));
        }
        if !matches!(kind, 3 | 4) {
            return;
        }
        assert!(read(&valid).is_ok());
        let ram = REGISTERED_PREFIX_BYTES + 1;
        let block = ram + 1;
        let configuration =
            Configuration::RV64I.with(if kind == 3 { Addon::M } else { Addon::Xbigint });
        let (statement, preprocessing) = registered_envelope_context::<EmptyWire>(configuration, 1);
        let mut cut = envelope_prefix(kind);
        cut.extend(preprocessing.descriptor_digest().unwrap().0);
        cut.extend([1, 5, 0]);
        cut.extend(RAM_START_ADDRESS.to_le_bytes());
        cut.resize(cut.len().next_multiple_of(8), 0);
        let at = cut.len();
        cut.extend([0; 31]);
        let (result, _, geometry, commitment) = run(
            &|bytes| {
                verify(VerifyRequest::bytes(
                    &preprocessing,
                    &statement,
                    bytes,
                    ByteAdmission::Execution,
                    Single::default(),
                ))
                .map(drop)
            },
            &cut,
        );
        assert!(matches!(
            result,
            Err(BinaryJoltVerifierError::Wire {
                at: offset,
                error: ProofDecodeError::Truncated
            }) if offset == at
        ));
        assert_eq!((geometry, commitment), (1, 1));

        let reject = |name: &str, wire: &[u8]| {
            let (result, heap, geometry, commitment) = run(read, wire);
            assert_eq!((geometry, commitment), (0, 0), "{name}");
            assert_eq!(heap, 0, "{name}");
            result
        };
        let reject_at = |name: &str, wire: &[u8], offset: usize, expected: ProofDecodeError| {
            let result = reject(name, wire);
            assert!(
                matches!(
                    &result,
                    Err(BinaryJoltVerifierError::Wire { at, error })
                        if *at == block + offset && *error == expected
                ),
                "{name}, kind {kind}, block {block}, offset {offset}: {result:?}"
            );
        };
        let base = if kind == 3 { 6 } else { 19 };
        for (name, edited, offset) in malformed_blocks(base) {
            let mut wire = valid.clone();
            drop(wire.splice(block..=block, edited));
            reject_at(name, &wire, offset, ProofDecodeError::ProofShape);
        }
        let check_trace_cap = |result| {
            assert!(matches!(
                (kind, result),
                (
                    3,
                    Err(BinaryJoltVerifierError::InvalidHeader(
                        DomainError::Resource("live cycles")
                    ))
                ) | (
                    4,
                    Err(BinaryJoltVerifierError::Descriptor(
                        DomainError::Declarations
                    ))
                )
            ));
        };
        let mut wire = valid.clone();
        let first = [2, base, 1, 0, 0, 0, 1, 0, 0, 0];
        let second = [base + 1, 2, 0, 0, 0, 2, 0, 0, 0];
        drop(wire.splice(block..=block, first.into_iter().chain(second)));
        check_trace_cap(reject("family total above cap", &wire));
        for count in [3_u32, 1 << 31, u32::MAX] {
            let mut wire = valid.clone();
            let fields = [count.to_le_bytes(); 2].into_iter().flatten();
            drop(wire.splice(block..=block, [1, base].into_iter().chain(fields)));
            check_trace_cap(reject("above trace cap", &wire));
            wire.truncate(block + 10);
            check_trace_cap(reject("above trace cap before final PC", &wire));
        }
        let mut wire = valid.clone();
        wire.insert(block, u8::MAX);
        reject_at(
            "explicit exponent for a fixed-zero family",
            &wire,
            0,
            ProofDecodeError::ProofShape,
        );
        let mut wire = valid.clone();
        wire[ram] = u8::MAX;
        assert_decode_error(
            kind,
            reject("wrong wire slot", &wire),
            ProofDecodeError::Dimensions,
        );
        // The old joint encoding carried record buckets after the entries. The reader
        // takes them as `final_pc = 1` and refuses it before any count-dependent geometry.
        let mut wire = valid.clone();
        let (buckets, total) = if kind == 3 { (13, true) } else { (10, false) };
        let copy = [1]
            .into_iter()
            .chain(std::iter::repeat_n(0, buckets - 1))
            .chain(total.then_some(1));
        let legacy = [1, 0, 1, 0, 0, 0];
        drop(wire.splice(block..=block, legacy.into_iter().chain(copy)));
        reject_at("legacy class ID", &wire, 1, ProofDecodeError::ProofShape);
        drop(wire.splice(
            block..block + legacy.len(),
            [1, base, 1, 0, 0, 0, 1, 0, 0, 0],
        ));
        assert!(matches!(
            reject("old wire bucket copy", &wire),
            Err(BinaryJoltVerifierError::FinalPcMisaligned { final_pc: 1 })
        ));
        let mut wire = valid[..=block].to_vec();
        wire[block] = 1;
        reject_at("truncated entry", &wire, 1, ProofDecodeError::Truncated);
        wire[block] = 2;
        wire.extend([base, 1, 0, 0, 0, 1, 0, 0, 0]);
        for (byte, offset) in [base + 1, 1, 0, 0, 0, 1, 0, 0, 0]
            .into_iter()
            .zip([10, 11, 11, 11, 11, 15, 15, 15, 15])
        {
            reject_at(
                "truncated second entry",
                &wire,
                offset,
                ProofDecodeError::Truncated,
            );
            wire.push(byte);
        }

        for _ in 0..64 {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            let mut entry = seed.to_le_bytes();
            entry[1] |= 0x80;
            entry[0] = 1;
            let mut wire = valid.clone();
            drop(wire.splice(block..=block, entry));
            reject_at("arbitrary block", &wire, 1, ProofDecodeError::ProofShape);
        }
    });
}
