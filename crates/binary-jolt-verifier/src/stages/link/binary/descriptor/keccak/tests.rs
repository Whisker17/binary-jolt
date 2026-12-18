use super::{KeccakPort, KeccakRecordShape};
use binary_jolt_arith::{KeccakCall, KeccakCallExt};
use jolt_field::F128;
use std::collections::BTreeSet;

// keep: (e) rejects out-of-range record counts and trace exponents
#[test]
fn keccak_shapes_match_exact_admission_allocations() {
    for (log_T, widths, indicators, floor) in [
        (20, vec![5, 5, 5, 5], 128, 10_551_296),
        (22, vec![5, 5, 4, 4, 4], 112, 9_764_864),
        (32, vec![5, 5, 5, 5, 4, 4, 4], 176, 12_910_592),
    ] {
        let shape = KeccakRecordShape::new(9, log_T).unwrap();
        assert_eq!(
            shape
                .pointer()
                .chunks()
                .iter()
                .map(|c| c.bits.len())
                .collect::<Vec<_>>(),
            widths
        );
        assert_eq!(shape.pointer().indicators(), indicators);
        assert_eq!(shape.segments().len(), if log_T == 20 { 8 } else { 14 });
        assert_eq!(
            shape.segments().iter().map(|&e| 1u64 << e).sum::<u64>(),
            floor as u64
        );
        for chunk in shape.pointer().chunks() {
            assert_eq!(chunk.columns.start % chunk.columns.len(), 0);
            assert!(shape
                .pointer()
                .blocks()
                .iter()
                .any(|b| b.start <= chunk.columns.start && chunk.columns.end <= b.end));
        }
    }
    let shape = KeccakRecordShape::new(14, 22).unwrap();
    assert_eq!(
        shape.segments(),
        vec![25, 25, 25, 25, 25, 24, 23, 25, 24, 23, 25, 24, 23, 21]
    );
    assert_eq!(shape.pointer().blocks(), &[0..64, 64..96, 96..112]);
    for n in 0..9 {
        let local = KeccakRecordShape::new(n, 22).unwrap();
        assert_eq!(
            local.segments(),
            shape
                .segments()
                .into_iter()
                .map(|e| e - 14 + n as u32)
                .collect::<Vec<_>>()
        );
    }
    for n in [33, usize::MAX] {
        assert!(KeccakRecordShape::new(n, 22).is_err());
    }
    for log_T in [0, 33, usize::MAX] {
        assert!(KeccakRecordShape::new(9, log_T).is_err());
    }
}
// keep: (d) Keccak ports and tags retain their specified ABI
#[test]
fn keccak_flavours_ports_forms_and_tags() {
    let mut tags = BTreeSet::new();
    for (flavour, counts) in [
        (KeccakCall::KeccakF, [25, 0, 0]),
        (KeccakCall::KeccakFXor, [17, 25, 0]),
        (KeccakCall::Sha3_256_64, [4, 4, 4]),
        (KeccakCall::Keccak256_64, [4, 4, 4]),
    ] {
        assert_eq!(flavour.call_opcode(), 96 + flavour.index() as u8);
        for (port, words) in KeccakPort::ALL.into_iter().zip(counts) {
            let descriptor = flavour.port(port);
            assert_eq!(descriptor.as_ref().map_or(0, |d| d.slots.len()), words);
            if let Some(descriptor) = descriptor {
                for (j, slot) in descriptor.slots.clone().enumerate() {
                    assert_eq!(descriptor.local_word(slot), Some(j));
                    let tag = descriptor.tag(slot).unwrap();
                    assert_eq!(
                        usize::from(tag),
                        513 + slot + 32 * (port.index() + 4 * flavour.index())
                    );
                    assert!(tags.insert(tag));
                }
                assert!(descriptor.tag(32).is_none());
            }
        }
    }
    assert_eq!(tags.last(), Some(&964));
    let b = KeccakCall::Sha3_256_64.port(KeccakPort::B).unwrap();
    assert_eq!(b.base_register, 11);
    assert_eq!(b.local_word(4), Some(0));
    assert_eq!(b.local_word(7), Some(3));
    let xor = KeccakCall::KeccakFXor.port(KeccakPort::B).unwrap();
    assert_eq!(xor.input_word(16, 0xaa, 0x55), Some(0xff));
    assert_eq!(xor.input_word(17, 0xaa, 0x55), Some(0xaa));
}

// keep: (c) native openings permute every coordinate of the full record point
#[test]
fn keccak_openings_cover_the_full_record_point() {
    for k in [0, 1, 8, 9, 14, 18, 24, 32] {
        let shape = KeccakRecordShape::new(k, 32).unwrap();
        let values = |n| {
            (0..n)
                .map(|i| F128::from_raw(i as u128))
                .collect::<Vec<_>>()
        };
        let output = (k + 5..k + 11)
            .chain(k..k + 5)
            .chain(0..k)
            .map(|i| F128::from_raw(i as u128))
            .collect::<Vec<_>>();
        assert_eq!(shape.permute_output(&values(k + 11)).unwrap(), output);
        let boundary = (k + 6..k + 12)
            .chain(k..k + 5)
            .chain(0..k)
            .map(|i| F128::from_raw(i as u128))
            .collect::<Vec<_>>();
        assert_eq!(
            shape.permute_boundary(&values(k + 12)).unwrap(),
            (boundary, F128::from_raw((k + 5) as u128)),
        );
    }
}
