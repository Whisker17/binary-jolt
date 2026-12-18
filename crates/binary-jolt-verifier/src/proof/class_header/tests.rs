#![expect(
    clippy::unwrap_used,
    reason = "oracle fixtures are literal valid test inputs"
)]

use super::*;
use crate::{
    bitz::plan::{IntegerClass, BIGINT_CLASSES},
    proof::allocation_watch::watch,
};
use binary_jolt_arith::FamilyKind;

// Offsets relative to the entry-count byte, shared by bare and advised headers.
pub(in crate::proof) fn malformed_blocks(base: u8) -> [(&'static str, Vec<u8>, usize); 10] {
    let one = |id, capacity, count| vec![1, id, capacity, 0, 0, 0, count, 0, 0, 0];
    let two = |first, second, capacity, count| {
        vec![
            2, first, 1, 0, 0, 0, 1, 0, 0, 0, second, capacity, 0, 0, 0, count, 0, 0, 0,
        ]
    };
    [
        ("entry count", vec![69], 0),
        ("descending", two(base + 1, base, 1, 1), 10),
        ("duplicate", two(base, base, 1, 1), 10),
        ("out of range", one(68, 1, 1), 1),
        ("inactive", one(0, 1, 1), 1),
        (
            "inactive integer",
            one(if base == 6 { 19 } else { 6 }, 1, 1),
            1,
        ),
        ("zero capacity", one(base, 0, 0), 2),
        ("second zero capacity", two(base, base + 1, 0, 0), 11),
        ("count above capacity", one(base, 1, 2), 6),
        ("second count above capacity", two(base, base + 1, 1, 2), 15),
    ]
}

const ID_SPACE: usize = u8::MAX as usize + 1;
const A_IDS: [u8; 96] = ids(0);
const ZICSR_IDS: [u8; 84] = ids(96);
const RMW: ClassFamily = ClassFamily {
    wire_ids: &ids::<180>(0),
};
const TRAP: ClassFamily = ClassFamily { wire_ids: &[0, 1] };

const fn ids<const N: usize>(start: u8) -> [u8; N] {
    let mut ids = [0; N];
    let mut next = start;
    let mut remaining = ids.as_mut_slice();
    while let [id, tail @ ..] = remaining {
        *id = next;
        next += 1;
        remaining = tail;
    }
    ids
}

fn hex(input: &str) -> Vec<u8> {
    input
        .as_bytes()
        .as_chunks::<2>()
        .0
        .iter()
        .map(|pair| u8::from_str_radix(str::from_utf8(pair).unwrap(), 16).unwrap())
        .collect()
}

fn assert_wire(name: &str, families: &[(ClassFamily, &[(u8, u64)])], expected: &str) {
    let expected = hex(expected);
    let mut encoded = Vec::new();
    let mut with_tail = expected.clone();
    with_tail.extend_from_slice(b"tail");
    let mut cursor = Cursor { bytes: &with_tail };
    let mut remaining = MAX_TRACE_ROWS;
    for &(family, declared) in families {
        let mut dense = [0; ID_SPACE];
        let dense = dense.get_mut(..family.wire_ids.len()).unwrap();
        for (count, &id) in dense.iter_mut().zip(family.wire_ids) {
            *count = declared
                .iter()
                .find_map(|&(class, count)| (class == id).then_some(count))
                .unwrap_or(0);
        }
        let mut decoded = [u64::MAX; ID_SPACE];
        let decoded = decoded.get_mut(..family.wire_ids.len()).unwrap();
        let before = cursor.bytes.len();
        let total = family.read(&mut cursor, decoded, remaining).unwrap();
        assert_eq!(decoded, dense, "{name}");
        let wire_len = family.wire_len(dense, remaining).unwrap();
        assert_eq!(before - cursor.bytes.len(), wire_len, "{name}");
        assert!(wire_len <= family.max_wire_bytes().unwrap(), "{name}");
        let write_total = family.write(&mut encoded, dense, remaining).unwrap();
        assert_eq!(
            total,
            declared.iter().map(|&(_, count)| count).sum::<u64>(),
            "{name}"
        );
        assert_eq!(write_total, total, "{name}");
        remaining -= total;
    }
    assert_eq!(encoded, expected, "{name}");
    assert_eq!(cursor.bytes, b"tail", "{name}");
}

// keep: (d) the family kinds and class block bytes match the independent oracle
#[test]
fn oracle_vectors_round_trip() {
    let [m, bigint] = IntegerClass::registered_families();
    assert_eq!([FamilyKind::Rmw.code(), FamilyKind::Trap.code()], [7, 8]);

    // Literal vectors from scripts/binary_jolt_tiled_weights.py.
    assert_wire(
        "literal Rmw and Trap",
        &[(RMW, &[(5, 1), (84, 0x0102_0304)]), (TRAP, &[(1, 2)])],
        "0205010000005404030201010102000000",
    );
    assert_wire("empty Rmw and Trap", &[(RMW, &[]), (TRAP, &[])], "0000");
    let a = ClassFamily { wire_ids: &A_IDS };
    assert_wire(
        "A Rmw",
        &[(a, &[(0, 3), (78, 1), (95, 6)])],
        "0300030000004e010000005f06000000",
    );
    let zicsr = ClassFamily {
        wire_ids: &ZICSR_IDS,
    };
    assert_wire(
        "Zicsr Rmw and Trap",
        &[(zicsr, &[(96, 5), (179, 1)]), (TRAP, &[(0, 1), (1, 4)])],
        "026005000000b3010000000200010000000104000000",
    );
    assert_wire("empty M", &[(m, &[])], "00");
    assert_wire(
        "M and empty Zicsr",
        &[(m, &[(7, 2)]), (zicsr, &[]), (TRAP, &[])],
        "0107020000000000",
    );
    let mixed: [(ClassFamily, &[(u8, u64)]); 2] = [(m, &[(0, 5), (12, 1)]), (bigint, &[(9, 3)])];
    assert_wire(
        "mixed M and Xbigint",
        &mixed,
        "0200050000000c01000000010903000000",
    );
    let all_m = std::array::from_fn::<_, 13, _>(|id| (id as u8, 1 << id));
    let all_bigint = std::array::from_fn::<_, 10, _>(|id| (id as u8, id as u64 + 1));
    assert_wire(
        "all M and Xbigint with occupied Rmw and Trap",
        &[(m, &all_m), (bigint, &all_bigint), (RMW, &[(0, 1)]), (TRAP, &[(1, 1)])],
        concat!(
            "0d0001000000010200000002040000000308000000041000000005200000000640000000078000000008000100000900",
            "0200000a000400000b000800000c001000000a0001000000010200000002030000000304000000040500000005060000",
            "00060700000007080000000809000000090a000000010001000000010101000000",
        ),
    );
    assert_wire("no class families", &[], "");
    assert_wire(
        "empty M and Zicsr",
        &[(m, &[]), (zicsr, &[]), (TRAP, &[])],
        "000000",
    );

    let oversized_trap = hex(concat!(
        "b4000100000001020000000203000000030400000004050000000506000000060700000007080000000809000000090a0000",
        "000a0b0000000b0c0000000c0d0000000d0e0000000e0f0000000f1000000010110000001112000000121300000013140000",
        "0014150000001516000000161700000017180000001819000000191a0000001a1b0000001b1c0000001c1d0000001d1e0000",
        "001e1f0000001f20000000202100000021220000002223000000232400000024250000002526000000262700000027280000",
        "002829000000292a0000002a2b0000002b2c0000002c2d0000002d2e0000002e2f0000002f30000000303100000031320000",
        "003233000000333400000034350000003536000000363700000037380000003839000000393a0000003a3b0000003b3c0000",
        "003c3d0000003d3e0000003e3f0000003f400000004041000000414200000042430000004344000000444500000045460000",
        "00464700000047480000004849000000494a0000004a4b0000004b4c0000004c4d0000004d4e0000004e4f0000004f500000",
        "00505100000051520000005253000000535400000054550000005556000000565700000057580000005859000000595a0000",
        "005a5b0000005b5c0000005c5d0000005d5e0000005e5f0000005f6000000060610000006162000000626300000063640000",
        "0064650000006566000000666700000067680000006869000000696a0000006a6b0000006b6c0000006c6d0000006d6e0000",
        "006e6f0000006f70000000707100000071720000007273000000737400000074750000007576000000767700000077780000",
        "007879000000797a0000007a7b0000007b7c0000007c7d0000007d7e0000007e7f0000007f80000000808100000081820000",
        "008283000000838400000084850000008586000000868700000087880000008889000000898a0000008a8b0000008b8c0000",
        "008c8d0000008d8e0000008e8f0000008f900000009091000000919200000092930000009394000000949500000095960000",
        "00969700000097980000009899000000999a0000009a9b0000009b9c0000009c9d0000009d9e0000009e9f0000009fa00000",
        "00a0a1000000a1a2000000a2a3000000a3a4000000a4a5000000a5a6000000a6a7000000a7a8000000a8a9000000a9aa0000",
        "00aaab000000abac000000acad000000adae000000aeaf000000afb0000000b0b1000000b1b2000000b2b3000000b3b40000",
        "000100ffffffff",
    ));
    let mut cursor = Cursor {
        bytes: &oversized_trap,
    };
    let (result, allocations) = watch(|| {
        let rmw = RMW.read(&mut cursor, &mut [0; RMW.wire_ids.len()], MAX_TRACE_ROWS)?;
        TRAP.read(
            &mut cursor,
            &mut [0; TRAP.wire_ids.len()],
            MAX_TRACE_ROWS - rmw,
        )
    });
    assert_eq!(
        result,
        Err(DomainError::Resource("live cycles").into()),
        "oracle Trap count 0xffffffff"
    );
    assert_eq!(allocations, 0, "oracle Trap count 0xffffffff");
}

// keep: (e) rejects malformed sparse blocks
#[test]
fn malformed_blocks_reject() {
    let [m, bigint] = IntegerClass::registered_families();
    let a = ClassFamily { wire_ids: &A_IDS };
    let zicsr = ClassFamily {
        wire_ids: &ZICSR_IDS,
    };
    let cases = [
        ("missing M block", m, "", ProofDecodeError::Truncated),
        (
            "truncated entry",
            m,
            "01000100",
            ProofDecodeError::Truncated,
        ),
        (
            "entry count above table size",
            m,
            "ff",
            ProofDecodeError::ProofShape,
        ),
        (
            "unsorted",
            m,
            "0201010000000001000000",
            ProofDecodeError::ProofShape,
        ),
        (
            "duplicate",
            m,
            "0201010000000101000000",
            ProofDecodeError::ProofShape,
        ),
        (
            "out of range",
            m,
            "010d01000000",
            ProofDecodeError::ProofShape,
        ),
        (
            "reserved ID",
            bigint,
            "010a01000000",
            ProofDecodeError::ProofShape,
        ),
        (
            "CSR class without zicsr",
            a,
            "016001000000",
            ProofDecodeError::ProofShape,
        ),
        (
            "AMO class without a",
            zicsr,
            "010001000000",
            ProofDecodeError::ProofShape,
        ),
        (
            "zero count",
            m,
            "010000000000",
            ProofDecodeError::ProofShape,
        ),
        (
            "count above trace",
            m,
            "010009000000",
            DomainError::Resource("live cycles").into(),
        ),
        (
            "total above trace",
            m,
            "0200040000000105000000",
            DomainError::Resource("live cycles").into(),
        ),
    ];
    for (name, family, wire, error) in cases {
        let wire = hex(wire);
        let mut cursor = Cursor { bytes: &wire };
        let mut counts = [0; ID_SPACE];
        let counts = counts.get_mut(..family.wire_ids.len()).unwrap();
        assert_eq!(family.read(&mut cursor, counts, 8), Err(error), "{name}");
    }
}

/// The production Xbigint class table extended by an eleventh class (`None`) assigned
/// wire ID 12, with 10 and 11 left reserved.
const EXTENDED_BIGINT: [(Option<IntegerClass>, u8); BIGINT_CLASSES + 1] = {
    let mut table = [(None, 12); BIGINT_CLASSES + 1];
    let mut remaining = table.as_mut_slice();
    let mut rows = IntegerClass::BIGINT_WIRE.as_slice();
    while let ([row, rest @ ..], [(class, id), tail @ ..]) = (remaining, rows) {
        *row = (Some(*class), *id);
        remaining = rest;
        rows = tail;
    }
    table
};

// keep: (d) sparse class ID 12 encodes at its assigned wire ID across reserved holes
#[test]
fn class_list_is_data() {
    const EXTENDED_IDS: [u8; BIGINT_CLASSES + 1] = IntegerClass::wire_ids(&EXTENDED_BIGINT);
    let [_, bigint] = IntegerClass::registered_families();
    assert_eq!(
        bigint.wire_ids,
        IntegerClass::wire_ids(&IntegerClass::BIGINT_WIRE)
    );
    assert_eq!(EXTENDED_IDS, [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 12]);
    let extended = ClassFamily {
        wire_ids: &EXTENDED_IDS,
    };
    let entries = &[(12, 3)];
    assert_wire(
        "ID 12, with reserved holes",
        &[(extended, entries)],
        "010c03000000",
    );
    let mut dense = [0; BIGINT_CLASSES + 1];
    let mut cursor = Cursor {
        bytes: &hex("010c03000000"),
    };
    assert_eq!(extended.read(&mut cursor, &mut dense, 8), Ok(3));
    assert_eq!(dense, [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 3]);
    // The encoder takes dense counts, so it can emit only the table's IDs: every
    // single-class population names its assigned ID, never 10 or 11.
    for (position, &id) in EXTENDED_IDS.iter().enumerate() {
        dense.fill(0);
        *dense.get_mut(position).unwrap() = 1;
        let mut encoded = Vec::new();
        assert_eq!(extended.write(&mut encoded, &dense, 8), Ok(1));
        assert_eq!(encoded.get(..2), Some([1, id].as_slice()));
    }
    let mut encoded = Vec::new();
    assert_eq!(
        extended.write(&mut encoded, &[0; BIGINT_CLASSES + 3], 8),
        Err(ProofDecodeError::Dimensions),
    );
    for wire in ["010a03000000", "010b03000000"] {
        let mut cursor = Cursor { bytes: &hex(wire) };
        assert_eq!(
            extended.read(&mut cursor, &mut dense, 8),
            Err(ProofDecodeError::ProofShape),
        );
    }
}

fn next(seed: &mut u64) -> u64 {
    *seed ^= *seed << 13;
    *seed ^= *seed >> 7;
    *seed ^= *seed << 17;
    *seed
}

// keep: (e) arbitrary header bytes and geometry return checked results
#[test]
fn arbitrary_bytes_never_panic() {
    let mut seed = 0x8418_8fdc_18ad_328f;
    let [m, bigint] = IntegerClass::registered_families();
    for family in [m, bigint, RMW, TRAP] {
        let mut counts = [0; ID_SPACE];
        let counts = counts.get_mut(..family.wire_ids.len()).unwrap();
        for length in 0..=248 {
            let mut bytes = [0; 248];
            let bytes = bytes.get_mut(..length).unwrap();
            for byte in &mut *bytes {
                *byte = next(&mut seed) as u8;
            }
            let trace_rows = next(&mut seed) % (MAX_TRACE_ROWS << 1);
            let mut cursor = Cursor { bytes };
            if let Ok(total) = family.read(&mut cursor, counts, trace_rows) {
                assert!(total <= trace_rows);
                assert!(trace_rows <= MAX_TRACE_ROWS);
            }
            counts.fill(0);
            for count in counts.iter_mut().take(2) {
                *count = next(&mut seed) >> (next(&mut seed) % 64);
            }
            let mut encoded = Vec::new();
            let size = family.wire_len(counts, trace_rows);
            let result = family.write(&mut encoded, counts, trace_rows);
            match (size, result) {
                (Ok(size), Ok(total)) => {
                    assert_eq!(size, encoded.len());
                    assert!(total <= trace_rows);
                }
                (Err(size_error), Err(write_error)) => assert_eq!(size_error, write_error),
                (size, result) => assert_eq!(size.is_ok(), result.is_ok()),
            }
        }
    }
}

// keep: (e) rejects integer counts beyond the public trace length
#[cfg(feature = "test-utils")]
#[test]
fn rejects_excessive_count_header_during_preflight() {
    use crate::{
        admission::descriptor::rows, bitz::bigint::BigintHeader,
        proof::execution_header::RegisteredHeaderLayout,
    };
    use binary_jolt_arith::{integer::MOpcode, Addon, Configuration, TraceExponent};

    let row = rows::benchmark(Configuration::RV64I.with(Addon::M), 2).unwrap();
    let counts = BigintHeader {
        counts: Default::default(),
        integer_counts: MOpcode::ALL.map(|opcode| u64::from(opcode == MOpcode::MUL) << 24),
    };
    let mut bytes = Vec::new();
    let layout = RegisteredHeaderLayout::new(&row, TraceExponent::literal::<24>());
    layout.write(&mut bytes, 5, &[0], &counts, 0).unwrap();
    let mut cursor = Cursor { bytes: &bytes };
    assert_eq!(layout.read(&mut cursor).unwrap().counts, counts);
    let mut cursor = Cursor { bytes: &bytes };
    let smaller = RegisteredHeaderLayout::new(&row, TraceExponent::literal::<23>());
    assert!(matches!(
        smaller.read(&mut cursor),
        Err(ProofDecodeError::Descriptor(DomainError::Resource(
            "live cycles"
        )))
    ));
}
