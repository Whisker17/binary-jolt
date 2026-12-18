use super::*;

/// The fixed Keccak record layout with every flavour active over this key's
/// cycle and RAM exponents, `m_P = 3`, one segment per pointer, each segment
/// on its own rows at column zero.
fn keccak_geometry(log_T: usize, ram: &Layout) -> PortGeometry {
    use crate::stages::reduce::ports::{segment_variables, FamilyLowering};
    use binary_jolt_arith::keccak::KeccakPartition;

    let calls = KeccakPartition::Short.flavours().map(PortCall::Keccak);
    let cycle = PointerLayout::new(log_T).unwrap();
    let base = PointerLayout::affine(20, 5).unwrap();
    let block = |segment, layout: &PointerLayout| PointerSegments {
        chunks: layout
            .chunks()
            .iter()
            .map(|chunk| chunk.columns.clone())
            .collect(),
        blocks: vec![PointerSegment {
            segment,
            columns: 0..layout.aux_columns(),
        }],
    };
    let segments = PortSegments {
        words: vec![(
            WordSource::Increment(2),
            WordSegment {
                segment: 0,
                first_lane: 0,
                lane_bits: 2,
            },
        )],
        flags: Some(1),
        cycle: block(2, &cycle),
        bases: (0..3).map(|port| block(3 + port, &base)).collect(),
    };
    let lowering = FamilyLowering::new(&calls).unwrap();
    let family = PortFamily::new(
        lowering,
        3,
        Selector::Flags,
        cycle,
        vec![base; 3],
        ram.clone(),
        segments,
    )
    .unwrap();
    let mut sizes: Vec<_> = segment_variables(&family)
        .map(|(segment, variables)| (segment, variables.unwrap() + 3))
        .collect();
    sizes.sort_unstable();
    let rects = (sizes.into_iter())
        .map(|(segment, size)| {
            let log_columns = size.min(6) as u32;
            Rect {
                column: 0,
                row: ((segment as u64) + 1) << 24,
                log_columns,
                log_rows: size as u32 - log_columns,
            }
        })
        .collect();
    PortGeometry {
        id: RamPortPlan::family(calls[0]),
        family,
        rects,
    }
}

/// MULMOD at B = 5 pairs each column span with rank spans of heights 4 and 1.
#[rustfmt::skip]
const MULMOD_RECTS: [(usize, u64, u32, u32); 132] = [
    (248, 672, 3, 4), (248, 800, 3, 2), (248, 688, 3, 3), (248, 892, 3, 1), (248, 804, 3, 2),
    (248, 962, 3, 0), (248, 894, 3, 1), (248, 998, 2, 0), (248, 963, 3, 0), (252, 1005, 1, 0),
    (248, 696, 3, 3), (248, 896, 3, 1), (248, 808, 3, 2), (248, 964, 3, 0), (248, 898, 3, 1),
    (248, 999, 2, 0), (248, 965, 3, 0), (252, 1006, 1, 0), (248, 1000, 2, 0), (244, 3, 0, 0),
    (248, 704, 3, 3), (248, 900, 3, 1), (248, 812, 3, 2), (248, 966, 3, 0), (248, 902, 3, 1),
    (248, 1001, 2, 0), (248, 967, 3, 0), (252, 1007, 1, 0), (248, 1002, 2, 0), (244, 4, 0, 0),
    (248, 712, 3, 3), (248, 904, 3, 1), (248, 816, 3, 2), (248, 968, 3, 0), (248, 906, 3, 1),
    (248, 1003, 2, 0), (248, 969, 3, 0), (252, 1008, 1, 0), (248, 1004, 2, 0), (244, 5, 0, 0),
    (248, 720, 3, 3), (248, 908, 3, 1), (248, 820, 3, 2), (248, 970, 3, 0), (248, 910, 3, 1),
    (248, 1005, 2, 0), (248, 971, 3, 0), (252, 1009, 1, 0), (248, 1006, 2, 0), (244, 6, 0, 0),
    (248, 728, 3, 3), (248, 912, 3, 1), (248, 824, 3, 2), (248, 972, 3, 0), (248, 914, 3, 1),
    (248, 1007, 2, 0), (248, 973, 3, 0), (252, 1010, 1, 0), (248, 1008, 2, 0), (244, 7, 0, 0),
    (248, 736, 3, 3), (248, 916, 3, 1), (248, 828, 3, 2), (248, 974, 3, 0), (248, 918, 3, 1),
    (248, 1009, 2, 0), (248, 975, 3, 0), (252, 1011, 1, 0), (248, 1010, 2, 0), (244, 8, 0, 0),
    (248, 744, 3, 3), (248, 920, 3, 1), (248, 832, 3, 2), (248, 976, 3, 0), (248, 922, 3, 1),
    (248, 1011, 2, 0), (248, 977, 3, 0), (252, 1012, 1, 0), (248, 1012, 2, 0), (244, 9, 0, 0),
    (248, 752, 3, 3), (248, 924, 3, 1), (248, 836, 3, 2), (248, 978, 3, 0), (248, 926, 3, 1),
    (248, 1013, 2, 0), (248, 979, 3, 0), (252, 1013, 1, 0), (248, 1014, 2, 0), (244, 10, 0, 0),
    (248, 760, 3, 3), (248, 928, 3, 1), (248, 840, 3, 2), (248, 980, 3, 0), (248, 930, 3, 1),
    (248, 1015, 2, 0), (248, 981, 3, 0), (252, 1014, 1, 0), (248, 1016, 2, 0), (244, 11, 0, 0),
    (248, 768, 3, 3), (248, 932, 3, 1), (248, 844, 3, 2), (248, 982, 3, 0), (248, 934, 3, 1),
    (248, 1017, 2, 0), (248, 983, 3, 0), (252, 1015, 1, 0), (248, 1018, 2, 0), (244, 12, 0, 0),
    (248, 776, 3, 3), (248, 936, 3, 1), (248, 848, 3, 2), (248, 984, 3, 0), (248, 938, 3, 1),
    (248, 1019, 2, 0), (248, 985, 3, 0), (252, 1016, 1, 0), (248, 1020, 2, 0), (244, 13, 0, 0),
    (248, 784, 3, 3), (248, 940, 3, 1), (248, 852, 3, 2), (248, 986, 3, 0), (248, 942, 3, 1),
    (248, 1021, 2, 0), (248, 987, 3, 0), (252, 1017, 1, 0), (248, 1022, 2, 0), (244, 14, 0, 0),
    (248, 256, 3, 7), (248, 640, 3, 5),
];

/// INVMOD at B = 2 has a single rank span and two RAM bases.
#[rustfmt::skip]
const INVMOD_RECTS: [(usize, u64, u32, u32); 46] = [
    (248, 792, 3, 3), (248, 856, 3, 2), (248, 944, 3, 1), (248, 988, 3, 0), (248, 1023, 2, 0),
    (248, 860, 3, 2), (248, 946, 3, 1), (248, 989, 3, 0), (252, 997, 2, 0), (252, 1018, 1, 0),
    (248, 864, 3, 2), (248, 948, 3, 1), (248, 990, 3, 0), (252, 998, 2, 0), (252, 1019, 1, 0),
    (248, 868, 3, 2), (248, 950, 3, 1), (248, 991, 3, 0), (252, 999, 2, 0), (252, 1020, 1, 0),
    (248, 872, 3, 2), (248, 952, 3, 1), (248, 992, 3, 0), (252, 1000, 2, 0), (252, 1021, 1, 0),
    (248, 876, 3, 2), (248, 954, 3, 1), (248, 993, 3, 0), (252, 1001, 2, 0), (252, 1022, 1, 0),
    (248, 880, 3, 2), (248, 956, 3, 1), (248, 994, 3, 0), (252, 1002, 2, 0), (252, 1023, 1, 0),
    (248, 884, 3, 2), (248, 958, 3, 1), (248, 995, 3, 0), (252, 1003, 2, 0), (244, 0, 1, 0),
    (248, 888, 3, 2), (248, 960, 3, 1), (248, 996, 3, 0), (252, 1004, 2, 0), (244, 1, 1, 0),
    (248, 576, 3, 6),
];

// keep: (c) derived geometry matches the class placement and PortFamilies admits it beside Keccak
#[test]
fn xbigint_port_geometry_matches_the_class_placement() {
    let key = Key::new(10);
    let keccak = KECCAK[2..]
        .iter()
        .map(|&word| (word, 4))
        .collect::<Vec<_>>();
    let checked = key.ported(&[&keccak[..], &[(word(MULMOD), 4), (word(INVMOD), 2)]].concat());
    let checked = key.place(checked, &[(MULMOD, 5), (INVMOD, 2)]).unwrap();
    let mut placed = Vec::new();
    checked
        .families()
        .append_bigint_port_geometries(&checked.ports, &checked.port_records, &mut placed)
        .unwrap();
    let actual: Vec<_> = placed
        .iter()
        .map(|geometry| {
            geometry
                .rects
                .iter()
                .map(|rect| (rect.column, rect.row, rect.log_columns, rect.log_rows))
                .collect::<Vec<_>>()
        })
        .collect();
    assert_eq!(actual, [&MULMOD_RECTS[..], &INVMOD_RECTS[..]]);
    let others = vec![keccak_geometry(10, checked.layout())];
    let checked = (checked.with_xbigint_port_families(others, true)).unwrap_or_else(|error| {
        panic!("expected the derived MULMOD and INVMOD geometry admitted, got {error:?}")
    });
    let families = checked.port_families().families();
    assert_eq!(
        families
            .iter()
            .map(|geometry| geometry.id)
            .collect::<Vec<_>>(),
        [512, 1536, 1537]
    );
    let cycle = [3..35, 35..51, 51..59, 59..63, 63..65];
    let base: Vec<_> = (0..4)
        .flat_map(|digit| {
            let start = 3 + 31 * digit;
            [
                start..start + 16,
                start + 16..start + 24,
                start + 24..start + 28,
                start + 28..start + 30,
                start + 30..start + 31,
            ]
        })
        .collect();
    for ((geometry, expected), (records, live, ports, writer)) in families[1..]
        .iter()
        .zip(placed)
        .zip([(3, 5, 3, 2), (1, 2, 2, 1)])
    {
        let family = &geometry.family;
        let Selector::Tiles(tiles) = &family.selector else {
            panic!("an Xbigint class selects its tiles")
        };
        assert_eq!((family.records, tiles.live()), (records, live));
        let bits = |layout: &PointerLayout| {
            layout
                .chunks()
                .iter()
                .map(|chunk| chunk.bits.clone())
                .collect::<Vec<_>>()
        };
        assert_eq!(bits(&family.cycle), [0..5, 5..10]);
        assert_eq!(family.bases.len(), ports);
        for layout in &family.bases {
            assert_eq!(bits(layout), [0..5, 5..10, 10..15, 15..20]);
        }
        let columns = |segments: &PointerSegments| {
            (segments.blocks.iter())
                .map(|block| (block.segment, block.columns.clone()))
                .collect::<Vec<_>>()
        };
        let numbered = |first: usize, ranges: &[Range<usize>]| {
            (first..).zip(ranges.iter().cloned()).collect::<Vec<_>>()
        };
        let id = geometry.id;
        let pointers = once(&family.segments.cycle).chain(&family.segments.bases);
        let first = once((0, &cycle[..])).chain((0..ports).map(|port| (5 + 20 * port, &base[..])));
        for (segments, (first, ranges)) in pointers.zip(first) {
            let expected = numbered(first, ranges);
            assert_eq!(
                columns(segments),
                expected,
                "pointer columns of family {id}"
            );
        }
        let delta = 5 + 20 * ports;
        assert_eq!(
            family.segments.words,
            [(
                WordSource::Increment(writer),
                WordSegment {
                    segment: delta,
                    first_lane: 0,
                    lane_bits: 2
                }
            )]
        );
        assert_eq!(geometry.rects, expected.rects, "rectangles of family {id}");
    }
}
