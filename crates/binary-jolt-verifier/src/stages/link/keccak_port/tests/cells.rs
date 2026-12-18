use super::*;
use crate::stages::link::keccak_port::shape::PackedPointer;
use crate::stages::link::pointer::PointerLayout;
use crate::stages::reduce::ports::{PointerSegment, PointerSegments};
use std::ops::Range;

/// A record with every committed value zero, so it sets no cell.
fn zero() -> KeccakPortRecord {
    KeccakPortRecord {
        s12: [0; 32],
        flags: [false; 2],
        cycle: 0,
        bases: [0; 3],
        increment: [0; 25],
    }
}

/// Every committed column of each literal chunk range lands at the same
/// offset in the chunk's literal layout columns, and nothing past the last.
fn assert_translation(
    segments: &PointerSegments,
    layout: &PointerLayout,
    chunks: &[(Range<usize>, usize)],
) {
    for (committed, start) in chunks {
        for column in committed.clone() {
            assert_eq!(
                segments.layout_column(layout, column),
                Some(start + column - committed.start)
            );
        }
    }
    let end = chunks.last().unwrap().0.end;
    assert_eq!(segments.layout_column(layout, end), None);
}

// keep: (c) a pointer's cells are its nonzero digits at `offset_c + v − 1`, chunk spans widest first, translated to the layout's columns
#[test]
fn keccak_port_pointer_cells_are_affine_and_packed() {
    let shape = reference_shape(1);
    let cells = |pointer: &PackedPointer, value| pointer.cells(value).unwrap().collect::<Vec<_>>();
    assert_eq!(cells(&shape.cycle, 0), [] as [usize; 0]);
    let (low, high) = (31 << 5, (1 << 10) + (15 << 18));
    assert_eq!(cells(&shape.cycle, low), [61]);
    assert_eq!(cells(&shape.cycle, high), [62, 106]);
    assert_eq!(cells(&shape.cycle, low + high), [61, 62, 106]);
    assert_eq!(cells(&shape.base, 1), [0]);
    assert_eq!(cells(&shape.base, (1 << 20) - 1), [14, 29, 44, 59, 74]);
    assert!(shape.cycle.cells(1 << 22).is_none());
    assert!(shape.base.cells(1 << 20).is_none());
    let ram: Vec<_> = (reference_layout().ram_ra().iter())
        .map(|chunk| chunk.bits())
        .collect();
    assert_eq!(ram, [4, 4, 4, 4, 4]);
    assert_eq!(shape.base_widths(), [4, 4, 4, 4, 4]);
    let block = |segment, columns| PointerSegment { segment, columns };
    let cycle = shape.cycle.segments(3);
    assert_eq!(
        cycle,
        PointerSegments {
            chunks: vec![0..31, 31..62, 62..77, 77..92, 92..107],
            blocks: vec![
                block(3, 0..64),
                block(4, 64..96),
                block(5, 96..104),
                block(6, 104..106),
                block(7, 106..107)
            ],
        }
    );
    let base = shape.base.segments(12);
    assert_eq!(
        base,
        PointerSegments {
            chunks: vec![0..15, 15..30, 30..45, 45..60, 60..75],
            blocks: vec![
                block(12, 0..64),
                block(13, 64..72),
                block(14, 72..74),
                block(15, 74..75)
            ],
        }
    );
    let columns = |layout: &PointerLayout| -> Vec<_> {
        (layout.chunks().iter())
            .map(|chunk| chunk.columns.clone())
            .collect()
    };
    assert_eq!(
        columns(shape.cycle_layout()),
        [3..34, 34..65, 65..80, 80..95, 95..110]
    );
    assert_eq!(
        columns(shape.base_layout()),
        [3..18, 18..33, 33..48, 48..63, 63..78]
    );
    let cycle_chunks = [
        (0..31, 3),
        (31..62, 34),
        (62..77, 65),
        (77..92, 80),
        (92..107, 95),
    ];
    assert_translation(&cycle, shape.cycle_layout(), &cycle_chunks);
    let base_chunks = [
        (0..15, 3),
        (15..30, 18),
        (30..45, 33),
        (45..60, 48),
        (60..75, 63),
    ];
    assert_translation(&base, shape.base_layout(), &base_chunks);
}

// keep: (c) each committed bit sets one hand-computed cell, and a record's cells are their union
#[test]
fn keccak_port_cells_follow_independent_bit_impulses() {
    type Set = fn(&mut KeccakPortRecord);
    let shape = reference_shape(1);
    assert_eq!(cells(&shape, 5, &zero()), [] as [(usize, u64); 0]);
    let impulses: &[(Set, (usize, u64), bool)] = &[
        (|r| r.s12[0] |= 1, (0, 5120), true),
        (|r| r.s12[3] |= 1 << 5, (0, 5317), true),
        (|r| r.s12[20] |= 1 << 40, (1, 2856), true),
        (|r| r.s12[24] |= 1 << 63, (2, 383), true),
        (|r| r.increment[3] |= 1 << 9, (17, 5321), true),
        (|r| r.increment[23] |= 1 << 31, (18, 3039), true),
        (|r| r.increment[24] |= 1, (19, 320), true),
        (|r| r.flags[0] = true, (16, 10), true),
        (|r| r.flags[1] = true, (16, 11), true),
        (|r| r.cycle += 1, (3, 320), true),
        (|r| r.cycle += 31 << 5, (3, 381), true),
        (|r| r.cycle += 2 << 10, (3, 383), true),
        (|r| r.cycle += 15 << 14, (4, 187), true),
        (|r| r.cycle += 5 << 18, (5, 40), false),
        (|r| r.cycle += 13 << 18, (6, 10), false),
        (|r| r.cycle += 15 << 18, (7, 5), true),
        (|r| r.bases[0] += 1, (8, 320), true),
        (|r| r.bases[0] += 3 << 4, (8, 337), true),
        (|r| r.bases[0] += 15 << 8, (8, 364), true),
        (|r| r.bases[0] += 6 << 12, (8, 370), true),
        (|r| r.bases[0] += 6 << 16, (9, 41), true),
        (|r| r.bases[0] += 13 << 16, (10, 10), false),
        (|r| r.bases[1] += 2, (12, 321), true),
        (|r| r.bases[1] += 15 << 4, (12, 349), true),
        (|r| r.bases[1] += 1 << 8, (12, 350), true),
        (|r| r.bases[1] += 15 << 12, (12, 379), true),
        (|r| r.bases[1] += 13 << 16, (14, 10), true),
        (|r| r.bases[1] += 15 << 16, (15, 5), false),
    ];
    let mut union = zero();
    let mut expected = Vec::new();
    for &(set, cell, joins) in impulses {
        let mut record = zero();
        set(&mut record);
        assert_eq!(cells(&shape, 5, &record), [cell]);
        if joins {
            set(&mut union);
            expected.push(cell);
        }
    }
    let mut actual = cells(&shape, 5, &union);
    actual.sort_unstable();
    expected.sort_unstable();
    assert_eq!(actual, expected);
}

// keep: (c) records 2^18 − 1 and 2^18 remain adjacent at m_K = 19 in every segment kind and span width
#[test]
fn keccak_port_high_record_cells_at_m_k_19() {
    let shape = reference_shape((1 << 18) + 1);
    assert_eq!(shape.record_bits(), 19);
    assert_eq!(reference_shape(1 << 18).record_bits(), 18);
    assert_eq!(shape.segment_exponents(KeccakSegment::S12), [29, 28, 25]);
    let last = (1 << 18) - 1;
    for (segment, local, number, offset, width) in [
        (KeccakSegment::S12, 0, 0, 0, 1024),
        (KeccakSegment::S12, 1023, 0, 1023, 1024),
        (KeccakSegment::S12, 1024, 1, 0, 512),
        (KeccakSegment::S12, 1599, 2, 63, 64),
        (KeccakSegment::Flags, 1, 16, 1, 2),
        (KeccakSegment::Increment, 255, 17, 255, 1024),
        (KeccakSegment::Increment, 1536, 19, 0, 64),
        (KeccakSegment::Cycle, 63, 3, 63, 64),
        (KeccakSegment::Cycle, 64, 4, 0, 32),
        (KeccakSegment::Cycle, 100, 5, 4, 8),
        (KeccakSegment::Cycle, 105, 6, 1, 2),
        (KeccakSegment::Cycle, 106, 7, 0, 1),
        (KeccakSegment::Base(1), 10, 12, 10, 64),
        (KeccakSegment::Base(1), 71, 13, 7, 8),
        (KeccakSegment::Base(1), 72, 14, 0, 2),
        (KeccakSegment::Base(1), 74, 15, 0, 1),
    ] {
        assert_eq!(
            shape.cell(last, segment, local),
            Some((number, last * width + offset))
        );
        assert_eq!(
            shape.cell(last + 1, segment, local),
            Some((number, (last + 1) * width + offset)),
        );
    }
    assert_eq!(
        shape.cell((1 << 19) - 1, KeccakSegment::S12, 1599),
        Some((2, (1 << 25) - 1))
    );
    assert_eq!(shape.cell(1 << 19, KeccakSegment::S12, 0), None);
}

// keep: (e) a local index or record past its segment has no cell and never overflows the coordinate sum
#[test]
fn keccak_port_cell_rejects_out_of_range_locals_without_overflow() {
    let shape = reference_shape(1);
    // (segment, last valid local, its cell at record 511, first local past the segment)
    let bounds = [
        (KeccakSegment::S12, 1599, (2, 32_767), 1600),
        (KeccakSegment::Cycle, 106, (7, 511), 107),
        (KeccakSegment::Base(0), 74, (11, 511), 75),
        (KeccakSegment::Base(1), 74, (15, 511), 75),
        (KeccakSegment::Flags, 1, (16, 1023), 2),
        (KeccakSegment::Increment, 1599, (19, 32_767), 1600),
    ];
    assert_eq!(shape.cell(0, KeccakSegment::Base(2), 0), None);
    for (segment, local, cell, past) in bounds {
        assert_eq!(shape.cell(1, segment, usize::MAX), None, "{segment:?}");
        assert_eq!(shape.cell(u64::MAX, segment, 0), None, "{segment:?}");
        assert_eq!(shape.cell(511, segment, local), Some(cell), "{segment:?}");
        assert_eq!(shape.cell(511, segment, past), None, "{segment:?}");
        assert_eq!(shape.cell(512, segment, 0), None, "{segment:?}");
    }
    assert_eq!(shape.cell(0, KeccakSegment::Base(3), 0), None);
}
