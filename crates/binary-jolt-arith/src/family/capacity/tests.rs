use super::*;
use crate::integer::MOpcode;
use crate::keccak::{KeccakNative, KeccakPartition};
use binary_jolt_isa::BigintFlavour;

// keep: (c) the ladder bounds span count and slack, including carries into a new leading bit
#[test]
fn ladder_and_tile_bounds() {
    for k in 0..=3 {
        let scale = 1u32 << k;
        let mut last = 0;
        let mut tiles = 0;
        for c in 0u32..1 << 16 {
            let b = ladder_k(k, c).unwrap();
            assert!(b >= last && b >= c && b.count_ones() <= u32::from(k) + 1);
            if c > 2 * scale {
                assert!(b * scale < (scale + 1) * c);
            }
            if k == 0 || c <= 2 * scale {
                assert_eq!(b, if c == 0 { 0 } else { c.next_power_of_two() });
            } else if k == 3 {
                let step = 1 << (c.bit_width() - 4);
                assert_eq!(b, c.div_ceil(step) * step);
            }
            last = b;
            tiles = tiles.max(c.count_ones());
            assert_eq!(tile_charge(c), tiles);
        }
    }
    assert_eq!(
        [1, 5, 8, 9, 16, 17, 29].map(|c| ladder_k(2, c).unwrap()),
        [1, 8, 8, 10, 16, 20, 32]
    );
    assert_eq!(ladder_k(2, u32::MAX), Err(CapacityError::Overflow));
    assert_eq!(spans(13).collect::<Vec<_>>(), [3, 2, 0]);
}

// keep: (d) global IDs, sparse gaps and both integer words bind the statement
#[test]
fn sparse_statement_words() {
    let types = [
        RecordType::GfMultiply(0),
        RecordType::Keccak(KeccakPartition::Short),
        RecordType::Keccak(KeccakPartition::Sponge),
        RecordType::CarrylessMultiply(0),
        RecordType::StraddleLoad(0),
        RecordType::StraddleStore(0),
    ]
    .into_iter()
    .chain(MOpcode::ALL.map(RecordType::M))
    .chain(BigintFlavour::all().map(RecordType::Bigint))
    .chain((1..3).map(RecordType::GfMultiply))
    .chain((1..3).map(RecordType::CarrylessMultiply))
    .chain((1..26).map(RecordType::StraddleLoad))
    .chain((1..11).map(RecordType::StraddleStore));
    for (id, ty) in (0u8..).zip(types) {
        assert_eq!(ty.id(), id);
        assert_eq!(RecordType::from_id(id), Some(ty));
    }
    assert_eq!(RecordType::from_id(68), None);
    let flag = RecordEntry::new(RecordType::StraddleStore(0), 1, Some(1)).unwrap();
    let mul = RecordType::M(MOpcode::MUL);
    for (b, c) in [(17, 17), (20, 17), (20, 18), (32, 17), (32, 0)] {
        let integer = RecordEntry::new(mul, b, Some(c)).unwrap();
        let records = RecordEntries::new([flag, integer]).unwrap();
        assert_eq!(
            records.statement_words().collect::<Vec<_>>(),
            [2, 261, 1, 6 + 256 * u64::from(b), u64::from(c)]
        );
        assert_eq!(
            RecordEntries::new([integer, flag]),
            Err(CapacityError::Order)
        );
    }
    assert_eq!(RecordEntries::new([flag, flag]), Err(CapacityError::Order));
    assert!(RecordEntry::new(mul, 1, None).is_err());
    assert!(RecordEntry::new(flag.ty(), 1, None).is_err());
}

// keep: (e) capacity checks admit zero counts and reject overfull classes and trace charges
#[test]
fn capacity_boundaries() {
    let mul = RecordType::M(MOpcode::MUL);
    let short = RecordType::Keccak(KeccakPartition::Short);
    assert!(check_capacity(0, 0).is_err());
    assert!(check_capacity(2, 3).is_err());
    for count in 0..=2 {
        assert_eq!(check_capacity(2, count), Ok(()));
    }
    let records = RecordEntries::new([RecordEntry::new(short, 18, None).unwrap()]).unwrap();
    assert_eq!(KeccakNative::from_entries(&records).unwrap().n(), 9);
    assert_eq!(
        capacity_charge(&records, TraceExponent::literal::<5>()),
        Ok(18)
    );
    assert!(capacity_charge(&records, TraceExponent::literal::<4>()).is_err());
    assert!(RecordEntry::new(mul, 0, Some(0)).is_err());
    assert!(RecordEntry::new(mul, 18, Some(19)).is_err());
    assert_eq!(RecordEntry::new(mul, 18, Some(0)).unwrap().capacity(), 18);
}

// keep: (c) MulMod shares one outer span across bit pieces and leaves MUL its own slot
#[test]
fn slots_round_only_after_packing() {
    let mul = RecordType::M(MOpcode::MUL);
    let bigint = RecordType::Bigint(BigintFlavour::from_index(0).unwrap());
    let records = RecordEntries::new([
        RecordEntry::new(mul, 1, Some(0)).unwrap(),
        RecordEntry::new(bigint, 3, Some(3)).unwrap(),
    ])
    .unwrap();
    let layout = SlotSpans::new(&records);
    assert_eq!(
        layout
            .slots()
            .iter()
            .map(|s| (s.class, s.first_rank, s.slot_base))
            .collect::<Vec<_>>(),
        [(bigint, 0, 0), (mul, 0, 2), (bigint, 2, 3)]
    );
    assert_eq!(layout.assigned_slots(), 4);
    assert_eq!(layout.log_slots(), Some(2));
    assert_eq!(layout.assigned_bits(), 256 + 2048 * 3);
    assert_eq!(layout.log_bits(), Some(13));
    assert_eq!(
        layout
            .pieces()
            .iter()
            .map(|p| (p.area(), p.offset, p.span.slot_base))
            .collect::<Vec<_>>(),
        [(4096, 0, 0), (2048, 4096, 3), (256, 6144, 2)]
    );
    let split = SlotSpans::with_widen_mask(&records, 0);
    assert_eq!(split.assigned_bits(), 256 + 1281 * 3);
    assert_eq!(split.log_bits(), Some(13));
    assert_eq!(split.pieces().len(), 7);
}

// keep: (c) split columns agree with a dense extension even for a nonzero public suffix
#[test]
fn exact_table_pieces_and_virtual_values() {
    use crate::family::segments::{Placement, Rect};
    use crate::records::KeccakRecord;
    use crate::Layout;
    use jolt_field::F128;
    use std::collections::HashSet;

    let layout = Layout::new(4, 5, 0).unwrap();
    let dead = F128::from_raw(u128::from(KeccakRecord::DEAD_OUTPUT[0]));
    for (ranks, width) in [(1, 1), (8, 128), (13, 451), (18, 1600), (31, 513)] {
        let table = RecordTable::new(ranks).unwrap();
        let exponents: Vec<_> = table.exponents(width).collect();
        let placed = Placement::new(&layout, 10, &exponents).unwrap();
        let view = table
            .rects(width, placed.rects(), placed.log_rows())
            .unwrap();
        assert_eq!(
            view.spans().len(),
            (ranks.count_ones() * width.count_ones()) as usize
        );
        let mut cells = HashSet::new();
        for span in view.spans() {
            for i in span.records() {
                for b in 0..1 << span.log_width {
                    let cell = view.cell(i, span.offset + b).unwrap();
                    assert_eq!(
                        cell,
                        span.rect.cell(((i - span.first) << span.log_width) + b)
                    );
                    assert!(cells.insert(cell));
                }
            }
        }
        assert_eq!(cells.len(), (ranks * width) as usize);
        assert!(view.cell(u64::from(ranks), 0).is_err());
        assert!(!Rect::valid_set(
            &[*placed.rects().first().unwrap(); 2],
            placed.log_rows()
        ));

        let point: Vec<_> = (0..table.log_records())
            .map(|i| F128::from_raw(17 + u128::from(i)))
            .collect();
        let dense = |start: u64, r: &[F128]| {
            (0..1u64 << r.len())
                .map(|i| {
                    let x = if start + i < u64::from(ranks) {
                        F128::from_raw(u128::from(start + i))
                    } else {
                        dead
                    };
                    r.iter().enumerate().fold(x, |v, (j, &z)| {
                        v * (z + F128::from_raw(1 - u128::from(i >> j & 1)))
                    })
                })
                .sum::<F128>()
        };
        assert_eq!(
            table.evaluate_column(&point, dead, |i, low| Some(dense(i, low))),
            Some(dense(0, &point))
        );
        assert_eq!(
            table.virtual_suffix(),
            u64::from(ranks)..u64::from(ranks).next_power_of_two()
        );
    }
}
