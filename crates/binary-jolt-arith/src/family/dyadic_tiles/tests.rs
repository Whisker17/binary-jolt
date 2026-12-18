use super::{DyadicTiledTable, TileError};
use crate::integer::MOpcode;
use crate::TraceExponent;

// keep: (d) the shared RV64M row map uses the public opcode order for equal sizes
#[test]
fn m_tiles_follow_size_then_opcode_order() {
    let counts = MOpcode::ALL.map(|opcode| {
        if opcode == MOpcode::MUL {
            5
        } else if opcode == MOpcode::DIV {
            6
        } else {
            0
        }
    });
    let table = DyadicTiledTable::rv64m(TraceExponent::literal::<4>(), &counts).unwrap();
    let coords: Vec<_> = table
        .tiles()
        .iter()
        .map(|tile| {
            (
                tile.class_id,
                tile.local_start,
                tile.global_start,
                tile.log_size,
            )
        })
        .collect();
    assert_eq!(
        coords,
        [
            (MOpcode::MUL, 0, 0, 2),
            (MOpcode::DIV, 0, 4, 2),
            (MOpcode::DIV, 4, 8, 1),
            (MOpcode::MUL, 4, 10, 0),
        ]
    );

    let counts =
        MOpcode::ALL.map(|opcode| u64::from(matches!(opcode, MOpcode::DIV | MOpcode::MULW)));
    let table = DyadicTiledTable::rv64m(TraceExponent::literal::<1>(), &counts).unwrap();
    let classes: Vec<_> = table.tiles().iter().map(|tile| tile.class_id).collect();
    assert_eq!(classes, [MOpcode::DIV, MOpcode::MULW]);
}

// keep: (c) aligned tiles partition both rank domains and leave one inactive tail
#[test]
fn tiles_partition_local_and_global_ranks() {
    let cases: &[(&[_], u64)] = &[
        (&[], 1),
        (&[(0, 0), (1, 1), (2, 0)], 1),
        (&[(0, 0), (1, 11), (2, 14)], 32),
        (&[(0, 1 << 30), (1, (1 << 30) - 6), (2, 3)], 1 << 31),
        (&[(0, 1 << 30), (1, (1 << 30) - 1), (2, 1)], 1 << 31),
    ];
    for &(counts, capacity) in cases {
        let (order, narrow): (Vec<_>, Vec<_>) = counts
            .iter()
            .map(|&(class, count)| (class, u32::try_from(count).unwrap()))
            .unzip();
        let table = DyadicTiledTable::from_counts(&order, &narrow).unwrap();
        let total = counts.iter().map(|&(_, count)| count).sum();
        assert_eq!(table.inactive_tail(), total..capacity);
        let log_records = (total != 0).then_some(capacity.ilog2());
        assert_eq!(table.active_log_capacity(), log_records);
        assert!(table.tiles().len() <= counts.len() * log_records.unwrap_or(0).max(1) as usize);

        let mut global_end = 0;
        for tile in table.tiles() {
            let len = 1u64 << tile.log_size;
            assert!(tile.local_start.is_multiple_of(len));
            assert!(tile.global_start.is_multiple_of(len));
            assert_eq!(tile.global_start, global_end);
            global_end += len;
        }
        assert_eq!(global_end, total);
        for &(class, count) in counts {
            let mut local_end = 0;
            for tile in table.tiles().iter().filter(|tile| tile.class_id == class) {
                assert_eq!(tile.local_start, local_end);
                local_end += 1u64 << tile.log_size;
            }
            assert_eq!(local_end, count);
        }
    }
}

// keep: (e) over-capacity live counts are refused
#[test]
fn rejects_over_capacity_counts() {
    let mut counts = [0; MOpcode::ALL.len()];
    counts[..2].copy_from_slice(&[1u64 << 31, 1]);
    assert_eq!(
        DyadicTiledTable::rv64m(TraceExponent::literal::<31>(), &counts),
        Err(TileError::Capacity { log_t: 31 })
    );
    counts[..2].copy_from_slice(&[1, u64::MAX]);
    assert_eq!(
        DyadicTiledTable::rv64m(TraceExponent::literal::<1>(), &counts),
        Err(TileError::Capacity { log_t: 1 })
    );
}
