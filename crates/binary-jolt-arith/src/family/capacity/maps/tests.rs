use super::*;
use crate::family::capacity::vectors::{B, D, D_REBOUND};
use crate::family::capacity::RecordEntry;

fn records(rows: &[(MOpcode, u32, u32)]) -> RecordEntries {
    RecordEntries::new(
        rows.iter()
            .map(|&(op, b, c)| RecordEntry::new(RecordType::M(op), b, Some(c)).unwrap()),
    )
    .unwrap()
}

fn reserve(entries: &RecordEntries, mode: UpperCells) -> Reserved {
    Reserved::new(entries, TraceExponent::literal::<19>(), mode).unwrap()
}

// keep: (d) examples A and B place classes in the same span and leave the last span dead
#[test]
fn shared_prefix_and_virtual_suffix() {
    for (b, c, log) in [(1, 1, 1), (4, 3, 3)] {
        let entries = records(&[(MOpcode::MUL, b, c), (MOpcode::MULH, 1, 1)]);
        let reserved = reserve(&entries, UpperCells::Segment);
        let live = reserved.bind(&entries).unwrap();
        assert_eq!(reserved.ranks(), u64::from(b + 1));
        assert_eq!(reserved.log_records(), Some(log));
        assert_eq!(live.live(), u64::from(c + 1));
        assert_eq!(
            live.tiles_for(MOpcode::MULH).next().unwrap().global_start,
            u64::from(c)
        );
        let mul = live.window(MOpcode::MUL, 0, b.ilog2()).unwrap();
        assert_eq!(
            mul.flat_map(|t| t.global_start..t.global_start + (1 << t.log_size))
                .collect::<Vec<_>>(),
            (0..u64::from(c)).collect::<Vec<_>>()
        );
        let padded = reserved.padded();
        assert_eq!(padded.ranks(), 1 << log);
        assert_eq!(padded.shared_spans().collect::<Vec<_>>(), [log]);
        assert_eq!(padded.bind(&entries).unwrap(), live);
    }
}

// keep: (c) example C requires 19 P1 terms even with a single capacity span
#[test]
fn one_reserved_span_can_have_many_live_tiles() {
    let entries = records(&[(MOpcode::MUL, 524_288, 524_287)]);
    let reserved = reserve(&entries, UpperCells::Segment);
    assert_eq!(reserved.shared_spans().count(), 1);
    let live = reserved.bind(&entries).unwrap();
    assert_eq!(live.window(MOpcode::MUL, 0, 19).unwrap().count(), 19);
    assert_eq!(live.window(MOpcode::MUL, 524_287, 0).unwrap().count(), 0);
}

// keep: (d) example D distinguishes compact upper slots from shared ranks with holes
#[test]
fn wide_tiles_keep_the_reserved_mode_on_rebind() {
    let rows = |c| records(&[(MOpcode::MUL, 18, c), (MOpcode::MULW, 4, 4)]);
    for (mode, last, spans) in [
        (UpperCells::Segment, 16, vec![4, 1]),
        (UpperCells::InWord, 20, vec![]),
    ] {
        let reserved = reserve(&rows(17), mode);
        assert_eq!(reserved.ranks(), 22);
        assert_eq!(reserved.upper_cells(), Some(mode));
        assert_eq!(reserved.upper_spans().collect::<Vec<_>>(), spans);
        for c in [17, 18] {
            let live = reserved.bind(&rows(c)).unwrap();
            assert_eq!(live.upper_rank(15), Some(15));
            assert_eq!(live.upper_rank(16), None);
            assert_eq!(live.upper_rank(20), Some(last));
            assert_eq!(live.upper_rank(21), (c == 18).then_some(last + 1));
            let tail = live.window(MOpcode::MUL, 16, 1).unwrap().next().unwrap();
            assert_eq!((tail.global_start, tail.log_size), (20, c - 17));
        }
        assert_eq!(reserved.bind(&rows(0)).unwrap().upper_tiles(), &[]);
    }
}

// keep: (e) a cached shape may bind a dead Bigint class but cannot lose it
#[test]
fn zero_count_preserves_bigint_rows() {
    let flavour = BigintFlavour::from_index(0).unwrap();
    let ty = RecordType::Bigint(flavour);
    let rows = |count| RecordEntries::new([RecordEntry::new(ty, 5, Some(count)).unwrap()]).unwrap();
    let reserved = reserve(&rows(4), UpperCells::Segment);
    assert_eq!(reserved.bigint_rows(flavour), 0..5);
    assert_eq!(reserved.local_log(ty), Some(3));
    assert_eq!(reserved.padded().ranks(), 0);
    assert_eq!(
        reserved.bind(&rows(0)).unwrap().bigint_prefix(flavour),
        0..0
    );
    assert_eq!(
        reserved.bind(&records(&[])),
        Err(CapacityError::ShapeMismatch)
    );
}

// keep: (d) Rust and Lean agree on every local, shared and upper start in examples B and D
#[test]
fn worked_vectors() {
    for example in [B, D, D_REBOUND] {
        let entries = records(&example.rows);
        for (mode, starts) in [
            (UpperCells::Segment, example.segment_upper_starts),
            (UpperCells::InWord, example.in_word_upper_starts),
        ] {
            let reserved = reserve(&entries, mode);
            assert!(reserved
                .shared_spans()
                .eq(example.shared_spans.iter().copied()));
            let live = reserved.bind(&entries).unwrap();
            assert!(live
                .tiles()
                .iter()
                .map(|t| (t.class_id, t.local_start, t.global_start, t.log_size))
                .eq(example.tiles));
            assert!(live
                .upper_tiles()
                .iter()
                .map(|t| t.upper_start)
                .eq(starts.iter().copied()));
        }
    }
}
