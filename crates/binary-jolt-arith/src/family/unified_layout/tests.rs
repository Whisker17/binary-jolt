#![expect(clippy::unwrap_used, reason = "test layouts and pointers are admitted")]

use super::{
    area, prefix_segments, Budget, FamilySegments, PointerTable, PrefixEntry, Segment, SelectError,
    UnifiedPlan,
};
use crate::family::capacity::RecordTable;
use crate::family::segments::{segment_area, Placement, Site};
use crate::{Layout, TraceExponent, MAX_CHUNKS, MAX_CHUNK_BITS};
use rand::seq::SliceRandom;
use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha8Rng;
use std::collections::BTreeSet;

fn packed(exponent: u32) -> Segment {
    Segment {
        exponent,
        packed_read: true,
    }
}

fn pointer(log_records: u8) -> PointerTable {
    PointerTable {
        ranks: 1 << log_records,
        packed_read: true,
    }
}

fn family(fixed: &[Segment], records: Option<u8>) -> FamilySegments<'_> {
    FamilySegments {
        fixed,
        pointer: records.map(pointer),
        word_log: None,
    }
}

fn trace(log_t: u8) -> TraceExponent {
    TraceExponent::try_from(u64::from(log_t)).unwrap()
}

fn counts(plan: &UnifiedPlan) -> (usize, usize) {
    (plan.layout.bytecode_ra().len(), plan.layout.ram_ra().len())
}

// keep: (c) packed RAM prefix geometry admits dyadic spans and rejects overflows
#[test]
fn packed_ram_prefix_never_panics() {
    let table = RecordTable::new(13).unwrap();
    let pieces = prefix_segments(&[PrefixEntry::PackedRamTable(table)], &[3, 2]).unwrap();
    assert!(pieces.iter().map(|s| s.exponent).eq([6, 5, 3, 4, 3, 1]));
    let entry = |capacity_log| [PrefixEntry::PackedRam { capacity_log }];
    assert_eq!(prefix_segments(&entry(9), &[64]), None);
    assert_eq!(prefix_segments(&entry(9), &[63, 63, 63]), None);
    assert_eq!(prefix_segments(&entry(u32::MAX), &[2]), None);

    let mut rng = ChaCha8Rng::seed_from_u64(0xa351);
    for _ in 0..200 {
        let widths: [u8; 4] = rng.gen();
        let capacity: u32 = rng.gen();
        let cells = widths.iter().all(|&width| width < 64).then(|| {
            widths
                .iter()
                .map(|&width| (1u128 << width) - 1)
                .sum::<u128>()
        });
        let fits = cells
            .and_then(|cells| u64::try_from(cells).ok())
            .is_some_and(|cells| cells == 0 || capacity <= u32::MAX - cells.ilog2());
        assert_eq!(prefix_segments(&entry(capacity), &widths).is_some(), fits);
    }

    for (widths, exponents) in [
        (&[5, 4, 4][..], &[14, 13, 12, 11, 9][..]),
        (&[4, 3, 3, 3][..], &[14, 11][..]),
    ] {
        let actual = prefix_segments(&entry(9), widths).unwrap();
        let expected: Vec<_> = exponents
            .iter()
            .map(|&exponent| Segment {
                exponent,
                packed_read: false,
            })
            .collect();
        assert_eq!(actual, expected);
    }
}

// keep: (c) the exact allocator independently checks the area theorem and its row cap
#[test]
fn single_sheet_area_predicts_exact_growth() {
    let mut rng = ChaCha8Rng::seed_from_u64(0x00d1_8d24);
    let layouts: Vec<_> = (1..=28)
        .flat_map(|b| (1..=32).filter_map(move |r| Layout::new(b, r, 0).ok()))
        .collect();
    for _ in 0..10_000 {
        let layout = layouts.choose(&mut rng).unwrap();
        let log_t = rng.gen_range(1..=31);
        let segments: Vec<_> = (0..rng.gen_range(0..=20))
            .map(|_| rng.gen_range(0..=u32::from(log_t) + 10))
            .collect();
        let budget = Budget::Single {
            used: layout.used_columns(),
            log_t: trace(log_t),
        };
        let predicted = budget
            .fit(
                area(segments.iter().copied().map(packed)),
                std::iter::empty(),
            )
            .map(|f| f.log_sheets());
        let placed = Placement::new(layout, usize::from(log_t), &segments).ok();
        let cells = segment_area(&segments);
        assert_eq!(
            Site::new(layout, usize::from(log_t))
                .unwrap()
                .least_sheets(cells),
            predicted.map(|log| 1_u64 << log),
        );
        assert_eq!(predicted, placed.map(|p| p.log_committed_sheets()));
    }
}

// keep: (c) a fragmented two-sheet native layout needs growth even when aggregate area fits
#[test]
fn fixed_native_gap_requires_exact_placement() {
    let layout = Layout::new(17, 24, 0)
        .unwrap()
        .with_read_address_counts(7, 4)
        .unwrap();
    let exponents = [4, 14];
    assert_eq!(layout.used_columns(), 415);
    let occupied = layout.direct_columns().iter().count() + 66;
    assert_eq!(occupied, 366);
    assert_eq!((512 - occupied) * 128, 18_688);
    assert_eq!(Site::new(&layout, 7).unwrap().least_sheets(16_400), Some(2));
    let plan =
        UnifiedPlan::select(&layout, trace(7), &[family(&exponents.map(packed), None)]).unwrap();
    assert_eq!(plan.layout, layout);
    assert_eq!(
        plan.placement,
        Placement::new(&layout, 7, &exponents).unwrap()
    );
    assert_eq!(plan.placement.committed_sheets(), 4);
}

// keep: (c) baseline selection retains the wider baseline on a tie and falls back when only compact fits
#[test]
fn baseline_compares_global_sheet_counts_and_the_row_cap() {
    // Counts (1,4) fit one sheet only with the compact pointer; starting compact would select them.
    let unscored = [FamilySegments {
        fixed: &[],
        pointer: Some(PointerTable {
            packed_read: false,
            ..pointer(20)
        }),
        word_log: None,
    }];
    let plan = UnifiedPlan::select(&Layout::new(1, 20, 0).unwrap(), trace(20), &unscored).unwrap();
    assert_eq!(plan.placement.committed_sheets(), 1);
    assert_eq!(
        (counts(&plan), plan.pointer_chunks),
        ((1, 5), vec![Some(5)])
    );
    // The preferred 58-cell pointer overflows the sheet; the compact one widens to 30 cells.
    let advice = [packed(26), packed(21), packed(22)];
    let families = [family(&advice, Some(20))];
    let plan = UnifiedPlan::select(&Layout::new(18, 18, 0).unwrap(), trace(20), &families).unwrap();
    assert_eq!(plan.placement.committed_sheets(), 1);
    assert_eq!(plan.pointer_chunks, [Some(10)]);
    let base = Layout::new(18, 18, 0).unwrap();
    // Fill every growth sheet through row exponent 32, leaving the same native-sheet budget.
    let mut fixed: Vec<_> = (28..40).map(packed).chain(advice).collect();
    let choose =
        |fixed: &[Segment]| UnifiedPlan::select(&base, trace(20), &[family(fixed, Some(20))]);
    let plan = choose(&fixed).unwrap();
    assert_eq!(plan.pointer_chunks, [Some(10)]);
    assert_eq!(plan.placement.log_rows(), 32);
    fixed.push(packed(25));
    assert!(matches!(choose(&fixed), Err(SelectError::NoFit)));
}

// keep: (c) layout ranking uses actual prefix rectangles and each contender's upgraded pointer
#[test]
fn rank_the_words_of_the_committed_rectangles() {
    let base = Layout::new(9, 14, 0).unwrap();
    for (packed_read, expected) in [(true, (3, 3)), (false, (2, 3))] {
        let segment = Segment {
            exponent: 27,
            packed_read,
        };
        let plan = UnifiedPlan::select(&base, trace(24), &[family(&[segment; 2], None)]).unwrap();
        assert_eq!(counts(&plan), expected);
        if packed_read {
            assert!(plan.placement.rects().iter().all(|r| r.column == 192));
        }
    }
    let base = Layout::new(1, 10, 0).unwrap();
    let plan = UnifiedPlan::select(&base, trace(8), &[family(&[packed(12)], Some(6))]).unwrap();
    assert_eq!(counts(&plan), (1, 2));
    assert_eq!(plan.pointer_chunks, [Some(2)]);
    assert!(plan.placement.rects().iter().all(|r| r.column == 192));
}

// keep: (c) all feasible native pairs compete against an exhaustive placement oracle
#[test]
fn prefix_layout_matches_exhaustive_native_comparison() {
    for (b, r, t) in [(9, 14, 7), (20, 24, 9), (1, 10, 8)] {
        let base = Layout::new(b, r, 0).unwrap();
        for exponents in [
            vec![],
            vec![0, 7, 8, 13, 7, 4, 10],
            vec![19, 9, 15],
            vec![12, 12, 12],
        ] {
            let segments: Vec<_> = exponents
                .iter()
                .copied()
                .enumerate()
                .map(|(i, exponent)| Segment {
                    exponent,
                    packed_read: i % 2 == 0,
                })
                .collect();
            let mut best = None;
            for bc in 1..=MAX_CHUNKS.min(b) {
                for ram in 1..=MAX_CHUNKS.min(r) {
                    if b.div_ceil(bc).max(r.div_ceil(ram)) > MAX_CHUNK_BITS {
                        continue;
                    }
                    let layout = base.with_read_address_counts(bc, ram).unwrap();
                    if layout.log_sheets() != 0 {
                        continue;
                    }
                    let p = Placement::new(&layout, t, &exponents).unwrap();
                    let native_words: BTreeSet<_> = layout
                        .bytecode_ra()
                        .iter()
                        .chain(layout.ram_ra())
                        .flat_map(|c| {
                            let first = usize::from(c.start());
                            (first..first + c.indicators()).map(|col| col / 64)
                        })
                        .collect();
                    let mixed: BTreeSet<_> = segments
                        .iter()
                        .zip(p.rects())
                        .filter(|(s, rect)| s.packed_read && rect.row < 1 << t)
                        .flat_map(|(_, rect)| {
                            (rect.column..rect.column + (1 << rect.log_columns)).map(|col| col / 64)
                        })
                        .filter(|word| native_words.contains(word))
                        .collect();
                    let key = (
                        p.committed_sheets(),
                        mixed.len(),
                        bc + ram,
                        bc.max(ram),
                        layout.used_columns(),
                        ram,
                    );
                    if best.as_ref().is_none_or(|(k, _)| key < *k) {
                        best = Some((key, (bc, ram)));
                    }
                }
            }
            let plan =
                UnifiedPlan::select(&base, trace(t as u8), &[family(&segments, None)]).unwrap();
            assert_eq!(Some(counts(&plan)), best.map(|(_, pair)| pair));
        }
    }
}

// keep: (e) trace and record capacity bounds apply before deriving any segment geometry
#[test]
fn trace_and_record_bounds_apply_to_empty_and_live_families() {
    let base = Layout::new(9, 14, 0).unwrap();
    assert!(matches!(
        UnifiedPlan::select(&base, trace(0), &[]),
        Err(SelectError::Trace(_))
    ));
    let empty = UnifiedPlan::select(&base, trace(31), &[]).unwrap();
    assert_eq!(empty.layout, base);
    assert_eq!(empty.placement.committed_sheets(), 1);
    let fixed =
        |exponent| UnifiedPlan::select(&base, trace(31), &[family(&[packed(exponent)], None)]);
    assert_eq!(fixed(39).unwrap().placement.log_rows(), 32);
    assert!(matches!(fixed(u32::MAX), Err(SelectError::NoFit)));
    assert!(matches!(
        UnifiedPlan::select(&base, trace(31), &[family(&[], Some(32))]),
        Err(SelectError::RecordExponent)
    ));
}

// keep: (d) tied upgrade ratios prefer larger record capacity, then caller order
#[test]
fn upgrade_ties_prefer_larger_record_capacity_then_caller_order() {
    let base = Layout::new(1, 1, 0).unwrap();
    // 56 filler columns leave room for one widest pointer of 2^18 records.
    let filler = [packed(23), packed(24), packed(25)];
    for (first, expected) in [
        (17, [Some(4), Some(3), None]),
        (18, [Some(3), Some(4), None]),
    ] {
        let families = [
            family(&[], Some(first)),
            family(&[], Some(18)),
            family(&filler, None),
        ];
        assert_eq!(
            UnifiedPlan::select(&base, trace(20), &families)
                .unwrap()
                .pointer_chunks,
            expected
        );
    }
    let advice = [packed(25)];
    let families = [
        family(&advice, Some(17)),
        family(&[], Some(18)),
        family(&filler, None),
    ];
    assert_eq!(
        UnifiedPlan::select(&base, trace(20), &families)
            .unwrap()
            .pointer_chunks,
        [Some(3), Some(4), None]
    );
}

// keep: (c) Changed prefix blocks, pointer ranks and word alignment must preserve the complete canonical plan.
#[cfg(not(target_os = "zkvm"))]
#[test]
fn incremental_matches_full_selector() {
    use super::{incremental, Families};
    use crate::integer::placement::RecordPlacement;

    let mut rng = ChaCha8Rng::seed_from_u64(0xc1_b5);
    RecordPlacement::with_selection_cache(true, || {
        for (b, r, t) in [(19, 25, 26), (1, 4, 9), (16, 30, 19), (19, 25, 26)] {
            let base = Layout::new(b, r, 0).unwrap();
            let mut prefix = vec![
                PrefixEntry::PackedRam { capacity_log: 1 },
                PrefixEntry::PackedRamTable(RecordTable::new(13).unwrap()),
            ];
            for i in 0..300 {
                if i % 12 == 0 {
                    prefix.truncate(2);
                }
                let capacity_log = rng.gen_range(1..=u32::from(t));
                prefix.push(match i % 3 {
                    0 => PrefixEntry::Segment(packed(capacity_log)),
                    1 => PrefixEntry::RamBlock {
                        capacity_log,
                        block: rng.gen_range(0..r),
                    },
                    _ => PrefixEntry::PackedRam { capacity_log },
                });
                let ranks = rng.gen_range(1..=1u64 << t);
                let fixed = [packed(capacity_log), packed(u32::from(t))];
                let rest = [FamilySegments {
                    fixed: &fixed,
                    pointer: Some(PointerTable {
                        ranks,
                        packed_read: true,
                    }),
                    word_log: (i % 2 == 0).then_some(5),
                }];
                let families = Families {
                    prefix: Some(&prefix),
                    rest: &rest,
                };
                let full = UnifiedPlan::select_full(&base, trace(t), families);
                let cached = incremental::select(&base, trace(t), families);
                assert_eq!(cached.as_ref(), full.as_ref().ok());
                assert_eq!(UnifiedPlan::select_with(&base, trace(t), families), full);
                if let Ok(plan) = full {
                    let [active] = rest;
                    let padded = [FamilySegments {
                        pointer: Some(PointerTable {
                            ranks: ranks.next_power_of_two(),
                            packed_read: true,
                        }),
                        ..active
                    }];
                    let retry = Families {
                        rest: &padded,
                        ..families
                    };
                    let replacement = incremental::replacement(&plan, trace(t), retry);
                    let expected = RecordPlacement::with_selection_cache(false, || {
                        plan.replacement(trace(t), retry)
                    });
                    assert_eq!(replacement, expected);
                }
            }
        }
    });
}
