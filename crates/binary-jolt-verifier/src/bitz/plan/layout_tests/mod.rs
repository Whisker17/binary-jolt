#![expect(clippy::unwrap_used, reason = "test fixtures must be valid")]

use super::{IntegerClass, Layout, Part, PlanError, Present, Rectangle};
use serde::Deserialize;
use std::collections::BTreeMap;

#[derive(Deserialize)]
struct Vector {
    name: String,
    counts: BTreeMap<IntegerClass, u64>,
    limit: u8,
    candidates: Vec<ExpectedLayout>,
}

#[derive(Deserialize)]
struct ExpectedLayout {
    log_n: Option<u8>,
    rectangles: Vec<ExpectedRectangle>,
}

#[derive(Deserialize)]
struct ExpectedRectangle {
    cls: IntegerClass,
    part: Part,
    size: u64,
    offset: u64,
    first: u64,
    height: usize,
    width: usize,
}

fn class_counts(records: &[(IntegerClass, u64)]) -> [u64; IntegerClass::COUNT] {
    IntegerClass::ALL.map(|class| {
        records
            .iter()
            .find_map(|&(candidate, count)| (candidate == class).then_some(count))
            .unwrap_or_default()
    })
}

fn brute_force_widening(present: &[Present]) -> (u8, usize, u64, u32) {
    let logical: u64 = present
        .iter()
        .map(|p| u64::from(p.descriptor.logical_bits) * p.cap)
        .sum();
    if logical == 0 {
        return (0, 0, 0, 0);
    }
    let domain = logical.next_power_of_two();
    let spare = domain - logical;
    let base_pieces: usize = present
        .iter()
        .map(|p| p.descriptor.logical_bits.count_ones() as usize * p.cap.count_ones() as usize)
        .sum();
    let items: Vec<(u32, u64, usize)> = present
        .iter()
        .filter(|p| !p.descriptor.logical_bits.is_power_of_two())
        .map(|p| {
            let b = p.descriptor.logical_bits;
            let ty = Layout::record_type(p.class).unwrap();
            let cost = u64::from(b.next_power_of_two() - b) * p.cap;
            let saved = (b.count_ones() as usize - 1) * p.cap.count_ones() as usize;
            (1u32 << ty.id(), cost, saved)
        })
        .collect();
    let mut best = (0usize, 0u64, 0u32);
    for subset in 0u32..(1u32 << items.len()) {
        let mut cost = 0u64;
        let mut saved = 0usize;
        let mut widen_mask = 0u32;
        for (i, &(bit, c, s)) in items.iter().enumerate() {
            if subset >> i & 1 != 0 {
                cost += c;
                saved += s;
                widen_mask |= bit;
            }
        }
        if cost <= spare
            && (saved > best.0
                || (saved == best.0 && (cost < best.1 || (cost == best.1 && widen_mask < best.2))))
        {
            best = (saved, cost, widen_mask);
        }
    }
    (
        domain.trailing_zeros() as u8,
        base_pieces - best.0,
        logical + best.1,
        best.2,
    )
}

// keep: (c) the width optimizer matches brute-force enumeration over all widening subsets.
#[test]
fn width_optimizer_matches_brute_force_enumeration() {
    let compare = |counts: &[u64; IntegerClass::COUNT]| {
        let present = Present::all(counts).unwrap();
        let spans = Layout::place(present.iter().map(|p| (p.class, p.cap))).unwrap();
        let layout = Layout::new(&present).unwrap();
        let (log_n, pieces, assigned, mask) = brute_force_widening(&present);
        assert_eq!(layout.log_N, log_n, "counts: {counts:?}");
        assert_eq!(layout.rectangles.len(), pieces, "counts: {counts:?}");
        assert_eq!(spans.assigned_bits(), assigned, "counts: {counts:?}");
        assert_eq!(spans.widen_mask(), mask, "counts: {counts:?}");
    };

    let mut state = 7u64;
    for (include_m, include_bigint) in [(true, false), (false, true), (true, true)] {
        for _ in 0..4_000 {
            let counts = IntegerClass::ALL.map(|class| {
                let included = if class.is_m() {
                    include_m
                } else {
                    include_bigint
                };
                if !included {
                    return 0;
                }
                state = state
                    .wrapping_mul(6_364_136_223_846_793_005)
                    .wrapping_add(1);
                let sample = state >> 32;
                let capacity = 1 << ((sample >> 4) % 20);
                match sample % 4 {
                    0 => 0,
                    1 => capacity,
                    _ => 1 + (sample >> 9) % capacity,
                }
            });
            compare(&counts);
        }
    }

    compare(&[0; IntegerClass::COUNT]);
    for class in IntegerClass::ALL {
        if class.descriptor().logical_bits.is_power_of_two() {
            compare(&class_counts(&[(class, 3)]));
        }
    }
}

// keep: (c) equal piece savings break ties by fewest spare bits spent.
#[test]
fn width_optimizer_breaks_piece_ties_by_spare_bits_spent() {
    // MUL=4, MULW=1, DIVU=1, REM=1 -> logical=1729, spare=319; REM (cost 192) beats DIVU (255).
    let counts = class_counts(&[
        (IntegerClass::Mul, 4),
        (IntegerClass::Mulw, 1),
        (IntegerClass::Divu, 1),
        (IntegerClass::Rem, 1),
    ]);
    let layout = Layout::of_counts(&counts).unwrap().unwrap();
    assert_eq!(layout.log_N, 11);
    assert!(layout
        .rectangles
        .iter()
        .any(|r| r.class == IntegerClass::Rem && r.part == Part::Whole));
    assert!(layout
        .rectangles
        .iter()
        .any(|r| r.class == IntegerClass::Divu && matches!(r.part, Part::Bit(_))));
}

// keep: (d) P1 rejects capacities outside the record entry domain.
#[test]
fn width_optimizer_rejects_out_of_range_capacities() {
    let counts = class_counts(&[(IntegerClass::Divu, 1 << 54), (IntegerClass::Mul, 1)]);
    let present = Present::all(&counts).unwrap();
    assert!(matches!(Layout::new(&present), Err(PlanError::Overflow)));
}

// keep: (d) P1 layouts match independent vectors
#[test]
fn layouts_match_the_python_reference() {
    let vectors: Vec<Vector> = serde_json::from_str(include_str!("vectors.json")).unwrap();
    for vector in vectors {
        let counts = IntegerClass::ALL.map(|class| vector.counts.get(&class).copied().unwrap_or(0));
        let present = Present::all(&counts).unwrap();
        match Layout::of_counts(&counts).unwrap() {
            None => assert!(vector.candidates.iter().all(|c| c.log_n.is_none())),
            Some(layout) if layout.log_N <= vector.limit => {
                let [expected]: &[ExpectedLayout; 1] =
                    vector.candidates.as_slice().try_into().unwrap();
                assert_eq!(Some(layout.log_N), expected.log_n, "{}", vector.name);
                let actual = layout
                    .rectangles
                    .iter()
                    .map(|r| (r.class, r.part, r.size, r.offset));
                let reference = expected
                    .rectangles
                    .iter()
                    .map(|r| (r.cls, r.part, r.size, r.offset));
                assert!(actual.eq(reference), "{}", vector.name);
            }
            Some(_) => assert!(vector.candidates.is_empty(), "{}", vector.name),
        }
        for expected in vector.candidates.iter().flat_map(|c| &c.rectangles) {
            let rect = Rectangle {
                class: expected.cls,
                part: expected.part,
                size: expected.size,
                offset: expected.offset,
            };
            let cap = present.iter().find(|p| p.class == rect.class).unwrap().cap;
            let log_capacity = expected.height;
            assert_ne!(cap & (1 << log_capacity), 0, "{}", vector.name);
            assert_eq!(
                expected.first,
                cap >> (log_capacity + 1) << (log_capacity + 1)
            );
            assert!(rect.is_full_height(expected.width, log_capacity));
        }
    }
}
