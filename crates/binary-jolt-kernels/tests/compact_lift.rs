// `compact_table` is private to the crate, so the module is compiled here from source.
#[path = "../src/packed/lift.rs"]
mod lift;

use crate::support::{point, rng, weighted_bits, ONE};
use jolt_field::F128;
use lift::{compact_table, CompactLift, LiftError};
use rand_chacha::rand_core::RngCore;
use rand_chacha::ChaCha20Rng;

fn check_lift<const N: usize, const TABLES: usize>(
    count: usize,
    bits: usize,
    arena: &mut Vec<F128>,
    rng: &mut ChaCha20Rng,
) {
    let weights = point(count, rng);
    let earlier = arena.clone();
    let lift = CompactLift::new(&weights, bits, arena).unwrap();
    assert_eq!(arena.len() - earlier.len(), N * TABLES);
    assert_eq!(arena[..earlier.len()], earlier);
    // A view keeps its offsets after later lifts extend the shared arena.
    arena.extend(point(3, rng));
    let view = lift.view::<N, TABLES>(arena).unwrap();
    for word in [0, u64::MAX]
        .into_iter()
        .chain((0..64).map(|bit| 1_u64 << bit))
        .chain((0..1000).map(|_| rng.next_u64()))
    {
        assert_eq!(view.lift(word), weighted_bits(&weights, word));
    }
}

// keep: (c) every table layout equals the weighted bit sum and preserves the shared arena before it
#[test]
fn layouts_match_definition() {
    let mut rng = rng(0x0c0a_1ac7);
    let mut arena = point(7, &mut rng);
    check_lift::<256, 4>(32, 8, &mut arena, &mut rng);
    check_lift::<256, 2>(16, 8, &mut arena, &mut rng);
    check_lift::<16, 4>(16, 4, &mut arena, &mut rng);
    check_lift::<16, 2>(8, 4, &mut arena, &mut rng);
    check_lift::<16, 1>(4, 4, &mut arena, &mut rng);
    check_lift::<4, 1>(2, 2, &mut arena, &mut rng);
    check_lift::<2, 1>(1, 1, &mut arena, &mut rng);
    check_lift::<256, 2>(9, 8, &mut arena, &mut rng);
    check_lift::<16, 2>(5, 4, &mut arena, &mut rng);
    check_lift::<4, 0>(0, 2, &mut arena, &mut rng);
}

// keep: (e) malformed weights, widths, views and arenas return typed errors
#[test]
fn rejects_malformed_layouts() {
    let mut arena = vec![ONE; 3];
    for (count, bits, expected) in [
        (65, 8, LiftError::WeightCount { count: 65 }),
        (3, 3, LiftError::Width { bits: 3 }),
    ] {
        let lift = CompactLift::new(&vec![ONE; count], bits, &mut arena);
        assert_eq!(lift.err(), Some(expected));
    }
    assert_eq!(arena, [ONE; 3]);
    let lift = CompactLift::new(&[ONE; 9], 8, &mut arena).unwrap();
    let short = &arena[..arena.len() - 1];
    for error in [
        lift.view::<16, 32>(&arena).err(),
        lift.view::<256, 1>(&arena).err(),
        lift.view::<256, 2>(short).err(),
        lift.view::<256, 2>(&[]).err(),
    ] {
        assert_eq!(error, Some(LiftError::Layout));
    }
    assert_eq!(
        compact_table::<8>(&[ONE; 3]),
        Err(LiftError::TableLength { entries: 8 })
    );
    let error = compact_table::<3>(&[ONE]).unwrap_err();
    assert_eq!(error, LiftError::TableLength { entries: 3 });
    assert_eq!(error.to_string(), "unsupported compact table length 3");
    assert_eq!(
        compact_table::<16>(&[ONE; 5]),
        Err(LiftError::TableWeightCount {
            capacity: 4,
            count: 5
        })
    );
}
