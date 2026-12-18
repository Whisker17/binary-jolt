#![expect(clippy::unwrap_used, reason = "fixed fixtures have u32 cycles")]

use super::{CycleSupport, RUN};
use crate::round::bind_pair;
use jolt_field::{Zero, F128};
use rayon::prelude::*;

fn value(seed: usize) -> F128 {
    F128::from_raw((seed as u128).wrapping_mul(0x9e37_79b9_7f4a_7c15_f39c_c060_5ced_c835) | 1)
}

/// A support gathered over several tiles whose boundaries split pairs, with
/// lone and paired entries, and its dense table.
fn fixture() -> (CycleSupport, Vec<F128>) {
    let domain = 1 << 17;
    let cycles: Vec<_> = (1..domain)
        .filter(|cycle| cycle % 7 < 3 || cycle % 11 == 0)
        .collect();
    assert!(cycles.len() > 3 * RUN && cycles[2 * RUN] == cycles[2 * RUN - 1] + 1);
    assert_eq!(cycles[2 * RUN - 1] % 2, 0);
    let support = CycleSupport::gather(cycles.len(), 1, |i, pushes| {
        pushes.push(0, cycles[i] as u32, value(cycles[i]));
        Ok::<_, ()>(())
    })
    .unwrap()
    .pop()
    .unwrap();
    assert!(support.increasing());
    let mut dense = vec![F128::zero(); domain];
    for &cycle in &cycles {
        dense[cycle] = value(cycle);
    }
    (support.into_support(), dense)
}

fn assert_matches(support: &CycleSupport, dense: &[F128]) {
    assert!(support.increasing());
    assert!(support.entries().all(|(_, value)| !value.is_zero()));
    assert!(dense
        .iter()
        .enumerate()
        .all(|(cycle, &value)| support.at(cycle) == value));
}

// keep: (c) a bind across segment boundaries that split pairs equals the
// dense fold, sparse or densified, and the pair cursor and the parallel pairs
// read both halves of every occupied pair once
#[test]
fn bind_matches_the_dense_fold() {
    let (support, dense) = fixture();
    let mut cursor = support.cursor(0..dense.len());
    let mut occupied = Vec::new();
    while let Some((pair, [low, high])) = cursor.next_pair() {
        assert_eq!((low, high), (dense[2 * pair], dense[2 * pair + 1]));
        occupied.push((pair, [low, high]));
    }
    assert_eq!(support.pairs().collect::<Vec<_>>(), occupied);
    for challenge in [F128::zero(), F128::from_raw(1), value(5)] {
        let folded: Vec<_> = (dense.chunks(2))
            .map(|pair| bind_pair(pair[0], pair[1], challenge))
            .collect();
        let mut sparse = support.clone();
        sparse.bind(challenge);
        assert_matches(&sparse, &folded);
        assert_eq!(sparse.densify(folded.len(), 0).unwrap(), folded);
        assert!(sparse.is_empty());
    }
}

// keep: (a) ordered pushes need no sort, out-of-order and repeated pushes are
// sorted and summed, merge sums pointwise, and the first error in candidate
// order wins
#[test]
fn gather_and_merge_sum_pushes_by_cycle() {
    let len = 3 * RUN + 7;
    let mut gathered = CycleSupport::gather(len, 2, |i, pushes| {
        pushes.push(0, 2 * i as u32, value(i));
        pushes.push(1, ((len - i) / 2) as u32, value(i));
        Ok::<_, usize>(())
    })
    .unwrap();
    let scattered = gathered.pop().unwrap();
    let ordered = gathered.pop().unwrap();
    assert!(ordered.increasing() && !scattered.increasing());
    let (ordered, scattered) = (ordered.into_support(), scattered.into_support());
    let mut dense = vec![F128::zero(); 2 * len];
    for i in 0..len {
        dense[2 * i] = value(i);
    }
    assert_matches(&ordered, &dense);
    let mut summed = dense.clone();
    for i in 0..len {
        summed[(len - i) / 2] += value(i);
    }
    assert_matches(&CycleSupport::merge(&[&ordered, &scattered]), &summed);
    assert!(CycleSupport::merge(&[&ordered, &ordered]).is_empty());
    // An early stream and a later one with more segments: each merged range
    // holds at most one segment of each, however the occupancy is skewed.
    let late = CycleSupport::gather(5 * RUN, 1, |i, pushes| {
        pushes.push(0, (8 * len + i) as u32, value(i));
        Ok::<_, ()>(())
    })
    .unwrap()
    .pop()
    .unwrap()
    .into_support();
    let skewed = CycleSupport::merge(&[&ordered, &late]);
    let longest = |support: &CycleSupport| {
        (support.segments.iter())
            .map(|segment| segment.indices.len())
            .max()
            .unwrap()
    };
    assert_eq!(skewed.len(), ordered.len() + late.len());
    assert!(longest(&skewed) <= longest(&ordered).max(longest(&late)));
    let failed = CycleSupport::gather(len, 1, |i, _| match i {
        i if i == RUN + 3 || i == 2 * RUN + 1 => Err(i),
        _ => Ok(()),
    });
    assert_eq!(failed.err(), Some(RUN + 3));
}
