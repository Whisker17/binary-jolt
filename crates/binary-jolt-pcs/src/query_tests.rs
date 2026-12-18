#![expect(clippy::unwrap_used, reason = "tests assert valid query plans")]

use super::{
    sibling_nodes, LevelZeroQueryCapacity, LevelZeroQueryRequest, QueryPlan, QueryReadback,
};
use crate::backend::{CommitPlan, OracleBinding, OwnedCommitInput};
use crate::merkle::MerkleTree;
use binary_jolt_verifier::whir::params::TraceOpening;
use binary_jolt_verifier::{
    commitment::BitsGeometry,
    hash_suite::HashSuite,
    whir::{
        error::{WhirError, WhirPart},
        merkle::{digest_lanes, hash_leaf, sibling_indices, verify_multiproof, Leaves},
        params::{ParameterSet, Queries, Schedule},
    },
};
use jolt_field::{CanonicalBytes, F128};
use std::sync::Arc;

fn input(plan: CommitPlan) -> OwnedCommitInput {
    let rows: Arc<[[u64; 4]]> = vec![[0; 4]; 1 << plan.geometry().log_rows].into();
    OwnedCommitInput::new(plan, &rows).unwrap()
}

fn binding(plan: CommitPlan) -> OracleBinding {
    input(plan).issue().1.oracle.clone()
}

/// t7 with the canonical layout `(k, c, d) = (5, 3, 4)` and an explicit
/// level-zero policy: 16 leaves of 512 bytes.
fn t7(queries: Queries) -> CommitPlan {
    let geometry = BitsGeometry { log_rows: 7 };
    let schedule = Schedule::from_levels(geometry, &[(5, 3, 4, queries, None)]).unwrap();
    CommitPlan::with_schedule(geometry, schedule).unwrap()
}

// keep: (c) query storage bounds actual Merkle authentication
#[test]
fn capacities_bound_the_canonical_level_zero_queries() {
    for t in 7..=25 {
        let plan = CommitPlan::trace(
            BitsGeometry { log_rows: t },
            ParameterSet::default(),
            TraceOpening::Public,
        )
        .unwrap();
        let capacity = plan.query_capacity().unwrap();
        let leaves = 1 << plan.code_log();
        let spread: Vec<usize> = (0..capacity.queries())
            .map(|i| i * (leaves / capacity.queries()))
            .collect();
        let siblings = sibling_indices(plan.code_log(), &spread, 0).unwrap();
        assert!(siblings.len() <= capacity.siblings(), "t{t}");
    }
    let plan = t7(Queries::All);
    let mut level = plan.schedule().levels()[0].clone();
    level.d = 3;
    let leaves = 1 << level.d;
    let shapes: Vec<_> = (1..1usize << leaves)
        .map(|mask| {
            let positions: Vec<_> = (0..leaves).filter(|pos| mask >> pos & 1 == 1).collect();
            (
                positions.len(),
                sibling_indices(level.d, &positions, 0).unwrap().len(),
            )
        })
        .collect();
    for leaf_bytes in [16, 512] {
        level.leaf_bytes = leaf_bytes;
        for queries in (1..=leaves as u32 + 1)
            .map(Queries::Count)
            .chain([Queries::All])
        {
            level.queries = queries;
            let (min, max) = match queries {
                Queries::All => (leaves, leaves),
                Queries::Count(cap) => (1, (cap as usize).min(leaves)),
            };
            let capacity = LevelZeroQueryCapacity::new(&level).unwrap();
            let feasible = || {
                shapes
                    .iter()
                    .copied()
                    .filter(|(q, _)| (min..=max).contains(q))
            };
            let index = |q, s| ((q + s) * 8) as u64;
            let output = |q, s| (q * leaf_bytes + s * 32) as u64;
            assert_eq!(capacity.queries(), max);
            assert_eq!(
                capacity.siblings(),
                feasible().map(|(_, s)| s).max().unwrap()
            );
            assert_eq!(
                capacity.index_bytes().unwrap(),
                feasible().map(|(q, s)| index(q, s)).max().unwrap()
            );
            assert_eq!(
                capacity.output_bytes().unwrap(),
                feasible().map(|(q, s)| output(q, s)).max().unwrap()
            );
            assert_eq!(
                capacity.gather_bytes().unwrap(),
                feasible()
                    .map(|(q, s)| index(q, s) + output(q, s))
                    .max()
                    .unwrap()
            );
        }
    }
}

/// In an eight-leaf tree, every nonempty position set's planned nodes give
/// digests that the verifier's multiproof check accepts against the root.
// keep: (c) query plans authenticate every subset of a small tree
#[test]
fn every_subset_of_a_small_tree_authenticates_through_its_planned_nodes() {
    let leaf = |position: usize| 0x9e37_79b9_7f4a_7c15_u64.wrapping_mul(position as u64 + 1);
    let tree = MerkleTree::from_leaves(HashSuite::Sha3_256, 8, |position| {
        hash_leaf(HashSuite::Sha3_256, &leaf(position).to_le_bytes())
    })
    .unwrap();
    for set in 1..1usize << 8 {
        let positions: Vec<usize> = (0..8).filter(|bit| set >> bit & 1 == 1).collect();
        let digests: Vec<_> = sibling_nodes(8, &positions, 0)
            .unwrap()
            .map(|node| digest_lanes(&tree.nodes()[node]))
            .collect();
        let leaves = Leaves::new(positions.iter().map(|&p| leaf(p)).collect(), 1).unwrap();
        verify_multiproof(
            HashSuite::Sha3_256,
            tree.root(),
            3,
            8,
            &positions,
            &leaves,
            &digests,
            0,
        )
        .unwrap();
    }
}

/// Every nonempty position set of a 16-leaf Count oracle is requested as its
/// positions followed by its planned nodes, as many as the verifier's sibling
/// walk, within the capacity; its reply has 64 words per leaf and four per
/// digest. An All oracle admits no siblings, so only the full set fits.
// keep: (d) query layout orders positions before authentication nodes
#[test]
fn requests_list_positions_then_their_planned_nodes_within_capacity() {
    let count = binding(t7(Queries::Count(16)));
    for set in 1..1usize << 16 {
        let positions: Vec<usize> = (0..16).filter(|bit| set >> bit & 1 == 1).collect();
        let request = LevelZeroQueryRequest::new(count.clone(), &positions).unwrap();
        let siblings = sibling_indices(4, &positions, 0).unwrap().len();
        let nodes: Vec<u64> = sibling_nodes(16, &positions, 0)
            .unwrap()
            .map(|node| node as u64)
            .collect();
        let (leaf_positions, node_indices) = request.indices().split_at(positions.len());
        assert!(leaf_positions
            .iter()
            .copied()
            .eq(positions.iter().map(|&p| p as u64)));
        assert_eq!(node_indices, nodes);
        assert_eq!(
            (request.queries(), request.siblings(), request.leaf_words()),
            (positions.len(), siblings, 64)
        );
        assert!(siblings <= 15);
        assert_eq!(request.output_words(), 64 * positions.len() + 4 * siblings);
        assert!(request.is_for(&count));
    }
    let all = binding(t7(Queries::All));
    let request = LevelZeroQueryRequest::new(all.clone(), &(0..16).collect::<Vec<_>>()).unwrap();
    assert_eq!((request.siblings(), request.output_words()), (0, 1024));
    assert!(!request.is_for(&count));
    assert!(matches!(
        LevelZeroQueryRequest::new(all, &[3]),
        Err(WhirError::Shape {
            part: WhirPart::Digests,
            expected: 0,
            actual: 4
        })
    ));
}

/// Empty, unsorted, repeated and out-of-range positions fail the verifier's
/// position rule before a request exists.
// keep: (e) verifier rejects malformed query positions
#[test]
fn malformed_positions_fail_the_verifier_rule() {
    let oracle = binding(t7(Queries::Count(16)));
    for positions in [&[][..], &[2, 1], &[1, 1], &[16]] {
        assert!(
            matches!(
                LevelZeroQueryRequest::new(oracle.clone(), positions),
                Err(WhirError::MerkleAuthentication { level: 0 })
            ),
            "{positions:?}"
        );
    }
}

/// A reply of exactly the request's words splits into its leaves, then its
/// digests, in order; one word short or long is a shape error.
// keep: (e) query reply rejects data with wrong lengths
#[test]
fn replies_have_exactly_the_requested_shape() {
    let request = LevelZeroQueryRequest::new(binding(t7(Queries::Count(16))), &[0, 5]).unwrap();
    let shape = request.shape();
    let siblings = request.siblings();
    let words = 128 + 4 * siblings;
    let (leaves, digests) = QueryReadback::new((0..words as u64).collect())
        .checked(shape)
        .unwrap();
    assert_eq!((leaves.len(), leaves.width()), (2, 64));
    assert!(leaves.lanes().iter().copied().eq(0..128));
    assert_eq!(digests.len(), siblings);
    for (k, digest) in digests.iter().enumerate() {
        let first = 128 + 4 * k as u64;
        assert_eq!(digest, &[first, first + 1, first + 2, first + 3]);
    }
    for actual in [words - 1, words + 1] {
        assert!(matches!(
            QueryReadback::new(vec![0; actual]).checked(shape),
            Err(WhirError::Shape { part: WhirPart::Leaves, expected, actual: a })
                if expected == words && a == actual
        ));
    }
}

// keep: (c) later query plans authenticate varied leaf widths
#[test]
fn later_query_plans_authenticate_variable_widths_and_all_queries() {
    for queries in [Queries::Count(3), Queries::All] {
        let schedule = Schedule::from_levels(
            BitsGeometry { log_rows: 13 },
            &[
                (5, 9, 10, Queries::Count(3), None),
                (4, 5, 6, queries, None),
                (3, 2, 3, queries, None),
            ],
        )
        .unwrap();
        for (index, level) in schedule.levels().iter().enumerate().skip(1) {
            let count = 1 << level.d;
            let values: Vec<_> = (0..count * level.leaf_bytes / F128::NUM_BYTES)
                .map(|i| {
                    F128::from_raw(
                        (i as u128 + 1).wrapping_mul(0x1122_3344_5566_7788_99aa_bbcc_ddee_ff01),
                    )
                })
                .collect();
            let bytes: Vec<_> = values
                .iter()
                .flat_map(CanonicalBytes::to_bytes_le_vec)
                .collect();
            let tree = MerkleTree::build(HashSuite::Sha3_256, &bytes, level.leaf_bytes).unwrap();
            let positions = match queries {
                Queries::Count(_) => vec![0, count / 2, count - 1],
                Queries::All => (0..count).collect(),
            };
            let plan = QueryPlan::new(level, index, &positions).unwrap();
            assert_eq!(plan.level, index);
            assert_eq!(plan.leaf_bytes(), level.leaf_bytes);
            assert!(plan.positions().eq(positions.iter().copied()));
            let digests = plan.digests(&tree).unwrap();
            let mut words: Vec<_> = positions
                .iter()
                .flat_map(|&position| {
                    bytes[position * level.leaf_bytes..(position + 1) * level.leaf_bytes]
                        .as_chunks::<8>()
                        .0
                        .iter()
                        .map(|word| u64::from_le_bytes(*word))
                })
                .collect();
            words.extend(digests.iter().flatten().copied());
            let (leaves, reply_digests) = QueryReadback::new(words).checked(plan.shape).unwrap();
            verify_multiproof(
                HashSuite::Sha3_256,
                tree.root(),
                level.d,
                level.leaf_bytes,
                &positions,
                &leaves,
                &reply_digests,
                index,
            )
            .unwrap();
            if queries == Queries::All {
                assert_eq!(digests, [] as [[u64; 4]; 0]);
                assert_eq!(plan.shape.output_words, count * level.leaf_bytes / 8);
                assert!(matches!(
                    QueryPlan::new(level, index, &[0]),
                    Err(WhirError::Shape {
                        part: WhirPart::Digests,
                        expected: 0,
                        ..
                    })
                ));
            }
            for actual in [plan.shape.output_words - 1, plan.shape.output_words + 1] {
                assert!(matches!(
                    QueryReadback::new(vec![0; actual]).checked(plan.shape),
                    Err(WhirError::Shape { part: WhirPart::Leaves, expected, actual: got })
                        if expected == plan.shape.output_words && got == actual
                ));
            }
            for positions in [&[][..], &[2, 1], &[1, 1], &[count]] {
                assert!(matches!(
                    QueryPlan::new(level, index, positions),
                    Err(WhirError::MerkleAuthentication { level: got }) if got == index
                ));
            }
        }
    }
}
