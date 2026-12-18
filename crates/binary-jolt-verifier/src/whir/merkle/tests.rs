use super::{
    digest_lanes, sibling_count, sibling_indices, verify_multiproof, Digest, DigestLanes, Leaves,
    MerkleScratch,
};
use crate::hash_suite::HashSuite;
use crate::whir::error::{WhirError, WhirPart};
use std::collections::BTreeSet;

// keep: (b) the r1-s1 join reserves for the exhaustive trace entrance before opening it.
#[test]
fn join_reserves_for_exhaustive_entrance() {
    use crate::commitment::{BitsGeometry, StaticGeometry};
    use crate::grinding::GrindBits;
    #[cfg(feature = "test-utils")]
    use crate::whir::join_schedule::Selection;
    use crate::whir::{
        join_schedule::JoinSchedule,
        params::{ParameterSet, Queries, Schedule},
    };

    let geometry = BitsGeometry { log_rows: 11 };
    let static_geometry = StaticGeometry::new(5, 4).unwrap();
    let parameters = ParameterSet::new(1).unwrap();
    let trace = Schedule::nonterminal_trace(geometry, parameters).unwrap();
    let statics = Schedule::static_opening(static_geometry).unwrap();
    // The certified join at (t, b_s) = (11, 6) opens both entrances exhaustively.
    let join = JoinSchedule {
        trace: trace.clone(),
        bridge: trace.parameters().bridge_grind_bits,
        trace_count: 1,
        static_count: 1,
        tail: Schedule::public_trace(BitsGeometry { log_rows: 7 }, parameters)
            .unwrap()
            .into_body(),
        gq: None,
        gb: GrindBits::new(9),
        query_count: 0,
        m: 7,
    };
    #[cfg(feature = "test-utils")]
    assert_eq!(
        Selection::force_join(geometry, static_geometry, parameters)
            .unwrap()
            .as_ref(),
        Some(&join)
    );
    let mut scratch = MerkleScratch::default();
    let [entrance, _] = scratch.reserve_join(&trace, &statics, &join).unwrap();
    assert_eq!(entrance.queries, Queries::All);
    assert_eq!(scratch.frontier.len(), 512);
}

// keep: (c) A borrowed leaf frame admits exactly the widths and counts of division.
#[test]
fn counted_leaf_frames_match_division() {
    use super::LeafView;

    let words = [1, 2, 3, 4, 5, 6, 7, 8, 9];
    for len in 0..=words.len() {
        for width in [0, 1, 2, 3, 4, 8, 9, 10, usize::MAX] {
            for count in (0..=words.len()).chain([usize::MAX]) {
                let lanes = &words[..len];
                let expected =
                    len.checked_rem(width) == Some(0) && len.checked_div(width) == Some(count);
                let view = LeafView::new(lanes, width, count);
                assert_eq!(view.is_some(), expected);
                if let Some(view) = view {
                    assert_eq!(
                        view.iter().collect::<Vec<_>>(),
                        lanes.chunks_exact(width).collect::<Vec<_>>()
                    );
                }
            }
        }
    }
}

// keep: (c) Scalar verifier hashes charge one permutation per Keccak block including padding
#[cfg(feature = "test-utils")]
#[test]
fn finalized_hash_owners_count_padding_rate_boundaries() {
    use super::{hash_lanes, hash_leaf, hash_node, SHA3_DOMAIN};
    use crate::whir::work::{HashWork, WorkScope};

    for (bytes, permutations) in [(135, 1), (136, 2)] {
        let scope = WorkScope::new();
        assert_eq!(scope.counts(), None);
        let _ = hash_leaf(HashSuite::Sha3_256, &vec![0; bytes]);
        assert_eq!(
            scope.counts().unwrap(),
            HashWork {
                leaf_hashes: 1,
                leaf_bytes: bytes as u64,
                permutations,
                ..HashWork::default()
            }
        );
    }
    let scope = WorkScope::new();
    let _ = hash_lanes::<SHA3_DOMAIN>(&[0; 17]);
    let aligned = HashWork {
        leaf_hashes: 1,
        leaf_bytes: 136,
        permutations: 2,
        ..HashWork::default()
    };
    assert_eq!(scope.counts(), Some(aligned));
    let _ = hash_node(HashSuite::Sha3_256, &[0; 32], &[0; 32]);
    assert_eq!(
        scope.counts(),
        Some(HashWork {
            node_hashes: 1,
            permutations: 3,
            ..aligned
        })
    );
}

/// Every query set of a depth-three tree of 512-byte leaves, against a tree
/// and per-leaf paths built with an independent hash of each suite.
// keep: (e) Reusing a frontier across query sets preserves Merkle tamper rejection.
#[test]
fn multiproofs_accept_and_reject_every_tamper() {
    for suite in HashSuite::ALL {
        multiproofs_accept_and_reject_every_tamper_in(suite);
    }
}

fn multiproofs_accept_and_reject_every_tamper_in(suite: HashSuite) {
    let other = match suite {
        HashSuite::Sha3_256 => HashSuite::Keccak256,
        HashSuite::Keccak256 => HashSuite::Sha3_256,
    };
    let depth = 3;
    let leaves: Vec<Vec<u64>> = (0..8u64)
        .map(|leaf| (0..64).map(|i| (leaf << 56) ^ (i * 0x9e37_79b9)).collect())
        .collect();
    let bytes = |lanes: &[u64]| -> Vec<u8> { lanes.iter().flat_map(|l| l.to_le_bytes()).collect() };
    let mut layers: Vec<Vec<Digest>> = vec![leaves
        .iter()
        .map(|leaf| suite.digest(&bytes(leaf)))
        .collect()];
    for _ in 0..depth {
        let next = layers
            .last()
            .unwrap()
            .as_chunks::<2>()
            .0
            .iter()
            .map(|pair| suite.digest(&pair.concat()))
            .collect();
        layers.push(next);
    }
    let root = layers[depth][0];
    let mut scratch = MerkleScratch::default();
    for mask in 1u32..1 << 8 {
        let positions: Vec<usize> = (0..8).filter(|p| mask & (1 << p) != 0).collect();
        let opened: Vec<u64> = positions.iter().flat_map(|&p| leaves[p].clone()).collect();
        let mut missing = BTreeSet::new();
        for &position in &positions {
            for height in 0..depth {
                let sibling = (position >> height) ^ 1;
                if !positions.iter().any(|&p| p >> height == sibling) {
                    let _ = missing.insert((height, sibling));
                }
            }
        }
        let proof: Vec<DigestLanes> = missing
            .iter()
            .map(|&(height, index)| digest_lanes(&layers[height][index]))
            .collect();
        let mut verify_in = |suite, opened: &[u64], proof: &[DigestLanes], root: &Digest| {
            let opened = Leaves::new(opened.to_vec(), 64).unwrap();
            scratch.verify_multiproof_view(
                suite,
                root,
                depth,
                512,
                &positions,
                (opened.view(), proof),
                5,
            )
        };
        let rejected = Err(WhirError::MerkleAuthentication { level: 5 });
        assert_eq!(verify_in(other, &opened, &proof, &root), rejected);
        let mut verify = |opened: &[u64], proof: &[DigestLanes], root: &Digest| {
            verify_in(suite, opened, proof, root)
        };
        assert_eq!(verify(&opened, &proof, &root), Ok(()));
        for i in 0..proof.len() {
            for lane in 0..4 {
                let mut changed = proof.clone();
                changed[i][lane] ^= 1 << 63;
                assert_eq!(verify(&opened, &changed, &root), rejected);
            }
        }
        for i in 0..positions.len() {
            for lane in [0, 16, 17, 63] {
                let mut changed = opened.clone();
                changed[64 * i + lane] ^= 1;
                assert_eq!(verify(&changed, &proof, &root), rejected);
            }
        }
        for byte in [0, 31] {
            let mut changed = root;
            changed[byte] ^= 1;
            assert_eq!(verify(&opened, &proof, &changed), rejected);
        }
        let mut extra = proof.clone();
        extra.push([0; 4]);
        assert_eq!(
            verify(&opened, &extra, &root),
            Err(WhirError::CountMismatch {
                level: 5,
                part: WhirPart::Digests,
                expected: proof.len(),
                actual: proof.len() + 1,
            })
        );
        if let Some((_, short)) = proof.split_last() {
            assert_eq!(
                verify(&opened, short, &root),
                Err(WhirError::CountMismatch {
                    level: 5,
                    part: WhirPart::Digests,
                    expected: proof.len(),
                    actual: short.len(),
                })
            );
        }
    }
}

// keep: (d) Small Merkle multiproofs use canonical sibling order
#[test]
fn canonical_smallest_multiproofs() {
    assert_eq!(sibling_indices(0, &[0], 0), Ok(vec![]));
    assert_eq!(sibling_indices(1, &[0], 0), Ok(vec![(0, 1)]));
    assert_eq!(sibling_indices(1, &[1], 0), Ok(vec![(0, 0)]));
    assert_eq!(sibling_indices(2, &[0, 2], 0), Ok(vec![(0, 1), (0, 3)]));
    assert_eq!(sibling_indices(2, &[0, 1], 0), Ok(vec![(1, 1)]));
    assert_eq!(
        sibling_indices(3, &[1, 4, 5], 0),
        Ok(vec![(0, 0), (1, 1), (1, 3)])
    );
    assert_eq!(sibling_indices(2, &[0, 1, 2, 3], 0), Ok(vec![]));
}

// keep: (e) Merkle proofs reject malformed positions and shapes
#[test]
fn malformed_positions_and_shapes_have_typed_errors() {
    for positions in [&[][..], &[0, 0], &[1, 0], &[0, 4], &[usize::MAX]] {
        assert_eq!(
            sibling_indices(2, positions, 7),
            Err(WhirError::MerkleAuthentication { level: 7 })
        );
    }
    assert_eq!(
        sibling_indices(usize::BITS as usize, &[0], 0),
        Err(WhirError::LengthOverflow {
            part: WhirPart::Leaves
        })
    );
    assert_eq!(
        verify_multiproof(
            HashSuite::Sha3_256,
            &[0; 32],
            0,
            16,
            &[0],
            &Leaves::new(vec![0; 1], 1).unwrap(),
            &[],
            7
        ),
        Err(WhirError::Shape {
            part: WhirPart::Leaves,
            expected: 16,
            actual: 8
        })
    );
    assert_eq!(
        verify_multiproof(
            HashSuite::Sha3_256,
            &[0; 32],
            0,
            16,
            &[0],
            &Leaves::new(vec![0; 3], 3).unwrap(),
            &[],
            7
        ),
        Err(WhirError::Shape {
            part: WhirPart::Leaves,
            expected: 16,
            actual: 24
        })
    );
    assert_eq!(Leaves::new(vec![0; 3], 0), None);
    assert_eq!(Leaves::new(vec![0; 3], 2), None);
    assert_eq!(Leaves::new(vec![], 2).map(|leaves| leaves.len()), Some(0));
}

mod sha3_fixtures {
    use super::super::{
        digest_bytes, hash_lanes, hash_leaf, hash_node, hash_node_lanes, SHA3_DOMAIN,
    };
    use super::*;

    fn hex_digest(hex: &str) -> Digest {
        let nibbles: Vec<u8> = hex.chars().map(|c| c.to_digit(16).unwrap() as u8).collect();
        std::array::from_fn(|i| (nibbles[2 * i] << 4) | nibbles[2 * i + 1])
    }

    // keep: (d) Selected leaf digests match published vectors
    #[test]
    fn selected_digest_published_vectors() {
        // FIPS 202 SHA3-256 vectors.
        for (bytes, hex) in [
            (
                &b"abc"[..],
                "3a985da74fe225b2045c172d6bd390bd855f086e3e9d525b46bfe24511431532",
            ),
            (
                &b""[..],
                "a7ffc6f8bf1ed76651c14756a061d662f580ff4de43b49fa82d80a4b80f8434a",
            ),
        ] {
            assert_eq!(hash_leaf(HashSuite::Sha3_256, bytes), hex_digest(hex));
        }
        // Keccak-256 vectors with the original `0x01` pad byte.
        for (bytes, hex) in [
            (
                &b"abc"[..],
                "4e03657aea45a94fc7d47ba826c8d667c0d1e6e33a64a036ec44f58fa12d6c45",
            ),
            (
                &b""[..],
                "c5d2460186f7233c927e7db2dcc703c0e500b653ca82273b7bfad8045d85a470",
            ),
        ] {
            assert_eq!(hash_leaf(HashSuite::Keccak256, bytes), hex_digest(hex));
        }
    }

    // keep: (d) Lane and byte hashers agree with independent digest vectors
    #[test]
    fn lane_and_byte_hashers_match_nist_and_independent_vectors() {
        // NIST SHA3-256 1600-bit message: 200 bytes of 0xa3.
        assert_eq!(
            hash_leaf(HashSuite::Sha3_256, &[0xa3; 200]),
            hex_digest("79f38adec5c20307a98ef76e8324afbfd46cfd81b22e3973c65fa1bd9de31787")
        );
        // Digests of bytes (167 i + 13) mod 256, frozen from an independent SHA3-256.
        for (len, hex) in [
            (
                0,
                "a7ffc6f8bf1ed76651c14756a061d662f580ff4de43b49fa82d80a4b80f8434a",
            ),
            (
                8,
                "a61ac83abd73945fd1361d363c1a4be85a6869e2322a66a63cc91a9063cfb67a",
            ),
            (
                64,
                "29dc2fc1a09cbfd1d0dd17422646eeb7e18131316da9eda681b798983551ca04",
            ),
            (
                128,
                "dbbf83ee9502760c62ebf6cd9761118590a1a04a1b11c6b7d7f0e7126475a575",
            ),
            (
                135,
                "8ffba2f5ead0112bd957428063b8708360d8f170bf3e3356271a6654492ef4b9",
            ),
            (
                136,
                "8637968a097008c992af0ee4342d218de523a99eef03a4daf8359cccb473a432",
            ),
            (
                137,
                "02d732fe199f4198f8fa57a5990dd8caa812d12b1d2c9fec47b678dc57d1829d",
            ),
            (
                272,
                "067c72dbe4cd02e06b73a398232c1865f9b87450f1973dd585e71db549400850",
            ),
            (
                256,
                "504503c9ddedf72e7e3563cc886e1cf1f6f38788fc2cb7e644c9aa9b9cc75eb5",
            ),
            (
                512,
                "fc805ab95f6a87b674a441dfd47b6843d285d28a3e6addc5947fb7245e9c22b6",
            ),
        ] {
            let bytes: Vec<u8> = (0..len).map(|i| (i * 167 + 13) as u8).collect();
            let expected = hex_digest(hex);
            assert_eq!(
                hash_leaf(HashSuite::Sha3_256, &bytes),
                expected,
                "{len} bytes"
            );
            if len % 8 == 0 {
                let lanes: Vec<u64> = bytes
                    .as_chunks::<8>()
                    .0
                    .iter()
                    .map(|word| u64::from_le_bytes(*word))
                    .collect();
                assert_eq!(
                    digest_bytes(&hash_lanes::<SHA3_DOMAIN>(&lanes)),
                    expected,
                    "{len} bytes"
                );
            }
            if len == 64 {
                let left: Digest = bytes[..32].try_into().unwrap();
                let right: Digest = bytes[32..].try_into().unwrap();
                assert_eq!(hash_node(HashSuite::Sha3_256, &left, &right), expected);
                assert_eq!(
                    digest_bytes(&hash_node_lanes::<SHA3_DOMAIN>(
                        &digest_lanes(&left),
                        &digest_lanes(&right)
                    )),
                    expected
                );
            }
        }
    }
}

// keep: (c) Count-free multiproofs consume exactly the siblings the prover emits.
#[test]
fn sibling_count_matches_every_small_multiproof() {
    for depth in 0..=4 {
        let width = 1usize << depth;
        for mask in 1..(1usize << width) {
            let positions = (0..width)
                .filter(|p| mask & (1 << p) != 0)
                .collect::<Vec<_>>();
            assert_eq!(
                sibling_count(depth, &positions),
                Some(sibling_indices(depth, &positions, 0).unwrap().len())
            );
        }
    }
    for positions in [&[][..], &[1, 1], &[2, 1], &[4]] {
        assert_eq!(sibling_count(2, positions), None);
    }
}
