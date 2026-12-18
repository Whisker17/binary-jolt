use super::{case, fields, hex, ok, outcome};
use crate::{fixed_transcript, pattern};
use binary_jolt_verifier::{
    hash_suite::HashSuite,
    whir::{
        challenge::draw_positions,
        merkle::{
            digest_lanes, hash_leaf, hash_node, sibling_indices, verify_multiproof, Digest, Leaves,
        },
        params::{Level, LevelKind, Queries},
    },
};
use jolt_field::F128;
use jolt_transcript::ScriptedTranscript;
use serde_json::{json, Value};

fn positions(cases: &mut Vec<Value>) {
    let words = [
        0xffff_ffffu32,
        0x8000_0001,
        3,
        0xc000_0046,
        0x8000_0000,
        0x8000_0001,
        0xffff_ffff,
        13,
    ];
    let draws: Vec<_> = words
        .as_chunks::<4>()
        .0
        .iter()
        .map(|block| {
            F128::from_raw(
                block
                    .iter()
                    .rev()
                    .fold(0, |a, &w| (a << 32) | u128::from(w)),
            )
        })
        .collect();
    for (d, count) in [
        (3, None),
        (32, Some(5u32)),
        (7, Some(6)),
        (4, Some(7)),
        (8, Some(8)),
    ] {
        let level = Level {
            kind: if count.is_some() {
                LevelKind::Johnson
            } else {
                LevelKind::Exact
            },
            d,
            c: d - 1,
            k: 0,
            queries: count.map_or(Queries::All, Queries::Count),
            grind_bits: None,
            fold_grind_bits: vec![],
            next_batch_grind_bits: None,
            leaf_bytes: 16,
        };
        let draws = &draws[..count.unwrap_or_default().div_ceil(4) as usize];
        let mut tape = ScriptedTranscript::with_script(fixed_transcript(0), draws.to_vec());
        let xs = draw_positions(&mut tape, &level).unwrap();
        assert!(tape.script().is_empty());
        assert_eq!(tape.draws().len(), draws.len());
        cases.push(case(
            "positions",
            format!("d{d}"),
            json!({"d":d,"count":count,"draws":fields(draws)}),
            ok(xs),
        ));
    }
}

fn hashes(cases: &mut Vec<Value>, suite: HashSuite) {
    for n in [16, 64, 135, 136, 137, 512] {
        let data = pattern(7 + n + 5, 29);
        let bytes = &data[7..7 + n];
        let digest = hash_leaf(suite, bytes);
        assert_eq!(digest, suite.digest(bytes));
        if n == 64 {
            assert_eq!(
                digest,
                hash_node(
                    suite,
                    bytes[..32].try_into().unwrap(),
                    bytes[32..].try_into().unwrap()
                )
            );
        }
        cases.push(case(
            "hash",
            format!("{}_{}", suite.id(), n),
            json!({"suite":suite.id(),"bytes":hex(&data),"offset":7,"length":n}),
            ok(hex(&digest)),
        ));
    }
}

fn proofs(cases: &mut Vec<Value>, suite: HashSuite) {
    let bytes = pattern(8 * 16, 73);
    let mut layers: Vec<Vec<Digest>> = vec![bytes
        .as_chunks::<16>()
        .0
        .iter()
        .map(|leaf| hash_leaf(suite, leaf))
        .collect()];
    while layers.last().unwrap().len() > 1 {
        let nodes = layers
            .last()
            .unwrap()
            .as_chunks::<2>()
            .0
            .iter()
            .map(|pair| hash_node(suite, &pair[0], &pair[1]))
            .collect();
        layers.push(nodes);
    }
    let depth = layers.len() - 1;
    let verify = |root: &Digest, leaf_bytes, xs: &[usize], opened: &[u8], siblings: &[Digest]| {
        let leaves = Leaves::new(
            opened
                .as_chunks::<8>()
                .0
                .iter()
                .map(|b| u64::from_le_bytes(*b))
                .collect(),
            2,
        )
        .unwrap();
        let lanes: Vec<_> = siblings.iter().map(digest_lanes).collect();
        verify_multiproof(suite, root, depth, leaf_bytes, xs, &leaves, &lanes, 2)
    };
    for (id, mut xs) in [
        ("one", vec![5]),
        ("adjacent", vec![2, 3]),
        ("all", (0..8).collect()),
        ("scattered", vec![0, 3, 5]),
        ("empty", vec![]),
        ("repeated", vec![2]),
        ("unordered", vec![2, 3]),
        ("outside", vec![5]),
        ("width", vec![5]),
        ("count", vec![5]),
        ("missing", vec![5]),
        ("extra", vec![0, 3, 5]),
        ("altered", vec![0, 3, 5]),
        ("root", vec![0, 3, 5]),
    ] {
        let mut root = layers[depth][0];
        let mut siblings: Vec<_> = if xs.is_empty() {
            vec![]
        } else {
            sibling_indices(depth, &xs, 2)
                .unwrap()
                .into_iter()
                .map(|(h, i)| layers[h][i])
                .collect()
        };
        if id == "missing" {
            // The verifier substitutes zero while counting missing siblings.
            *siblings.last_mut().unwrap() = [0; 32];
            root = hash_node(suite, &[0; 32], &layers[depth - 1][1]);
        }
        let mut opened: Vec<_> = xs
            .iter()
            .flat_map(|&x| bytes[16 * x..16 * x + 16].iter().copied())
            .collect();
        if !xs.is_empty() {
            verify(&root, 16, &xs, &opened, &siblings).unwrap();
        }
        let mut leaf_bytes = 16;
        match id {
            "repeated" | "outside" => {
                // Both paths use the same low bits and consume one sibling each per height.
                xs.push(if id == "repeated" {
                    xs[0]
                } else {
                    xs[0] + (1 << depth)
                });
                opened.extend_from_within(..);
                siblings = siblings.into_iter().flat_map(|s| [s, s]).collect();
            }
            "unordered" => {
                xs.reverse();
                opened.as_chunks_mut::<16>().0.reverse();
            }
            "count" => opened.extend_from_within(..),
            "width" => leaf_bytes = 32,
            "missing" => {
                siblings.pop();
            }
            "extra" => siblings.push(root),
            "altered" => siblings[0][0] ^= 1,
            "root" => root[0] ^= 1,
            _ => {}
        }
        let result = verify(&root, leaf_bytes, &xs, &opened, &siblings);
        assert_eq!(
            result.is_ok(),
            matches!(id, "one" | "adjacent" | "all" | "scattered"),
            "{id}"
        );
        let input = json!({
            "suite": suite.id(), "root": hex(&root), "depth": depth, "level": 2,
            "leaf_bytes": leaf_bytes, "positions": xs, "width": 16, "leaves": hex(&opened),
            "siblings": siblings.iter().map(|s|hex(s)).collect::<Vec<_>>(),
        });
        cases.push(case(
            "multiproof",
            format!("{}_{id}", suite.id()),
            input,
            outcome(result),
        ));
    }
}

pub(super) fn vectors() -> Vec<Value> {
    let mut cases = vec![];
    positions(&mut cases);
    for suite in HashSuite::ALL {
        hashes(&mut cases, suite);
        proofs(&mut cases, suite);
    }
    cases
}
