use super::{Encoder, FusedPart, FusedShape, FusedSpan, FUSED_PIECES_PER_THREAD};
use crate::merkle::{MerkleBuilder, MerkleTree};
use crate::open::test_support::{eq_e, on_threads, packed, packed_rows, Words};
use binary_jolt_verifier::hash_suite::HashSuite;
use binary_jolt_verifier::whir::code::{encode_by_definition, DomainTable};
use binary_jolt_verifier::whir::error::{WhirError, WhirPart};
use jolt_field::{Field, One, Zero, F128, F8};
use rayon::prelude::{
    IndexedParallelIterator, IntoParallelIterator, ParallelIterator, ParallelSliceMut,
};
use rayon::ThreadPoolBuilder;
use std::ops::Range;
use std::sync::atomic::{AtomicUsize, Ordering};

fn word(raw: u64) -> F128 {
    packed([raw, 0])
}

/// The first `c` normalized subspace polynomials at each position, from their
/// roots, independently of `DomainTable` and `Encoder`.
fn subspace_values(c: usize, positions: &[usize]) -> Vec<Vec<F128>> {
    let subspace =
        |l, x: usize| (0..1usize << l).fold(F128::one(), |p, root| p * word((x ^ root) as u64));
    let inverses: Vec<_> = (0..c)
        .map(|l| subspace(l, 1 << l).inverse().unwrap())
        .collect();
    positions
        .into_par_iter()
        .map(|&x| {
            let layers = inverses.iter().enumerate();
            layers
                .map(|(l, &inverse)| subspace(l, x) * inverse)
                .collect()
        })
        .collect()
}

/// Basis polynomial `w` at a position with these subspace values.
fn basis_value(subspaces: &[F128], w: usize) -> F128 {
    let layers = subspaces.iter().enumerate();
    layers
        .filter(|(l, _)| w >> l & 1 != 0)
        .map(|(_, &value)| value)
        .product()
}

// keep: (c) additive encoding and the native word order of rows against direct polynomial evaluation
#[test]
fn encodings_match_direct_polynomial_at_every_position() {
    let mut rng = Words(42);
    let table = DomainTable::<F128>::new(7, 8).unwrap();
    for d in 2..=8 {
        for c in 1..d {
            for k in [0, 1, 3, 4, 5, 6] {
                let lanes = 1 << k;
                let shape = format!("c={c} d={d} lanes={lanes}");
                let encoder = Encoder::new(&table, c, d, lanes).unwrap();
                let rows = rng.rows(c + k - 1);
                let message = packed_rows(&rows);
                let want = encode_by_definition(&message, c, d, lanes).unwrap();
                assert_eq!(
                    encoder.encode_extension(&message).unwrap(),
                    want,
                    "E {shape}"
                );
                assert_eq!(encoder.encode_rows(&rows).unwrap(), want, "rows {shape}");
            }
        }
    }
}

// keep: (c) packed lane encoding against direct polynomial evaluation
#[test]
fn packed_lane_groups_match_the_polynomial_at_every_position() {
    let mut rng = Words(57);
    let (c, d, lanes, width) = (5, 7, 16, 4);
    let table = DomainTable::<F128>::new(c, d).unwrap();
    let encoder = Encoder::new(&table, c, d, lanes).unwrap();
    let rows = rng.rows(c + 3);
    let message = packed_rows(&rows);
    let want = encode_by_definition(&message, c, d, lanes).unwrap();
    for start in (0..lanes).step_by(width) {
        let got = encoder
            .encode_rows_lane_group(&rows, start, width, None)
            .unwrap();
        for (group, leaf) in got.chunks_exact(width).zip(want.chunks_exact(lanes)) {
            assert_eq!(group, &leaf[start..start + width]);
        }
    }
}

// keep: (c) Raw packing and up to five lowest NTT layers in two windows per snapshot geometry
#[test]
fn u4_snapshot_lane_encoder_matches_literal_packed_polynomials() {
    use binary_jolt_verifier::whir::{params::Schedule, sample::sample_coordinates};

    let mut rng = Words(57);
    for s in 3..=29 {
        let schedule = Schedule::snapshot(s).unwrap();
        let first = &schedule.levels()[0];
        let (c, d) = (first.c, first.d);
        let lanes = 1 << first.k;
        let table = DomainTable::<F128>::new(c, d).unwrap();
        let encoder = Encoder::new(&table, c, d, lanes).unwrap();
        let low = c.min(5);
        let window = 1 << low;
        let rows = rng.rows(low + first.k - 1);
        let message = packed_rows(&rows);
        let low_delta = table.w_hat(0, 2);
        for base in [0, (1 << d) - window] {
            // With only low coefficients, the earlier butterfly layers
            // replicate these inputs into each window without a multiplication.
            let mut actual: Vec<_> = (0..message.len())
                .map(|i| Encoder::packed_symbol(&rows, i))
                .collect();
            encoder.local_layers(&mut actual, lanes, base, low, low_delta);
            for (i, leaf) in actual.chunks_exact(lanes).enumerate() {
                let mut weights = vec![F128::zero(); low];
                sample_coordinates(F128::from_raw((base + i) as u128), &mut weights);
                let basis: Vec<_> = (0..window).map(|t| basis_value(&weights, t)).collect();
                for (lane, &encoded) in leaf.iter().enumerate() {
                    let expected: F128 = basis
                        .iter()
                        .enumerate()
                        .map(|(t, &weight)| message[t * lanes + lane] * weight)
                        .sum();
                    assert_eq!(
                        encoded,
                        expected,
                        "s={s}, position={}, lane={lane}",
                        base + i
                    );
                }
            }
        }
    }
}

// keep: (c) small transform shapes against direct basis evaluation
#[test]
fn every_tiny_shape_matches_direct_encoding_and_transpose() {
    for d in 0..=5 {
        for c in 0..=d {
            let domain = DomainTable::<F128>::new(c, d).unwrap();
            for k in 0..=3 {
                let lanes = 1usize << k;
                let message: Vec<_> = (0..(1 << c) * lanes)
                    .map(|i| F128::from_raw((i as u128 + 1).rotate_left(73) ^ (17 * i as u128 + 3)))
                    .collect();
                let code = Encoder::new(&domain, c, d, lanes)
                    .unwrap()
                    .encode_extension(&message)
                    .unwrap();
                assert_eq!(
                    code,
                    encode_by_definition(&message, c, d, lanes).unwrap(),
                    "c={c},d={d},k={k}"
                );
                let mut weights: Vec<_> = (0..1 << d)
                    .map(|x| F128::from_raw((x as u128 + 5).rotate_left(91)))
                    .collect();
                let duals: Vec<F128> = (0..lanes)
                    .map(|lane| {
                        code.chunks_exact(lanes)
                            .zip(&weights)
                            .map(|(column, weight)| column[lane] * *weight)
                            .sum()
                    })
                    .collect();
                let transposed = Encoder::new(&domain, c, d, 1)
                    .unwrap()
                    .transpose(&mut weights)
                    .unwrap();
                for (lane, dual) in duals.iter().enumerate() {
                    let contracted: F128 = message
                        .chunks_exact(lanes)
                        .zip(&transposed)
                        .map(|(column, weight)| column[lane] * *weight)
                        .sum();
                    assert_eq!(contracted, *dual, "c={c},d={d},k={k},lane={lane}");
                }
            }
        }
    }
}

// keep: (c) parallel encoder at the small-transform cutoff against direct evaluation
#[test]
fn small_encoding_cutoff_obeys_definition_on_twelve_threads() {
    on_threads(12, || {
        let c = 5;
        let lanes = 16;
        let table = DomainTable::<F128>::new(c, 13).unwrap();
        let mut rng = Words(712);
        let message = rng.elements((1 << c) * lanes);
        let rows = rng.rows(c + 3);
        let row_message = packed_rows(&rows);
        for d in [7, 8, 9] {
            let expected = encode_by_definition(&message, c, d, lanes).unwrap();
            let encoder = Encoder::new(&table, c, d, lanes).unwrap();
            assert_eq!(encoder.encode_extension(&message).unwrap(), expected);
            let mut builder = MerkleBuilder::new(1 << d).unwrap();
            let reusable = vec![F128::one(); expected.len()];
            assert_eq!(
                builder
                    .fill_leaves(|leaves| {
                        encoder.encode_extension_with_leaves_into(&message, leaves, reusable)
                    })
                    .unwrap(),
                expected
            );
        }
        for d in [7, 8, 9, 11, 12, 13] {
            let expected = encode_by_definition(&row_message, c, d, lanes).unwrap();
            let encoder = Encoder::new(&table, c, d, lanes).unwrap();
            assert_eq!(encoder.encode_rows(&rows).unwrap(), expected, "d={d}");
        }
    });
}

// keep: (c) fused transform layers against direct evaluation
#[test]
fn every_fused_layer_split_matches_definition() {
    let mut rng = Words(1009);
    // Splits give one to three fused passes, one or two tiles per run
    // row, and windows on either side of HASH_WINDOW_LOG; 512-byte leaves
    // cap the hashed lane count.
    for (c, d, lane_counts) in [
        (7, 8, &[1, 2, 4, 8, 16, 32, 64][..]),
        (6, 9, &[1, 8, 64][..]),
        (10, 11, &[32][..]),
        (12, 12, &[1][..]),
    ] {
        let table = DomainTable::<F128>::new(c, d).unwrap();
        let positions: Vec<_> = (0..1 << d).collect();
        let subspaces = subspace_values(c, &positions);
        for &lanes in lane_counts {
            let message = rng.elements((1 << c) * lanes);
            let mut expected = vec![F128::zero(); (1 << d) * lanes];
            expected
                .par_chunks_mut(lanes)
                .zip(&subspaces)
                .for_each(|(position, subspaces)| {
                    for (w, values) in message.chunks_exact(lanes).enumerate() {
                        let basis = basis_value(subspaces, w);
                        for (sum, &coefficient) in position.iter_mut().zip(values) {
                            *sum += coefficient * basis;
                        }
                    }
                });
            let modes: &[bool] = if lanes * 16 <= 512 {
                &[false, true]
            } else {
                &[false]
            };
            let expected_tree = if modes.len() == 2 {
                let mut builder = MerkleBuilder::new(1 << d).unwrap();
                let mut bytes = vec![0; 16 * lanes * 16];
                builder
                    .fill_leaves(|leaves| {
                        MerkleTree::hash_canonical_into(
                            HashSuite::Sha3_256,
                            &expected,
                            lanes,
                            leaves,
                            &mut bytes,
                        )
                    })
                    .unwrap();
                Some(builder.finish(HashSuite::Sha3_256).unwrap())
            } else {
                None
            };
            let encoder = Encoder::new(&table, c, d, lanes).unwrap();
            for local_layers in 0..=c {
                for &with_leaves in modes {
                    let mut code = encoder.replicate(None, |index| message[index]).unwrap();
                    let tree = if with_leaves {
                        let mut builder = MerkleBuilder::new(1 << d).unwrap();
                        builder
                            .fill_leaves(|leaves| {
                                encoder.split_forward(
                                    &mut code,
                                    lanes,
                                    c,
                                    local_layers,
                                    Some(leaves),
                                )
                            })
                            .unwrap();
                        Some(builder.finish(HashSuite::Sha3_256).unwrap())
                    } else {
                        encoder
                            .split_forward(&mut code, lanes, c, local_layers, None)
                            .unwrap();
                        None
                    };
                    let shape = format!("c={c} d={d} lanes={lanes} local={local_layers}");
                    assert_eq!(code, expected, "{shape}");
                    if let (Some(tree), Some(expected_tree)) = (tree, expected_tree.as_ref()) {
                        assert_eq!(tree.leaves(), expected_tree.leaves(), "{shape}");
                    }
                }
            }
        }
    }
}

// keep: (c) small-field transform layers against direct evaluation
#[test]
fn every_fused_layer_split_matches_definition_over_f8() {
    let mut rng = Words(1011);
    let (c, d) = (7, 8);
    let table = DomainTable::<F8>::new(c, d).unwrap();
    for lanes in [1, 4, 32] {
        let message: Vec<_> = (0..(1 << c) * lanes)
            .map(|_| F8::from_raw(rng.next().to_le_bytes()[0]))
            .collect();
        let expected = encode_by_definition(&message, c, d, lanes).unwrap();
        let encoder = Encoder::new(&table, c, d, lanes).unwrap();
        for local_layers in 0..=c {
            let mut code = encoder.replicate(None, |index| message[index]).unwrap();
            encoder
                .split_forward(&mut code, lanes, c, local_layers, None)
                .unwrap();
            assert_eq!(code, expected, "lanes={lanes} local={local_layers}");
        }
    }
}

/// Applies `layers` to each run of `rows` rows as a single tile.
fn whole_rows(
    encoder: &Encoder<'_, F128>,
    data: &[F128],
    rows: usize,
    row_len: usize,
    layers: Range<usize>,
) -> Vec<F128> {
    let mut out = data.to_vec();
    for (run, data) in out.chunks_mut(rows * row_len).enumerate() {
        let mut rows: Vec<_> = data.chunks_mut(row_len).collect();
        encoder.fused_tile(&mut rows, layers.clone(), run << layers.end);
    }
    out
}

/// Splits `part` as far as its budget allows, collecting the pieces.
fn split_fully<'a>(
    shape: FusedShape,
    part: FusedPart<'a, F128>,
    out: &mut Vec<FusedPart<'a, F128>>,
) {
    match shape.split(part) {
        (head, Some(tail)) => {
            split_fully(shape, head, out);
            split_fully(shape, tail, out);
        }
        (part, None) => out.push(part),
    }
}

// keep: (b) fused split work exceeded its piece budget
#[test]
fn fused_split_budget_caps_pieces() {
    // Runs, row length and tile give 8192, 4096, 3 and 5 tiles; split
    // as far as allowed, the pieces still cover every tile once.
    let mut rng = Words(1021);
    let table = DomainTable::<F128>::new(16, 17).unwrap();
    let encoder = Encoder::new(&table, 16, 17, 1).unwrap();
    for (runs, row_len, tile, budget) in [
        (2, 1 << 12, 1, 32),
        (64, 64, 1, 32),
        (1, 9, 4, 32),
        (5, 8, 8, 32),
        (2, 1 << 12, 1, 1),
    ] {
        let shape = FusedShape {
            rows: 2,
            row_len,
            tile,
        };
        let data = rng.elements(runs * 2 * row_len);
        let layers = row_len.trailing_zeros() as usize..row_len.trailing_zeros() as usize + 1;
        let expected = whole_rows(&encoder, &data, 2, row_len, layers.clone());
        let mut code = data.clone();
        let mut parts = Vec::new();
        let pass = FusedPart {
            span: FusedSpan::Runs(&mut code),
            run: 0,
            pieces: budget,
        };
        split_fully(shape, pass, &mut parts);
        let tiles = runs * row_len.div_ceil(tile);
        assert_eq!(
            parts.len(),
            budget.min(tiles),
            "runs={runs} budget={budget}"
        );
        for part in parts {
            encoder.fused_part(shape, &layers, part);
        }
        assert_eq!(code, expected, "runs={runs} budget={budget}");
    }
}

// keep: (b) FIFO split queues exceeded the task budget
#[test]
#[expect(
    deprecated,
    reason = "a FIFO worker runs older queued jobs inside a waiting join"
)]
fn fused_passes_stay_within_budget_on_one_fifo_worker() {
    // Two sibling runs of 32768 one-element tiles, and 64 runs of 512.
    // A FIFO worker reports queued jobs it pops as migrated, so Rayon's
    // own counter can keep resetting; the piece budget still caps joins.
    let mut rng = Words(1019);
    let table = DomainTable::<F128>::new(16, 17).unwrap();
    let encoder = Encoder::new(&table, 16, 17, 1).unwrap();
    let fifo = ThreadPoolBuilder::new()
        .num_threads(1)
        .breadth_first()
        .build()
        .unwrap();
    let fifo4 = ThreadPoolBuilder::new()
        .num_threads(4)
        .breadth_first()
        .build()
        .unwrap();
    let twelve = ThreadPoolBuilder::new().num_threads(12).build().unwrap();
    for (runs, row_len) in [(2, 1 << 15), (64, 1 << 9)] {
        let shape = FusedShape {
            rows: 2,
            row_len,
            tile: 1,
        };
        let layers = row_len.trailing_zeros() as usize..row_len.trailing_zeros() as usize + 1;
        let data = rng.elements(runs * 2 * row_len);
        let expected = whole_rows(&encoder, &data, 2, row_len, layers.clone());
        for (pool, threads) in [(&fifo, 1), (&fifo4, 4), (&twelve, 12)] {
            let joins = AtomicUsize::new(0);
            let mut code = data.clone();
            pool.install(|| {
                let pass = FusedPart {
                    span: FusedSpan::Runs(&mut code),
                    run: 0,
                    pieces: FUSED_PIECES_PER_THREAD * rayon::current_num_threads(),
                };
                rayon::iter::split(pass, |part| {
                    let split = shape.split(part);
                    if split.1.is_some() {
                        let _ = joins.fetch_add(1, Ordering::Relaxed);
                    }
                    split
                })
                .for_each(|part| encoder.fused_part(shape, &layers, part));
            });
            assert_eq!(code, expected, "runs={runs} threads={threads}");
            assert!(joins.into_inner() < FUSED_PIECES_PER_THREAD * threads);
            let mut code = data.clone();
            pool.install(|| encoder.fused_pass(&mut code, shape, layers.clone()));
            assert_eq!(code, expected, "runs={runs} threads={threads}");
        }
    }
    let message = rng.elements(1 << 17);
    let encode = || {
        Encoder::new(&table, 13, 17, 16)
            .unwrap()
            .encode_extension(&message)
            .unwrap()
    };
    assert_eq!(fifo.install(encode), twelve.install(encode));
}

// keep: (c) additive encoding commutes with linear combinations and lane folds
#[test]
fn encoding_linearity_and_lane_fold_commutation() {
    let mut rng = Words(190);
    let table = DomainTable::<F128>::new(5, 7).unwrap();
    let a = rng.elements(3);
    let eq: Vec<_> = (0..8).map(|u| eq_e(&a, u)).collect();
    let message = rng.elements(32 * 8);
    let other = rng.elements(message.len());
    let scale = rng.element();
    let combined: Vec<_> = message
        .iter()
        .zip(&other)
        .map(|(&a, &b)| a + scale * b)
        .collect();
    let encoder = Encoder::new(&table, 5, 7, 8).unwrap();
    let code = encoder.encode_extension(&message).unwrap();
    let code_other = encoder.encode_extension(&other).unwrap();
    let code_combined = encoder.encode_extension(&combined).unwrap();
    assert!(code
        .iter()
        .zip(code_other)
        .zip(code_combined)
        .all(|((&a, b), c)| a + scale * b == c));
    let fold = |symbols: &[F128]| -> Vec<F128> {
        let positions = symbols.as_chunks::<8>().0.iter();
        positions
            .map(|lanes| lanes.iter().zip(&eq).map(|(&v, &w)| v * w).sum())
            .collect()
    };
    let folded = Encoder::new(&table, 5, 7, 1).unwrap();
    assert_eq!(
        fold(&code),
        folded.encode_extension(&fold(&message)).unwrap()
    );
    // Raw packing happens before encoding, so native challenge folds commute.
    let rows = rng.rows(7);
    assert_eq!(
        fold(&encoder.encode_rows(&rows).unwrap()),
        folded.encode_extension(&fold(&packed_rows(&rows))).unwrap()
    );
}

// keep: (c) transpose satisfies the inner-product identity
#[test]
fn transpose_inner_product_identity_dense_and_sparse() {
    let mut rng = Words(509);
    let table = DomainTable::<F128>::new(7, 8).unwrap();
    for d in 2..=8 {
        for c in 1..d {
            let encoder = Encoder::new(&table, c, d, 1).unwrap();
            let f = rng.elements(1 << c);
            let code = encode_by_definition(&f, c, d, 1).unwrap();
            for sparse in [false, true] {
                let mut g: Vec<_> = (0..1 << d)
                    .map(|i| {
                        if sparse && i % 7 != 0 {
                            F128::zero()
                        } else {
                            rng.element()
                        }
                    })
                    .collect();
                let lhs = code
                    .iter()
                    .zip(&g)
                    .fold(F128::zero(), |s, (&f, &g)| s + f * g);
                let gt = encoder.transpose(&mut g).unwrap();
                let rhs = f.iter().zip(gt).fold(F128::zero(), |s, (&f, g)| s + f * g);
                assert_eq!(lhs, rhs, "c={c},d={d},sparse={sparse}");
            }
        }
    }
}

// keep: (c) sparse transpose against direct weights across cache windows
#[test]
fn transpose_across_cache_windows_matches_direct_sparse_weights() {
    let mut rng = Words(910);
    let table = DomainTable::<F128>::new(13, 14).unwrap();
    let positions = [0usize, 73, 8191, 8192, 16383];
    let values: Vec<_> = positions.iter().map(|_| rng.element()).collect();
    let subspaces = subspace_values(13, &positions);
    let expected: Vec<F128> = (0..1 << 13)
        .map(|w| {
            let queried = values.iter().zip(&subspaces);
            queried.map(|(&v, at)| v * basis_value(at, w)).sum()
        })
        .collect();
    for threads in [1, 12] {
        on_threads(threads, || {
            let mut g = vec![F128::zero(); 1 << 14];
            for (&x, &v) in positions.iter().zip(&values) {
                g[x] = v;
            }
            assert_eq!(
                Encoder::new(&table, 13, 14, 1)
                    .unwrap()
                    .transpose(&mut g)
                    .unwrap(),
                expected
            );
        });
    }
}

// keep: (c) base transform and constant polynomial evaluations
#[test]
fn literal_smallest_transform_and_constant_message() {
    let table = DomainTable::<F128>::new(2, 3).unwrap();
    let base = [word(3), word(5)];
    let out = Encoder::new(&table, 1, 2, 1)
        .unwrap()
        .encode(&base)
        .unwrap();
    assert_eq!(
        out.iter().map(|v| v.to_raw()).collect::<Vec<_>>(),
        [3, 6, 9, 12]
    );
    let message = [word(17)];
    let encoder = Encoder::new(&table, 0, 3, 1).unwrap();
    assert_eq!(encoder.encode_extension(&message).unwrap(), [message[0]; 8]);
    let mut g = [message[0]; 8];
    assert_eq!(encoder.transpose(&mut g).unwrap(), [F128::zero()]);
}

// keep: (e) transform rejects malformed dimensions
#[test]
fn bad_transform_dimensions_are_typed_errors() {
    let table = DomainTable::<F128>::new(2, 3).unwrap();
    for (c, lanes, expected) in [
        (4, 1, WhirPart::Levels),
        (2, 0, WhirPart::Leaves),
        (2, 3, WhirPart::Leaves),
    ] {
        assert!(
            matches!(
                Encoder::new(&table, c, 3, lanes),
                Err(WhirError::Shape { part, .. }) if part == expected
            ),
            "c={c} lanes={lanes}"
        );
    }
    assert!(matches!(
        Encoder::new(&table, 2, 3, 1usize << (usize::BITS - 1)),
        Err(WhirError::LengthOverflow { .. })
    ));
    let shape = |part, expected, actual| WhirError::Shape {
        part,
        expected,
        actual,
    };
    let encoder = Encoder::new(&table, 2, 3, 1).unwrap();
    assert_eq!(
        encoder.encode_extension(&[]),
        Err(shape(WhirPart::FinalValues, 4, 0))
    );
    assert_eq!(encoder.encode_rows(&[]), Err(shape(WhirPart::Rows, 2, 0)));
    assert_eq!(
        encoder.transpose(&mut []),
        Err(shape(WhirPart::Leaves, 8, 0))
    );
    assert_eq!(
        Encoder::new(&table, 2, 3, 2).unwrap().transpose(&mut []),
        Err(shape(WhirPart::Leaves, 1, 2))
    );
}

// keep: (c) parallel cache-window encoding against direct evaluation
#[test]
fn parallel_cache_windows_obey_definition() {
    let mut rng = Words(47);
    let table = DomainTable::<F128>::new(13, 14).unwrap();
    // Unit messages evaluate to their literal basis polynomial; the message
    // size crosses the cache boundary without a quadratic reference encoder.
    for threads in [1, 12] {
        on_threads(threads, || {
            let lanes = 64;
            let encoder = Encoder::new(&table, 13, 14, lanes).unwrap();
            let mut f = vec![F128::zero(); (1 << 13) * lanes];
            let coefficient = rng.element();
            let w = 0b1010_1010_1010;
            f[w * lanes + 19] = coefficient;
            let code = encoder.encode_extension(&f).unwrap();
            for (x, row) in code.chunks_exact(lanes).enumerate() {
                let basis = (0..13)
                    .filter(|l| w & (1 << l) != 0)
                    .fold(F128::one(), |p, l| p * table.w_hat(l, x as u32));
                assert_eq!(row[19], coefficient * basis);
                assert!(row.iter().enumerate().all(|(u, v)| u == 19 || v.is_zero()));
            }
        });
    }
}

// keep: (c) global fused transform against sampled direct evaluations
#[test]
fn fused_global_passes_match_sampled_polynomial_values() {
    for c in [17, 18] {
        let d = c + 1;
        let w = (1usize << 13)
            | (1 << 12)
            | (1 << 11)
            | (1 << 3)
            | 1
            | if c == 18 { 7 << (c - 3) } else { 0 };
        let table = DomainTable::<F128>::new(c, d).unwrap();
        let mut positions = vec![
            0usize, 1, 9, 127, 128, 1023, 1024, 2047, 2048, 16383, 16384, 65535, 65536, 131_072,
            262_143,
        ];
        if c == 18 {
            positions.extend([262_144, 393_216, 524_287]);
        }
        let subspaces = subspace_values(c, &positions);
        let coefficient = packed([3, 5]);

        for threads in [1, 12] {
            on_threads(threads, || {
                let lanes = 16;
                let mut message = vec![F128::zero(); (1 << c) * lanes];
                message[w * lanes + 7] = coefficient;
                message[(w | 2) * lanes + 8] = coefficient;
                let code = Encoder::new(&table, c, d, lanes)
                    .unwrap()
                    .encode_extension(&message)
                    .unwrap();
                for (&x, subspaces) in positions.iter().zip(&subspaces) {
                    let row = &code[x * lanes..(x + 1) * lanes];
                    assert_eq!(row[7], coefficient * basis_value(subspaces, w));
                    assert_eq!(row[8], coefficient * basis_value(subspaces, w | 2));
                    assert!(row
                        .iter()
                        .enumerate()
                        .all(|(u, v)| u == 7 || u == 8 || v.is_zero()));
                }
                drop(code);
                drop(message);

                let lanes = 32;
                let word_lanes = 2 * lanes;
                let mut rows = vec![[0u64; 4]; (1 << c) * word_lanes / 4];
                rows[(w * word_lanes + 19) / 4][19 % 4] = 3;
                let code = Encoder::new(&table, c, d, lanes)
                    .unwrap()
                    .encode_rows(&rows)
                    .unwrap();
                for (&x, subspaces) in positions.iter().zip(&subspaces) {
                    let row = &code[x * lanes..(x + 1) * lanes];
                    assert_eq!(row[9], packed([0, 3]) * basis_value(subspaces, w));
                    assert!(row.iter().enumerate().all(|(u, v)| u == 9 || v.is_zero()));
                }
            });
        }
    }
}

// keep: (b) ARM64 mixed radix-4 butterfly panics on an undersized slice instead of reading OOB
#[cfg(all(
    feature = "arch",
    target_arch = "aarch64",
    target_feature = "neon",
    target_feature = "aes",
    target_endian = "little"
))]
#[test]
#[should_panic(expected = "stride <= block.len() / 4")]
fn arm64_radix4_full_word_panics_on_undersized_slice() {
    use crate::arch::ntt::{FullTwiddle, PreparedTwiddle};

    let mut block = [F128::zero(); 3];
    let t1 = FullTwiddle::from_f128(F128::from_raw(1u128 << 80));
    PreparedTwiddle::butterfly_full_word_radix4(&mut block, 1, t1, 3, 5);
}

// keep: (b) ARM64 all-full radix-4 butterfly panics on an undersized slice instead of reading OOB
#[cfg(all(
    feature = "arch",
    target_arch = "aarch64",
    target_feature = "neon",
    target_feature = "aes",
    target_endian = "little"
))]
#[test]
#[should_panic(expected = "stride <= block.len() / 4")]
fn arm64_radix4_full_panics_on_undersized_slice() {
    use crate::arch::ntt::PreparedTwiddle;

    let mut block = [F128::zero(); 3];
    let full = PreparedTwiddle::new(F128::from_raw(1u128 << 80));
    PreparedTwiddle::butterfly_radix4(&mut block, 1, full, full, full);
}
